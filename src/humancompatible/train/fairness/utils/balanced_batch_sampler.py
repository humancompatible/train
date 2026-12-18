import numpy as np
import torch
from torch.utils.data import Sampler
from typing import Iterable, Optional, Sequence


def to_group_indices(group_onehot, group_indices):
    """Validate the group spec (exactly one of one-hot / index lists, no overlap) and return index lists."""
    if group_indices is None and group_onehot is None:
        raise ValueError(
            "Exactly one of `group_onehot`, `group_indices` must be given, got neither"
        )
    if group_indices is not None and group_onehot is not None:
        raise ValueError(
            "Exactly one of `group_onehot`, `group_indices` must be given, got both"
        )

    # convert one-hot group masks (fairret style) to group indices
    if group_onehot is not None:
        group_onehot = group_onehot.cpu().numpy()
        group_indices = [
            np.flatnonzero(group_onehot[:, gr] == 1)
            for gr in range(group_onehot.shape[-1])
        ]

    all_indices = np.concatenate([np.asarray(g, dtype=int) for g in group_indices])
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError(
            "Groups must not overlap: some samples belong to more than one group."
        )
    return group_indices


class BalancedBatchSampler(Sampler[list[int]]):
    """
    A batch sampler that yields an equal number of samples from each group, with groups specified either by one-hot
    encoding or by index lists. It yields whole batches (lists of indices), so pass it to
    ``DataLoader(batch_sampler=...)``, not ``sampler=``.

    With ``K`` groups and batch size ``B``, each batch holds ``B // K`` samples of each group, in random order (the
    whole batch is shuffled, so samples of one group are NOT contiguous).

    Groups listed in ``extend_groups`` are oversampled: their samples are reused across batches so that the epoch is
    as long as the largest group allows, instead of ending when the smallest group is exhausted. A group that is not
    extended still binds the epoch length. With ``n = B // S`` samples per group per batch, the number of batches is
    ``min_q(target_q) // n``, where ``target_q`` is the size of the largest group if group ``q`` is extended and the
    size of group ``q`` itself otherwise.

    Oversampling reuses a group's samples evenly: over one epoch, each sample of an extended group is drawn either
    ``floor`` or ``ceil`` of the per-sample average, and no sample is ever repeated within a single batch.

    Because every batch draws the same number of samples per group regardless of true group size, the batch loss
    over-represents small groups relative to their population share. The ``group_weights`` property gives the
    inverse-propensity per-group weight (``K * group_size / total_size``) that corrects for this: passing it, indexed
    per sample, as the per-element ``weight`` of a mean-reduced loss (e.g. ``BCEWithLogitsLoss``; not
    ``CrossEntropyLoss``, whose ``weight`` is per-class) recovers an unbiased estimate of the population loss.

    :param group_onehot: One-hot group memberships of shape ``(n_samples, K)``; every sample must belong to exactly
        one group (each row has exactly one 1). Defaults to ``None``.
    :type group_onehot: torch.Tensor
    :param group_indices: Index list for each group; the lists must be disjoint and together cover every sample.
        Defaults to ``None``. Exactly one of ``group_onehot`` and ``group_indices`` must be given.
    :type group_indices: Sequence[Sequence[int]]
    :param batch_size: Number of samples per batch (``B``). Must be divisible by ``K``, and every group must have at
        least ``B // K`` samples; otherwise ``ValueError`` is raised. Defaults to 1.
    :type batch_size: int
    :param drop_last: If ``True``, drop the last incomplete batch. Supports only ``True`` for now. Defaults to ``True``.
    :type drop_last: bool
    :param extend_groups: Groups to extend (oversample): either their indices, or ``True`` for all of them.
        Defaults to ``None``.
    :type extend_groups: bool | Iterable[int]
    :param generator: Optional ``torch.Generator`` for reproducible sampling; shuffles are drawn on its device. When
        ``None``, the global RNG on torch's default device is used.
    :type generator: torch.Generator
    """

    def __init__(
        self,
        group_onehot: Optional[torch.Tensor] = None,
        group_indices: Optional[Sequence[Sequence[int]]] = None,
        batch_size: int = 1,
        drop_last: bool = True,
        extend_groups: Optional[bool | Iterable[int]] = None,
        generator: Optional[torch.Generator] = None,
    ):

        group_indices = to_group_indices(group_onehot, group_indices)
        self._n_groups = len(group_indices)
        # Check if batch_size is divisible by the number of groups
        if not batch_size % self._n_groups == 0:
            raise ValueError(
                f"Batch size ({batch_size}) must be divisible by the number of groups ({self._n_groups})."
            )
        self.batch_size = batch_size
        self._n_samples_per_group = batch_size // self._n_groups
        if not all(
            [self._n_samples_per_group <= len(group) for group in group_indices]
        ):
            raise ValueError(
                f"Size of every group must be greater or equal to batch_size / number_of_groups to avoid repeating samples within a batch. "
                + f"Got {self._n_samples_per_group} samples per group, {[len(group) for group in group_indices]} group lengths."
            )

        if drop_last is False:
            raise NotImplementedError("drop_last=False not supported yet!")
        self.drop_last = drop_last

        self._group_indices = group_indices
        self._group_sizes = [len(indices) for indices in group_indices]
        # `True` extends every group; an iterable names the groups to extend
        if extend_groups is True:
            self._extend_groups = frozenset(range(self._n_groups))
        elif extend_groups is None or extend_groups is False:
            self._extend_groups = frozenset()
        else:
            self._extend_groups = frozenset(extend_groups)

        self.generator = generator
        # randperm is drawn on the generator's device, otherwise the default one
        self._device = generator.device if generator is not None else None

    def _stream(self, size, length):
        """Stream of ``length`` group-local indices, in tiles of ``_n_samples_per_group``.

        A tile never repeats an index, and each index is used ``floor`` or ``ceil`` of
        ``length / size`` times: every drawn permutation contributes each of its entries
        to the stream exactly once, either as ``fill`` or later off the deck.
        """
        n = self._n_samples_per_group
        out, deck = [], []
        while len(out) < length:
            tile, deck = deck[:n], deck[n:]
            if len(tile) < n:  # deck ran out mid-tile
                perm = torch.randperm(
                    size, generator=self.generator, device=self._device
                ).tolist()
                held = set(tile)
                fill = [i for i in perm if i not in held][: n - len(tile)]
                tile += fill
                deck = [i for i in perm if i not in fill]
            out.extend(tile)
        return out[:length]

    def __iter__(self):
        n = self._n_samples_per_group
        n_batches = len(self)
        # extended groups are streamed past their size, the rest get a permutation prefix
        streams = [self._stream(size, n_batches * n) for size in self._group_sizes]
        for batch_idx in range(n_batches):
            start = batch_idx * n
            end = start + n
            batch = [
                self._group_indices[group_idx][i]
                for group_idx in range(self._n_groups)
                for i in streams[group_idx][start:end]
            ]
            # Yield the global indices for the batch, shuffled within the batch
            shuffled_batch_indices = torch.randperm(
                len(batch), generator=self.generator, device=self._device
            )
            yield [batch[i] for i in shuffled_batch_indices.tolist()]

    def __len__(self):
        # an extended group is streamed up to the largest group; the rest bind as they are
        return (
            min(
                max(self._group_sizes)
                if group_idx in self._extend_groups
                else self._group_sizes[group_idx]
                for group_idx in range(self._n_groups)
            )
            // self._n_samples_per_group
        )

    @property
    def group_weights(self) -> torch.Tensor:
        """Inverse-propensity per-group weight (n_groups * population proportion), shape
        ``(K,)``, correcting for this sampler's equal per-batch group representation.
        Index it per sample (``group_weights[group_id]``) and pass the result as the
        per-element ``weight`` of a mean-reduced loss; passing the ``(K,)`` tensor itself
        to e.g. ``CrossEntropyLoss(weight=...)`` would weight classes, not groups."""
        sizes = torch.tensor(self._group_sizes, dtype=torch.float32)
        return self._n_groups * sizes / sizes.sum()
