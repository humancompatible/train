import numpy as np
import torch
from torch.utils.data import Sampler
from typing import Optional, Sequence

from .balanced_batch_sampler import to_group_indices

class ProportionalBatchSampler(Sampler[list[int]]):
    """
    A batch sampler that yields batches whose group composition matches the groups' proportions in the
    data (stratified sampling). It yields whole batches (lists of indices), so pass it to
    ``DataLoader(batch_sampler=...)``, not ``sampler=``.

    With group sizes ``size_q``, total ``T`` and batch size ``B``, group ``q`` contributes
    ``n_q ≈ B * size_q / T`` samples to every batch, with ``sum n_q = B`` and ``n_q >= 1`` so no group
    vanishes from a batch. Slots are allocated greedily to minimise the epoch length (Adams' apportionment
    method). Batches are shuffled, so samples of one group are NOT contiguous.

    An epoch lasts ``max_q ceil(size_q / n_q)`` batches (close to ``T // B``), so every sample is seen at
    least once; groups that run out are re-shuffled, so samples of oversampled (small) groups repeat within
    an epoch. Unlike :class:`BalancedBatchSampler`, a sample can occasionally appear twice in the same
    batch, where one shuffle of its group ends and the next begins.

    Rounding makes the batch slightly mis-represent groups; the ``group_weights`` property
    (``B * size_q / (T * n_q)``, close to 1) corrects for it when passed, indexed per sample, as the
    per-element ``weight`` of a mean-reduced loss.

    :param group_onehot: Tensor of one-hot-encoded group memberships of shape ``(N, K)``; every sample must
        belong to exactly one group (each row has exactly one 1). Defaults to ``None``.
    :type group_onehot: torch.Tensor
    :param group_indices: Index list for each group; the lists must be disjoint and together cover every
        sample. Defaults to ``None``. Exactly one of ``group_onehot`` and ``group_indices`` must be given.
    :type group_indices: Sequence[Sequence[int]]
    :param batch_size: Number of samples per batch; must be at least the number of groups. Defaults to 1.
    :type batch_size: int
    :param generator: Optional ``torch.Generator`` for reproducible sampling; shuffles are drawn on its
        device. When ``None``, the global RNG on torch's default device is used.
    :type generator: torch.Generator
    """

    def __init__(
        self,
        group_onehot: Optional[torch.Tensor] = None,
        group_indices: Optional[Sequence[Sequence[int]]] = None,
        batch_size: int = 1,
        generator: Optional[torch.Generator] = None,
    ):
        self._group_indices = to_group_indices(group_onehot, group_indices)
        self._group_sizes = np.array([len(g) for g in self._group_indices])
        n_groups = len(self._group_sizes)
        if batch_size < n_groups:
            raise ValueError(
                f"Batch size ({batch_size}) must be at least the number of groups ({n_groups})."
            )
        self.batch_size = batch_size

        # every group gets 1 slot; each extra slot goes to the group needing the most batches to be covered,
        # which minimises the epoch length max_g ceil(size_g / n_g), hence the repeats len * B - T within an epoch
        n = np.ones(n_groups, dtype=int)
        while sum(n) < batch_size:
            n[np.argmax(self._group_sizes / n)] += 1
        self._n_per_group = n

        self.generator = generator
        self._device = generator.device if generator is not None else None

    def _randperm(self, size):
        return torch.randperm(size, generator=self.generator, device=self._device).tolist()

    def __iter__(self):
        # groups that run out are re-shuffled, so small groups repeat within an epoch
        perms = [
            sum((self._randperm(N_g) for _ in range(int(np.ceil(len(self) * n_g / N_g)))), [])
            for N_g, n_g in zip(self._group_sizes, self._n_per_group)
        ]
        for batch in range(len(self)):
            batch = [
                self._group_indices[g][i]
                for g, n_g in enumerate(self._n_per_group)
                for i in perms[g][batch * n_g : (batch + 1) * n_g]
            ]
            yield [batch[i] for i in self._randperm(len(batch))]

    def __len__(self):
        return int(max(np.ceil(self._group_sizes / self._n_per_group)))

    @property
    def group_weights(self) -> torch.Tensor:
        """Per-group weight (true share / batch share), shape ``(K,)``, correcting the rounding in the
        batch composition. Index it per sample (``group_weights[group_id]``) and pass the result as the
        per-element ``weight`` of a mean-reduced loss."""
        share = self.batch_size * self._group_sizes / self._group_sizes.sum()
        return torch.tensor(share / self._n_per_group, dtype=torch.float32)
