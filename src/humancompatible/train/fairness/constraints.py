r"""Group-fairness constraints, shaped for a dual optimizer with ``is_ineq=True``.

Each function computes a statistic :math:`\bar\psi_q` for each of the :math:`K` groups
:math:`q` (the batch mean of the predicted probability, of the predicted probability over
the samples with label 1 or 0, or of the loss) and compares the groups in one of two ways
(``mode``):

- ``"pairwise"`` (default): :math:`\bar\psi_q - \bar\psi_{q'}` for every *ordered* pair
  :math:`q \neq q'`, i.e. :math:`K(K-1)` values, in row-major order of the group indices
  (the columns of ``sens``): :math:`(0, 1), (0, 2), \dots, (0, K-1), (1, 0), (1, 2), \dots`.
  With ``absolute=True``, the unordered pairs :math:`q < q'` come in the order of
  :func:`torch.triu_indices`.
- ``"overall"``: :math:`\bar\psi - \bar\psi_q` for every group :math:`q`, i.e. :math:`K`
  values, where :math:`\bar\psi` is the same statistic over the whole batch (groups
  ignored). ``ratio=True`` gives the relative gap :math:`1 - \bar\psi_q / \bar\psi`
  instead; if :math:`\bar\psi = 0`, all values are 0 (no bound subtracted).
  One-sided: only groups *below* the batch value are penalized (:func:`fpr_parity` and
  :func:`loss_parity`: *above*, since a lower false-positive rate or loss is better),
  unless ``absolute=True``.

Every function subtracts its ``bound`` :math:`\varepsilon` from the gaps, so a returned
value is :math:`\le 0` exactly when that constraint holds. Pairwise gaps come with both
signs, so bounding all of them by :math:`\varepsilon` is the same as bounding
:math:`|\bar\psi_q - \bar\psi_{q'}|`, but each constraint is smooth. Pass ``absolute=True``
to get :math:`|\bar\psi_q - \bar\psi_{q'}|` over the :math:`K(K-1)/2` unordered pairs
instead, or :math:`|\bar\psi - \bar\psi_q|` in overall mode (two-sided; nonsmooth at 0)::

    dual = ALM(m=K * (K - 1), lr=0.01, is_ineq=True)
    ...
    c = demographic_parity(torch.sigmoid(logits), sens, bound=0.05)
    dual.update_forward(loss, c).backward()

``sens`` is a float one-hot ``(n, K)`` group-membership matrix: every sample must
belong to exactly one group (each row has exactly one 1). Rates are computed from
predicted probabilities, i.e. they are soft (differentiable) versions of the usual
rates of hard predictions.

On a minibatch, a group may have no samples (or, for the rates conditioned on the
label, no samples with that label). Its statistic is then undefined, so every value
involving it is set to exactly 0, with no bound subtracted: no evidence, rather than a
spurious violation or satisfaction. Subtracting the bound yourself instead would make
these values read as satisfied.
"""

import torch
from torch import Tensor

__all__ = ["demographic_parity", "equal_opportunity", "fpr_parity", "loss_parity"]


def _group_means(
    x: Tensor, w: Tensor, sens: Tensor, group_weights: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted means ``sum(w * x) / sum(w)`` per group, over the batch, and group presence.

    ``x`` is the predictions for rate constraints, loss for loss constraints.
    ``w = torch.ones_like(x)`` for positive rate, ``label`` for TPR, 1-``label`` for FPR.
    ``group_weights`` (shape ``(K,)``) reweights the groups in the batch-wide mean only: a
    per-group constant cancels in each group's own mean.

    If a group is absent from the batch, returns all zeros for that group.
    """
    num = (w * x) @ sens
    den = w @ sens
    g = 1 if group_weights is None else group_weights.to(den)
    ref_den = (g * den).sum()
    # a weighted count can be in (0, 1), so guard only the empty case (num is 0 then too)
    ref = (g * num).sum() / torch.where(ref_den > 0, ref_den, 1)
    return num / den.clamp(min=1), ref, den > 0


def _gaps(
    stat: Tensor,
    present: Tensor,
    bound: float,
    mode: str,
    absolute: bool,
    ref: Tensor,
    ratio: bool,
    lower_is_better: bool = False,
) -> Tensor:
    """Gaps of ``stat`` in the given ``mode`` (see module docstring), zeroed where a group is absent.

    ``ref`` is the batch-wide statistic, used in ``"overall"`` mode. With
    ``lower_is_better``, the one-sided overall gap is reversed (:math:`\\bar\\psi_q - \\bar\\psi`), so that
    groups *above* the batch value are penalized.
    """
    if mode == "overall":
        if ratio:
            ok = (ref != 0) & present # "overall is not 0" and "group is not absent from batch"
            diff = torch.where(ok, 1 - stat / torch.where(ok, ref, torch.ones_like(ref)), 0.0)
        else:
            ok = present
            diff = ref - stat
        diff = torch.where(ok, diff, torch.zeros_like(diff))
        if lower_is_better:
            # reverse before the bound is subtracted, so the bound still loosens the constraint
            diff = -diff
        if absolute:
            diff = diff.abs()
        return diff - torch.where(ok, bound, 0.0)
    
    if mode != "pairwise":
        raise ValueError(f"mode must be 'pairwise' or 'overall', got {mode!r}")
    if ratio:
        raise ValueError("ratio=True is only supported for mode='overall'")
    k, device = stat.shape[0], stat.device
    if absolute:
        i, j = torch.triu_indices(k, k, 1, device=device)
    else:  # ordered pairs i != j, row-major
        i = torch.arange(k, device=device).repeat_interleave(k - 1)
        j = torch.arange(k - 1, device=device).repeat(k)
        j = j + (j >= i)
    both_present = present[i] & present[j]
    diff = torch.where(both_present, stat[i] - stat[j], 0.0)
    if absolute:
        diff = diff.abs()
    return diff - torch.where(both_present, bound, 0.0)


def demographic_parity(
    pred: Tensor, sens: Tensor, bound: float = 0, mode: str = "pairwise", absolute: bool = False, ratio: bool = False,
    group_weights: Tensor | None = None,
) -> Tensor:
    r"""Demographic-parity gaps in the positive rate :math:`\bar\psi_q` of each group :math:`q`:
    the mean of ``pred`` over the group, a soft version of :math:`P(\hat Y = 1 \mid q)`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, K)``; exactly one 1 per row.
    :param bound: Tolerance :math:`\varepsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`\bar\psi_q - \bar\psi_{q'}` for every ordered pair of
        groups :math:`q \neq q'` (both signs, so bounding all by :math:`\varepsilon` bounds the
        absolute gap). ``"overall"``: :math:`\bar\psi - \bar\psi_q` for every group
        :math:`q`, where :math:`\bar\psi` is the positive rate over the whole batch; penalizes
        only groups below it.
    :param absolute: Return :math:`|\bar\psi_q - \bar\psi_{q'}|` over unordered pairs
        :math:`q < q'` (pairwise), or the two-sided :math:`|\bar\psi - \bar\psi_q|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`1 - \bar\psi_q / \bar\psi` instead
        (:math:`|1 - \bar\psi_q / \bar\psi|` with ``absolute``).
    :param group_weights: Per-group weights, shape ``(K,)``, applied to the batch-wide statistic
        :math:`\bar\psi` (overall mode only). Pass a batch sampler's ``group_weights`` so that
        :math:`\bar\psi` estimates the population value despite the sampler's group composition.
    :return: ``K(K-1)`` values (pairwise), ``K(K-1)/2`` (pairwise,
        ``absolute``), or ``K`` (overall), minus ``bound``. Those involving a group absent from the batch are 0.
    """
    pred = pred.reshape(-1)
    stat, ref, present = _group_means(pred, torch.ones_like(pred), sens, group_weights)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio)


def equal_opportunity(
    pred: Tensor,
    sens: Tensor,
    label: Tensor,
    bound: float = 0,
    mode: str = "pairwise",
    absolute: bool = False,
    ratio: bool = False,
    group_weights: Tensor | None = None,
) -> Tensor:
    r"""Gaps in the true-positive rate :math:`\bar\psi_q` of each group :math:`q`: the mean of
    ``pred`` over the group's samples with ``label == 1``, a soft version of
    :math:`P(\hat Y = 1 \mid Y = 1, q)`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, K)``; exactly one 1 per row.
    :param label: Binary targets, shape ``(n,)`` or ``(n, 1)``.
    :param bound: Tolerance :math:`\varepsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`\bar\psi_q - \bar\psi_{q'}` for every ordered pair of
        groups :math:`q \neq q'` (both signs, so bounding all by :math:`\varepsilon` bounds the
        absolute gap). ``"overall"``: :math:`\bar\psi - \bar\psi_q` for every group
        :math:`q`, where :math:`\bar\psi` is the rate over the whole batch; penalizes only
        groups below it.
    :param absolute: Return :math:`|\bar\psi_q - \bar\psi_{q'}|` over unordered pairs
        :math:`q < q'` (pairwise), or the two-sided :math:`|\bar\psi - \bar\psi_q|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`1 - \bar\psi_q / \bar\psi` instead
        (:math:`|1 - \bar\psi_q / \bar\psi|` with ``absolute``).
    :param group_weights: Per-group weights, shape ``(K,)``, applied to the batch-wide statistic
        :math:`\bar\psi` (overall mode only). Pass a batch sampler's ``group_weights`` so that
        :math:`\bar\psi` estimates the population value despite the sampler's group composition.
    :return: TPR gaps: ``K(K-1)`` values (pairwise), ``K(K-1)/2`` (pairwise,
        ``absolute``), or ``K`` (overall), minus ``bound``. Those involving a group with no
        samples of the relevant label in the batch are 0.
    """
    pred, label = pred.reshape(-1), label.reshape(-1).to(pred.dtype)
    stat, ref, present = _group_means(pred, label, sens, group_weights)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio)


def fpr_parity(
    pred: Tensor,
    sens: Tensor,
    label: Tensor,
    bound: float = 0,
    mode: str = "pairwise",
    absolute: bool = False,
    ratio: bool = False,
    group_weights: Tensor | None = None,
) -> Tensor:
    r"""Gaps in the false-positive rate :math:`\bar\psi_q` of each group :math:`q`: the mean of
    ``pred`` over the group's samples with ``label == 0``, a soft version of
    :math:`P(\hat Y = 1 \mid Y = 0, q)`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, K)``; exactly one 1 per row.
    :param label: Binary targets, shape ``(n,)`` or ``(n, 1)``.
    :param bound: Tolerance :math:`\varepsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`\bar\psi_q - \bar\psi_{q'}` for every ordered pair of
        groups :math:`q \neq q'` (both signs, so bounding all by :math:`\varepsilon` bounds the
        absolute gap). ``"overall"``: :math:`\bar\psi_q - \bar\psi` for every group
        :math:`q`, where :math:`\bar\psi` is the rate over the whole batch; penalizes only
        groups above it. False positives are treated as the harm: no group's FPR may exceed
        the batch FPR by more than ``bound``. Use ``absolute=True`` to also bound groups
        below it.
    :param absolute: Return :math:`|\bar\psi_q - \bar\psi_{q'}|` over unordered pairs
        :math:`q < q'` (pairwise), or the two-sided :math:`|\bar\psi_q - \bar\psi|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`\bar\psi_q / \bar\psi - 1` instead
        (:math:`|\bar\psi_q / \bar\psi - 1|` with ``absolute``).
    :param group_weights: Per-group weights, shape ``(K,)``, applied to the batch-wide statistic
        :math:`\bar\psi` (overall mode only). Pass a batch sampler's ``group_weights`` so that
        :math:`\bar\psi` estimates the population value despite the sampler's group composition.
    :return: FPR gaps: ``K(K-1)`` values (pairwise), ``K(K-1)/2`` (pairwise,
        ``absolute``), or ``K`` (overall), minus ``bound``. Those involving a group with no
        samples of the relevant label in the batch are 0.
    """
    pred, label = pred.reshape(-1), label.reshape(-1).to(pred.dtype)
    stat, ref, present = _group_means(pred, 1 - label, sens, group_weights)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio, lower_is_better=True)

def loss_parity(
    loss: Tensor, sens: Tensor, bound: float = 0, mode: str = "pairwise", absolute: bool = False, ratio: bool = False,
    group_weights: Tensor | None = None,
) -> Tensor:
    r"""Gaps in the mean loss :math:`\bar\psi_q` of each group :math:`q`.

    :param loss: Per-sample loss, shape ``(n,)`` -- e.g. from a criterion with ``reduction="none"``.
    :param sens: One-hot group membership, shape ``(n, K)``; exactly one 1 per row.
    :param bound: Tolerance :math:`\varepsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`\bar\psi_q - \bar\psi_{q'}` for every ordered pair of
        groups :math:`q \neq q'` (both signs, so bounding all by :math:`\varepsilon` bounds the
        absolute gap). ``"overall"``: :math:`\bar\psi_q - \bar\psi` for every group :math:`q`,
        where :math:`\bar\psi` is the mean loss over the whole batch; penalizes only groups
        with above-average loss.
    :param absolute: Return :math:`|\bar\psi_q - \bar\psi_{q'}|` over unordered pairs
        :math:`q < q'` (pairwise), or the two-sided :math:`|\bar\psi_q - \bar\psi|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`\bar\psi_q / \bar\psi - 1`
        instead (:math:`|\bar\psi_q / \bar\psi - 1|` with ``absolute``).
    :param group_weights: Per-group weights, shape ``(K,)``, applied to the batch-wide statistic
        :math:`\bar\psi` (overall mode only). Pass a batch sampler's ``group_weights`` so that
        :math:`\bar\psi` estimates the population value despite the sampler's group composition.
    :return: ``K(K-1)`` values (pairwise), ``K(K-1)/2`` (pairwise, ``absolute``), or ``K``
        (overall), minus ``bound``. Those involving a group absent from the batch are 0.
    """
    loss = loss.reshape(-1)
    stat, ref, present = _group_means(loss, torch.ones_like(loss), sens, group_weights)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio, lower_is_better=True)
