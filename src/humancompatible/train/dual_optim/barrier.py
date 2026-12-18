r"""
Penalty-barrier functions :math:`\varphi` and their derivatives, used by
:class:`~humancompatible.train.dual_optim.pbm.PBM` (its ``pbf`` argument).

Each :math:`\varphi` equals :math:`t + t^2/2` for :math:`t` above a threshold and
continues with a different tail below it, matching value and first derivative at
the threshold. A more detailed description of the properties of these functions:
https://www.researchgate.net/publication/2775406_PenaltyBarrier_Multiplier_Methods_for_Convex_Programming_Problems

The piecewise functions use ``torch.where`` (no boolean indexing, so no GPU->CPU sync);
the inactive branch is fed a safe dummy input so it never produces NaN gradients.
"""

import torch


def augmented_lagrangian(t):
    r"""
    :math:`\varphi(t) = t + t^2/2` for :math:`t \ge -1`, else :math:`-1/2`.
    """
    return torch.where(t >= -1, t + 0.5 * torch.square(t), -0.5 * torch.ones_like(t))


def quad_log(t):
    r"""
    Quadratic-logarithmic :math:`\varphi(t) = t + t^2/2` for :math:`t \ge -1/2`, else
    :math:`-\tfrac14 \log(-2t) - \tfrac38`.
    """
    mask = t >= -0.5
    tl = torch.where(mask, -1.0, t)
    return torch.where(
        mask, t + 0.5 * torch.square(t), -0.25 * torch.log(-2 * tl) - 3 / 8
    )


def quad_recipr(t):
    r"""
    Quadratic-reciprocal :math:`\varphi(t) = t + t^2/2` for :math:`t \ge -1/3`, else
    :math:`\tfrac{32}{27} \cdot \tfrac{1}{1 - t} - \tfrac76`.
    """
    mask = t >= -1 / 3
    tl = torch.where(mask, -1.0, t)
    return torch.where(mask, t + 0.5 * torch.square(t), (32 / 27) / (1 - tl) - 7 / 6)


def aug_lagr_der(t):
    r"""Derivative of :func:`augmented_lagrangian`: :math:`1 + t` for :math:`t \ge -1`, else 0."""
    return torch.where(t >= -1, 1 + t, torch.zeros_like(t))


def quad_log_der(t):
    r"""Derivative of :func:`quad_log`: :math:`1 + t` for :math:`t \ge -1/2`, else :math:`-1/(4t)`."""
    mask = t >= -0.5
    tl = torch.where(mask, -1.0, t)
    return torch.where(mask, 1 + t, -1 / (4 * tl))


def quad_recipr_der(t):
    r"""Derivative of :func:`quad_recipr`: :math:`1 + t` for :math:`t \ge -1/3`, else :math:`\tfrac{32}{27} (1 - t)^{-2}`."""
    mask = t >= -1 / 3
    tl = torch.where(mask, -1.0, t)
    return torch.where(mask, 1 + t, (32 / 27) / torch.square(1 - tl))
