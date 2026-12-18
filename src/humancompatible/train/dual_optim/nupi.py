import torch
import torch.distributed as dist
from typing import Any, Optional, Tuple
from torch import Tensor

from .base import DualOptimizer

# cite: On PI Controllers for Updating Lagrange Multipliers in Constrained Optimization
# https://arxiv.org/pdf/2406.04558v1


class nuPI(DualOptimizer):
    def __init__(
        self,
        m: int = None,
        nu: float = 0.99,
        init_duals: float | Tensor = None,
        *,
        dual_range: Tuple[float, float] = (-100.0, 100.0),
        ki: float = 0.1,
        kp: float = 1.0,
        is_ineq: bool = False,
        device=None,
        process_group: Optional[dist.ProcessGroup] = None,
        name: Optional[str] = None,
    ) -> None:

        params, settings = self._make_group(
            m, nu, ki, kp, init_duals, dual_range, is_ineq, device
        )
        if name is not None:
            settings["name"] = name
        super().__init__(
            [{"params": params, **settings}],
            self._scalar_defaults(settings),
            process_group=process_group,
        )

    @classmethod
    def _make_group(
        cls,
        m: int = None,
        nu: float = None,
        ki: float = None,
        kp: float = None,
        init_duals: float | Tensor = None,
        dual_range: Tuple[float, float] = None,
        is_ineq: bool = None,
        device=None,
    ):
        duals, settings = cls._base_group(m, init_duals, dual_range, is_ineq, device)
        settings.update(
            {
                "nu": nu,
                "ki": ki,
                "kp": kp,
                "momentum_buffer": torch.zeros_like(
                    duals.data, requires_grad=False, device=device
                ),
            }
        )
        settings = cls._drop_none(settings)
        # False must survive the drop-None filter, so it is set afterwards.
        settings["_momentum_initialized"] = False
        return [duals], settings

    def add_constraint_group(
        self,
        m: int,
        nu: float = None,
        ki: float = None,
        kp: float = None,
        init_duals: Tensor = None,
        dual_range: tuple[float, float] = None,
        is_ineq: bool = None,
        device=None,
        *,
        name: str = None,
    ) -> None:
        """
        Allows to add a group of dual variables with separate initial values and controller gains.

        :param m: Size of group (number of dual variables to add)
        :type m: int
        :param nu: Decay of the error buffer.
        :type nu: float
        :param ki: Integral gain.
        :type ki: float
        :param kp: Proportional gain.
        :type kp: float
        :param init_duals: Initial values for the new dual variables. Defaults to 0 (not inherited from the optimizer).
        :type init_duals: Tensor
        :param dual_range: After each dual update, the dual variables will be clamped to this range.
        :type dual_range: Tuple[float, float]
        :param is_ineq: Whether to treat the constraints as equality or inequality. If ``True``, dual variables will be relaxed on strict satisfaction and lower-bounded by `max(dual_range[0], 0)`.
        :type is_ineq: bool
        :param name: Name for this group, used when passing constraints as a mapping. Defaults to `group<k>`.
        :type name: str
        :param device: Device for the new dual variables. Defaults to the device of the first group.
        :type device: torch.device, optional

        .. note::
            Parameters left unset default to the values given when creating the
            optimizer, except ``init_duals``.

        """
        d = self.defaults
        if is_ineq is None:
            is_ineq = d["is_ineq"]
        if dual_range is None:
            dual_range = d.get("dual_range")
        if device is None:
            device = self._device

        params, settings = self._make_group(
            m, nu, ki, kp, init_duals, dual_range, is_ineq, device
        )
        if name is not None:
            settings["name"] = name
        self.add_param_group({"params": params, **settings})

    ##### method #####

    def _dual_update(self, group: dict[str, Any], c: Tensor) -> None:
        duals = group["params"][0]
        buffer = group["momentum_buffer"]
        ki = group.get("ki", 0.0)
        kp = group.get("kp", 0.0)

        if not group.get("_momentum_initialized", False):
            # first step: y_1 = y_0 + ki*g_0 + kp*buffer_0, with buffer_0 = 0
            duals.add_(c, alpha=ki).add_(buffer, alpha=kp)
        else:
            # later steps: general recursion
            _update_duals(duals, buffer, c, group["nu"], ki, kp)

    def _post_update(self, group: dict[str, Any], c: Tensor) -> None:
        if group.get("_momentum_initialized", False):
            _update_c_buffers(c, group["nu"], group["momentum_buffer"])
        group["_momentum_initialized"] = True

    def _add_constraint_contributions(
        self, lagrangian: Tensor, group: dict[str, Any], snapshot: Any, c: Tensor
    ) -> None:
        lagrangian.add_(snapshot @ c)


def _update_c_buffers(
    constraints: Tensor,
    nu: float,
    buffer: Tensor,
) -> None:
    """Update the error buffer"""
    buffer.mul_(nu).add_(constraints, alpha=1 - nu)


def _update_duals(
    duals: Tensor, buffer: Tensor, constraints: Tensor, nu: float, ki: float, kp: float
) -> None:
    duals.add_(constraints, alpha=ki + kp * (1 - nu)).add_(buffer, alpha=-kp * (1 - nu))


nuPI.__doc__ = r"""
    Dual optimizer that updates the multipliers with a proportional-integral (PI)
    controller on the constraint violation, which damps the oscillation and overshoot
    of plain dual gradient ascent. Creates and updates dual variables.
    Reference: https://doi.org/10.48550/arXiv.2406.04558

    With integral gain :math:`\kappa_i` (``ki``), proportional gain :math:`\kappa_p`
    (``kp``) and decay :math:`\nu` (``nu``) of the error buffer :math:`\beta`, every
    step after the first applies

    .. math::
        y_{k+1} & \leftarrow y_k + \kappa_i \bar g(x_k) + \kappa_p (1 - \nu) \big( \bar g(x_k) - \beta_{k-1} \big)

        \beta_k & \leftarrow \nu \beta_{k-1} + (1 - \nu) \bar g(x_k)

        \bar{\mathcal{L}}_{k+1} & \leftarrow \bar f(x_k) + y_{k+1}^\top \bar g(x_k)

    The first step is plain dual ascent,
    :math:`y_1 \leftarrow y_0 + \kappa_i \bar g(x_0)`, and leaves the buffer at
    :math:`\beta_0 = 0`: :math:`\bar g(x_0)` never enters it. The multipliers are
    clamped to ``dual_range``, whose lower bound is raised to 0 for inequality groups.
    With :math:`\kappa_p = 0` (for any :math:`\nu`), every step is plain dual gradient
    ascent with step size :math:`\kappa_i`.

    :param m: Number of constraints (determines the number of dual variables to create)
    :type m: int
    :param nu: Decay :math:`\nu` of the error buffer. The reference recommends 0 for
        deterministic constraints and 0.99 (the default) for stochastic ones.
    :type nu: float
    :param init_duals: Initial values for the new dual variables. Defaults to 0 for all.
    :type init_duals: float | Tensor
    :param dual_range: Safeguarding range for dual variables; they will be ``clamp``-ed to this range. Defaults to ``(-100, 100)``.
    :type dual_range: Tuple[float, float]
    :param ki: Integral gain :math:`\kappa_i` ("step size"). The reference suggests 0.1
        (the default) as a starting value.
    :type ki: float
    :param kp: Proportional gain :math:`\kappa_p` ("damping"). The reference suggests 1
        (the default) as a starting value.
    :type kp: float
    :param is_ineq: Whether to treat the constraints as equality or inequality. If ``True``, dual variables will be decreased on strict satisfaction and lower-bounded by `max(dual_range[0], 0)`.
    :type is_ineq: bool
    :param device: Device for the dual variables. Defaults to that of ``init_duals`` if it is a tensor, else torch's default.
    :type device: torch.device, optional
    :param process_group: Distributed process group for DDP. When set, constraint values are averaged across all workers via ``dist.all_reduce`` before each dual update, keeping dual variables consistent across replicas. Defaults to ``None`` (no synchronization).
    :type process_group: dist.ProcessGroup, optional
    :param name: Name of the first constraint group, used when passing constraints as a mapping. Defaults to `group0`.
    :type name: str, optional

    .. note::
        Constraint values may be passed to :meth:`forward` / :meth:`update` /
        :meth:`update_forward` as a flat tensor, as one tensor per constraint
        group, or as a mapping from group name to tensor. See
        :class:`~humancompatible.train.dual_optim.base.DualOptimizer`.
    """
