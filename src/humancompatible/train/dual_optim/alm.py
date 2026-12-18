import torch
import torch.distributed as dist
from typing import Any, Optional, Tuple
from torch import Tensor

from .base import DualOptimizer

AUGMENTATIONS = ("hpr", None)


class ALM(DualOptimizer):
    def __init__(
        self,
        m: int = None,
        lr: float = 0.01,
        init_duals: float | Tensor = None,
        penalty: float = 0.0,
        *,
        dual_range: Tuple[float, float] = (-100.0, 100.0),
        momentum: float = 0.0,
        dampening: Optional[float] = None,
        is_ineq: bool = False,
        restart: bool = False,
        augmentation: Optional[str] = None,
        device=None,
        process_group: Optional[dist.ProcessGroup] = None,
        name: Optional[str] = None,
    ) -> None:

        # Validated before the coercions below, which would otherwise hide a typo.
        if augmentation not in AUGMENTATIONS:
            raise ValueError(
                f"Unknown augmentation: {augmentation!r}; expected one of "
                f"{AUGMENTATIONS}"
            )
        if penalty < 0:
            raise ValueError(f"penalty must be non-negative; got {penalty}")

        # Unset + a nonzero penalty means "augment"; HPR is the better default surrogate.
        if augmentation is None and penalty > 0:
            augmentation = "hpr"
        # A zero penalty always means the plain Lagrangian.
        if augmentation is not None and penalty == 0:
            augmentation = None

        self.penalty = penalty
        self.augmentation = augmentation
        # SGD-style momentum. Set here, not in _make_group, so groups added later inherit it.
        if dampening is None:
            dampening = 0.0
        params, settings = self._make_group(
            m, lr, momentum, dampening, init_duals, dual_range, is_ineq, restart, device
        )
        if name is not None:
            settings["name"] = name
        super().__init__(
            [{"params": params, **settings}],
            self._scalar_defaults(settings),
            process_group=process_group,
        )

    # helpers to add a constraint group

    @classmethod
    def _make_group(
        cls,
        m: int = None,
        lr: float = None,
        momentum: float = None,
        dampening: float = None,
        init_duals: float | Tensor = None,
        dual_range: Tuple[float, float] = None,
        is_ineq: bool = None,
        restart: bool = None,
        device=None,
    ):

        if not isinstance(restart, bool):
            raise ValueError(
                f"Expected a Boolean value for restart, got {type(restart)}"
            )

        duals, settings = cls._base_group(m, init_duals, dual_range, is_ineq, device)
        settings.update(
            {
                "lr": lr,
                "momentum": momentum,
                "dampening": dampening,
                "momentum_buffer": torch.zeros_like(
                    duals.data, requires_grad=False, device=device
                ),
                "restart": restart,
            }
        )
        return [duals], cls._drop_none(settings)

    # function to add constraint group exposed to user

    def add_constraint_group(
        self,
        m: int,
        lr: float = None,
        momentum: float = None,
        dampening: Optional[float] = None,
        init_duals: Tensor = None,
        dual_range: tuple[float, float] = None,
        is_ineq: bool = None,
        restart: bool = None,
        device=None,
        *,
        name: str = None,
    ) -> None:
        """
        Allows to add a group of dual variables with separate initial values and learning rates.

        :param m: Size of group (number of dual variables to add)
        :type m: int
        :param lr: Dual variable update rate.
        :type lr: float
        :param momentum: Momentum/Smoothing factor for dual variables. Equivalent to SGD momentum. Set to `0` to disable.
        :type momentum: float
        :param dampening: Dampening for momentum. Equivalent to SGD dampening. Set to `0` to disable.
        :type dampening: float
        :param init_duals: Initial values for the new dual variables. Defaults to 0 (not inherited from the optimizer).
        :type init_duals: Tensor
        :param dual_range: After each dual update, the dual variables will be clamped to this range.
        :type dual_range: Tuple[float, float]
        :param is_ineq: Whether to treat the constraints as equality or inequality. If ``True``, dual variables will be relaxed on strict satisfaction and lower-bounded by `max(dual_range[0], 0)`.
        :type is_ineq: bool
        :param restart: Whether to set the dual variables to zero immediately on strict satisfaction of corresponding constraints. Only applies to inequality groups. Not recommended for stochastic constraints.
        :type restart: bool
        :param name: Name for this group, used when passing constraints as a mapping. Defaults to `group<k>`.
        :type name: str
        :param device: Device for the new dual variables. Defaults to the device of the first group.
        :type device: torch.device, optional

        .. note::
            Parameters left unset default to the values given when creating the
            optimizer, except ``init_duals``. ``penalty`` and ``augmentation`` are
            optimizer-wide and shared by every group.

        """
        # Resolved here because _make_group / _base_group would otherwise fill
        # these with their own fallbacks instead of the optimizer's settings.
        d = self.defaults
        if dampening is None:
            dampening = d.get("dampening")
        if is_ineq is None:
            is_ineq = d["is_ineq"]
        if restart is None:
            restart = d["restart"]
        if dual_range is None:
            dual_range = d.get("dual_range")
        if device is None:
            device = self._device

        params, settings = self._make_group(
            m, lr, momentum, dampening, init_duals, dual_range, is_ineq, restart, device
        )
        if name is not None:
            settings["name"] = name
        self.add_param_group({"params": params, **settings})

    ###### actual method ######

    def _ascent_direction(self, group: dict[str, Any], c: Tensor) -> Tensor:
        """This group's dual ascent direction, i.e. the Lagrangian's gradient w.r.t. duals."""
        if not self.augmentation or not group.get("is_ineq"):
            return c
        return _hpr_direction(group["params"][0], c, self.penalty)

    def _dual_update(self, group: dict[str, Any], c: Tensor) -> None:
        momentum = group.get("momentum", 0.0)
        buffer = group["momentum_buffer"]

        d = self._ascent_direction(group, c)

        if momentum > 0:
            _update_c_buffers(d, momentum, group.get("dampening", 0.0), buffer)

        _update_duals(
            group["params"][0],
            buffer if momentum > 0 else d,
            group["lr"],
            group.get("restart") and group.get("is_ineq"),
            raw_constraints=c,
        )

    def _add_constraint_contributions(
        self, lagrangian: Tensor, group: dict[str, Any], snapshot: Any, c: Tensor
    ) -> None:
        """Construct the Lagrangian, apart from the objective function"""
        if not self.augmentation:
            lagrangian.add_(snapshot @ c)
            return
        _add_hpr_terms(lagrangian, snapshot, c, self.penalty, group.get("is_ineq"))

    def _extra_state(self) -> dict[str, Any]:
        return {"penalty": self.penalty, "augmentation": self.augmentation}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        self.penalty = state["penalty"]
        # Checkpoints written before the augmentation option lack the key.
        augmentation = state.get("augmentation", "hpr")
        if augmentation not in AUGMENTATIONS:
            raise ValueError(f"Unsupported augmentation in checkpoint: {augmentation!r}")
        # Same rule as __init__: a zero penalty means the plain Lagrangian (HPR divides by it).
        self.augmentation = augmentation if self.penalty > 0 else None


def _hpr_direction(duals: Tensor, c: Tensor, rho) -> Tensor:
    """Dual ascent direction of the AL with the inequality slack minimised out."""
    return (torch.clamp(duals + rho * c, min=0.0) - duals) / rho


def _add_hpr_terms(
    lagrangian: Tensor, lam: Tensor, c: Tensor, rho, is_ineq: bool
) -> None:
    """Add the augmented-Lagrangian terms of one group; for inequalities the slack is minimised out."""
    if is_ineq:
        with torch.no_grad():
            lam_star = torch.clamp(lam + rho * c, min=0.0)
            step = lam_star - lam
        lagrangian.add_(lam_star @ c)
        lagrangian.sub_(step.dot(step) / (2 * rho))
    else:
        lagrangian.add_(lam @ c)
        lagrangian.add_(0.5 * rho * torch.dot(c, c))


def _update_c_buffers(
    constraints: Tensor,
    momentum: float,
    dampening: float,
    buffer: Tensor,
) -> None:
    """Update the momentum buffer of the dual ascent direction (c, or the HPR direction)."""
    buffer.mul_(momentum).add_(constraints, alpha=1 - dampening)


def _update_duals(
    duals: Tensor,
    buffer: Tensor,
    lr: float,
    restart: bool,
    raw_constraints: Tensor,
) -> None:
    """Step the duals along the (possibly momentum-averaged) ascent direction."""
    duals.add_(buffer, alpha=lr)
    if restart:
        # Use raw constraints (not the EMA buffer) to check satisfaction.
        duals.masked_fill_(raw_constraints < 0, 0.0)


ALM.__doc__ = r"""
    Dual optimizer for the (augmented) Lagrangian method: gradient ascent on the
    multipliers, alternating with the primal optimizer's descent on the weights.
    Creates and updates dual variables. References: Hestenes (1969),
    https://doi.org/10.1007/BF00927673; Powell (1969); Rockafellar (1973),
    https://doi.org/10.1007/BF01580138.

    By default (``augmentation=None``, ``penalty=0``), this is projected dual ascent on
    the sampled Lagrangian:

    .. math::

        y_{k+1} & \leftarrow \big[ y_k + \eta_\text{dual}\, \bar g(x_k) \big]_+

        \bar{\mathcal{L}}_{k+1} & \leftarrow \bar f(x_k) + y_{k+1}^\top \bar g(x_k)

    where :math:`\eta_\text{dual}` is ``lr``. The projection :math:`[\,\cdot\,]_+` is the
    clamp to ``dual_range``, whose lower bound is raised to 0 for inequality groups;
    equality groups are only clamped to ``dual_range``. Setting ``penalty > 0`` augments
    the Lagrangian with the Hestenes--Powell--Rockafellar (HPR) expression, one per group,

    .. math::

        y_{k+1} \leftarrow \left( 1 - \tfrac{\eta_\text{dual}}{\rho} \right) y_k
            + \tfrac{\eta_\text{dual}}{\rho} \big[ y_k + \rho \, \bar g(x_k) \big]_+

        \bar{\mathcal{L}}_{k+1} \leftarrow \bar f(x_k) + \frac{1}{2\rho} \left[
            \big\| \big[ y_{k+1} + \rho \, \bar g(x_k) \big]_+ \big\|^2_2
            - \| y_{k+1} \|^2_2 \right]

    for inequality groups, where :math:`\rho` is ``penalty``; the dual update is
    gradient ascent on the surrogate. Writing :math:`\sigma = y + \rho \bar g` for the
    trial multiplier, the weight the surrogate puts on :math:`\partial \bar g / \partial x`
    is :math:`\max(0, \sigma)`, so a multiplier stops pulling on the primal step once
    :math:`\sigma \le 0`. Consequences:

    * For **equality groups** HPR coincides with the classical augmented Lagrangian,
      since :math:`\frac{1}{2\rho}(\|y + \rho \bar g\|^2 - \|y\|^2)
      = y^\top \bar g + \frac{\rho}{2}\|\bar g\|^2` identically: the quadratic penalty
      is still added, and the dual update is the plain
      :math:`y_{k+1} = y_k + \eta_\text{dual}\, \bar g(x_k)`.
    * With ``lr == penalty``, the dual update becomes the classical augmented-Lagrangian
      multiplier update :math:`y_{k+1} = [y_k + \rho \bar g(x_k)]_+`.
    * ``restart=True``, which resets a multiplier to 0 as soon as its constraint is
      strictly satisfied, is less needed with HPR: a multiplier stops affecting the
      primal step once :math:`y + \rho \bar g \le 0`, even while it is still positive.

    :param m: Number of constraints (determines the number of dual variables to create)
    :type m: int
    :param lr: Dual step size :math:`\eta_\text{dual}`.
    :type lr: float
    :param init_duals: Initial values for the new dual variables. Defaults to 0 for all.
    :type init_duals: float | Tensor
    :param penalty: Augmented Lagrangian penalty parameter :math:`\rho`. Defaults to ``0.`` (plain Lagrangian, no augmentation term); any nonzero value gives the HPR augmentation.
    :type penalty: float
    :param dual_range: Safeguarding range for dual variables; they will be `clamp`-ed to this range. Defaults to ``(-100, 100)``.
    :type dual_range: Tuple[float, float]
    :param momentum: Momentum/Smoothing factor for dual variables. Equivalent to SGD momentum. Set to `0` to disable.
    :type momentum: float
    :param dampening: Dampening for momentum. Equivalent to SGD dampening. Set to `0` to disable.
    :type dampening: float
    :param is_ineq: Whether to treat the constraints as equality or inequality. If ``True``, dual variables will be decreased on strict satisfaction and lower-bounded by `max(dual_range[0], 0)`.
    :type is_ineq: bool
    :param restart: Whether to set the dual variables to zero immediately on strict satisfaction of corresponding constraints. Only applies to inequality groups. Not recommended for stochastic constraints.
    :type restart: bool
    :param augmentation: `None` or `"hpr"`. Has no effect: either way, `penalty > 0` gives the HPR augmentation above and `penalty == 0` the plain Lagrangian.
    :type augmentation: str, optional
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

    .. note::
        The HPR term also exists in this package as
        :func:`~humancompatible.train.dual_optim.barrier.augmented_lagrangian`, which
        :class:`~.pbm.PBM` reproduces with ``pbf="augmented_lagrangian"`` and
        per-coordinate penalties :math:`p = y / \rho`, i.e.
        ``PBM(penalty_update="alm", rho=1/penalty)`` (the surrogate term only;
        see PBM's ``rho`` for how the two methods still differ). That parametrisation is not
        reused here because it divides by :math:`y` and so breaks at
        :math:`y = 0`.
    """
