import warnings

import torch
import torch.distributed as dist
from torch.nn import Parameter
from typing import Any, Optional, Tuple
from torch import clamp_, Tensor

from .barrier import (
    aug_lagr_der,
    augmented_lagrangian,
    quad_log,
    quad_log_der,
    quad_recipr,
    quad_recipr_der,
)
from .base import DualOptimizer

# Initial value of the duals when init_duals is not given.
DEFAULT_INIT_DUALS = 0.1


class PBM(DualOptimizer):
    def __init__(
        self,
        m: int = None,
        kappa: float = 0.9,
        gamma: float = 0.9,
        penalty_update: str = "dimin_adapt",
        *,
        pbf: str = "quadratic_logarithmic",
        init_duals: float | Tensor = None,
        init_penalties: float | Tensor = None,
        dual_range: Tuple[float, float] = (1e-5, 100.0),
        penalty_range: Tuple[float, float] = (0.1, 1.0),
        device=None,
        rho=None,  # only used if penalty_update == 'alm': p = rho * lambda (ALM's penalty is 1/rho); by default rho = 2.0
        process_group: Optional[dist.ProcessGroup] = None,
        name: Optional[str] = None,
    ) -> None:

        if penalty_range[0] <= 0:
            raise ValueError(
                f"penalty_range must be strictly positive, since the surrogate "
                f"divides by the penalty; got {penalty_range}"
            )

        self.dual_range = dual_range
        self.penalty_range = penalty_range
        self.gamma = gamma

        params, settings = self._make_group(
            m,
            kappa,
            penalty_update,
            pbf,
            init_duals,
            init_penalties,
            dual_range,
            penalty_range,
            rho=rho,
            device=device,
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
        m: int,
        p_mult: float = None,
        penalty_update: str = None,
        pbf: str = None,
        init_duals: float | Tensor = None,
        init_penalties: float | Tensor = None,
        dual_range: Tuple[float, float] = None,
        penalty_range: Tuple[float, float] = None,
        rho=None,
        device=None,
    ):
        # Checked before defaulting init_duals below, which would otherwise mask
        # the "neither m nor init_duals given" error.
        if init_duals is None and m is None:
            raise ValueError("At least one of m, init_duals must be set")
        if m is None:
            m = torch.as_tensor(init_duals).numel()

        # Duals start at DEFAULT_INIT_DUALS, not at the lower end of their range:
        # the multiplicative update grows a dual only geometrically, so a dual
        # started near the floor takes thousands of steps to have any effect.
        # Penalties default to the upper end of their range.
        if init_duals is None:
            init_duals = max(DEFAULT_INIT_DUALS, dual_range[0])
        if init_penalties is None:
            init_penalties = penalty_range[1]
        for label, value in (
            ("init_duals", init_duals),
            ("init_penalties", init_penalties),
        ):
            if not (torch.as_tensor(value) > 0).all():
                raise ValueError(
                    f"PBM needs {label} > 0: the dual update is multiplicative, so a "
                    f"zero dual never moves, and the surrogate divides by the "
                    f"penalty; got {value}"
                )

        duals, settings = cls._base_group(
            m, init_duals, dual_range, is_ineq=True, device=device
        )
        # A fresh tensor on the duals' device; broadcasting also checks the length.
        penalties = Parameter(
            torch.zeros_like(duals) + torch.as_tensor(init_penalties).to(duals),
            requires_grad=False,
        )

        if penalty_update is not None and penalty_update not in penalty_updates:
            raise ValueError(f"Unknown penalty update function: {penalty_update}!")
        if pbf is not None and pbf not in penalty_barrier_funcs:
            raise ValueError(
                f"Unknown pbf: {pbf!r}; expected one of {list(penalty_barrier_funcs)}"
            )

        if penalty_update == "alm":
            if rho is None:
                warnings.warn(
                    "rho parameter is not set for the ALM penalty update. "
                    "By default, rho = 2.0. Set a custom value in the init to "
                    "hide this message.",
                    stacklevel=3,
                )
                rho = 2.0
            if penalty_range[1] <= 10.0:
                warnings.warn(
                    "penalty range for ALM penalty update should be large. Note "
                    "that the penalty is in each iteration equal to lambda * rho, "
                    "which can give large numbers in norm. We suggest setting the "
                    "upper range of the penalties to some bigger number. Having small penalty range"
                    "might not lead to the alm-like behavior of the method.",
                    stacklevel=3,
                )

        settings.update(
            {
                "p_mult": p_mult,
                "penalty_update": penalty_update,
                "pbf": pbf,
                "rho": rho,
            }
        )
        return [duals, penalties], cls._drop_none(settings)

    @property
    def penalties(self) -> Tensor:
        """
        Returns all penalty variables concatenated from all constraint groups.

        :return: Penalties, concatenated into a single tensor.
        :rtype: Tensor
        """
        return torch.cat([group["params"][1] for group in self.param_groups])

    def add_constraint_group(
        self,
        m: int,
        kappa: float = None,
        penalty_update: str = None,
        pbf: str = None,
        init_duals: float | Tensor = None,
        init_penalties: float | Tensor = None,
        *,
        rho: float = None,
        name: str = None,
    ) -> None:
        """
        Adds an additional group of dual variables with separate hyperparameters and barrier functions.

        :param m: Number of constraints in this group (determines the number of dual variables to add)
        :type m: int
        :param kappa: Penalty multiplier :math:`\\kappa` of the ``dimin`` and ``dimin_adapt`` penalty updates; ignored by ``const`` and ``alm``. If None, inherits from parent.
        :type kappa: float
        :param penalty_update: Penalty update strategy; must be one of `dimin`, `dimin_adapt`, `const`, `alm`. If None, inherits from parent.
        :type penalty_update: str
        :param pbf: Penalty-Barrier Function to use. Must be one of ``quadratic_logarithmic``, ``quadratic_reciprocal``, ``augmented_lagrangian``. If None, inherits from parent.
        :type pbf: str
        :param init_duals: Initial values for the dual variables in this group; must be > 0. Defaults to 0.1, or to the dual lower bound if that is larger.
        :type init_duals: float | Tensor
        :param init_penalties: Initial values for the penalty variables in this group; must be > 0. Defaults to penalty upper bound for all.
        :type init_penalties: float | Tensor
        :param rho: Penalty multiplier for ``penalty_update='alm'`` (:math:`p = \\rho y`); ignored otherwise. If None, inherits from parent, except when ``penalty_update='alm'`` is passed explicitly, which falls back to 2.0.
        :type rho: float
        :param name: Name for this group, used when passing constraints as a mapping. Defaults to `group<k>`.
        :type name: str

        .. note::
            The dual and penalty safeguarding ranges are properties of the
            optimizer and are shared by every group.
        """
        params, settings = self._make_group(
            m,
            kappa,
            penalty_update,
            pbf,
            init_duals,
            init_penalties,
            self.dual_range,
            self.penalty_range,
            rho=rho,
            device=self._device,
        )
        if name is not None:
            settings["name"] = name
        self.add_param_group({"params": params, **settings})

    # ------------------------------------------------------------------ #
    # hooks
    # ------------------------------------------------------------------ #

    def _snapshot(self, group: dict[str, Any]) -> Any:
        """The multipliers and penalties this primal step is entitled to use.

        Copied *before* the dual update: sharing a constraint estimate between the
        surrogate and the multiplier update correlates the two, which biases the
        primal gradient.
        """
        return (
            group["params"][0].detach().clone(),
            group["params"][1].detach().clone(),
        )


    def _dual_update(self, group: dict[str, Any], c: Tensor) -> None:
        duals, penalties = group["params"][0], group["params"][1]
        _update_duals(
            duals,
            c.div(penalties),
            penalty_barrier_funcs[group["pbf"]]["d"],
            self.gamma,
        )

    def _post_update(self, group: dict[str, Any], c: Tensor) -> None:
        duals, penalties = group["params"][0], group["params"][1]
        pbf = group["pbf"]
        # Computed against the pre-update penalties, which _update_penalties then
        # overwrites in place.
        cdivp = c.div(penalties)
        penalty_updates[group["penalty_update"]](
            penalties,
            group["p_mult"],
            duals,
            penalty_barrier_funcs[pbf]["d"](c),
            cdivp,
            rho=group.get("rho", 2.0),
        )
        clamp_(penalties, min=self.penalty_range[0], max=self.penalty_range[1])

    def _add_constraint_contributions(
        self, lagrangian: Tensor, group: dict[str, Any], snapshot: Any, c: Tensor
    ) -> None:
        lam, pen = snapshot
        pbf_val = penalty_barrier_funcs[group["pbf"]]["f"](c / pen)
        lagrangian.add_((lam * pen) @ pbf_val)


    def _extra_state(self) -> dict[str, Any]:
        return {
            "dual_range": self.dual_range,
            "penalty_range": self.penalty_range,
        }

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        self.dual_range = state["dual_range"]
        self.penalty_range = state["penalty_range"]


penalty_barrier_funcs = {
    "quadratic_logarithmic": {"f": quad_log, "d": quad_log_der},
    "quadratic_reciprocal": {"f": quad_recipr, "d": quad_recipr_der},
    "augmented_lagrangian": {"f": augmented_lagrangian, "d": aug_lagr_der},
}


def _update_duals(duals: Tensor, cdivp: Tensor, pbf_der, gamma: float) -> None:

    pbf_der_val = pbf_der(cdivp)
    upd = pbf_der_val.mul(duals)
    duals.mul_(gamma).add_(upd, alpha=1 - gamma)


# Every penalty update takes the same arguments so that the strategy can be
# stored in the param group as a *string* and resolved here; keeping a resolved
# callable in the group made state dicts pickle a module-level function.


def _update_penalties_const(
    penalties: Tensor,
    p_mult: Tensor = None,
    duals: Tensor = None,
    phi_der: Tensor = None,
    cdivp: Tensor = None,
    rho: float = None,
):

    pass


def _update_penalties_alm(
    penalties: Tensor,
    p_mult: Tensor = None,
    duals: Tensor = None,
    phi_der: Tensor = None,
    cdivp: Tensor = None,
    rho: float = 2.0,
):

    penalties.copy_(duals * rho)  # the penalty update that transforms SPBM into ALM


def _update_penalties_dimin(
    penalties: Tensor,
    p_mult: Tensor,
    duals: Tensor = None,
    phi_der: Tensor = None,
    cdivp: Tensor = None,
    rho: float = None,
):
    penalties.mul_(p_mult)


def _update_penalties_adapt(
    penalties: Tensor,
    p_mult: Tensor,
    duals: Tensor,
    phi_der: Tensor,
    cdivp: Tensor = None,
    rho: float = None,
):
    b = (1 - p_mult) * penalties / (phi_der + 1e-8)
    penalties.mul_(p_mult).add_(b)


def _update_penalties_aimd(
    penalties: Tensor,
    p_mult: Tensor,
    duals: Tensor,
    phi_der: Tensor,
    cdivp: Tensor,
    rho: float = None,
):
    p_add_rate = 0.1
    p_upd_add = torch.where(cdivp <= 0.0, p_add_rate, 0.0)
    p_upd_mult = torch.where(cdivp > 0.0, p_mult, 1.0)
    penalties.add_(p_upd_add).mul_(p_upd_mult)


penalty_updates = {
    "const": _update_penalties_const,
    "dimin": _update_penalties_dimin,
    "dimin_adapt": _update_penalties_adapt,
    "alm": _update_penalties_alm,
}


PBM.__doc__ = r"""
    Dual optimizer for the stochastic penalty-barrier method (SPBM). Creates and
    updates the multipliers and per-constraint penalties.
    Reference: https://arxiv.org/abs/2605.18618

    With multipliers :math:`y`, penalties :math:`p` and penalty-barrier function
    :math:`\varphi` (``pbf``), the sampled Lagrangian and the dual update are

    .. math::
        \bar{\mathcal{L}}_k = \bar f(x_k) + \sum_i y_{k,i} \, p_{k,i} \, \varphi \left( \frac{\bar g_i(x_k)}{p_{k,i}} \right)

        y_{k+1} \leftarrow \gamma y_k + (1 - \gamma) y_k \varphi' \left( \frac{\bar g(x_k)}{p_k} \right)

    with the multipliers clamped to ``dual_range``. Unlike the other dual optimizers,
    the surrogate uses the *pre*-update :math:`y_k, p_k`, so the multipliers it applies
    do not depend on the constraint estimate they multiply. After the dual step the
    penalties are updated according to ``penalty_update``, with :math:`\kappa` =
    ``kappa``, and clamped to ``penalty_range``:

    * ``const``: :math:`p_{k+1} = p_k`
    * ``dimin``: :math:`p_{k+1} = \kappa p_k`
    * ``dimin_adapt``: :math:`p_{k+1} = \kappa p_k + (1 - \kappa) p_k / \varphi'(\bar g(x_k))`
    * ``alm``: :math:`p_{k+1} = \rho y_{k+1}`, with :math:`\rho` = ``rho``

    Optionally, wrapping the primal optimizer in :class:`~.moreau.MoreauEnvelope` (or
    :class:`~.moreau.MoreauHook`) adds a proximal term that pulls :math:`x` towards a
    running average of past iterates.

    .. note::

        This method supports inequality constraints only (see reference). Write an
        equality constraint :math:`\bar g_i(x) = 0` as
        :math:`|\bar g_i(x)| - \varepsilon \le 0` with a small tolerance
        :math:`\varepsilon > 0`.

    :param m: Number of constraints (determines the number of dual variables to create)
    :type m: int
    :param kappa: Penalty multiplier :math:`\kappa` of the ``dimin`` and ``dimin_adapt`` penalty updates; ignored by ``const`` and ``alm``.
    :type kappa: float
    :param gamma: Smoothing factor :math:`\gamma` of the dual update. Values close to 1 make the duals change slowly.
    :type gamma: float
    :param penalty_update: Penalty update strategy; must be one of ``dimin``, ``dimin_adapt``, ``const``, ``alm``. Defaults to ``dimin_adapt``.
    :type penalty_update: str
    :param pbf: Penalty-Barrier Function to use. Must be one of ``quadratic_logarithmic`` (default), ``quadratic_reciprocal``, ``augmented_lagrangian``; see :mod:`~humancompatible.train.dual_optim.barrier`.
    :type pbf: str
    :param init_duals: Initial values for the dual variables; must be > 0. Defaults to 0.1, or to the dual lower bound if that is larger.
    :type init_duals: float | Tensor
    :param init_penalties: Initial values for the penalty variables; must be > 0. Defaults to the penalty upper bound for all.
    :type init_penalties: float | Tensor
    :param dual_range: Safeguarding range for dual variables; they will be ``clamp``-ed to this range. Defaults to ``(1e-5, 100)``.
    :type dual_range: Tuple[float, float]
    :param penalty_range: Safeguarding range for penalty variables; they will be ``clamp``-ed to this range. Must be strictly positive, since the surrogate divides by the penalties. Defaults to ``(0.1, 1.0)``.
    :type penalty_range: Tuple[float, float]
    :param rho: Penalty multiplier for ``penalty_update='alm'`` (ignored otherwise; defaults to 2.0 with a warning), which sets :math:`p_{k+1} = \rho y_{k+1}`. Together with ``pbf='augmented_lagrangian'``, the surrogate term is the HPR term of :class:`~.alm.ALM` with ``penalty = 1 / rho``, and the dual update is ALM's with ``lr = (1 - gamma) / rho``. The methods still differ in that PBM's surrogate uses the pre-update :math:`y_k` (ALM: :math:`y_{k+1}`), the first step uses ``init_penalties`` rather than :math:`\rho y_0`, and the penalties are clamped to ``penalty_range``, which must be widened for :math:`p = \rho y` to hold.
    :type rho: float
    :param device: Device for the dual and penalty variables. Defaults to that of ``init_duals`` if it is a tensor, else torch's default.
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
