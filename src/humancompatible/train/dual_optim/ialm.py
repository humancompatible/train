import torch
import torch.distributed as dist
from torch.nn import Parameter
from typing import Any, Optional, Tuple
from torch import Tensor

from .alm import _add_hpr_terms, _hpr_direction, _update_c_buffers
from .base import DualOptimizer

# cite: Stochastic inexact augmented Lagrangian method for nonconvex expectation constrained optimization
# https://link.springer.com/content/pdf/10.1007/s10589-023-00521-z.pdf


class iALM(DualOptimizer):
    def __init__(
        self,
        m: int = None,
        sigma: float = 1.0,
        gamma: float = 1.0,
        init_duals: float | Tensor = None,
        penalty: float = 1.0,
        *,
        max_penalty: Optional[float] = None,
        dual_range: Tuple[float, float] = (-100.0, 100.0),
        momentum: float = 0.0,
        dampening: Optional[float] = None,
        is_ineq: bool = False,
        device=None,
        process_group: Optional[dist.ProcessGroup] = None,
        name: Optional[str] = None,
    ) -> None:

        params, settings = self._make_group(
            m,
            penalty,
            sigma,
            gamma,
            momentum,
            dampening,
            init_duals,
            dual_range,
            is_ineq,
            device,
            max_penalty=max_penalty,
        )
        if name is not None:
            settings["name"] = name
        super().__init__(
            [{"params": params, **settings}],
            # penalty/sigma/gamma are tensors in the group, which _scalar_defaults
            # drops, so later groups inherit them from these floats instead.
            {
                **self._scalar_defaults(settings),
                "penalty": penalty,
                "sigma": sigma,
                "gamma": gamma,
            },
            process_group=process_group,
        )

    @classmethod
    def _make_group(
        cls,
        m: int = None,
        penalty: float = None,
        sigma: float = None,
        gamma: float = None,
        momentum: float = None,
        dampening: float = None,
        init_duals: float | Tensor = None,
        dual_range: Tuple[float, float] = None,
        is_ineq: bool = None,
        device=None,
        max_penalty: float = None,
    ):
        if momentum is not None and (momentum < 0 or momentum > 1):
            raise ValueError(f"`momentum`must be within [0,1]; got {momentum}")
        if max_penalty is not None and max_penalty < penalty:
            raise ValueError(
                f"max_penalty ({max_penalty}) must be at least the initial penalty ({penalty})"
            )

        # Default dampening to momentum (EMA) when unset and momentum > 0; else 0.
        if dampening is None:
            dampening = momentum if (momentum is not None and momentum > 0) else 0.0

        duals, settings = cls._base_group(m, init_duals, dual_range, is_ineq, device)
        settings.update(
            {
                # penalty is advanced in place by the sigma schedule, so it is a
                # tensor rather than a plain float.
                "penalty": Parameter(torch.tensor(penalty), requires_grad=False),
                "sigma": Parameter(torch.tensor(sigma), requires_grad=False),
                "gamma": Parameter(torch.tensor(gamma), requires_grad=False),
                # a float, so later groups inherit it via _scalar_defaults
                "max_penalty": max_penalty,
                "momentum": momentum,
                "dampening": dampening,
                "momentum_buffer": torch.zeros_like(
                    duals.data, requires_grad=False, device=device
                ),
            }
        )
        return [duals], cls._drop_none(settings)

    def add_constraint_group(
        self,
        m: int = None,
        sigma: float = None,
        gamma: float = None,
        init_duals: Tensor = None,
        penalty: float = None,
        momentum: float = None,
        dampening: Optional[float] = None,
        dual_range: tuple[float, float] = None,
        is_ineq: bool = None,
        device=None,
        *,
        max_penalty: float = None,
        name: str = None,
    ) -> None:
        """
        Allows to add a group of dual variables with separate initial values and learning rates.

        :param m: Size of group (number of dual variables to add)
        :type m: int
        :param sigma: Multiplier for increasing `penalty`
        :type sigma: float
        :param gamma: Numerator of the step-size cap :math:`\\gamma / \\|\\bar g(x_k)\\|`.
        :type gamma: float
        :param init_duals: Initial values for the new dual variables. Defaults to 0 (not inherited from the optimizer).
        :type init_duals: Tensor
        :param penalty: Initial penalty :math:`\\beta_0`: the coefficient of the quadratic penalty term and a cap on the dual step size. Multiplied by ``sigma`` after every dual update.
        :type penalty: float
        :param max_penalty: Upper bound on the penalty, applied after each ``sigma`` step.
        :type max_penalty: float
        :param momentum: Momentum for dual variable updates
        :type momentum: float
        :param dampening: Dampening for momentum. If unset while ``momentum`` is given, defaults to ``momentum`` (EMA).
        :type dampening: float
        :param dual_range: After each dual update, the dual variables will be clamped to this range.
        :type dual_range: Tuple[float, float]
        :param is_ineq: Whether to treat the constraints as equality or inequality. If ``True``, dual variables will be relaxed on strict satisfaction and lower-bounded by `max(dual_range[0], 0)`.
        :type is_ineq: bool
        :param device: Device for the new dual variables. Defaults to the device of the first group.
        :type device: torch.device, optional
        :param name: Name for this group, used when passing constraints as a mapping. Defaults to `group<k>`.
        :type name: str

        .. note::
            Parameters left unset default to the values given when creating the
            optimizer, except ``init_duals``.
        """
        d = self.defaults
        penalty = d["penalty"] if penalty is None else penalty
        sigma = d["sigma"] if sigma is None else sigma
        gamma = d["gamma"] if gamma is None else gamma
        max_penalty = d.get("max_penalty") if max_penalty is None else max_penalty
        # Resolved together: _make_group defaults dampening to momentum, which
        # must be the inherited momentum, not None.
        if momentum is None:
            momentum = d.get("momentum")
            if dampening is None:
                dampening = d.get("dampening")
        if is_ineq is None:
            is_ineq = d["is_ineq"]
        if dual_range is None:
            dual_range = d.get("dual_range")
        if device is None:
            device = self._device

        params, settings = self._make_group(
            m,
            penalty,
            sigma,
            gamma,
            momentum,
            dampening,
            init_duals,
            dual_range,
            is_ineq,
            device,
            max_penalty=max_penalty,
        )
        if name is not None:
            settings["name"] = name
        self.add_param_group({"params": params, **settings})

    ##### actual method #####

    def _dual_update(self, group: dict[str, Any], c: Tensor) -> None:
        momentum = group.get("momentum", 0.0)
        buffer = group.get("momentum_buffer")

        if group.get("is_ineq"):
            c = _hpr_direction(group["params"][0], c, group["penalty"])

        if momentum > 0:
            _update_c_buffers(c, momentum, group.get("dampening", 0.0), buffer)

        _update_duals(
            group["params"][0],
            group.get("penalty"),
            group.get("gamma"),
            buffer if momentum > 0 else c,
        )

    def _add_constraint_contributions(
        self, lagrangian: Tensor, group: dict[str, Any], snapshot: Any, c: Tensor
    ) -> None:
        # On updating steps the penalty has already been advanced by _post_update.
        _add_hpr_terms(lagrangian, snapshot, c, group["penalty"], group.get("is_ineq"))

    def _post_update(self, group: dict[str, Any], c: Tensor) -> None:
        # Advance after the dual step (which uses rho_k) and before the surrogate
        # is built, so the surrogate pairs lambda_{k+1} with rho_{k+1}.
        group["penalty"].mul_(group["sigma"])
        # Without the inner loop of the reference, sigma acts per minibatch, so
        # sigma > 1 overflows on long runs unless capped.
        if group.get("max_penalty") is not None:
            group["penalty"].clamp_(max=group["max_penalty"])


def _update_duals(
    duals: Tensor,
    penalty: Tensor,
    gamma: Tensor,
    buffer: Tensor,
) -> None:

    update_mult = torch.min(penalty, gamma / torch.linalg.norm(buffer))
    # tensor multiply, not alpha=: alpha would sync a GPU scalar to the host every step
    duals.add_(buffer * update_mult)


iALM.__doc__ = (
    r"""
    Dual optimizer for the stochastic inexact augmented Lagrangian method (Stoc-iALM),
    with the adaptive dual step size of Li et al. (2022),
    https://arxiv.org/abs/2212.09513. Creates and updates dual variables.

    .. math::

        y_{k+1} & \leftarrow y_k + \min\left\{ \beta_k, \frac{\gamma}{\|\bar g(x_k)\|} \right\} \bar g(x_k)

        \beta_{k+1} & \leftarrow \min\{ \sigma \beta_k, \beta_{\max} \}

        \bar{\mathcal{L}}_{k+1} & \leftarrow \bar f(x_k) + y_{k+1}^\top \bar g(x_k) + \frac{\beta_{k+1}}{2} \| \bar g(x_k) \|^2_2

    Each group's penalty :math:`\beta` is multiplied by its :math:`\sigma` right after
    its dual step and before the surrogate is built, giving the geometric penalty
    schedule of the inexact ALM with the multiplier and penalty paired as in the
    reference. Unlike the reference, which grows :math:`\beta` once per outer
    iteration, this happens on every dual step, i.e. every minibatch, so with
    :math:`\sigma > 1` set ``max_penalty`` (:math:`\beta_{\max}`, default
    :math:`\infty`) or keep :math:`\sigma` very close to 1.

    For constraint groups registered with ``is_ineq=True`` the slack reformulation
    :math:`\bar g(x) + s = 0,\ s \ge 0` of the paper is used with the slack minimised
    out in closed form, i.e. :math:`\bar g` is replaced by
    :math:`\tilde g = \max(\bar g, -y/\beta)` in both the dual step (with
    :math:`y_k, \beta_k`) and the surrogate (with :math:`y_{k+1}, \beta_{k+1}`). The
    surrogate term becomes the HPR form
    :math:`\frac{1}{2\beta}(\|[y + \beta \bar g]_+\|^2_2 - \|y\|^2_2)`, and since the
    step size never exceeds :math:`\beta_k` the duals stay non-negative without
    projection (absent momentum; they are clamped regardless). With stochastic
    constraints :math:`\tilde g` is a nonlinear function of the estimate, which biases
    the duals upward (Jensen). Note that :math:`\beta` is simultaneously the quadratic
    coefficient and the cap on the dual step size, so unlike :class:`~.alm.ALM` this
    method cannot be reduced to a pure Lagrangian by setting its penalty to zero.

    :param m: Number of constraints (determines the number of dual variables to create)
    :type m: int
    :param sigma: Multiplier for increasing `penalty`.
    :type sigma: float
    :param gamma: Numerator of the step-size cap :math:`\gamma / \|\bar g(x_k)\|`, the norm taken over the group's constraint vector.
    :type gamma: float
    :param init_duals: Initial values for the new dual variables. Defaults to 0 for all.
    :type init_duals: float | Tensor
    :param penalty: Initial penalty :math:`\beta_0`: the coefficient of the quadratic penalty term and a cap on the dual step size. Multiplied by ``sigma`` after every dual update.
    :type penalty: float
    :param max_penalty: Upper bound :math:`\beta_{\max}` on the penalty, applied after each ``sigma`` step. Must be at least ``penalty``. Defaults to ``None`` (no bound).
    :type max_penalty: float, optional
    :param dual_range: Safeguarding range for dual variables; they will be ``clamp``-ed to this range. Defaults to ``(-100, 100)``.
    :type dual_range: Tuple[float, float]
    :param momentum: Momentum/smoothing factor for dual variables, in :math:`[0, 1]`. With the default ``dampening`` this is an EMA of the dual ascent direction. Set to `0` to disable.
    :type momentum: float
    :param dampening: Dampening for momentum. Equivalent to SGD dampening. Set to `0` to disable. Defaults to `momentum` (EMA) when unset and momentum > 0.
    :type dampening: float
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
)
