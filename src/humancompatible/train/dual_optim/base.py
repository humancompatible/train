"""
Shared machinery for the dual optimizers.

Every algorithm in this module solves the same problem template

.. math::
    \\min_{x} \\; \\mathbb{E}[f(x, \\xi)]
    \\quad \\text{s.t.} \\quad \\mathbb{E}[g(x, \\zeta)] \\le 0,

by forming a scalar surrogate whose gradient with respect to the weights :math:`x` costs
a single backward pass, and driving dual variables (multipliers, and for some
methods penalties) from constraint *values* alone. What distinguishes the methods
is essentially one component: the map that updates those dual variables.

The constraints are organised into *constraint groups*: blocks of constraints
that share hyperparameters, such as the dual step size, the dual range, and
whether they are inequalities (``is_ineq=True``, :math:`\\mathbb{E}[g] \\le 0`)
or equalities (:math:`\\mathbb{E}[g] = 0`). The constructor creates the first
group and ``add_constraint_group`` adds more. Each group has one dual variable
per constraint and a name (``group0``, ``group1``, ... unless given); constraint
values are matched to groups by registration order or by name (see
:class:`DualOptimizer`).

In the subclasses' docstrings, :math:`\\bar f(x_k)` and :math:`\\bar g(x_k)` are the
minibatch estimates of the objective and the constraint vector at step :math:`k`,
evaluated at the primal iterate :math:`x_k`; :math:`y_k` are the dual variables and
:math:`\\bar{\\mathcal{L}}_k` the surrogate.

:class:`DualOptimizer` factors out everything else -- constraint-group
bookkeeping, input validation, dual clamping, the three public entry points
(:meth:`~DualOptimizer.forward`, :meth:`~DualOptimizer.update`,
:meth:`~DualOptimizer.update_forward`), checkpointing, and the data-parallel
reduction -- leaving each subclass to implement two required hooks and, where
needed, the optional ones below.

Subclass contract
-----------------

Required:

``_dual_update(group, c)``
    Advance this group's dual variables in place, given the group's slice of
    the constraint vector. The base clamps the duals to the group's range
    immediately afterwards.
``_add_constraint_contributions(lagrangian, group, snapshot, c)``
    Add this group's constraint-dependent terms to the surrogate, in place.

Optional:

``_snapshot(group)``
    What :meth:`_add_constraint_contributions` is entitled to use. Defaults to the live
    dual tensor, i.e. the surrogate sees the *post*-update multipliers, which is
    what the augmented-Lagrangian recursions prescribe. :class:`~.pbm.PBM`
    overrides it to take a pre-update copy instead, so that the multipliers in the
    surrogate do not depend on the constraint estimate they multiply.
``_post_update(group, c)``
    Side effects that must happen after the duals are updated *and clamped* --
    penalty updates, or a buffer whose recursion needs the previous value.

The ordering inside :meth:`_walk` is deliberate and load-bearing: a buffer whose
recursion needs the *previous* constraint estimate belongs in ``_post_update``
(after the dual update), whereas one that feeds the current dual step belongs
inside ``_dual_update`` itself. Getting this wrong silently changes an algorithm.
"""

import abc
import warnings
import copy
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor, clamp_
from torch.nn import Parameter
from torch.optim import Optimizer


def _flat(c) -> Tensor:
    if isinstance(c, (list, tuple)):
        return torch.cat([_flat(x) for x in c])
    return torch.as_tensor(c).reshape(-1)


class DualOptimizer(Optimizer, abc.ABC):
    """Base class for the dual (multiplier / penalty) optimizers.

    Constraint values may be passed to :meth:`forward`, :meth:`update` and
    :meth:`update_forward` in three forms:

    * a **flat tensor** with ``m`` entries (any shape; it is flattened), matched
      to groups by position in registration order;
    * a **sequence** with one tensor per group, which also catches per-group size
      mistakes;
    * a **mapping** from group name to tensor, which makes the order irrelevant.

    The autograd graph is kept in all three. :meth:`step` is an alias of
    :meth:`update`.

    Internally, each constraint group is a :class:`torch.optim.Optimizer` param
    group: its ``params`` entry holds the group's dual tensor (and, for
    :class:`~.pbm.PBM`, its penalty tensor), and its hyperparameters are sibling
    keys.

    :param param_groups: List of group dictionaries, each with a ``params`` key.
    :param defaults: Scalar hyperparameters inherited by groups added later.
    :param process_group: Distributed process group. When set, constraint values
        are averaged across workers before each dual update, so replicas keep
        identical multipliers. The surrogate still uses the *local* constraint
        tensor, so autograd flows through :math:`\\partial \\bar g / \\partial x`.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        defaults: dict[str, Any],
        *,
        process_group: Optional["dist.ProcessGroup"] = None,
    ) -> None:
        self.process_group = process_group
        super().__init__(param_groups, defaults)

    # ------------------------------------------------------------------ #
    # construction helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _base_group(
        m: Optional[int],
        init_duals: float | Tensor | None,
        dual_range: Optional[Tuple[float, float]],
        is_ineq: bool,
        device=None,
    ) -> Tuple[Parameter, dict[str, Any]]:
        """Validate a group's inputs and build its dual tensor and settings.

        Shared by every subclass: the scalar-to-tensor promotion of
        ``init_duals``, the ``is_ineq``-dependent defaulting of ``dual_range``,
        and the derived clamp bounds.
        """
        if init_duals is None and m is None:
            raise ValueError("At least one of m, init_duals must be set")

        if not isinstance(is_ineq, bool):
            raise ValueError(
                f"Expected a Boolean value for is_ineq, got {type(is_ineq)}"
            )

        init = None if init_duals is None else torch.as_tensor(init_duals)
        m = m if m is not None else init.numel()
        if init is not None and init.ndim > 0 and init.numel() != m:
            raise ValueError(f"init_duals has {init.numel()} entries, expected m={m}")

        # Always a fresh tensor: wrapping the caller's would alias it, so e.g. a
        # sweep reusing one `init_duals` would start each run from the last run's duals.
        duals = torch.zeros(
            m,
            device=device if device is not None else getattr(init, "device", None),
            # Only a torch tensor sets the dtype; Python/NumPy scalars keep the default.
            dtype=init_duals.dtype
            if isinstance(init_duals, Tensor) and init_duals.is_floating_point()
            else None,
        )
        if init is not None:
            duals += init.to(duals)
        duals = Parameter(duals, requires_grad=False)

        # Kept as given, before the inequality clip below, for later groups to
        # inherit: a clipped lower bound would wrongly carry over to equality groups.
        raw_range = dual_range
        if dual_range is None:
            dual_range = (0, None) if is_ineq else (None, None)

        lower = dual_range[0]
        if is_ineq:
            lower = 0 if lower is None else max(lower, 0)

        settings = {
            "lower_bound": lower,
            "upper_bound": dual_range[1],
            "is_ineq": is_ineq,
            "dual_range": raw_range,
        }
        return duals, settings

    @staticmethod
    def _drop_none(settings: dict[str, Any]) -> dict[str, Any]:
        """Drop unset entries so groups added later inherit them from defaults."""
        return {k: v for k, v in settings.items() if v is not None}

    @staticmethod
    def _scalar_defaults(settings: dict[str, Any]) -> dict[str, Any]:
        """The subset of a group's settings that later groups may inherit.

        Per-group *state* must never be inherited: ``Optimizer.add_param_group``
        fills missing keys from ``self.defaults`` by reference, so leaving a
        tensor buffer in the defaults would make two groups share one buffer.
        Names are per-group by definition, and so are the clamp bounds, which
        depend on the group's own ``is_ineq``; later groups re-derive them from
        the inherited ``dual_range`` instead.
        """
        return {
            k: v
            for k, v in settings.items()
            if k not in ("name", "lower_bound", "upper_bound")
            and not isinstance(v, torch.Tensor)
        }

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Register a group, giving it a default name if it has none."""
        param_group.setdefault("name", f"group{len(self.param_groups)}")
        if param_group["name"] in self.names:
            raise ValueError(
                f"Constraint group name {param_group['name']!r} is already taken; "
                f"pass a unique `name`."
            )
        super().add_param_group(param_group)

    # ------------------------------------------------------------------ #
    # constraint plumbing
    # ------------------------------------------------------------------ #

    def _sizes(self) -> list[int]:
        """Number of constraints per group, in registration order."""
        return [len(group["params"][0]) for group in self.param_groups]

    @property
    def m(self) -> int:
        """Total number of constraints across all groups."""
        return sum(self._sizes())

    @property
    def names(self) -> list[str]:
        """Constraint-group names, in registration order."""
        return [group["name"] for group in self.param_groups]

    @property
    def _device(self) -> torch.device:
        """Where groups added later put their tensors: alongside the first group's."""
        return self.param_groups[0]["params"][0].device

    def _gather_constraints(self, constraints) -> Tensor:
        """Normalize and validate the caller's constraint values.

        Three input forms are accepted:

        * a **flat tensor** with ``m`` entries (any shape, e.g. ``(m, 1)``; it is
          flattened), whose entries are matched to groups by position in
          registration order;
        * a **sequence** of per-group tensors, which additionally catches arity
          mistakes the flat form cannot see;
        * a **mapping** from group name to tensor, which removes the coupling
          between registration order and the order the caller happens to build
          its constraint values in.

        Every part is flattened with ``reshape(-1)``, a view wherever possible,
        so the returned tensor keeps the caller's autograd graph.
        """
        sizes = self._sizes()
        total = sum(sizes)

        def _check(parts, labels):
            for part, size, label in zip(parts, sizes, labels):
                if part.numel() != size:
                    raise ValueError(
                        f"constraint group {label!r} has {size} dual variable(s) "
                        f"but was given {part.numel()} constraint value(s)"
                    )

        if isinstance(constraints, Mapping):
            names = self.names
            missing = [n for n in names if n not in constraints]
            unknown = [k for k in constraints if k not in names]
            if missing or unknown:
                raise ValueError(
                    "constraint mapping must have exactly one entry per group; "
                    f"registered groups {names}, missing {missing}, "
                    f"unknown {unknown}"
                )
            constraints = [constraints[n] for n in names]

        if isinstance(constraints, Sequence) and not isinstance(
            constraints, (str, bytes)
        ):
            if len(constraints) != len(sizes):
                raise ValueError(
                    f"expected one constraint tensor per group ({len(sizes)}), "
                    f"got {len(constraints)}"
                )
            parts = [_flat(c) for c in constraints]
            _check(parts, self.names)
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        flat = constraints.reshape(-1)
        if flat.numel() != total:
            raise ValueError(
                f"expected {total} constraint value(s) for group sizes {sizes}, "
                f"got {flat.numel()}"
            )
        return flat

    # ------------------------------------------------------------------ #
    # the shared step
    # ------------------------------------------------------------------ #

    def _walk(self, loss: Optional[Tensor], constraints, *, update: bool):
        """Single pass over the constraint groups: either build the Lagrangian function ('surrogate') or update the duals, or both."""
        constraints = self._gather_constraints(constraints)

        # Reduced values drive the dual update so replicas stay consistent; the
        # local tensor is what enters the surrogate, so autograd still sees
        # this rank's dependence on the parameters.
        if update and self.process_group is not None:
            with torch.no_grad():
                constraints_for_update = constraints.detach().clone()
                dist.all_reduce(
                    constraints_for_update,
                    op=dist.ReduceOp.SUM,
                    group=self.process_group,
                )
                constraints_for_update.div_(dist.get_world_size(self.process_group))
        else:
            constraints_for_update = constraints

        lagrangian = None
        if loss is not None:
            # copy: the group terms are added in place and must not modify the caller's loss
            lagrangian = loss.clone()

        offset = 0
        for group in self.param_groups:
            n = len(group["params"][0])
            c_local = constraints[offset : offset + n]
            c_update = constraints_for_update[offset : offset + n]

            snapshot = self._snapshot(group)

            if update:
                with torch.no_grad():
                    self._dual_update(group, c_update)
                    clamp_(
                        group["params"][0],
                        min=group.get("lower_bound"),
                        max=group.get("upper_bound"),
                    )
                    self._post_update(group, c_update)

            if lagrangian is not None:
                self._add_constraint_contributions(lagrangian, group, snapshot, c_local)

            offset += n

        return lagrangian

    # ------------------------------------------------------------------ #
    # public entry points
    # ------------------------------------------------------------------ #

    def forward(self, loss: Tensor, constraints) -> Tensor:
        """Build the surrogate at the current multipliers, changing no state.

        :param loss: Objective value.
        :param constraints: Constraint values, in any of the accepted forms.
        :return: The surrogate (Lagrangian) to call ``.backward()`` on.

        .. warning::
            Call ``.backward()`` on the returned surrogate **before**
            :meth:`update`. Where the surrogate is built from the live dual (or
            penalty) tensor, e.g. the plain Lagrangian or equality groups,
            autograd keeps that tensor for its backward pass and :meth:`update`
            modifies it in place -- so ``forward`` → ``update`` → ``backward``
            raises ``RuntimeError: one of the variables needed for gradient
            computation has been modified by an inplace operation``.
            :meth:`update_forward` is not subject to this, and is the recommended
            entry point. Where the primal optimizer's ``step()`` goes relative to
            :meth:`update` makes no difference: the constraint tensor already
            holds the values from the current iterate.
        """
        return self._walk(loss, constraints, update=False)

    def update(self, constraints) -> None:
        """Update the dual variables only.

        :param constraints: Constraint values, in any of the accepted forms.

        .. note::
            When paired with :meth:`forward`, this must come after the
            ``.backward()`` call -- see the warning there.
        """
        self._walk(None, constraints, update=True)

    def step(self, constraints) -> None:
        """Alias for :meth:`update`."""
        self.update(constraints)

    def update_forward(self, loss: Tensor, constraints) -> Tensor:
        """Update the dual variables and build the surrogate in one pass.

        Typical use::

            optimizer.zero_grad()
            dual.update_forward(loss, constraints).backward()
            optimizer.step()

        The surrogate is formed with the **post**-update multipliers:
        (:math:`\\bar{\\mathcal{L}}_{k+1} = \\bar f(x_k) + y_{k+1}^\\top \\bar g(x_k)`).
        :class:`~.pbm.PBM` is the exception: it overrides
        ``_snapshot`` to take a pre-update copy.

        :param loss: Objective value.
        :param constraints: Constraint values, in any of the accepted forms.
        :return: The surrogate (Lagrangian) to call ``.backward()`` on.
        """
        return self._walk(loss, constraints, update=True)

    def forward_update(self, loss: Tensor, constraints) -> Tensor:
        """Deprecated alias of :meth:`update_forward`."""
        warnings.warn(
            "forward_update is deprecated; use update_forward",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.update_forward(loss, constraints)

    @property
    def duals(self) -> Tensor:
        """
        :return: Dual variables, concatenated across groups (a new tensor, not a
            view; use :attr:`duals_by_group` for the live tensors).
        :rtype: Tensor
        """
        return torch.cat([group["params"][0] for group in self.param_groups])

    @property
    def duals_by_group(self) -> dict[str, Tensor]:
        """Each group's dual tensor by group name. These are the live tensors, not copies."""
        return {group["name"]: group["params"][0] for group in self.param_groups}

    # ------------------------------------------------------------------ #
    # checkpointing
    # ------------------------------------------------------------------ #

    def _extra_state(self) -> dict[str, Any]:
        """Optimizer-level scalars to store alongside the param groups."""
        return {}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        """Restore whatever :meth:`_extra_state` saved."""

    def state_dict(self) -> dict[str, Any]:
        """A deep copy of the param groups, holding the dual (and penalty) tensors
        themselves, plus any optimizer-level state such as counters."""
        state_dict = super().state_dict()
        state_dict["state"].update(self._extra_state())
        # Store the dual tensors themselves rather than the param IDs
        for id_pg, pg in enumerate(state_dict["param_groups"]):
            pg["params"] = list(self.param_groups[id_pg]["params"])
        # Copy so the checkpoint does not follow the live tensors as training continues.
        return copy.deepcopy(state_dict)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore from :meth:`state_dict`. The dual tensors are replaced by new
        objects, so handles taken earlier from :attr:`duals_by_group` go stale."""
        # Copy so training does not mutate the caller's checkpoint (reloadable twice).
        state_dict = copy.deepcopy(state_dict)
        self._load_extra_state(state_dict["state"])
        self.param_groups = list(state_dict["param_groups"])

    # ------------------------------------------------------------------ #
    # subclass hooks
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def _dual_update(self, group: dict[str, Any], c: Tensor) -> None:
        """Advance this group's dual variables in place."""

    @abc.abstractmethod
    def _add_constraint_contributions(
        self, lagrangian: Tensor, group: dict[str, Any], snapshot: Any, c: Tensor
    ) -> None:
        """Add this group's constraint-dependent surrogate terms, in place."""

    def _snapshot(self, group: dict[str, Any]) -> Any:
        """What the surrogate may use; by default the live (post-update) duals."""
        return group["params"][0]

    def _post_update(self, group: dict[str, Any], c: Tensor) -> None:
        """Side effects to run after the duals are updated and clamped."""
