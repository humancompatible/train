Custom Dual Optimizers
======================

All dual optimizers in the package (``ALM``, ``iALM``, ``PBM`` and ``nuPI``) subclass
:class:`~humancompatible.train.dual_optim.DualOptimizer`. To implement your own
primal-dual method, subclass it as well.

What the base class provides
----------------------------

``DualOptimizer`` holds the structure shared by all primal-dual methods, so a
subclass only defines the update rule. The base class:

- accepts constraints as a flat tensor, a sequence of per-group tensors, or a dict
  keyed by group name;
- stores the multipliers in constraint groups (PyTorch param groups), each with its
  own hyperparameters;
- clamps the multipliers to the group's ``dual_range`` after every update, and keeps
  them non-negative for inequality constraints;
- averages constraint values across workers when given a ``process_group``;
- provides ``update_forward``, ``forward``, ``update``, ``state_dict`` and
  ``load_state_dict``.

The two methods to override
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Method
     - What it does
   * - ``_dual_update(group, c)``
     - Updates the group's multipliers, ``group["params"][0]``, in place from its
       constraint values ``c``. It runs under ``torch.no_grad()``, and the base
       class clamps the result afterwards.
   * - ``_add_constraint_contributions(lagrangian, group, snapshot, c)``
     - Adds the group's constraint terms to ``lagrangian`` in place. ``snapshot``
       holds the multipliers to use; ``c`` keeps its autograd graph, so gradients
       flow back to the model.

Example: dual gradient ascent
-----------------------------

The simplest Lagrangian method uses the sampled Lagrangian
:math:`\bar{\mathcal{L}}(x, y) = \bar f(x) + y^\top \bar g(x)` and updates the multipliers by
gradient ascent, :math:`y \leftarrow y + \eta_\text{dual}\, \bar g(x)`:

.. code-block:: python

   from humancompatible.train.dual_optim import DualOptimizer

   class GradientAscent(DualOptimizer):
       """Plain Lagrangian, multipliers updated by gradient ascent."""

       def __init__(self, m, lr=0.01, *, is_ineq=False, dual_range=None):
           # Builds the multiplier tensor and the clamp bounds for one group.
           duals, settings = self._base_group(m, None, dual_range, is_ineq)
           settings["lr"] = lr
           group = {"params": [duals], **settings}
           super().__init__([group], self._scalar_defaults(settings))

       def _dual_update(self, group, c):
           # The gradient of the Lagrangian with respect to the multipliers is c.
           group["params"][0].add_(c, alpha=group["lr"])

       def _add_constraint_contributions(self, lagrangian, group, snapshot, c):
           lagrangian.add_(snapshot @ c)

Hyperparameters such as ``lr`` are extra keys in the group dictionary. Passing
``self._scalar_defaults(settings)`` as the defaults lets constraint groups added later
inherit them.

The new class is used like the built-in optimizers:

.. code-block:: python

   dual = GradientAscent(m=1, lr=0.05, is_ineq=True)

   for x, y in loader:
       optimizer.zero_grad()
       loss = criterion(model(x), y)
       constraint = evaluate_constraint(model, x, y)   # want constraint <= 0
       dual.update_forward(loss, constraint).backward()
       optimizer.step()

Optional hooks
--------------

These methods have working defaults and can be overridden when a method needs them:

- ``_snapshot(group)``: the multipliers the Lagrangian uses. The default is the
  updated multipliers. ``PBM`` returns a copy taken before the update, so that the
  Lagrangian and the dual update do not share one noisy constraint estimate.
- ``_post_update(group, c)``: side effects after the multipliers are updated and
  clamped.
- ``_extra_state()`` and ``_load_extra_state(state)``: optimizer-level settings to
  save and restore with ``state_dict``. ``ALM`` uses them for its penalty.

See :class:`~humancompatible.train.dual_optim.DualOptimizer` in the API reference for
the full interface.
