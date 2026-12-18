Constrained Optimization Overview
=================================

This page introduces the problems that ``humancompatible.train`` solves and the methods it
uses to solve them.

Problem
-------

Constrained machine learning problems are commonly formulated as statistical optimization
problems

.. math::

   \min_{x \in \mathbb{R}^n} \; F(x) := \mathbb{E}\big[f(x, \xi)\big]
   \quad \text{subject to} \quad G(x) := \mathbb{E}\big[g(x, \zeta)\big] \le 0,

where :math:`x` are the network weights, :math:`f` is the loss, and
:math:`g\colon \mathbb{R}^n \times Z \to \mathbb{R}^m` returns the values of :math:`m`
constraints; the inequality is componentwise. The random variables :math:`\xi` and
:math:`\zeta` stand for the data on which the objective and the constraints are evaluated.
The constraints can express, for example, a fairness requirement, a physical law, or a
bound on the size of the model.

- **Bounds.** A requirement :math:`G_i(x) \le \varepsilon` is written as
  :math:`G_i(x) - \varepsilon \le 0`; :math:`\varepsilon` is the **bound** of the
  constraint.
- **Equality constraints.** :math:`G_i(x) = 0` is equivalent to the two inequality
  constraints :math:`G_i(x) \le 0` and :math:`-G_i(x) \le 0`. ``ALM``, ``iALM`` and
  ``nuPI`` also accept equality constraints directly (``is_ineq=False``); ``PBM`` and
  ``GhostSQP`` handle inequality constraints only.

Stochastic estimates
--------------------

The expectations cannot be computed exactly. At every step, the methods use the minibatch
estimates

.. math::

   \bar f(x) = \frac{1}{B} \sum_{j=1}^{B} f(x, \xi_j), \qquad
   \bar g(x) = \frac{1}{B} \sum_{j=1}^{B} g(x, \zeta_j),

and their gradients :math:`\nabla \bar f` and :math:`\nabla \bar g`, computed by
backpropagation. Not only the gradients but also the constraint values are therefore noisy.
For neural networks, :math:`f` and :math:`g` are in general neither convex nor smooth.
Convergence guarantees require additional assumptions, such as (weak) convexity, linear
constraints, or constraint qualifications; without them, none of the methods is guaranteed
to converge.

Primal-dual methods
-------------------

Primal-dual methods combine the objective and the constraints in the sampled Lagrangian

.. math::

   \bar{\mathcal{L}}(x, y) = \bar f(x) + y^\top \bar g(x),

with one multiplier :math:`y_i \ge 0` per constraint. The simplest method alternates a
projected gradient-ascent step on the multipliers and a gradient-descent step on the
weights:

.. math::

   y_{k+1} &\leftarrow \big[y_k + \eta_\text{dual}\, \bar g(x_k)\big]_+, \\
   x_{k+1} &\leftarrow x_k - \eta_\text{primal} \nabla_x \bar{\mathcal{L}}(x_k, y_{k+1}),

where :math:`[\,\cdot\,]_+ = \max(0, \cdot)` componentwise and
:math:`\eta_\text{primal}, \eta_\text{dual} > 0` are learning rates. The multiplier of a
violated constraint (:math:`\bar g_i(x_k) > 0`) grows, which increases the weight of that
constraint in the Lagrangian; the multiplier of a satisfied constraint shrinks, down to
zero. For equality constraints, the projection is dropped:
:math:`y_{k+1} \leftarrow y_k + \eta_\text{dual}\, \bar g(x_k)`.

The weights are updated with the *updated* multipliers :math:`y_{k+1}`. This alternating
scheme has been shown to reduce oscillations compared to the simultaneous one, which uses
:math:`y_k`.

In the package
--------------

Every primal-dual method in the package has the same structure as the Lagrangian method
above, split between two optimizers:

- A **dual optimizer**, a subclass of ``DualOptimizer``, performs the dual step.
  ``update_forward(loss, constraints)`` updates its dual variables from
  :math:`\bar g(x_k)` and returns a scalar surrogate of the constrained problem. For the
  Lagrangian method above, the dual variables are the multipliers and the surrogate is
  :math:`\bar{\mathcal{L}}(x_k, y_{k+1})`; the other methods use other surrogates and dual
  updates, listed below. Calling ``forward(loss, constraints)``, which builds the
  surrogate at the current dual variables, before the primal step and
  ``update(constraints)`` after it gives the simultaneous scheme instead.
- **Any PyTorch optimizer**, such as SGD or Adam, performs the primal step on the
  surrogate.

Optionally, the primal optimizer can be wrapped in ``MoreauEnvelope``. Before each primal
step, it adds the gradient of the proximal term :math:`\frac{\mu}{2} \|x - z\|^2`, which pulls
the weights towards :math:`z`, an exponential moving average of past iterates,
:math:`z \leftarrow (1 - \beta)\, z + \beta\, x_k`. This proximal smoothing is used by smoothed
primal-dual methods, and it works with any dual optimizer. 

The dual optimizers differ in the surrogate they return and in how they update the dual
variables:

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - Class
     - Surrogate
     - Dual update
   * - ``ALM``
     - Lagrangian; augmented Lagrangian if ``penalty > 0``
     - projected gradient ascent, as above
   * - ``iALM``
     - augmented Lagrangian with penalty :math:`\beta_k`, multiplied by ``sigma`` at every
       step
     - gradient ascent with step size :math:`\min\{\beta_k, \gamma / \|\bar g(x_k)\|\}`
   * - ``nuPI``
     - Lagrangian
     - PI controller, which generalizes gradient ascent with momentum
   * - ``PBM``
     - penalty-barrier function :math:`\bar f(x) + \sum_i y_i p_i\, \varphi(\bar g_i(x) / p_i)`
     - multiplicative update of the multipliers, and an update of the penalties :math:`p_i`

New methods can be added by subclassing ``DualOptimizer``; see :doc:`custom_algorithms`.

``GhostSQP`` takes a different approach: it has no multipliers and replaces the PyTorch
optimizer. At every step, it solves a quadratic program for a search direction that
decreases the loss subject to the linearized constraints; see :doc:`ghost_sqp_fairness`.

:doc:`basic_usage` shows the training loop in practice.
