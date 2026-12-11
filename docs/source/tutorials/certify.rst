Certificates of global optimality
=================================

The dual optimizers of this package are local methods. They return a model, and give no bound on
the distance of its objective value from the global minimum of the constrained problem. For small
problems, the subpackage ``humancompatible.train.certify`` computes such a bound, and records a
certificate from which the bound can be checked without repeating the computation.

The problem
-----------

The subpackage treats a network with one hidden layer of :math:`m` units,

.. math::

    N_\theta(z) = \sum_{j=1}^{m} a_j\, \sigma(w_j \cdot z + b_j), \qquad \theta = (w, b, a) \in \mathbb{R}^{m(d+2)},

where :math:`\sigma` is ReLU, GELU or the sine. Given inputs :math:`z_1, \dots, z_N` with labels
:math:`y_n`, and :math:`k` pairs of inputs :math:`(z_i^+, z_i^-)` on which the outputs should differ
by at most :math:`\varepsilon`, the training problem is

.. math::

    \min_{\theta \in \Theta} \; g(\theta) = \frac{1}{N} \sum_{n=1}^{N} \bigl(N_\theta(z_n) - y_n\bigr)^2 + \mu \lVert \theta \rVert^2
    \quad \text{subject to} \quad
    f_i(\theta) = \varepsilon^2 - \bigl(N_\theta(z_i^+) - N_\theta(z_i^-)\bigr)^2 \ge 0, \quad i = 1, \dots, k,

where :math:`\Theta` is a box. In the convention of the dual optimizers the constraints are
:math:`c_i = -f_i \le 0`.

The certificate
---------------

A *piecewise certificate* of a lower bound :math:`\beta` consists of a partition of :math:`\Theta`
into boxes and, for each box :math:`B`, one of the following:

- multipliers :math:`\lambda_B \ge 0` such that :math:`g(\theta) - \lambda_B \cdot f(\theta) \ge \beta`
  for all :math:`\theta \in B`;
- an index :math:`i` such that :math:`f_i(\theta) < 0` for all :math:`\theta \in B`.

Every feasible point lies in a box of the first kind, where :math:`g \ge \beta + \lambda_B \cdot f \ge \beta`.
Hence :math:`\beta` is a lower bound on the global minimum. The inequalities on the boxes are
verified in interval arithmetic with outward rounding. An upper bound :math:`U` is the value of
:math:`g` at a point whose feasibility has been verified in the same way.

The multipliers play the part of the dual variables of the dual optimizers; the difference is that
they may vary from box to box, which is what allows the bound to be tight for a nonconvex problem.

Training, then certifying
-------------------------

.. code-block:: python

    import torch
    from humancompatible.train.certify import ShallowProblem, certify
    from humancompatible.train.certify.network import network
    from humancompatible.train.dual_optim import ALM

    # Z: inputs (N x d); y: labels; P, Q: the two inputs of each pair (k x d)
    problem = ShallowProblem(Z, y, P, Q, m=1, act="relu", eps2=1 / 64, mu=1 / 128)

    model = network(problem.d, m=1, act="relu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    dual_optimizer = ALM(m=problem.k, lr=0.2, is_ineq=True)

    for _ in range(5000):
        loss = problem.objective(model)
        constraints = problem.constraints(model)
        lgr = dual_optimizer.forward_update(loss, constraints)
        lgr.backward()
        optimizer.step()
        optimizer.zero_grad()

    report = certify(problem, model=model, duals=dual_optimizer.duals)
    print(report)

The search starts from the trained parameters and tries the dual variables as multipliers on every
box. Neither is trusted: both bounds of the report are derived from the certificate by a separate
program, the checker. For the synthetic instance of ``examples/certify_training.py`` the report is

.. code-block:: text

    checked lower bound  0.15757177
    checked upper bound  0.15767076   (gap 9.90e-05)
    point supplied       feasible; g in [0.22546060, 0.22546060]; between 6.78e-02 and 6.79e-02 above the global minimum
    certificate          2672 leaves (683 infeasible); search 0.72 s, check 0.25 s

In this run the training ended at a feasible point whose objective value exceeds the global
minimum by about 0.068. The point at which the upper bound is attained is ``report.theta``;
``network.set_parameters`` writes it into a model.

A point is called feasible only when the enclosures of all constraints prove it to be so. Training
with a dual optimizer often ends at a point that violates a constraint slightly; the report then
gives the size of the violation, and no bound on the suboptimality of the point. In the example a
margin of ``1e-3`` is added to the constraints during training for this reason.

.. note::

    ``network`` builds a model in the default precision of PyTorch. If the model is in double
    precision, pass ``init_duals=torch.zeros(k, dtype=torch.float64)`` to the dual optimizer.

The output of a global solver
-----------------------------

A deterministic global solver returns a point and a lower bound, but as a rule no object by which
the lower bound can be checked. Its output is taken in the same way:

.. code-block:: python

    from humancompatible.train.certify import ibex

    out = ibex.solve(problem)                  # IbexOpt, if installed
    report = certify(problem, theta=out["theta"], lower_bound=out["lower"])
    print(report.claim)                        # 'confirmed', 'refuted' or 'undecided'

The search stops as soon as the claimed bound has been certified. The module ``maingo`` does the
same for MAiNGO.

Checking a certificate
----------------------

.. code-block:: python

    from humancompatible.train.certify import Certificate, check, upper_bound

    report.certificate.save("certificate.npz")

    certificate = Certificate.load("certificate.npz")
    beta = check(certificate)["beta"]
    U = upper_bound(certificate.problem(), certificate.theta)

The file contains the problem, the partition, the multipliers and the point. The same check is run
from the command line by ``python -m humancompatible.train.certify certificate.npz``. The functions
``ibex.check_pieces`` and ``maingo.check_pieces`` pass the pieces of a certificate to Ibex and to
MAiNGO for a second opinion. The notebook ``examples/certify_training.ipynb`` runs the two calls of
this page, and ``examples/certify_global_solvers.ipynb`` records a comparison of the search with
IbexOpt and MAiNGO.

Limits
------

The cost of the search grows quickly with the number of parameters. One hidden unit with inputs
of dimension up to three is within reach; with two hidden units, short trials did not close the
gap. When the search stops at a limit (``time_limit``, ``max_nodes``), the bounds reported are
valid but may be far apart. For GELU and the sine the bounds are rigorous only if python-flint is
installed; the report says so otherwise.

Universal terms
---------------

The subpackage ``humancompatible.train.certify.universal`` builds, measures and evaluates the
universal terms of the Positivstellensätze of Kim, Gehret, Ma and Mareček, which give a certificate
of every valid bound in closed form, of a size that depends on the number of constraints alone,
but no means of checking it. They are not used by ``certify``. See :doc:`../examples/universal` and
the four notebooks ``examples/universal_*.ipynb``.
