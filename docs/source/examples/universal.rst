Universal terms of the Positivstellensätze
==========================================

Overview
--------

The subpackage ``humancompatible.train.certify.universal`` contains the terms of the two
Positivstellensätze of Kim, Gehret, Ma and Mareček (*Axiomatic Positivstellensätze for Function
Algebras over Ordered Fields*, `arXiv:2609.08736 <https://arxiv.org/abs/2609.08736>`_). For each
number :math:`k` of constraints there are fixed terms :math:`t_0, \dots, t_k` in the language of
ordered fields with five further function symbols :math:`\sigma, \rho, \xi, \delta, \nu` such that

.. math::

    g = \sigma(t_0) + \sum_{i=1}^{k} \sigma(t_i)\, f_i, \qquad t_0, \dots, t_k > 0,

holds at a point :math:`\theta`, with the values :math:`g(\theta)` and :math:`f_i(\theta)`
substituted for the variables of the terms, if and only if :math:`\theta` is infeasible or
:math:`g(\theta) > 0`. In the main example of the paper, :math:`\sigma(x) = x^2`,
:math:`\rho(x) = \sqrt{|x|}`, :math:`\xi(x) = \mathrm{ReLU}(x)^2`,
:math:`\delta(x) = 2\sqrt{1 + x^2}` and :math:`\nu(x, y) = \sqrt{x^2 + y^2} + x`.

There are four notebooks, one for each module that builds or measures the terms. Each uses the
training problems of :doc:`../tutorials/certify`. They need SymPy and matplotlib:

.. code-block:: bash

    pip install humancompatible-train[certify,examples]

The function symbols
--------------------

``examples/universal_FixedArityFunction.ipynb`` introduces the five symbols as functions of SymPy
of fixed arity, and their interpretations: that of the main example, in double precision and in
multiple precision, and one of ReLU type over the rational numbers, which is evaluated exactly. It
plots the functions, and tests on a grid the axioms that the Positivstellensätze require of them.

The strict Positivstellensatz
-----------------------------

``examples/universal_psatz.ipynb`` builds the terms :math:`t_0, \dots, t_k` and evaluates them.

.. code-block:: python

    from humancompatible.train.certify import ShallowProblem, certify
    from humancompatible.train.certify.universal import evaluate

    problem = ShallowProblem.synthetic(d=1, N=32, k=4)
    report = certify(problem)                     # checked bounds: report.lower, report.upper

    # g: values of the objective at some points; fs: the values of the k constraints there
    t0, ts, residual = evaluate.strict(g - beta, fs, arithmetic="mpmath", digits=40)

For a level :math:`\beta` below the minimum the identity for :math:`g - \beta` holds at every point
of a slice of the box, with positive terms, to the precision of the arithmetic. For a level above the
minimum it fails exactly at the feasible points with :math:`g \le \beta`, where the residual is
:math:`2(\beta - g)`. The notebook closes with a comparison with the piecewise certificate of the
same bound: the universal terms show that a certificate exists and how large it is, but they do
not provide a check.

The weak Positivstellensatz
---------------------------

``examples/universal_wpsatz.ipynb`` does the same for the identity

.. math::

    \sigma(p)\,(g - U) = \sigma(t_0) + \sum_{i=1}^{k} \sigma(t_i)\, f_i ,

which holds at every point for every level :math:`U`; the level is a lower bound on the minimum if
and only if :math:`p` vanishes only where :math:`g = U`. The notebook checks the identity at random
values, in exact arithmetic for the interpretation of ReLU type, and shows that the factors
:math:`\xi(-z_i)` of the multipliers cannot be omitted. The values of :math:`p` range over hundreds
of orders of magnitude, so that multiple precision is needed.

The lengths of the terms
------------------------

``examples/universal_complexity.ipynb`` derives the lengths of the terms as polynomials in
:math:`k`, compares them with a count of the letters of the terms built by the modules for
:math:`k = 1, \dots, 8`, counts the distinct subterms, and sets these sizes beside the size of a
piecewise certificate.

See Also
--------

- :doc:`../tutorials/certify` for the piecewise certificates and the checker
- :doc:`../api_reference/certify` for the functions of the subpackage
- The full notebooks: ``examples/universal_FixedArityFunction.ipynb``, ``examples/universal_psatz.ipynb``,
  ``examples/universal_wpsatz.ipynb``, ``examples/universal_complexity.ipynb``
- ``examples/universal_check_terms.py``, a separate program that uses only the standard library and
  checks in exact rational arithmetic the lengths of the terms, the identities of both
  Positivstellensätze at random rational points, the certificate of the rounding example of the
  paper, and some inequalities used in its proofs
