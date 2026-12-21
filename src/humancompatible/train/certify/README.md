# Certificates of global optimality

The training algorithms of this package are local methods: they return a point, and say nothing
about its distance from a global minimum.  For small problems this directory supplies what is
missing.  Given a training problem and the output of a solver, it computes

    beta  <=  min { g(theta) : f_i(theta) >= 0 for all i, theta in Theta }  <=  U

together with a *piecewise certificate* of the lower bound: a partition of the box Theta into
boxes, and for each box either nonnegative multipliers lam with g - lam . f >= beta on the box, or
the index of a constraint that is violated on the whole box.  A separate program, the checker,
derives both bounds afresh from the certificate in outward-rounded interval arithmetic.  The
certificate is a small file, which a third party can check without repeating the search.

## Scope

The problems treated are those of the class `ShallowProblem`: a network with one hidden layer,

    N_theta(z) = sum_j a_j act(w_j . z + b_j),     act = ReLU, GELU or sin,

the mean squared error with a ridge term as the objective g, and constraints which require that the
outputs on given pairs of inputs differ by at most a given amount.  The parameters lie in a box.

The cost of the search grows quickly with the number of parameters.  With one hidden unit, inputs
of dimension at most three and up to 1024 examples, the search took between under a second and
about ten minutes on most instances that we have tried.  With two hidden units, short trials did
not close the gap.  When the search stops at a limit, the bounds returned are valid all the same,
but may be far apart.  This is not a tool for networks of practical size.

## Installation

The core needs NumPy alone, and PyTorch for the conversion of models.  Three further packages are
used when present:

    pip install humancompatible-train[certify]      # SciPy, python-flint and SymPy

* SciPy supplies the local optimisation (SLSQP) by which the search finds good feasible points.
  Without it the search relies on the points and the dual variables that are supplied, and on the
  centres of its boxes; it is then slower.
* python-flint supplies the ball arithmetic of Arb, in which the checker encloses GELU and the
  sine.  Without it these activations are enclosed in floating point with a margin that is not
  proved, and the report says that the bounds are not rigorous.  For ReLU nothing is lost.
* SymPy, with mpmath, which it installs, is needed by the directory `universal/` alone (see
  "Universal terms" below).  It is imported only when `humancompatible.train.certify.universal` is.

## The output of the training algorithms of this package

    import torch
    from humancompatible.train.certify import ShallowProblem, certify
    from humancompatible.train.certify.network import network
    from humancompatible.train.dual_optim import ALM

    problem = ShallowProblem(Z, y, P, Q, m=1, act="relu", eps2=1/64, mu=1/128)
    model = network(problem.d, m=1, act="relu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    dual_optimizer = ALM(m=problem.k, lr=0.2, is_ineq=True)

    for _ in range(5000):
        lgr = dual_optimizer.forward_update(problem.objective(model), problem.constraints(model))
        lgr.backward()
        optimizer.step()
        optimizer.zero_grad()

    report = certify(problem, model=model, duals=dual_optimizer.duals)
    print(report)

`problem.objective` and `problem.constraints` are differentiable tensors, the constraints in the
convention c <= 0 of the dual optimisers, so that the dual variables are the multipliers of the
certificate.  The search starts from the trained point and tries the dual variables on every box.
Neither is trusted.  The report reads, for the example in `examples/certify_training.py`,

    checked lower bound  0.15757177
    checked upper bound  0.15767076   (gap 9.90e-05)
    point supplied       feasible; objective in [0.22546060, 0.22546060]; between 6.78e-02 and 6.79e-02 above the global minimum
    certificate          2672 leaves (683 infeasible); search 0.72 s, check 0.25 s

that is, training stopped at a feasible point which is not a global minimiser.  A point is called
feasible only if the enclosures of all constraints prove it so, without a tolerance: a point that
violates a constraint by 1e-9 is not called feasible, and the report gives the size of the violation.
`report.theta` is the point at which the upper bound is attained, and
`network.set_parameters(model, report.theta)` writes it into a model.

Any model with the structure `Linear(d, m)`, activation, `Linear(m, 1, bias=False)` is accepted.
The function `network` builds one in the default precision of PyTorch.  For a model in double
precision, give the dual optimiser `init_duals=torch.zeros(k, dtype=torch.float64)`, since its dual
variables are otherwise in single precision.

## The output of a global solver

Deterministic global solvers return a point and a lower bound, but no object by which the lower
bound could be checked.  The same function takes their output:

    report = certify(problem, theta=point, lower_bound=claimed)

The search then stops as soon as the claimed bound is certified, and `report.claim` is
`'confirmed'` (the checked lower bound is at least the claimed one), `'refuted'` (a feasible point
with a smaller value has been verified) or `'undecided'` (a limit was reached).  Two solvers can be
called directly, if they are installed:

    from humancompatible.train.certify import ibex, maingo

    out = ibex.solve(problem)        # IbexOpt; ReLU and the sine
    out = maingo.solve(problem)      # MAiNGO, through maingopy; all three activations
    report = certify(problem, theta=out["theta"], lower_bound=out["lower"])

IbexOpt prints its point to about twelve significant digits, so that the point read back may
violate a constraint by about 1e-13 and is then reported as infeasible.  MAiNGO accepts points
that violate a constraint by up to 1e-6.  In both cases the upper bound of the report rests on a
point verified here.

## Checking a certificate

    report.certificate.save("certificate.npz")

    from humancompatible.train.certify import Certificate, check, upper_bound
    certificate = Certificate.load("certificate.npz")
    beta = check(certificate)["beta"]
    U = upper_bound(certificate.problem(), certificate.theta)

or, from the command line,

    python -m humancompatible.train.certify certificate.npz

The file holds the problem (data, constants, box), the bisection tree, the multipliers and the
point.  The checker rebuilds the boxes, verifies that the leaves cover Theta, and recomputes every
bound; it raises `CertificateError` if the tree is not a bisection tree of Theta, if a multiplier
is negative, or if a box claimed to be infeasible is not shown to be so.  Wrong multipliers that
are nonnegative can only weaken the bound returned.

## A second opinion on a certificate

The checker shares the interval arithmetic and the enclosures with the search: it is a separate
program, but not an independent implementation, and an error in the shared code would affect both.
Two functions pass the pieces of a certificate to other software.

* `ibex.check_pieces(certificate, how)` has Ibex prove the claim of the certificate on every piece.
  With `how="multipliers"` it proves g - lam . f >= beta on each box with the stored multipliers;
  with `how="partition"` it proves that no feasible point of the box has g < beta, using the
  partition only; `"coarse"` and `"whole"` are described in `ibex.py`.  Ibex is rigorous, is
  written in another language on another interval library, and reads a statement of the problem
  written afresh.  It has no error function, and so cannot treat GELU.
* `maingo.check_pieces(certificate)` asks MAiNGO for the same lower bound on every piece.  MAiNGO
  computes its relaxations in floating point without directed rounding, so that this is a test and
  not a proof; it does treat GELU.

The first needs the helper `ibex_pieces`, compiled from `ibex_pieces.cpp` in this directory by

    c++ -std=c++11 -O2 ibex_pieces.cpp -o ibex_pieces $(pkg-config --cflags --libs ibex)

The executables are found on the path, or through the environment variables `IBEXOPT` and
`IBEX_PIECES`.

The notebook `docs/source/tutorials/certify_training.ipynb` shows the two calls to `certify`, with the output
of a global solver and with a trained model.  The notebook `examples/certify_global_solvers.ipynb`
records a comparison of the search with IbexOpt and MAiNGO, and the second checks of certificates
by the two.

## Universal terms

The directory `universal/` is of a different kind.  For each number k of constraints, the
Positivstellensätze of Kim, Gehret, Ma and Mareček (arXiv:2609.08736) give fixed terms t_0, ..., t_k
in the language of ordered fields with five further function symbols sigma, rho, xi, delta and nu,
such that

    g = sigma(t_0) + sum_i sigma(t_i) f_i,        all t_i positive,

at the point theta, with g = g(theta) and f_i = f_i(theta) substituted for the variables of the
terms, if and only if theta is infeasible or g(theta) > 0; a second family of terms gives an identity
sigma(p) g = sigma(t_0) + sum_i sigma(t_i) f_i for functions g that are nonnegative on the feasible
set.  The modules build these terms in SymPy, count their lengths, and evaluate them at numbers:

    from humancompatible.train.certify.universal import evaluate, psatz

    g, fs = psatz.variables(2)                    # the variables of the terms for k = 2
    terms = [psatz.t0(g, fs), *psatz.ti(g, fs)]   # t_0, t_1, t_2 as expressions of SymPy

    # z0: values of g - beta at some points; zs: the values of the k constraints there
    t0, ts, residual = evaluate.strict(z0, zs, arithmetic="mpmath", digits=40)

The interpretations of the five symbols supplied are that of the main example of the paper
(sigma(x) = x^2, rho(x) = sqrt|x|, xi(x) = ReLU(x)^2, delta(x) = 2 sqrt(1 + x^2),
nu(x, y) = sqrt(x^2 + y^2) + x), in double precision or in mpmath, and one of ReLU type over the
rational numbers (sigma = rho = ReLU, xi = ReLU^2, delta = 2 ReLU + 1, nu = max), which is evaluated
exactly.  The inverse is total, with the inverse of 0 equal to 0, as in the paper.

`FixedArityFunction.py`, `psatz.py`, `wpsatz.py` and `complexity.py` are the scripts written for
that paper, with relative imports and with functions that return what the scripts print or write;
the formulas are unchanged.

The universal terms are not used by `certify`.  They show that a certificate of every valid bound
exists and has a size that depends on k alone, but they do not provide a check: to verify the
identity on Theta is to decide the bound.  The notebooks `examples/universal_FixedArityFunction.ipynb`,
`universal_psatz.ipynb`, `universal_wpsatz.ipynb` and `universal_complexity.ipynb`, one for each of
the four scripts, evaluate the terms on training problems of this directory and set them beside the
piecewise certificates.

## What is trusted

A bound confirmed by the checker rests on the checker (`checker.py`), the enclosures
(`problem.py`), the interval arithmetic (`interval.py`), NumPy, the rounding of the processor, and,
for GELU and the sine, Arb.  It does not rest on the search, on the solver whose output was
supplied, or on SciPy.  The data are taken as the binary floating-point numbers stored, so that the
problem certified is exactly the problem in the file.

## Files

| file | contents |
| --- | --- |
| `api.py` | `certify` and `Report` |
| `problem.py` | `ShallowProblem`: enclosures, floating-point evaluation, tensors for PyTorch |
| `network.py` | conversion between models of PyTorch and parameter vectors |
| `interval.py` | interval arithmetic with outward rounding; enclosures of the activations |
| `search.py` | branch and bound with multipliers, which produces the certificate |
| `certificate.py` | the certificate and its file format |
| `checker.py` | the checker |
| `minibex.py`, `ibex.py`, `ibex_pieces.cpp` | IbexOpt as a solver, and Ibex as a second checker |
| `maingo.py` | MAiNGO as a solver, and as a test of certificates |
| `universal/FixedArityFunction.py` | the function symbols sigma, rho, xi, delta and nu, of fixed arity |
| `universal/psatz.py` | the universal terms of the strict Positivstellensatz |
| `universal/wpsatz.py` | the universal terms of the weak Positivstellensatz |
| `universal/complexity.py` | the lengths of the terms as polynomials in the number of constraints |
| `universal/evaluate.py` | evaluation of terms at numbers: double precision, mpmath, exact rational numbers |
| `universal/length.py` | the length and the number of distinct subterms of a term as built |

Tests are in `tests/test_certify.py`; those which need python-flint, Ibex or MAiNGO are skipped
when these are absent.  The tests of `universal/` are in `tests/test_universal.py`, and are skipped
when SymPy is absent.
