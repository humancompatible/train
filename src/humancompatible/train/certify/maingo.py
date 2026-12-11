"""MAiNGO as a solver whose output is certified, and as a test of certificates.

MAiNGO (https://git.rwth-aachen.de/avt-svt/public/maingo; the Python package
maingopy) is a spatial branch and bound in the space of the variables of the
problem, here theta = (w, b, a): it propagates McCormick relaxations and
their subgradients through the expression, solves a linear relaxation at each
node and finds feasible points by a local solver.  ReLU is written max(u, 0)
and GELU u (1 + erf(u / sqrt 2)) / 2.  The relaxations and the linear
programmes are computed in floating point without directed rounding, so that
the bounds are not rigorous, and a point is accepted as feasible when it
violates a constraint by at most the option deltaIneq (1e-6 by default).

As a solver.  :func:`solve` returns the point and the bounds of MAiNGO in the
form in which :func:`..certify` takes them:

    out = maingo.solve(problem)
    report = certify(problem, theta=out["theta"], lower_bound=out["lower"])

The report then states whether the lower bound has been confirmed by a
certificate, and whether the point is feasible without the tolerance.

As a test.  :func:`check_pieces` asks MAiNGO, for every leaf B of a
certificate, enlarged to B' as in :mod:`.checker` and intersected with Theta,
for a lower bound of at least beta on the points of the piece that satisfy
the constraints (the option targetLowerBound), beta being the bound confirmed
by the checker.  The multipliers are not used.  MAiNGO has the error function,
so that certificates for GELU can be treated, which Ibex cannot do; since
MAiNGO is not rigorous, this is a test and not a proof.
"""
import math
import time

import numpy as np

from . import interval as ia
from .checker import check, leaf_boxes

try:
    import maingopy as mp
except ImportError:                                  # the module can be imported without MAiNGO
    mp = None


def available():
    """Whether maingopy is installed."""
    return mp is not None


def _model(problem, lo=None, hi=None, constraints=True):
    if mp is None:
        raise RuntimeError("maingopy is not installed")
    lo = [float(v) for v in (problem.lo0 if lo is None else lo)]
    hi = [float(v) for v in (problem.hi0 if hi is None else hi)]
    m, d = problem.m, problem.d

    class Model(mp.MAiNGOmodel):
        def __init__(self):
            mp.MAiNGOmodel.__init__(self)

        def get_variables(self):
            return [mp.OptimizationVariable(mp.Bounds(l, h), mp.VT_CONTINUOUS, f"th{j}")
                    for j, (l, h) in enumerate(zip(lo, hi))]

        def get_initial_point(self):
            return []

        def _out(self, th, x):
            out = 0.0
            for i in range(m):
                u = th[m * d + i]
                for j in range(d):
                    u = u + float(x[j]) * th[i * d + j]
                if problem.act_name == "relu":
                    h = mp.max(u, 0.0)
                elif problem.act_name == "gelu":
                    h = u * (0.5 + 0.5 * mp.erf(u * (1.0 / math.sqrt(2.0))))
                else:
                    h = mp.sin(u)
                out = out + th[m * d + m + i] * h
            return out

        def evaluate(self, th):
            loss = 0.0
            for n in range(problem.N):
                loss = loss + mp.sqr(self._out(th, problem.Z[n]) - float(problem.y[n]))
            reg = 0.0
            for v in th:
                reg = reg + mp.sqr(v)
            res = mp.EvaluationContainer()
            res.objective = problem.c * loss + problem.mu * reg
            if constraints:
                res.ineq = [mp.sqr(self._out(th, problem.P[i]) - self._out(th, problem.Q[i])) - problem.eps2
                            for i in range(problem.k)]
            return res

    return Model()


def _quiet(solver):
    for option in ("loggingDestination", "writeResultFile", "writeCsv", "writeJson"):
        solver.set_option(option, 0)


def solve(problem, time_limit=900.0, tol_abs=1e-4, tol_rel=1e-4, options=None):
    """Run MAiNGO on a problem.

    :param problem: The problem.
    :type problem: ShallowProblem
    :param time_limit: Time limit in seconds.
    :type time_limit: float
    :param tol_abs: Absolute tolerance on the gap between the bounds.
    :type tol_abs: float
    :param tol_rel: Relative tolerance on the gap.
    :type tol_rel: float
    :param options: Further options of MAiNGO, as a dictionary.
    :type options: dict
    :return: A dictionary with ``lower`` and ``upper`` (the bounds reported; not rigorous), ``theta`` (the
        point at which the upper bound is attained, or ``None``), ``status``, ``time`` (as reported by
        MAiNGO), ``wall`` and ``nodes``.
    :rtype: dict
    """
    model = _model(problem)
    solver = mp.MAiNGO(model)
    _quiet(solver)
    solver.set_option("epsilonA", tol_abs)
    solver.set_option("epsilonR", tol_rel)
    solver.set_option("maxTime", time_limit)
    for key, val in (options or {}).items():
        solver.set_option(key, val)
    t0 = time.time()
    status = solver.solve()
    wall = time.time() - t0
    res = dict(solver="maingo", status=str(status).split(".")[-1], lower=solver.get_final_LBD(), upper=None,
               theta=None, time=solver.get_cpu_solution_time(), wall=wall, nodes=int(solver.get_iterations()))
    try:
        res["upper"] = solver.get_objective_value()
        res["theta"] = np.array(solver.get_solution_point())
    except Exception:
        pass
    return res


def prove(problem, lo, hi, beta, time_limit=60.0, constraints=True):
    """For each box, ask MAiNGO for a lower bound of at least beta on the feasible part of the box.

    :return: For each box a tuple (verdict, nodes, lower bound, status of MAiNGO); the verdict is
        ``'proved'`` when MAiNGO reports the box infeasible or its lower bound reaches beta, and otherwise
        the status.  Not rigorous.
    :rtype: list
    """
    out = []
    for l, h in zip(lo, hi):
        model = _model(problem, l, h, constraints)
        solver = mp.MAiNGO(model)
        _quiet(solver)
        solver.set_option("epsilonA", 1e-9)
        solver.set_option("epsilonR", 1e-9)
        solver.set_option("targetLowerBound", beta)
        solver.set_option("PRE_maxLocalSearches", 0)
        solver.set_option("maxTime", time_limit)
        status = str(solver.solve()).split(".")[-1]
        lbd = solver.get_final_LBD()
        ok = status == "INFEASIBLE" or lbd >= beta
        out.append(("proved" if ok else status, int(solver.get_iterations()), lbd, status))
    return out


def check_pieces(certificate, timeout=60.0, mode=None, first=None, last=None, eta_rel=2.0 ** -30):
    """Test the partition of a certificate with MAiNGO, piece by piece.

    :param certificate: The certificate.
    :type certificate: Certificate
    :param timeout: Time limit for each piece, in seconds.
    :type timeout: float
    :param mode: Mode in which :func:`.checker.check` computes beta (by default ``'arb'`` for GELU and the
        sine if python-flint is installed).
    :type mode: str
    :param first: Index of the first leaf to be treated (by default all leaves are treated).
    :type first: int
    :param last: Index after that of the last leaf to be treated.
    :type last: int
    :return: A dictionary with ``beta``, the number of ``pieces``, the number ``proved``, the flag
        ``all_proved``, the statuses of the pieces not proved, the number reported infeasible, the number
        settled at the root, the numbers of nodes, the least excess of a lower bound of MAiNGO over beta,
        and the time.
    :rtype: dict
    """
    problem = certificate.problem()
    if mode is None:
        mode = "arb" if (problem.act_name != "relu" and ia.have_arb()) else "fast"
    problem = problem.with_mode(mode)
    beta = check(certificate, mode=mode, eta_rel=eta_rel)["beta"]
    _, Lo, Hi = leaf_boxes(certificate, problem, eta_rel)
    Lo, Hi = np.maximum(Lo, problem.lo0)[first:last], np.minimum(Hi, problem.hi0)[first:last]
    t0 = time.time()
    rows = prove(problem, Lo, Hi, beta, timeout)
    wall = time.time() - t0
    nodes = np.array([r[1] for r in rows])
    margins = [r[2] - beta for r in rows if r[3] != "INFEASIBLE"]
    proved = int(sum(r[0] == "proved" for r in rows))
    return dict(check="maingo_partition", beta=beta, beta_mode=mode, pieces=len(rows), proved=proved,
                all_proved=bool(proved == len(rows)), failed=sorted(set(r[0] for r in rows if r[0] != "proved")),
                infeasible=int(sum(r[3] == "INFEASIBLE" for r in rows)), at_root=int(np.sum(nodes <= 1)),
                nodes=int(nodes.sum()), max_nodes=int(nodes.max()),
                min_lbd_minus_beta=float(min(margins)) if margins else None, time=wall)
