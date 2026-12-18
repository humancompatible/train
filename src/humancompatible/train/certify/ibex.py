"""Ibex as a solver whose output is certified, and as a second checker of certificates.

Ibex (http://www.ibex-lib.org) is a library of interval arithmetic and of
interval branch and bound.  Its optimiser IbexOpt contracts each box by
constraint propagation and by linear relaxations, and bisects; its bounds are
rigorous.  It has ReLU (as max) and the sine but no error function, so that
problems with GELU cannot be passed to it.  Two uses are made of it here.

As a solver.  :func:`solve` runs IbexOpt on the problem, written in the
parameters alone (:mod:`.minibex`), and returns its point and its bounds, in
the form in which :func:`..certify` takes them:

    out = ibex.solve(problem)
    report = certify(problem, theta=out["theta"], lower_bound=out["lower"])

IbexOpt returns no object that a third party could check; the report states
whether its lower bound has been confirmed by a certificate.

As a checker.  :func:`check_pieces` verifies a certificate piece by piece
with Ibex, which shares nothing with :mod:`.interval`, :mod:`.problem` and
:mod:`.checker` except the reconstruction of the boxes of the tree: other
code in another language, another interval library, and a statement of the
problem written afresh by :mod:`.minibex`.  Every leaf B is enlarged to B'
exactly as in :mod:`.checker`, and beta is the lower bound confirmed there.

  multipliers  For every leaf, Ibex proves that g - lam . f >= beta on B', as
               a problem without constraints.  For a bound leaf lam is the
               stored multiplier vector; for an infeasibility leaf with index
               i it is the multiple of the i-th unit vector that the checker
               computes.  This is the statement of the certificate itself.
  partition    For every leaf, Ibex proves that no point of B' that satisfies
               the constraints has g < beta.  The multipliers are not used:
               only the partition is taken from the certificate.
  coarse       As 'partition', from the root of the tree downwards: a node is
               accepted as soon as Ibex proves the claim with at most one
               bisection of its own.  The accepted nodes form a coarser
               partition than the leaves.
  whole        For comparison: Ibex proves the same claim on Theta itself,
               with its own branch and bound and without the partition.

:func:`evaluate` encloses g and the constraints at a point by Ibex.

The executable ``ibexopt`` is taken from the environment variable IBEXOPT or
from the path.  The piecewise checks need the helper ``ibex_pieces``, whose
source ``ibex_pieces.cpp`` lies beside this file; it is taken from the
environment variable IBEX_PIECES or from the path.  With Ibex installed, it
is compiled by

    c++ -std=c++11 -O2 ibex_pieces.cpp -o ibex_pieces $(pkg-config --cflags --libs ibex)
"""
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import interval as ia
from . import minibex
from .checker import check, leaf_boxes, rebuild, upper_f

_NUM = r"([-+0-9.eEinfa]+)"
CHECKS = ("multipliers", "partition", "coarse", "whole")


def helper_source():
    """The path of ``ibex_pieces.cpp``."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "ibex_pieces.cpp")


def _executable(variable, default):
    name = os.environ.get(variable, default)
    return name if os.path.isfile(name) else shutil.which(name)


def available(pieces=False):
    """Whether ``ibexopt`` (or, with ``pieces=True``, the helper ``ibex_pieces``) can be found."""
    return _executable("IBEX_PIECES", "ibex_pieces") is not None if pieces else _executable("IBEXOPT", "ibexopt") is not None


def _need(variable, default):
    exe = _executable(variable, default)
    if exe is None:
        raise RuntimeError(f"the executable {default} was found neither in the environment variable {variable} "
                           f"nor on the path")
    return exe


def solve(problem, time_limit=900.0, tol_abs=1e-4, tol_rel=1e-4, seed=1, extra=()):
    """Run IbexOpt on a problem.

    :param problem: The problem; its activation must be ReLU or the sine.
    :type problem: ShallowProblem
    :param time_limit: Time limit in seconds.
    :type time_limit: float
    :param tol_abs: Absolute tolerance on the gap between the bounds.
    :type tol_abs: float
    :param tol_rel: Relative tolerance on the gap.
    :type tol_rel: float
    :param seed: Seed of the random numbers of IbexOpt.
    :type seed: int
    :param extra: Further arguments of the command line of IbexOpt.
    :return: A dictionary with ``lower`` and ``upper`` (the bounds reported), ``theta`` (the point at which
        the upper bound is attained, or ``None``), ``status``, ``time`` (as reported by IbexOpt), ``wall``
        and ``cells``.
    :rtype: dict
    """
    exe = _need("IBEXOPT", "ibexopt")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "p.bch")
        with open(path, "w") as fh:
            fh.write(minibex.problem(problem))
        cmd = [exe, path, "-a", repr(float(tol_abs)), "-r", repr(float(tol_rel)), "-t", repr(float(time_limit)),
               f"--random-seed={seed}"] + list(extra)
        t0 = time.time()
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp).stdout
        wall = time.time() - t0
    out = re.sub(r"\x1b\[[0-9;]*m", "", out)
    res = dict(solver="ibexopt", status="unknown", lower=None, upper=None, theta=None, time=None, wall=wall,
               cells=None)
    for key in ("optimization successful", "infeasible problem", "time limit", "no feasible point found",
                "unbounded objective", "unreached precision"):
        if key in out:
            res["status"] = key
            break
    m = re.search(r"f\* in\s*\[" + _NUM + "," + _NUM + r"\]", out)
    if m:
        res["lower"], res["upper"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"x\* =\s*\(([^)]*)\)", out)
    if m:
        res["theta"] = np.array([float(v) for v in m.group(1).split(";")])
    m = re.search(r"cpu time used:\s*" + _NUM + "s", out)
    if m:
        res["time"] = float(m.group(1))
    m = re.search(r"number of cells:\s*(\d+)", out)
    if m:
        res["cells"] = int(m.group(1))
    if res["status"] == "unknown":
        res["output"] = out[-2000:]
    return res


# ----------------------------------------------------------------------
# piecewise checks
# ----------------------------------------------------------------------

def _hex(a):
    return " ".join(float(x).hex() for x in a)


def _boxes(lo, hi):
    return np.stack([lo, hi], axis=2).reshape(lo.shape[0], -1)


def _run(what, system, lines, timeout):
    exe = _need("IBEX_PIECES", "ibex_pieces")
    with tempfile.TemporaryDirectory() as tmp:
        ps, pp = os.path.join(tmp, "s.bch"), os.path.join(tmp, "p.txt")
        with open(ps, "w") as fh:
            fh.write(system)
        with open(pp, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        t0 = time.time()
        out = subprocess.run([exe, what, ps, pp, repr(float(timeout))], capture_output=True, text=True)
        wall = time.time() - t0
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return [line.split() for line in out.stdout.splitlines()], wall


def _leaf_multipliers(problem, certificate, Lo, Hi, leaves, beta, batch=256):
    """The multiplier vector of every leaf; for an infeasibility leaf, as in the checker."""
    lam = np.array(np.asarray(certificate.lam)[leaves], dtype=float)
    infeas = np.asarray(certificate.infeas)[leaves]
    il = np.where(infeas >= 0)[0]
    for s in range(0, len(il), batch):
        sl = il[s:s + batch]
        fu = upper_f(problem, Lo[sl], Hi[sl], infeas[sl])
        glo = problem.loss_iv(Lo[sl], Hi[sl], 0)[0][0]
        if not np.all(fu < 0):
            raise ValueError("an infeasibility leaf is not infeasible")
        li = ia.up(ia.up(np.maximum(beta - glo, 0.0) / (-fu)) * (1 + 1e-12))
        lam[sl] = 0.0
        lam[sl, infeas[sl]] = li
    return lam


def _summary(rows, wall, pieces):
    status = [r[0] for r in rows]
    cells = np.array([int(r[1]) for r in rows])
    proved = int(sum(s == "INFEASIBLE" for s in status))
    return dict(pieces=pieces, proved=proved, all_proved=bool(proved == pieces and pieces == len(rows)),
                failed=sorted(set(s for s in status if s != "INFEASIBLE")),
                without_bisection=int(np.sum(cells == 0)), cells=int(cells.sum()), max_cells=int(cells.max()),
                time=wall)


def check_pieces(certificate, how="partition", timeout=60.0, mode=None, eta_rel=2.0 ** -30):
    """Verify a certificate with Ibex, piece by piece.

    :param certificate: The certificate; the activation of its problem must be ReLU or the sine.
    :type certificate: Certificate
    :param how: ``'multipliers'``, ``'partition'``, ``'coarse'`` or ``'whole'``, as described in this module.
    :type how: str
    :param timeout: Time limit for each piece, in seconds.
    :type timeout: float
    :param mode: Mode in which :func:`.checker.check` computes beta (by default ``'arb'`` for the sine if
        python-flint is installed).
    :type mode: str
    :return: A dictionary with ``beta``, the number of ``pieces``, the number ``proved`` by Ibex, the flag
        ``all_proved``, the statuses of the pieces not proved, the number of pieces proved without
        bisection, the numbers of cells and the time.
    :rtype: dict
    """
    if how not in CHECKS:
        raise ValueError(f"the check {how!r} is not one of {CHECKS}")
    problem = certificate.problem()
    if mode is None:
        mode = "arb" if (problem.act_name != "relu" and ia.have_arb()) else "fast"
    problem = problem.with_mode(mode)
    beta = check(certificate, mode=mode, eta_rel=eta_rel)["beta"]
    if not np.isfinite(beta):
        raise ValueError("the certificate has no bound leaf")
    res = dict(check=how, beta=beta)
    if how == "whole":
        line = float(beta).hex() + " " + _hex(_boxes(problem.lo0[None], problem.hi0[None])[0])
        rows, wall = _run("list", minibex.problem(problem), [line], timeout)
        res.update(_summary(rows, wall, 1))
    elif how == "coarse":
        lo, hi, is_leaf = rebuild(problem.lo0, problem.hi0, certificate.parent, certificate.side, certificate.dim)
        eta = eta_rel * (problem.hi0 - problem.lo0)
        B = _boxes(ia.dn(lo - eta), ia.up(hi + eta))
        n = len(is_leaf)
        ch = -np.ones((n, 2), dtype=int)
        for v in range(1, n):
            ch[certificate.parent[v], certificate.side[v]] = v
        lines = [float(beta).hex() + f" {ch[v, 0]} {ch[v, 1]} " + _hex(B[v]) for v in range(n)]
        rows, wall = _run("tree", minibex.problem(problem), lines, timeout)
        res.update(_summary([r[1:] for r in rows], wall, len(rows)))
        res["leaves"] = int(is_leaf.sum())
        res["accepted_leaves"] = int(sum(is_leaf[int(r[0])] for r in rows))
    else:
        leaves, Lo, Hi = leaf_boxes(certificate, problem, eta_rel)
        B = _boxes(Lo, Hi)
        if how == "partition":
            lines = [float(beta).hex() + " " + _hex(B[i]) for i in range(len(leaves))]
            system = minibex.problem(problem)
        else:
            lam = _leaf_multipliers(problem, certificate, Lo, Hi, leaves, beta)
            lines = [float(beta).hex() + " " + _hex(B[i]) + " "
                     + " ".join(float(v).hex() + " " + float(v).hex() for v in lam[i]) for i in range(len(leaves))]
            system = minibex.lagrangian(problem, 2.0 * float(lam.max()) + 1.0)
        rows, wall = _run("list", system, lines, timeout)
        res.update(_summary(rows, wall, len(leaves)))
    return res


def evaluate(problem, theta):
    """Enclosures by Ibex of g and of the constraints at the point theta.

    :return: A dictionary with ``value`` (the two ends of the enclosure of g), ``violation`` (the largest
        upper end of the enclosures of the functions -f_i; the point is feasible if it is at most zero),
        ``inside`` and ``upper`` (the upper end of the value if the point is inside Theta and feasible, else
        ``inf``).
    :rtype: dict
    """
    th = np.array(theta, dtype=float).reshape(-1)
    rows, _ = _run("eval", minibex.problem(problem), ["0x0p+0 " + _hex(np.repeat(th, 2))], 0.0)
    glo, ghi, worst = (float(x) for x in rows[0])
    inside = bool(np.all(th >= problem.lo0) and np.all(th <= problem.hi0))
    return dict(value=(glo, ghi), violation=worst, inside=inside,
                upper=ghi if (worst <= 0 and inside) else float("inf"))
