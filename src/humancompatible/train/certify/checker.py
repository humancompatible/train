"""Checker of piecewise certificates.

Given a certificate (:mod:`.certificate`), the checker

1. rebuilds every box from the root Theta by bisection (the mid-point of
   each interval is computed in floating point and verified to lie strictly
   inside it; the two children share it, so that they cover the parent
   whatever the rounding) and verifies that each internal node has exactly
   two children, one per side, so that the leaves cover Theta;
2. enlarges every leaf box B by eta_j in the j-th coordinate (default
   eta_j = 2^-30 times the j-th width of Theta) to a box B';
3. for each bound leaf, verifies that its multipliers are nonnegative and
   computes afresh a lower bound c_B of g - lam . f on B' by the natural,
   mean-value and Taylor forms;
4. for each infeasibility leaf, verifies that f_i < 0 on B', and computes a
   multiplier lam_i with g - beta - lam_i f_i >= 0 on B';
5. returns beta = min_B c_B, which is then a lower bound on g over the
   feasible points of Theta.

The function :func:`upper_bound` confirms an upper bound: the point theta
lies in Theta, the enclosures of all f_i at theta have nonnegative lower
ends, and the upper end of the enclosure of g(theta) is returned.

The checker reads nothing from the search but the tree, the multipliers and
the indices, and it does not import :mod:`.search`.  It does share with the
search the interval arithmetic of :mod:`.interval` and the enclosures of
:mod:`.problem`, so that it is a separate program but not an independent
implementation: an error in the shared code would affect both.  GELU and the
sine are evaluated in the mode ``'arb'`` (ball arithmetic of Arb through
python-flint) by default; for ReLU no transcendental function occurs.

A certificate may also be checked from the command line:

    python -m humancompatible.train.certify certificate.npz [arb|fast]
"""
import time

import numpy as np

from . import interval as ia


class CertificateError(ValueError):
    """A certificate is malformed, or one of its claims has been found false."""


def _require(cond, message):
    if not cond:
        raise CertificateError(message)


def rebuild(lo0, hi0, parent, side, dim):
    """The boxes of all nodes of a bisection tree with root [lo0, hi0], and which of them are leaves."""
    n = len(parent)
    p = len(lo0)
    _require(n >= 1 and len(side) == n and len(dim) == n, "the arrays of the tree differ in length")
    _require(parent[0] == -1, "the first node is not the root")
    lo = np.empty((n, p))
    hi = np.empty((n, p))
    lo[0], hi[0] = lo0, hi0
    children = {}
    for v in range(1, n):
        u = int(parent[v])
        _require(0 <= u < v, "parents must precede children")
        children.setdefault(u, []).append(v)
    for u in range(n):
        ch = children.get(u, [])
        if not ch:
            continue
        _require(len(ch) == 2 and sorted(int(side[v]) for v in ch) == [0, 1], f"node {u} is not bisected properly")
        j = int(dim[u])
        _require(0 <= j < p, f"node {u} is bisected along a coordinate that does not exist")
        mid = 0.5 * (lo[u, j] + hi[u, j])
        _require(lo[u, j] < mid < hi[u, j], f"node {u} is too narrow to be bisected")
        for v in ch:
            lo[v], hi[v] = lo[u], hi[u]
            if side[v] == 0:
                hi[v, j] = mid
            else:
                lo[v, j] = mid
    is_leaf = np.array([u not in children for u in range(n)])
    return lo, hi, is_leaf


def bound_leaf(problem, lo, hi, lam):
    """Lower bounds of g - lam . f over boxes (rows); lam has one row per box."""
    B = lo.shape[0]
    e = problem.enclose(lo, hi)
    delta, dd = e["delta"], e["dd"]

    def comb(g, f):
        sh = (B,) + (1,) * (f[0].ndim - 2)
        s = None
        for i in range(problem.k):
            t = ia.scale(lam[:, i].reshape(sh), (f[0][:, i], f[1][:, i]))
            s = t if s is None else ia.add(s, t)
        return ia.sub(g, s)

    Lc, Lcg = comb(e["gc"], e["fc"]), comb(e["gcg"], e["fcg"])
    LB_, LBg, LBH = comb(e["gB"], e["fB"]), comb(e["gBg"], e["fBg"]), comb(e["gBH"], e["fBH"])
    nat = LB_[0]
    mv = ia.add(Lc, ia.isum(ia.mul(LBg, delta), 1))[0]
    quad = ia.scale(0.5, ia.isum(ia.isum(ia.mul(LBH, dd), 2), 1))
    tay = ia.add(ia.add(Lc, ia.isum(ia.mul(Lcg, delta), 1)), quad)[0]
    tay = np.where(e["smooth"] & ~np.isnan(tay), tay, -np.inf)
    out = np.maximum(np.maximum(nat, mv), tay)
    return np.where(np.isnan(out), -np.inf, out)


def upper_f(problem, lo, hi, idx):
    """Upper bounds of f_idx over boxes (natural, mean-value and Taylor forms)."""
    e = problem.enclose(lo, hi)
    delta, dd = e["delta"], e["dd"]
    r = np.arange(len(idx))
    pick = lambda a: (a[0][r, idx], a[1][r, idx])
    fc, fcg, fB, fBg, fBH = pick(e["fc"]), pick(e["fcg"]), pick(e["fB"]), pick(e["fBg"]), pick(e["fBH"])
    mv = ia.add(fc, ia.isum(ia.mul(fBg, delta), 1))[1]
    quad = ia.scale(0.5, ia.isum(ia.isum(ia.mul(fBH, dd), 2), 1))
    tay = ia.add(ia.add(fc, ia.isum(ia.mul(fcg, delta), 1)), quad)[1]
    tay = np.where(e["smooth"] & ~np.isnan(tay), tay, np.inf)
    out = np.minimum(np.minimum(fB[1], mv), tay)
    return np.where(np.isnan(out), np.inf, out)


def leaf_boxes(certificate, problem, eta_rel=2.0 ** -30):
    """The indices of the leaves of a certificate and their enlarged boxes B'."""
    lo, hi, is_leaf = rebuild(problem.lo0, problem.hi0, certificate.parent, certificate.side, certificate.dim)
    leaves = np.where(is_leaf)[0]
    eta = eta_rel * (problem.hi0 - problem.lo0)
    return leaves, ia.dn(lo[leaves] - eta), ia.up(hi[leaves] + eta)


def check(certificate, mode="arb", eta_rel=2.0 ** -30, batch=256):
    """Derive afresh the lower bound that a certificate supports.

    :param certificate: The certificate.
    :type certificate: Certificate
    :param mode: ``'arb'`` (ball arithmetic for GELU and the sine; requires python-flint) or ``'fast'``
        (library functions, widened; no claim of rigour).  For ReLU the two coincide.
    :type mode: str
    :param eta_rel: Every leaf is enlarged by this fraction of the width of Theta in each coordinate.
    :type eta_rel: float
    :param batch: Number of leaves treated at once.
    :type batch: int
    :return: A dictionary with ``beta``, a lower bound on g over the feasible points of Theta
        (``inf`` if every leaf is an infeasibility leaf, which shows that no point is feasible), the numbers
        of leaves of the two kinds, the largest multiplier needed on an infeasibility leaf, and the time.
    :rtype: dict
    :raises CertificateError: if the tree is not a bisection tree of Theta, if a multiplier is negative, or
        if an infeasibility leaf is not shown to be infeasible.
    """
    t0 = time.time()
    problem = certificate.problem(mode)
    k = problem.k
    leaves, Lo, Hi = leaf_boxes(certificate, problem, eta_rel)
    _require(len(certificate.infeas) == certificate.nodes and np.shape(certificate.lam) == (certificate.nodes, k),
             "the arrays of the leaves do not fit the tree")
    infeas = np.asarray(certificate.infeas)[leaves].astype(np.int64)
    _require(np.all(infeas < k), "an infeasibility leaf names a constraint that does not exist")
    bl = np.where(infeas < 0)[0]
    il = np.where(infeas >= 0)[0]
    lam = np.asarray(certificate.lam, dtype=float)[leaves[bl]]
    _require(np.all(lam >= 0) and np.all(np.isfinite(lam)), "a multiplier is negative or not finite")
    cb = np.empty(len(bl))
    for s in range(0, len(bl), batch):
        sl = bl[s:s + batch]
        cb[s:s + batch] = bound_leaf(problem, Lo[sl], Hi[sl], lam[s:s + batch])
    fu = np.empty(len(il))
    glo = np.empty(len(il))
    for s in range(0, len(il), batch):
        sl = il[s:s + batch]
        fu[s:s + batch] = upper_f(problem, Lo[sl], Hi[sl], infeas[sl])
        glo[s:s + batch] = problem.loss_iv(Lo[sl], Hi[sl], 0)[0][0]
    _require(np.all(fu < 0), "an infeasibility leaf is not infeasible")
    beta = float(cb.min()) if len(cb) else np.inf
    # multipliers for the infeasibility leaves: g - beta - lam_i f_i >= 0 on B'
    if len(il) and np.isfinite(beta):
        lam_inf = np.maximum(beta - glo, 0.0) / (-fu)
        lam_inf = float(ia.up(ia.up(lam_inf) * (1 + 1e-12)).max())
    else:
        lam_inf = 0.0
    return dict(beta=beta, leaves=int(len(leaves)), bound_leaves=int(len(bl)), infeasible_leaves=int(len(il)),
                max_lam_infeasible=lam_inf, time=time.time() - t0, eta_rel=eta_rel, mode=mode,
                rigorous=bool(problem.act_name == "relu" or mode == "arb"))


def assess(problem, theta, mode="arb"):
    """What interval arithmetic establishes about one parameter vector.

    :return: A dictionary with ``inside`` (whether theta lies in Theta), ``feasible`` (whether theta is
        inside and every f_i is shown to be nonnegative), ``infeasible`` (whether theta is outside or some
        f_i is shown to be negative), ``value`` (the two ends of an enclosure of g(theta)), ``violation``
        (the two ends of an enclosure of max_i -f_i(theta), which is positive when a constraint is
        violated) and ``upper`` (the upper end of the value if theta is feasible, else ``inf``).
    :rtype: dict
    """
    problem = problem.with_mode(mode)
    if hasattr(theta, "detach"):
        theta = theta.detach().cpu().numpy()
    th = np.array(theta, dtype=float).reshape(1, -1)
    if th.shape != (1, problem.p) or not np.all(np.isfinite(th)):
        raise ValueError(f"theta must be a finite vector of {problem.p} entries")
    inside = bool(np.all(th >= problem.lo0) and np.all(th <= problem.hi0))
    f = problem.cons_iv(th, th, 0)[0]
    g = problem.loss_iv(th, th, 0)[0]
    feasible = bool(inside and (f[0] >= 0).all())
    return dict(inside=inside, feasible=feasible, infeasible=bool(not inside or (f[1] < 0).any()),
                value=(float(g[0][0]), float(g[1][0])), violation=(float((-f[1]).max()), float((-f[0]).max())),
                upper=float(g[1][0]) if feasible else np.inf)


def upper_bound(problem, theta, mode="arb"):
    """An upper bound on the minimum from the point theta, or ``inf``.

    The point must lie in Theta, and the lower ends of the enclosures of all f_i at theta must be
    nonnegative; the bound is then the upper end of the enclosure of g(theta).
    """
    try:
        return assess(problem, theta, mode)["upper"]
    except ValueError:
        return np.inf

