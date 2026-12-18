"""Branch and bound with multipliers that are constant on each box.

For a box B and a multiplier vector lam >= 0 we bound

    L_lam(theta) = g(theta) - sum_i lam_i f_i(theta)

from below on all of B by the best of three interval forms (the natural
extension, the mean-value form and, where g and f are twice differentiable on
B, the second-order Taylor form with an interval Hessian).  If the bound is
c_B, then g - c_B - sum lam_i f_i >= 0 on B: a local certificate of
positivity with constant multipliers.  A box on which some f_i is negative is
discarded as infeasible.  Best-first bisection, with upper bounds from
feasible points, runs until the least lower bound of the open boxes is within
the tolerance of the upper bound.

The output is a tree whose leaves cover Theta, each carrying either a
multiplier vector and a bound, or the index of a violated constraint.  The
least of the leaf bounds is the lower bound beta.  Nothing that the search
reports is to be trusted: the checker (:mod:`.checker`) derives beta afresh
from the tree and the multipliers.

The search can take the output of other solvers.  Points returned by a
training algorithm or by a global solver are tried as feasible points and as
starting points of the local optimisation, and dual variables are added to
the multiplier vectors that are tried on every box.  If SciPy is installed,
feasible points are improved by SLSQP and multipliers are fitted to the
Karush-Kuhn-Tucker conditions; without SciPy the search uses the points and
the multipliers supplied and the centres of the boxes, and fits multipliers
at the best centre found.
"""
import heapq
import time

import numpy as np

from . import interval as ia

try:
    from scipy.optimize import minimize as _minimize
except ImportError:                                   # SciPy is optional
    _minimize = None


_CENTRE_TOL = 1e-3     # a constraint counts as active at a centre when f_i is at most this


def have_scipy():
    """Whether SciPy, and with it the local optimisation, is available."""
    return _minimize is not None


def _combine(gpart, fpart, lams):
    """Enclosure of g - sum_i lam_i f_i for each candidate lam.

    gpart: interval of shape (B, ...); fpart: interval of shape (B, k, ...);
    lams: array (C, k).  Returns an interval of shape (B, C, ...).
    """
    extra = gpart[0].ndim - 1
    lam = lams.reshape((1,) + lams.shape + (1,) * extra)
    lf = ia.scale(lam, (fpart[0][:, None], fpart[1][:, None]))
    s = ia.isum(lf, 2)
    g = (gpart[0][:, None], gpart[1][:, None])
    return ia.sub(g, s)


def evaluate(problem, lo, hi, lams, taylor=True):
    """Bounds for a batch of boxes.

    Returns a dict with: lb (B,) best lower bound of L_lam over the box,
    lam_idx (B,) the index of the best candidate, infeasible (B,) the index of
    a constraint that is negative on the whole box or -1, split (B,) the
    coordinate to bisect, ub (B,) an upper bound on g at the centre if the
    centre is feasible (else inf), smooth (B,).
    """
    B, p = lo.shape
    e = problem.enclose(lo, hi)
    c, delta, dd = e["c"], e["delta"], e["dd"]
    gc, gcg, fc, fcg = e["gc"], e["gcg"], e["fc"], e["fcg"]
    gB, gBg, gBH = e["gB"], e["gBg"], e["gBH"]
    fB, fBg, fBH = e["fB"], e["fBg"], e["fBH"]

    # --- infeasibility: an upper bound of some f_i below zero on the box
    d3 = (delta[0][:, None, :], delta[1][:, None, :])
    f_mv = ia.add(fc, ia.isum(ia.mul(fBg, d3), 2))
    f_up = np.minimum(fB[1], f_mv[1])
    if taylor:
        smooth = e["smooth"]
        dd4 = (dd[0][:, None], dd[1][:, None])
        f_t = ia.add(ia.add(fc, ia.isum(ia.mul(fcg, d3), 2)),
                     ia.scale(0.5, ia.isum(ia.isum(ia.mul(fBH, dd4), 3), 2)))
        f_up = np.where(smooth[:, None], np.minimum(f_up, np.nan_to_num(f_t[1], nan=np.inf)), f_up)
    else:
        smooth = np.zeros(B, dtype=bool)
    viol = f_up < 0
    infeasible = np.where(viol.any(axis=1), np.argmax(viol, axis=1), -1)

    # --- lower bounds of L_lam for each candidate lam
    Lc = _combine(gc, fc, lams)                       # (B, C)
    Lcg = _combine(gcg, fcg, lams)                    # (B, C, p)
    LB_ = _combine(gB, fB, lams)                      # (B, C)
    LBg = _combine(gBg, fBg, lams)                    # (B, C, p)
    d2 = (delta[0][:, None, :], delta[1][:, None, :])
    nat = LB_[0]
    mv = ia.add(Lc, ia.isum(ia.mul(LBg, d2), 2))[0]
    lb = np.maximum(nat, mv)
    if taylor:
        LBH = _combine(gBH, fBH, lams)                # (B, C, p, p)
        dd2 = (dd[0][:, None], dd[1][:, None])
        tq = ia.scale(0.5, ia.isum(ia.isum(ia.mul(LBH, dd2), 3), 2))
        ta = ia.add(ia.add(Lc, ia.isum(ia.mul(Lcg, d2), 2)), tq)[0]
        ta = np.where(smooth[:, None], np.nan_to_num(ta, nan=-np.inf), -np.inf)
        lb = np.maximum(lb, ta)
    lb = np.nan_to_num(lb, nan=-np.inf)
    lam_idx = np.argmax(lb, axis=1)
    best = lb[np.arange(B), lam_idx]

    # --- coordinate to bisect: largest (|dL/dtheta_j| + 1e-12) * width_j for the best lam.
    # The constant ensures that every coordinate is bisected again and again along an
    # infinite branch: the enclosures of the derivatives are bounded, so that the score
    # of a coordinate bisected indefinitely tends to zero, whereas that of a coordinate
    # of width w remains at least 1e-12 w.
    Mg = ia.mag((LBg[0][np.arange(B), lam_idx], LBg[1][np.arange(B), lam_idx]))
    Mg = np.nan_to_num(Mg, nan=np.inf)
    w = hi - lo
    score = Mg * w
    score = np.where(np.isfinite(score), score, w * 1e300)
    split = np.argmax(score + 1e-12 * w, axis=1)

    # --- upper bound at the centre if it is feasible
    feas = (fc[0] >= 0).all(axis=1)
    ub = np.where(feas, gc[1], np.inf)
    return dict(lb=best, lam_idx=lam_idx, infeasible=infeasible, split=split, ub=ub,
                smooth=smooth, centre=c)


# ----------------------------------------------------------------------
# upper bounds and multipliers
# ----------------------------------------------------------------------

def certified_value(problem, th):
    """Upper bound on g(th), th being first moved into Theta, if the result is feasible; else inf."""
    th = np.clip(np.asarray(th, dtype=float), problem.lo0, problem.hi0)[None]
    f = problem.cons_iv(th, th, 0)[0]
    if not (f[0] >= 0).all():
        return np.inf
    return float(problem.loss_iv(th, th, 0)[0][1][0])


def nnls(A, b):
    """A nonnegative x that minimises |A x - b| (SciPy, or the method of Lawson and Hanson in NumPy)."""
    try:
        from scipy.optimize import nnls as _nnls
        return _nnls(A, b)[0]
    except Exception:
        pass
    n = A.shape[1]
    x = np.zeros(n)
    passive = np.zeros(n, dtype=bool)
    tol = 1e-12 * max(1.0, float(np.abs(A).max()) * float(np.abs(b).max()))
    for _ in range(3 * n):
        w = A.T @ (b - A @ x)
        if passive.all() or w[~passive].max() <= tol:
            break
        passive[np.argmax(np.where(passive, -np.inf, w))] = True
        for _ in range(3 * n):
            s = np.zeros(n)
            s[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            bad = passive & (s <= 0)
            if not bad.any():
                break
            den = x[bad] - s[bad]
            alpha = float(np.min(np.where(den > 0, x[bad] / np.where(den > 0, den, 1.0), 0.0)))
            x = x + alpha * (s - x)
            passive &= x > 1e-15
            x[~passive] = 0.0
        else:
            s = x
        x = np.maximum(s, 0.0)
    return x


def fit_multipliers(problem, th, tol=1e-5):
    """Nonnegative multipliers fitting the Karush-Kuhn-Tucker conditions at th (by least squares)."""
    f, J = problem.fl_cons(th)
    _, gg = problem.fl_loss(th)
    act = np.where(f <= tol)[0]
    lam = np.zeros(problem.k)
    if len(act):
        lam[act] = nnls(J[act].T, gg)
    return lam


def local_opt(problem, th0, margin=1e-9):
    """A local minimiser found by SLSQP from th0, its certified value and fitted multipliers."""
    if _minimize is None:
        return None, np.inf, np.zeros(problem.k)
    cons = [{"type": "ineq", "fun": lambda t: problem.fl_cons(t)[0] - margin,
             "jac": lambda t: problem.fl_cons(t)[1]}]
    bounds = list(zip(problem.lo0, problem.hi0))
    try:
        r = _minimize(lambda t: problem.fl_loss(t), th0, jac=True, method="SLSQP", bounds=bounds,
                      constraints=cons, options={"maxiter": 500, "ftol": 1e-15})
        th = r.x
        v = certified_value(problem, th)
    except Exception:
        return None, np.inf, np.zeros(problem.k)
    return th, v, fit_multipliers(problem, th)


def multistart(problem, n_starts=32, seed=0, points=()):
    """The best of the local minimisers found from the points supplied and from random points."""
    rng = np.random.default_rng(seed)
    best = (None, np.inf, np.zeros(problem.k))
    for th0 in points:                               # the points themselves are candidates
        v = certified_value(problem, th0)
        if v < best[1]:
            th0 = np.clip(th0, problem.lo0, problem.hi0)
            best = (th0, v, fit_multipliers(problem, th0))
    if _minimize is None:
        return best
    starts = list(points) + [np.zeros(problem.p) + 0.1]
    starts += [rng.uniform(problem.lo0, problem.hi0) * 0.5 for _ in range(n_starts)]
    for th0 in starts:
        th, v, lam = local_opt(problem, np.clip(th0, problem.lo0, problem.hi0))
        if v < best[1]:
            best = (th, v, lam)
    return best


# ----------------------------------------------------------------------
# the search
# ----------------------------------------------------------------------

class Tree:
    """The bisection tree, in arrays that grow."""

    def __init__(self, p, k, cap=1 << 12):
        self.p, self.k, self.n = p, k, 0
        self._alloc(cap)

    def _alloc(self, cap):
        def grow(a, shape, dtype, fill):
            b = np.full((cap,) + shape, fill, dtype=dtype)
            if a is not None:
                b[:len(a)] = a
            return b
        old = getattr(self, "lo", None) is not None
        g = (lambda name: getattr(self, name)) if old else (lambda name: None)
        self.lo = grow(g("lo"), (self.p,), float, 0.0)
        self.hi = grow(g("hi"), (self.p,), float, 0.0)
        self.parent = grow(g("parent"), (), np.int64, -1)
        self.dim = grow(g("dim"), (), np.int64, -1)       # split coordinate (internal nodes)
        self.side = grow(g("side"), (), np.int8, -1)
        self.lb = grow(g("lb"), (), float, -np.inf)
        self.lam = grow(g("lam"), (self.k,), float, 0.0)
        self.infeas = grow(g("infeas"), (), np.int64, -1)
        self.status = grow(g("status"), (), np.int8, 0)   # 0 open, 1 internal, 2 leaf
        self.nextdim = grow(g("nextdim"), (), np.int64, 0)
        self.cap = cap

    def add(self, lo, hi, parent, side):
        n = len(lo)
        while self.n + n > self.cap:
            self._alloc(2 * self.cap)
        ids = np.arange(self.n, self.n + n)
        self.lo[ids], self.hi[ids] = lo, hi
        self.parent[ids], self.side[ids] = parent, side
        self.n += n
        return ids

    def arrays(self):
        n = self.n
        return dict(parent=self.parent[:n].copy(), dim=self.dim[:n].copy(), side=self.side[:n].copy(),
                    lb=self.lb[:n].copy(), lam=self.lam[:n].copy(), infeas=self.infeas[:n].copy(),
                    status=self.status[:n].copy())


def _vectors(vs, n, what):
    out = []
    for v in ([] if vs is None else vs):
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        v = np.array(v, dtype=float).reshape(-1)
        if v.shape != (n,) or not np.all(np.isfinite(v)):
            raise ValueError(f"{what} must be finite vectors of {n} entries")
        out.append(v)
    return out


def solve(problem, points=None, multipliers=None, target=None, tol_abs=1e-4, tol_rel=1e-4, batch=128,
          max_nodes=2_000_000, time_limit=3600.0, n_starts=32, local_every=50, taylor=True, seed=0,
          verbose=False):
    """Minimise g subject to f >= 0 over Theta by branch and bound, and return the tree.

    :param problem: The problem.
    :type problem: ShallowProblem
    :param points: Parameter vectors returned by other solvers.  Each is tried as a feasible point and, if
        SciPy is installed, as the starting point of a local optimisation.
    :param multipliers: Multiplier vectors (dual variables) returned by other solvers, of k entries each;
        negative entries are replaced by zero.  They are tried on every box, besides zero and the
        multipliers fitted at the best point.
    :param target: If given, the search stops as soon as the lower bound reaches this number, instead of
        when it comes within the tolerance of the upper bound; it also stops if a feasible point with a
        value below the target is found, which refutes the target.
    :type target: float
    :param tol_abs: Absolute tolerance on the gap between the upper and the lower bound.
    :type tol_abs: float
    :param tol_rel: Relative tolerance on the gap.
    :type tol_rel: float
    :param batch: Number of boxes bisected at once.
    :type batch: int
    :param max_nodes: The search stops when the tree has this many nodes.
    :type max_nodes: int
    :param time_limit: The search stops after this many seconds.
    :type time_limit: float
    :param n_starts: Number of random starting points of the local optimisation at the outset.
    :type n_starts: int
    :param local_every: A local optimisation is run from the most promising box every so many iterations
        (0: never).
    :type local_every: int
    :param taylor: Whether the Taylor form is used besides the natural and the mean-value forms.
    :type taylor: bool
    :return: A dictionary with the lower bound ``beta``, the upper bound ``UB`` attained at ``theta``, the
        ``tree``, the flag ``done`` (whether the tolerance or the target was reached), the flag ``refuted``
        (whether a feasible point below the target was found) and statistics.  None of it is verified;
        see :func:`.checker.check`.
    :rtype: dict
    """
    t0 = time.time()
    points = _vectors(points, problem.p, "points")
    given = [np.maximum(v, 0.0) for v in _vectors(multipliers, problem.k, "multipliers")]
    th_best, UB, lam_star = multistart(problem, n_starts, seed, points)
    t_ms = time.time() - t0

    def candidates():
        return np.array([np.zeros(problem.k), lam_star, 0.5 * lam_star, 2.0 * lam_star] + given)

    def threshold():
        if target is not None:
            return target
        return UB - max(tol_abs, tol_rel * abs(UB)) if np.isfinite(UB) else np.inf

    tree = Tree(problem.p, problem.k)
    root = tree.add(problem.lo0[None], problem.hi0[None], -1, -1)
    heap = []
    stats = dict(evaluated=0, infeasible=0, smooth=0)

    def process(ids):
        nonlocal UB, th_best, lam_star
        lams = candidates()
        r = evaluate(problem, tree.lo[ids], tree.hi[ids], lams, taylor=taylor)
        stats["evaluated"] += len(ids)
        stats["smooth"] += int(r["smooth"].sum())
        tree.lb[ids] = r["lb"]
        tree.lam[ids] = lams[r["lam_idx"]]
        tree.infeas[ids] = r["infeasible"]
        tree.nextdim[ids] = r["split"]
        j = np.argmin(r["ub"])
        if r["ub"][j] < UB:
            UB = float(r["ub"][j])
            th_best = r["centre"][j].copy()
            if _minimize is None:                    # no local optimisation: fit multipliers at the centre
                lam_star = fit_multipliers(problem, th_best, tol=_CENTRE_TOL)
        for i, nid in enumerate(ids):
            if r["infeasible"][i] >= 0:
                tree.status[nid] = 2
                stats["infeasible"] += 1
            else:
                heapq.heappush(heap, (float(r["lb"][i]), int(nid)))

    process(root)
    it = 0
    refuted = False
    while heap:
        if target is not None and UB < target:
            refuted = True
            break
        thr = threshold()
        if heap[0][0] >= thr:
            break
        if tree.n >= max_nodes or time.time() - t0 > time_limit:
            break
        ids = []
        while heap and len(ids) < batch and heap[0][0] < thr:
            ids.append(heapq.heappop(heap)[1])
        ids = np.array(ids)
        tree.status[ids] = 1
        dims = tree.nextdim[ids]
        tree.dim[ids] = dims
        lo, hi = tree.lo[ids].copy(), tree.hi[ids].copy()
        mid = 0.5 * (lo[np.arange(len(ids)), dims] + hi[np.arange(len(ids)), dims])
        hi0 = hi.copy()
        hi0[np.arange(len(ids)), dims] = mid
        lo1 = lo.copy()
        lo1[np.arange(len(ids)), dims] = mid
        c0 = tree.add(lo, hi0, ids, 0)
        c1 = tree.add(lo1, hi, ids, 1)
        process(np.concatenate([c0, c1]))
        it += 1
        if _minimize is not None and local_every and it % local_every == 0 and heap:
            nid = heap[0][1]
            th, v, lam = local_opt(problem, 0.5 * (tree.lo[nid] + tree.hi[nid]))
            if v < UB:
                UB, th_best, lam_star = v, th, lam
        if verbose and it % 200 == 0:
            print(f"  it {it:6d} nodes {tree.n:8d} open {len(heap):7d} LB {heap[0][0]:.6f} UB {UB:.6f}"
                  f" t {time.time() - t0:.1f}s", flush=True)
    # the remaining open boxes become leaves
    open_ids = [nid for _, nid in heap]
    tree.status[open_ids] = 2
    tree.status[np.where(tree.status[:tree.n] == 0)[0]] = 2
    leaves = np.where(tree.status[:tree.n] == 2)[0]
    bound_leaves = leaves[tree.infeas[leaves] < 0]
    beta = float(tree.lb[bound_leaves].min()) if len(bound_leaves) else np.inf
    done = bool(beta >= threshold()) and not refuted
    return dict(beta=beta, UB=float(UB), theta=th_best, lam_star=lam_star, tree=tree.arrays(), done=done,
                refuted=refuted, target=target, nodes=int(tree.n), leaves=int(len(leaves)),
                time=time.time() - t0, time_multistart=t_ms, local_optimisation=have_scipy(), stats=stats)
