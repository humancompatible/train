"""Interval arithmetic on NumPy arrays, with outward rounding.

An interval is a pair ``(lo, hi)`` of float64 arrays of one shape.  The
operations +, -, * and the square are carried out in IEEE-754 double
precision, which rounds correctly to nearest, and the end-points are then
moved outward by one unit in the last place, so that the result encloses
the exact one.  (In the range of subnormal numbers a sum or difference is
exact and a product is in error by at most half the spacing 2^-1074, which
the outward step covers; an operation that overflows gives an infinite
end-point, which is a valid bound.)  Every operation is one NumPy ufunc on
float64 arrays, so that no two operations are fused and no extended
precision is used.  Sums along an axis use the a priori bound
``|fl(sum x) - sum x| <= gamma_{n-1} sum |x|``, which holds for summation
in any order.

The only transcendental functions needed are those in the GELU and sine
activations.  They are evaluated at the end-points of an interval in one of
two modes:

* ``'arb'``: ball arithmetic of Arb (through ``python-flint``) at 128 bits;
  the end-points returned are doubles ``lo < v < hi`` for every point ``v`` of
  the ball computed, each of the two inequalities being decided by a
  comparison of balls.  The critical points of GELU and of its derivatives
  are enclosed in the same way, and whether a critical point of the sine
  lies in an interval is decided from enclosures of the reduced argument.
  This is the mode of the checker, and the only one on which a claim of
  rigour rests;
* ``'fast'``: the normal distribution function of SciPy (of PyTorch, if SciPy
  is not installed), ``numpy.exp``, ``numpy.sin`` and ``numpy.cos``, widened
  by a relative ``1e-13`` (some hundreds of units in the last place; the
  library functions are accurate to a few, but carry no guarantee).  This is
  the mode of the search, whose output is not trusted.

For networks with ReLU activation no transcendental function occurs, the two
modes coincide, and NumPy alone is needed.
"""
import math

import numpy as np

INF = np.inf
EPS = np.finfo(float).eps


def dn(x):
    return np.nextafter(x, -INF)


def up(x):
    return np.nextafter(x, INF)


def point(x):
    x = np.asarray(x, dtype=float)
    return x.copy(), x.copy()


def const(c, shape=()):
    """Enclosure of the real number c (a Python float is taken as exact)."""
    c = float(c)
    return np.full(shape, c), np.full(shape, c)


def add(a, b):
    return dn(a[0] + b[0]), up(a[1] + b[1])


def sub(a, b):
    return dn(a[0] - b[1]), up(a[1] - b[0])


def neg(a):
    return -a[1], -a[0]


def mul(a, b):
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return dn(lo), up(hi)


def scale(c, a):
    """c * a for an exactly representable real array c."""
    p1 = c * a[0]
    p2 = c * a[1]
    return dn(np.minimum(p1, p2)), up(np.maximum(p1, p2))


def sqr(a):
    l2 = a[0] * a[0]
    h2 = a[1] * a[1]
    lo = np.where(a[0] > 0, l2, np.where(a[1] < 0, h2, 0.0))
    return np.maximum(dn(lo), 0.0), up(np.maximum(l2, h2))


def mag(a):
    """max |x| over the interval."""
    return np.maximum(np.abs(a[0]), np.abs(a[1]))


def isum(a, axis):
    """Enclosure of the sum along an axis."""
    n = a[0].shape[axis]
    if n <= 1:
        return np.sum(a[0], axis=axis), np.sum(a[1], axis=axis)
    g = 2.0 * (n + 1) * EPS
    slo = np.sum(a[0], axis=axis)
    shi = np.sum(a[1], axis=axis)
    elo = g * np.sum(np.abs(a[0]), axis=axis) + 1e-300
    ehi = g * np.sum(np.abs(a[1]), axis=axis) + 1e-300
    return dn(dn(slo) - elo), up(up(shi) + ehi)


def hull(a, b):
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def where(mask, a, b):
    return np.where(mask, a[0], b[0]), np.where(mask, a[1], b[1])


# ---------------------------------------------------------------------------
# Activations.  Each returns enclosures of the activation and of its first
# two derivatives over interval arguments.  For ReLU the "derivative" is the
# Clarke generalized derivative, and the second derivative is returned as
# NaN on intervals that contain the kink, which marks the box as non-smooth.
# ---------------------------------------------------------------------------

def relu(u):
    return np.maximum(u[0], 0.0), np.maximum(u[1], 0.0)


def drelu(u):
    lo = np.where(u[0] > 0, 1.0, 0.0)
    hi = np.where(u[1] >= 0, 1.0, 0.0)
    return lo, hi


def d2relu(u):
    smooth = (u[0] > 0) | (u[1] < 0)
    z = np.where(smooth, 0.0, np.nan)
    return z, z.copy()


_SQ2PI = math.sqrt(2.0 * math.pi)


_NDTR = None


def ndtr(x):
    """The distribution function of the standard normal law, from SciPy or, failing that, from PyTorch."""
    global _NDTR
    if _NDTR is None:
        try:
            from scipy.special import ndtr as _NDTR
        except ImportError:
            import torch

            def _NDTR(v):
                return torch.special.ndtr(torch.as_tensor(np.asarray(v, dtype=float))).numpy()
    return _NDTR(x)


def have_arb():
    """Whether python-flint, and with it the mode 'arb', is available."""
    try:
        _flint()
    except ImportError:
        return False
    return True


def _gelu_fast(x, r):
    """Enclosure of the r-th derivative of GELU at the points x (fast mode)."""
    x = np.asarray(x, dtype=float)
    Phi = ndtr(x)
    phi = np.exp(-0.5 * x * x) / _SQ2PI
    if r == 0:
        v = x * Phi
        pad = 1e-13 * np.abs(v)
    elif r == 1:
        v = Phi + x * phi
        pad = 1e-13 * (Phi + np.abs(x) * phi)
    else:
        v = phi * (2.0 - x * x)
        pad = 1e-13 * phi * (2.0 + x * x)
    pad = pad + 1e-300
    return dn(v - pad), up(v + pad)



# ---------------------------------------------------------------------------
# Ball arithmetic (Arb, through python-flint).
# ---------------------------------------------------------------------------

_FL = None


def _flint():
    global _FL
    if _FL is None:
        import flint
        flint.ctx.prec = 128
        _FL = flint
    return _FL


def _arb_out(v):
    """Doubles lo < hi that enclose the ball v; both inequalities are decided by Arb."""
    arb = _flint().arb
    if not v.is_finite():
        raise ArithmeticError("a ball is not finite")
    lo = math.nextafter(float(v.lower()), -INF)
    hi = math.nextafter(float(v.upper()), INF)
    for _ in range(8):
        if v > arb(lo):
            break
        lo = math.nextafter(lo, -INF)
    else:
        raise ArithmeticError("no lower bound found for a ball")
    for _ in range(8):
        if v < arb(hi):
            break
        hi = math.nextafter(hi, INF)
    else:
        raise ArithmeticError("no upper bound found for a ball")
    return lo, hi


def _gelu_balls(X, orders=(0, 1, 2)):
    """Balls for GELU, GELU' and GELU'' at the ball X."""
    fl = _flint()
    arb = fl.arb
    Phi = (-X / arb(2).sqrt()).erfc() / 2
    phi = (-X * X / 2).exp() / (2 * arb.pi()).sqrt()
    out = {}
    if 0 in orders:
        out[0] = X * Phi
    if 1 in orders:
        out[1] = Phi + X * phi
    if 2 in orders:
        out[2] = phi * (2 - X * X)
    return out


def _arb_map(x, fn, nout):
    """Apply fn (float -> nout pairs of doubles) to the distinct entries of x.

    Returns arrays lo, hi of shape (nout,) + x.shape.
    """
    x = np.asarray(x, dtype=float)
    uniq, inv = np.unique(x.ravel(), return_inverse=True)
    lo = np.empty((nout, len(uniq)))
    hi = np.empty((nout, len(uniq)))
    for i, xi in enumerate(uniq.tolist()):
        res = fn(xi)
        for r in range(nout):
            lo[r, i], hi[r, i] = res[r]
    return lo[:, inv].reshape((nout,) + x.shape), hi[:, inv].reshape((nout,) + x.shape)


def _gelu_arb(x, nout):
    """Enclosures of GELU^{(r)}, r < nout, at the points x (arb mode)."""
    arb = _flint().arb
    orders = tuple(range(nout))

    def fn(xi):
        b = _gelu_balls(arb(xi), orders)
        return [_arb_out(b[r]) for r in orders]
    return _arb_map(x, fn, nout)


def _gelu_constants_arb():
    """As _gelu_constants, with every statement decided by Arb.

    GELU' = Phi + x phi is negative on (-inf, -sqrt2] (it decreases there and
    tends to 0 at -inf), increases on [-sqrt2, sqrt2] and is positive on
    [sqrt2, inf) (it decreases there to 1).  Its only zero x0 therefore lies in
    any interval [l, h] inside (-sqrt2, sqrt2) with GELU'(l) < 0 < GELU'(h),
    and the two signs are decided by Arb.  The critical points of GELU' are
    +-sqrt2 and those of GELU'' are 0 and +-2, exactly.  The critical values
    are enclosed by evaluating the functions on balls that contain the
    critical points.
    """
    arb = _flint().arb

    def d1(x):
        return _gelu_balls(arb(x), (1,))[1]

    l, h = -1.0, -0.5
    assert d1(l) < 0 and d1(h) > 0
    for _ in range(200):                     # bisection; the signs at l and h remain certain
        mid = 0.5 * (l + h)
        if not (l < mid < h):
            break
        d = d1(mid)
        if d < 0:
            l = mid
        elif d > 0:
            h = mid
        else:
            break
    r2l = math.nextafter(math.sqrt(2.0), 0.0)
    r2h = math.nextafter(math.sqrt(2.0), 2.0)
    assert arb(r2l) < arb(2).sqrt() < arb(r2h) and -r2l < l and h < r2l

    def over(a, b):                          # a ball containing [a, b]
        return arb(a).union(arb(b))

    return {
        0: [(l, h, _arb_out(_gelu_balls(over(l, h), (0,))[0]))],
        1: [(-r2h, -r2l, _arb_out(_gelu_balls(over(-r2h, -r2l), (1,))[1])),
            (r2l, r2h, _arb_out(_gelu_balls(over(r2l, r2h), (1,))[1]))],
        2: [(-2.0, -2.0, _arb_out(_gelu_balls(arb(-2.0), (2,))[2])),
            (0.0, 0.0, _arb_out(_gelu_balls(arb(0.0), (2,))[2])),
            (2.0, 2.0, _arb_out(_gelu_balls(arb(2.0), (2,))[2]))],
    }


_GCA = None


def gelu_all_arb(u, order):
    """Enclosures of GELU^{(r)}, r <= order, over the interval u (arb mode)."""
    global _GCA
    if _GCA is None:
        _GCA = _gelu_constants_arb()
    nout = order + 1
    a = _gelu_arb(u[0], nout)
    b = _gelu_arb(u[1], nout)
    out = []
    for r in range(nout):
        lo = np.minimum(a[0][r], b[0][r])
        hi = np.maximum(a[1][r], b[1][r])
        for (cl, ch, (vl, vh)) in _GCA[r]:
            inside = (u[0] <= ch) & (u[1] >= cl)
            lo = np.where(inside, np.minimum(lo, vl), lo)
            hi = np.where(inside, np.maximum(hi, vh), hi)
        out.append((lo, hi))
    return out


def sin_all_arb(u, order):
    """Enclosures of sin^{(r)}, r <= order, over the interval u (arb mode).

    sin^{(r)}(x) = sin(x + r pi/2).  A point of maximum c + 2 pi j, c =
    (1 - r) pi/2, lies in [u0, u1] only if some integer lies between
    (u0 - c)/(2 pi) and (u1 - c)/(2 pi); the test uses a rigorous lower bound
    of the first number and a rigorous upper bound of the second, so that it
    can err only by reporting a critical point that is not there.
    """
    arb = _flint().arb
    nout = order + 1
    pi = arb.pi()

    def val(xi):
        s, c = arb(xi).sin_cos()
        return [_arb_out(t) for t in (s, c, -s)[:nout]]

    def red_lo(xi):
        X = arb(xi)
        return [(_arb_out((X - (1 - r) * pi / 2) / (2 * pi))[0], _arb_out((X + (1 + r) * pi / 2) / (2 * pi))[0])
                for r in range(nout)]

    def red_hi(xi):
        X = arb(xi)
        return [(_arb_out((X - (1 - r) * pi / 2) / (2 * pi))[1], _arb_out((X + (1 + r) * pi / 2) / (2 * pi))[1])
                for r in range(nout)]

    a = _arb_map(u[0], val, nout)
    b = _arb_map(u[1], val, nout)
    # (max, min) reduced arguments: lower bounds at u0, upper bounds at u1
    al = _arb_map(u[0], red_lo, nout)
    bh = _arb_map(u[1], red_hi, nout)
    out = []
    for r in range(nout):
        lo = np.minimum(a[0][r], b[0][r])
        hi = np.maximum(a[1][r], b[1][r])
        has_max = np.ceil(al[0][r]) <= np.floor(bh[0][r])
        has_min = np.ceil(al[1][r]) <= np.floor(bh[1][r])
        hi = np.where(has_max, 1.0, hi)
        lo = np.where(has_min, -1.0, lo)
        out.append((np.maximum(lo, -1.0), np.minimum(hi, 1.0)))
    return out



def _gelu_constants():
    """Critical points and critical values of GELU and its derivatives.

    GELU(x) = x Phi(x) is decreasing on (-inf, x0] and increasing on
    [x0, inf); GELU' is decreasing on (-inf, -sqrt2], increasing on
    [-sqrt2, sqrt2] and decreasing on [sqrt2, inf) since
    GELU'' = phi(x)(2 - x^2); and GELU''' = phi(x)(x^3 - 4x) vanishes exactly
    at 0 and +-2.  Each critical point is enclosed in an interval of radius
    1e-12 and each critical value in an interval of doubles.  The numbers
    were computed at 40 digits and are tabulated here; the mode 'arb' does not
    use the table, but derives its own enclosures (_gelu_constants_arb).
    """
    return {
        0: [(-0.7517915246945645, -0.7517915246925645, (-0.16997120747990369, -0.16997120747990363))],
        1: [(-1.4142135623740952, -1.414213562372095, (-0.1289041451851548, -0.12890414518515475)),
            (1.414213562372095, 1.4142135623740952, (1.1289041451851545, 1.128904145185155))],
        2: [(-2.000000000001, -1.999999999999, (-0.10798193302637611, -0.10798193302637608)),
            (-1e-12, 1e-12, (0.7978845608028653, 0.7978845608028655)),
            (1.999999999999, 2.000000000001, (-0.10798193302637611, -0.10798193302637608))],
    }


_GC = None


def gelu_r(u, r):
    """Enclosure of GELU^{(r)} over the interval u, r = 0, 1, 2 (fast mode)."""
    global _GC
    if _GC is None:
        _GC = _gelu_constants()
    a = _gelu_fast(u[0], r)
    b = _gelu_fast(u[1], r)
    lo = np.minimum(a[0], b[0])
    hi = np.maximum(a[1], b[1])
    for (cl, ch, (vl, vh)) in _GC[r]:
        inside = (u[0] <= ch) & (u[1] >= cl)
        lo = np.where(inside, np.minimum(lo, vl), lo)
        hi = np.where(inside, np.maximum(hi, vh), hi)
    return lo, hi


# ---------------------------------------------------------------------------
# Sine.  The r-th derivative of sin is sin(u + r pi/2).  Over an interval the
# range is the hull of the values at the end-points, together with +1 if a
# point of maximum pi/2 - r pi/2 + 2 pi j lies in the interval and -1 if a
# point of minimum -pi/2 - r pi/2 + 2 pi j does.  Whether such a point lies in
# the interval is decided with a tolerance, on the safe side.
# ---------------------------------------------------------------------------

_TWO_PI = 2.0 * math.pi


def _sin_fast(x, r):
    x = np.asarray(x, dtype=float)
    v = (np.sin(x), np.cos(x), -np.sin(x))[r]
    pad = 1e-13 * np.abs(v) + 1e-300
    return dn(v - pad), up(v + pad)


def _contains_critical(u, c):
    """True where some c + 2 pi j, j an integer, may lie in the interval u."""
    a = (u[0] - c) / _TWO_PI
    b = (u[1] - c) / _TWO_PI
    tol = 1e-12 * (1.0 + np.maximum(np.abs(a), np.abs(b)))
    return np.ceil(a - tol) <= np.floor(b + tol)


def sin_r(u, r):
    """Enclosure of the r-th derivative of sin over the interval u, r = 0, 1, 2 (fast mode)."""
    assert np.all(mag(u) < 1e6), "arguments of sin too large for the tolerance used"
    a = _sin_fast(u[0], r)
    b = _sin_fast(u[1], r)
    lo = np.minimum(a[0], b[0])
    hi = np.maximum(a[1], b[1])
    hi = np.where(_contains_critical(u, (1 - r) * 0.5 * math.pi), 1.0, hi)
    lo = np.where(_contains_critical(u, (-1 - r) * 0.5 * math.pi), -1.0, lo)
    return np.maximum(lo, -1.0), np.minimum(hi, 1.0)


ACTIVATIONS = ("relu", "gelu", "sin")


class Activation:
    """One of the activations 'relu', 'gelu' and 'sin', with its enclosures in the mode 'fast' or 'arb'."""

    def __init__(self, name, mode="fast"):
        if name not in ACTIVATIONS:
            raise ValueError(f"activation {name!r} is not one of {ACTIVATIONS}")
        if mode not in ("fast", "arb"):
            raise ValueError(f"mode {mode!r} is not 'fast' or 'arb'")
        self.name = name
        self.mode = mode

    def iv(self, u, order):
        """Interval enclosures of act, act', act'' (as many as order + 1)."""
        if self.name == "relu":
            fs = (relu, drelu, d2relu)
            return [fs[r](u) for r in range(order + 1)]
        if self.mode == "arb":
            return sin_all_arb(u, order) if self.name == "sin" else gelu_all_arb(u, order)
        if self.name == "sin":
            return [sin_r(u, r) for r in range(order + 1)]
        return [gelu_r(u, r) for r in range(order + 1)]

    def fl(self, u):
        """Floating-point values of act and act' (for local optimization)."""
        if self.name == "relu":
            return np.maximum(u, 0.0), (u > 0).astype(float)
        if self.name == "sin":
            return np.sin(u), np.cos(u)
        Phi = ndtr(u)
        phi = np.exp(-0.5 * u * u) / _SQ2PI
        return u * Phi, Phi + u * phi
