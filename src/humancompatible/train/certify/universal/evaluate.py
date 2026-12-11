"""Numerical evaluation of terms in the five auxiliary function symbols.

The inverse is total, with the inverse of 0 equal to 0, as in the paper.  For this reason a term is
evaluated by a walk over its tree and not by ``sympy.lambdify``.  Two interpretations of the symbols are
provided (:data:`FUNCTIONS`), and three arithmetics: floating point (NumPy), multiple precision (mpmath)
and, for the interpretation of ReLU type, which needs no square roots, exact rational arithmetic.

In floating point the values of the weak terms underflow, since they contain high powers of small numbers;
multiple precision is then needed.
"""
from fractions import Fraction
from functools import lru_cache, reduce

import numpy as np
from sympy import Add, Integer, Mul, Pow, Rational, Symbol

from .FixedArityFunction import FixedArityFunction

#: The interpretations provided.  ``'main'`` is the main example of the paper, over the real numbers;
#: ``'relu'`` is the interpretation of ReLU type, which makes sense over the rational numbers.
FUNCTIONS = {
    "main": dict(sigma="x^2", rho="sqrt|x|", xi="ReLU(x)^2", delta="2 sqrt(1 + x^2)", nu="sqrt(x^2 + y^2) + x"),
    "relu": dict(sigma="ReLU(x)", rho="ReLU(x)", xi="ReLU(x)^2", delta="2 ReLU(x) + 1", nu="max(x, y)"),
}

_NAMES = {r"\sigma": "sigma", r"\rho": "rho", r"\xi": "xi", r"\delta": "delta", r"\nu": "nu"}


class _Float:
    """Double precision; the values are arrays of NumPy."""

    def array(self, x):
        return np.asarray(x, dtype=float)

    def number(self, p, q=1):
        return float(p) / float(q)

    def inv(self, x):
        x = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x == 0, 0.0, 1.0 / np.where(x == 0, 1.0, x))

    def sqrt(self, x):
        return np.sqrt(x)

    def abs(self, x):
        return np.abs(x)

    def relu(self, x):
        return np.maximum(x, 0.0)

    def max(self, x, y):
        return np.maximum(x, y)


class _Object:
    """Numbers of Python (of mpmath, or fractions); the values are such numbers or arrays of them."""

    def __init__(self, convert, sqrt=None):
        self._convert = convert
        self._zero = convert(0)
        self._to = np.frompyfunc(convert, 1, 1)
        self.inv = np.frompyfunc(lambda a: self._zero if a == 0 else 1 / a, 1, 1)
        self.abs = np.frompyfunc(abs, 1, 1)
        self.relu = np.frompyfunc(lambda a: a if a > 0 else self._zero, 1, 1)
        self.max = np.frompyfunc(lambda a, b: a if a >= b else b, 2, 1)
        self._sqrt = None if sqrt is None else np.frompyfunc(sqrt, 1, 1)

    def array(self, x):
        return self._to(np.asarray(x, dtype=object))

    def number(self, p, q=1):
        return self._convert(p) / self._convert(q)

    def sqrt(self, x):
        if self._sqrt is None:
            raise ValueError("rational arithmetic has no square roots: use the functions 'relu' or the "
                             "arithmetic 'mpmath'")
        return self._sqrt(x)


def _arithmetic(arithmetic, digits):
    if arithmetic == "float":
        return _Float()
    if arithmetic == "fraction":
        return _Object(Fraction)
    if arithmetic == "mpmath":
        import mpmath
        ctx = mpmath.MPContext()
        ctx.dps = int(digits)

        def convert(x):
            if isinstance(x, Fraction):
                return ctx.mpf(x.numerator) / x.denominator
            if isinstance(x, (np.floating, np.integer)):
                x = x.item()
            return ctx.mpf(x)
        return _Object(convert, ctx.sqrt)
    raise ValueError("arithmetic must be 'float', 'mpmath' or 'fraction'")


def _functions(name, a):
    if isinstance(name, dict):
        missing = set(_NAMES.values()) - set(name)
        if missing:
            raise ValueError(f"no interpretation of {sorted(missing)}")
        return name
    if name == "main":
        return dict(sigma=lambda x: x * x,
                    rho=lambda x: a.sqrt(a.abs(x)),
                    xi=lambda x: a.relu(x) ** 2,
                    delta=lambda x: 2 * a.sqrt(1 + x * x),
                    nu=lambda x, y: a.sqrt(x * x + y * y) + x)
    if name == "relu":
        return dict(sigma=a.relu,
                    rho=a.relu,
                    xi=lambda x: a.relu(x) ** 2,
                    delta=lambda x: 2 * a.relu(x) + 1,
                    nu=a.max)
    raise ValueError("functions must be 'main', 'relu' or a dictionary of the five functions")


def interpretation(functions="main", arithmetic="float", digits=50):
    """The five auxiliary functions of an interpretation, as functions of numbers or of arrays.

    :param functions: ``'main'`` or ``'relu'`` (see :data:`FUNCTIONS`).
    :param arithmetic: ``'float'``, ``'mpmath'`` or ``'fraction'``.
    :param digits: Number of decimal digits of the arithmetic ``'mpmath'``.
    :return: A dictionary with the entries ``sigma``, ``rho``, ``xi``, ``delta`` and ``nu``.
    :rtype: dict
    """
    a = _arithmetic(arithmetic, digits)
    fns = _functions(functions, a)
    return {name: (lambda f: lambda *args: f(*[a.array(x) for x in args]))(f) for name, f in fns.items()}


def evaluate(terms, values, functions="main", arithmetic="float", digits=50):
    """Evaluate a term, or several terms, at numbers.

    Sums, products, negatives and integer powers are those of the field; a negative power is a power of the
    inverse, and the inverse of 0 is 0.  The symbol with the name ``0``, by which :mod:`.psatz` writes an
    empty sum, has the value 0.  Subterms that occur several times are evaluated once.

    :param terms: A term of SymPy, or a list or tuple of terms.
    :param values: The values of the variables: a dictionary from symbols (or their names) to numbers or to
        arrays of one shape.
    :type values: dict
    :param functions: The interpretation of the five symbols: ``'main'``, ``'relu'``, or a dictionary of
        five functions with the entries ``sigma``, ``rho``, ``xi``, ``delta`` and ``nu``.
    :param arithmetic: ``'float'`` (double precision), ``'mpmath'`` (multiple precision; the results are
        numbers of mpmath) or ``'fraction'`` (exact; only for functions without square roots).
    :type arithmetic: str
    :param digits: Number of decimal digits of the arithmetic ``'mpmath'``.
    :type digits: int
    :return: The value of the term, or the list of the values of the terms; arrays if the values of the
        variables are arrays.
    """
    a = _arithmetic(arithmetic, digits)
    fns = _functions(functions, a)
    env = {str(key): a.array(value) for key, value in values.items()}
    memo = {}

    def walk(term):
        if term in memo:
            return memo[term]
        if isinstance(term, Symbol):
            if term.name in env:
                out = env[term.name]
            elif term.name == "0":
                out = a.number(0)
            else:
                raise KeyError(f"no value was given for the variable {term.name}")
        elif isinstance(term, Rational):
            out = a.number(int(term.p), int(term.q))
        elif isinstance(term, Add):
            out = reduce(lambda x, y: x + y, [walk(t) for t in term.args])
        elif isinstance(term, Mul):
            out = reduce(lambda x, y: x * y, [walk(t) for t in term.args])
        elif isinstance(term, Pow):
            base, exponent = term.args
            if not isinstance(exponent, Integer) or exponent == 0:
                raise TypeError(f"the exponent {exponent} is not a nonzero integer")
            out = walk(base)
            if exponent < 0:
                out = a.inv(out)
            n = abs(int(exponent))
            if n > 1:
                out = out ** n
        elif isinstance(term, FixedArityFunction):
            out = fns[_NAMES[term.func.name]](*[walk(t) for t in term.args])
        else:
            raise TypeError(f"not a term in the five function symbols: {type(term).__name__}")
        memo[term] = out
        return out

    def finish(x):
        return np.asarray(x, dtype=float if arithmetic == "float" else object)[()]

    if isinstance(terms, (list, tuple)):
        return [finish(walk(t)) for t in terms]
    return finish(walk(terms))


@lru_cache(maxsize=None)
def _strict_terms(k):
    from . import psatz
    g, fs = psatz.variables(k)
    return g, fs, psatz.t0(g, fs), tuple(psatz.ti(g, fs))


@lru_cache(maxsize=None)
def _weak_terms(k):
    from . import wpsatz
    g, fs = wpsatz.variables(k)
    return g, fs, wpsatz.ttilde_m1(g, fs), wpsatz.ttilde_0(g, fs), tuple(wpsatz.ttilde_is(g, fs))


def strict(z0, zs, functions="main", arithmetic="float", digits=50):
    """The strict universal terms at given values, with the residual of the identity.

    :param z0: The values of g (for a bound beta on a minimum: of g - beta), a number or an array.
    :param zs: The values of f_1, ..., f_k, a sequence of k numbers or of k arrays of the shape of ``z0``.
    :return: ``(t0, ts, residual)``, where ``ts`` is the list of t_1, ..., t_k and the residual is
        sigma(t_0) + sum_i sigma(t_i) f_i - g.
    """
    zs = list(zs)
    g, fs, t0, ts = _strict_terms(len(zs))
    values = {g: z0, **dict(zip(fs, zs))}
    out = evaluate([t0, *ts], values, functions, arithmetic, digits)
    sigma = interpretation(functions, arithmetic, digits)["sigma"]
    z = evaluate([g, *fs], values, functions, arithmetic, digits)
    residual = sigma(out[0]) - z[0]
    for t, f in zip(out[1:], z[1:]):
        residual = residual + sigma(t) * f
    return out[0], out[1:], residual


def weak(z0, zs, functions="main", arithmetic="mpmath", digits=50):
    """The weak universal terms at given values, with the residual of the identity.

    :param z0: The values of g (for a level U: of g - U), a number or an array.
    :param zs: The values of f_1, ..., f_k, a sequence of k numbers or of k arrays of the shape of ``z0``.
    :return: ``(p, t0, ts, residual)``, where the residual is
        sigma(t_0) + sum_i sigma(t_i) f_i - sigma(p) g.
    """
    zs = list(zs)
    g, fs, p, t0, ts = _weak_terms(len(zs))
    values = {g: z0, **dict(zip(fs, zs))}
    out = evaluate([p, t0, *ts], values, functions, arithmetic, digits)
    sigma = interpretation(functions, arithmetic, digits)["sigma"]
    z = evaluate([g, *fs], values, functions, arithmetic, digits)
    residual = sigma(out[1]) - sigma(out[0]) * z[0]
    for t, f in zip(out[2:], z[1:]):
        residual = residual + sigma(t) * f
    return out[0], out[1], out[2:], residual
