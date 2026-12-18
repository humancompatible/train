"""The universal terms of the strict and of the weak Positivstellensatz.

For each number k of constraints there are fixed terms, in the language of ordered fields with five further
function symbols sigma, rho, xi, delta and nu, which evaluated at g, f_1, ..., f_k give the multipliers of a
certificate of positivity of g on the set where all f_i are nonnegative.  The modules
:mod:`.FixedArityFunction`, :mod:`.psatz`, :mod:`.wpsatz` and :mod:`.complexity` build these terms in SymPy
and count their lengths; :mod:`.evaluate` evaluates them at numbers, and :mod:`.length` measures the terms
built.  See the file README.md of the directory above.

SymPy is required, and mpmath for evaluation in multiple precision.  Neither is imported by
``humancompatible.train.certify`` itself.
"""
try:
    import sympy as _sympy  # noqa: F401
except ImportError as _error:  # pragma: no cover
    raise ImportError("humancompatible.train.certify.universal needs SymPy: "
                      "pip install humancompatible-train[certify]") from _error

from . import complexity, evaluate, length, psatz, wpsatz
from .FixedArityFunction import FixedArityFunction, delta, make_function, nu, rho, sigma, xi

__all__ = ["FixedArityFunction", "make_function", "sigma", "rho", "xi", "delta", "nu", "psatz", "wpsatz",
           "complexity", "evaluate", "length"]
