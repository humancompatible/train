"""The length of a term that has been built in SymPy.

The length is that of :mod:`.complexity`: the number of letters of the term as a word, where a sum of m
terms has m - 1 signs of addition, a quotient is a product with an inverse, a difference is a sum with a
negative, and a natural number m >= 2 is a sum of m ones.

SymPy rewrites expressions as it builds them: it cancels a factor against its inverse, distributes a number
over a sum, and collects equal factors into powers.  The terms returned by :mod:`.psatz` and :mod:`.wpsatz`
are therefore not letter for letter those of the definitions, although they take the same values.  Within
the context :func:`unevaluated` SymPy builds what is written, and :func:`length` then counts the term of the
definition.
"""
from sympy import Add, Integer, Mul, Pow, Rational, Symbol, evaluate
from sympy.core.function import Function


def unevaluated():
    """A context within which SymPy builds terms as they are written, without rewriting them."""
    return evaluate(False)


def _numeral(n):
    n = int(n)
    if n < 0:
        return 1 + _numeral(-n)
    return 1 if n <= 1 else 2 * n - 1


def length(term, _memo=None):
    """The length of a term as a word.

    A zero that the function ``sum`` of Python places before the first summand is not counted.  A power
    with exponent n >= 2 is counted as a product of n factors, and one with a negative exponent as the
    inverse of such a product.

    :param term: A term in the variables, the numbers and the five function symbols.
    :return: The length.
    :rtype: int
    """
    memo = {} if _memo is None else _memo
    if term in memo:
        return memo[term]
    if isinstance(term, Symbol):
        out = 1
    elif isinstance(term, Integer) or isinstance(term, int):
        out = _numeral(term)
    elif isinstance(term, Rational):
        p, q = int(term.p), int(term.q)
        out = 1 + _numeral(q) if p == 1 else _numeral(p) + 2 + _numeral(q)
    elif isinstance(term, Add):
        args = [a for a in term.args if a != 0 or not a.is_Integer]
        out = len(args) - 1 + sum(length(a, memo) for a in args)
    elif isinstance(term, Mul):
        negative = sum(1 for a in term.args if a.is_Integer and a == -1)
        args = [a for a in term.args if not (a.is_Integer and a == -1)]
        out = negative + len(args) - 1 + sum(length(a, memo) for a in args)
    elif isinstance(term, Pow):
        base, exponent = term.args
        if not exponent.is_Integer or exponent == 0:
            raise TypeError(f"the exponent {exponent} is not a nonzero integer")
        n = abs(int(exponent))
        out = n - 1 + n * length(base, memo) + (1 if exponent < 0 else 0)
    elif isinstance(term, Function):
        out = 1 + sum(length(a, memo) for a in term.args)
    else:
        raise TypeError(f"not a term: {type(term).__name__}")
    memo[term] = out
    return out


def distinct_subterms(terms):
    """The number of distinct subterms of a term or of several terms.

    This is the number of instructions of a program that computes every subterm once.  A sum or a product
    of several arguments is one subterm in the representation of SymPy.
    """
    if not isinstance(terms, (list, tuple)):
        terms = [terms]
    seen = set()
    stack = list(terms)
    while stack:
        term = stack.pop()
        if term in seen:
            continue
        seen.add(term)
        stack.extend(term.args)
    return len(seen)
