"""The universal terms of the strict Positivstellensatz.

For g and fs = (f_1, ..., f_k), the terms ``t0(g, fs)`` and ``ti(g, fs)`` satisfy
g = sigma(t_0) + sum_i sigma(t_i) f_i, with all t_i positive, wherever some f_i is negative or g is positive.
From the command line, ``python -m humancompatible.train.certify.universal.psatz k`` writes the identity
for k constraints in LaTeX to the file ``output/psatz_k``.
"""
from sympy import symbols
from .FixedArityFunction import sigma,rho,xi,delta,nu
from sys import argv

ZERO = symbols("0")

# If a function can possibly return 0
# make that 0 into a syntactic object
def syntactic(func):
    def wrapper(*args):
        res = func(*args)
        if res == 0:
            return ZERO
        else:
            return res
    return wrapper

# we implement the list of functions mentioned in the paper for strict positivstellensatz.

def epsi(x,y,z):
    return nu(x,y)/delta(z)

@syntactic
def psi(xs):
    return sum(xi(-x)*x for x in xs)

def epsii(x0, xs):
    k = len(xs)
    return [epsi(x0, -psi(xs)/k, x) for x in xs]

def si(x0, xs):
    return [rho(xi(-x)+e) for (x,e) in zip(xs, epsii(x0,xs))]

@syntactic
def h(x0, xs):
    return sum(sigma(s)*x for (x,s) in zip(xs, si(x0, xs)))

def phi1(x0,xs):
    return xi(x0+4*h(x0,xs))

def phi2(x0,xs):
    return xi(-(x0+h(x0,xs)))

def phi3(x0,xs):
    return xi(-x0*h(x0,xs))

def phi(x0,xs):
    return phi1(x0,xs)+phi2(x0,xs)+phi3(x0,xs)

def w(x0,xs):
    x0hxs = x0+h(x0,xs)
    w1 = x0*phi1(x0,xs)/x0hxs
    w2 = x0hxs*phi2(x0,xs)/h(x0,xs)
    w3 = phi3(x0,xs)
    return (w1+w2+w3)/phi(x0,xs)

def u(x0,xs):
    return x0-w(x0,xs)*h(x0,xs)

def t0(x0,xs):
    return rho(u(x0,xs))

def ti(x0,xs):
    return [rho(w(x0,xs))*s for s in si(x0,xs)]

def psatz(g, fs):
    return sigma(t0(g,fs))+sum(f*sigma(ti_) for (f,ti_) in zip(fs, ti(g,fs)))    

def variables(k):
    """The symbols g and f0, ..., f(k-1) used by :func:`formula`."""
    return symbols("g"), symbols(f"f:{k}")

def formula(k):
    """The identity of the strict Positivstellensatz for k constraints, in LaTeX."""
    from sympy import latex

    g, fs = variables(k)
    return "g="+latex(psatz(g,fs))

def write(k, directory="output"):
    """Write :func:`formula` to the file ``psatz_k`` of the directory, and return the path."""
    import os

    if not os.path.exists(directory):
        os.makedirs(directory)

    path = os.path.join(directory, f"psatz_{k}")
    with open(path,'w') as f:
        f.write(formula(k))
    return path

if __name__ == "__main__":
    write(int(argv[1]))
