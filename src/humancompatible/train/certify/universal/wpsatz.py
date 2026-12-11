"""The universal terms of the weak Positivstellensatz.

For g and fs = (f_1, ..., f_k), the terms p = ``ttilde_m1(g, fs)``, ``ttilde_0(g, fs)`` and the t_i are to
satisfy sigma(p) g = sigma(t_0) + sum_i sigma(t_i) f_i.  From the command line,
``python -m humancompatible.train.certify.universal.wpsatz k`` writes the identity for k constraints in
LaTeX to the file ``output/wpsatz_k``.
"""
from sympy import symbols
from .FixedArityFunction import sigma,rho,xi,delta,nu

from .psatz import ZERO,syntactic
from sys import argv


# we implement the list of functions mentioned in the paper for weak positivstellensatz.

@syntactic
def htilde(zs):
    return sum(sigma(xi(-z))*z for z in zs)

def phi_tilde_1(z,zs):
    return xi(z+4*htilde(zs))

def phi_tilde_2(z,zs):
    return xi(-(z+htilde(zs)))

def phi_tilde_3(z,zs):
    return xi(-z*htilde(zs))

def phi_tilde(z,zs):
    return phi_tilde_1(z,zs)+phi_tilde_2(z,zs)+phi_tilde_3(z,zs)

def qtilde(z,zs):
    h = htilde(zs)
    return phi_tilde(z,zs)*xi(z*z)*(xi(-h)+xi(z)*xi(z+h))

def omega_tilde_1(z,zs):
    return phi_tilde_3(z,zs)*qtilde(z,zs)/phi_tilde(z,zs)

def omega_tilde_2(z,zs):
    h = htilde(zs)
    return qtilde(z,zs)*phi_tilde_2(z,zs)*(z+h)/(h*phi_tilde(z,zs))

def omega_tilde_3(z,zs):
    return qtilde(z,zs)*phi_tilde_1(z,zs)*z/((z+htilde(zs))*phi_tilde(z,zs))

def omega_tilde(z,zs):
    return omega_tilde_1(z,zs)+omega_tilde_2(z,zs)+omega_tilde_3(z,zs)

def utilde(z,zs):
    return qtilde(z,zs)*z-omega_tilde(z,zs)*htilde(zs)

def psi_tilde_1(z,zs):
    return xi(utilde(z,zs))

def Psi_tilde_1(z,zs):
    return psi_tilde_1(z,zs)*rho(utilde(z,zs))

def psi_tilde_2(z,zs):
    return xi(omega_tilde(z,zs))

def Psi_tilde_2(z,zs):
    return psi_tilde_2(z,zs)*rho(omega_tilde(z,zs))

def psi_tilde_3(z,zs):
    return xi(qtilde(z,zs))

def Psi_tilde_3(z,zs):
    return psi_tilde_3(z,zs)*rho(qtilde(z,zs))

def ttilde_m1(z,zs):
    return psi_tilde_1(z,zs)*psi_tilde_2(z,zs)*Psi_tilde_3(z,zs)

def ttilde_0(z,zs):
    return Psi_tilde_1(z,zs)*psi_tilde_2(z,zs)*psi_tilde_3(z,zs)

def ttilde_is(z,zs):
    return [psi_tilde_1(z,zs)*Psi_tilde_2(z,zs)*psi_tilde_3(z,zs)*xi(-z_) for z_ in zs]

@syntactic
def ttilde_sum(z,zs):
    return sum(sigma(t)*z_ for t,z_ in zip(ttilde_is(z,zs),zs))

def sides(g, fs):
    """The two sides of the identity."""
    lhs = sigma(ttilde_m1(g,fs))*g
    rhs = sigma(ttilde_0(g,fs))+ttilde_sum(g,fs)
    return lhs, rhs

def variables(k):
    """The symbols g and f0, ..., f(k-1) used by :func:`formula`."""
    return symbols("g"), symbols(f"f:{k}")

def formula(k):
    """The identity of the weak Positivstellensatz for k constraints, in LaTeX."""
    from sympy import latex

    g, fs = variables(k)
    lhs, rhs = sides(g, fs)
    return latex(lhs)+'='+latex(rhs)

def write(k, directory="output"):
    """Write :func:`formula` to the file ``wpsatz_k`` of the directory, and return the path."""
    import os

    if not os.path.exists(directory):
        os.makedirs(directory)

    path = os.path.join(directory, f'wpsatz_{k}')
    with open(path,'w') as f:
        f.write(formula(k))
    return path

if __name__ == "__main__":
    write(int(argv[1]))
