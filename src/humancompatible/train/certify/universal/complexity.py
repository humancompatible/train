"""The lengths of the two sides of the identities of the strict and of the weak Positivstellensatz.

A term is a word over the function symbols and the variables, and its length is the number of its letters:
a variable, 0 and 1 have length 1; a unary symbol (the negative, the inverse, sigma, rho, xi, delta) adds 1
to the length of its argument; a binary symbol (the sum, the product, nu) adds 1 to the sum of the lengths
of its arguments.  A quotient s/t is the product of s with the inverse of t, a difference s - t is the sum
of s with the negative of t, and a natural number m >= 2 is the sum of m ones, of length 2m - 1.
"""
from sympy import symbols,simplify,latex
# In this python script we produce the explicit count formulas for the length function of strict and weak positivstellensatz


def strict_lengths(k=None):
    """The lengths of the terms of the strict construction, by name, as expressions in k."""
    if k is None:
        k = symbols("k")
    psi = 4*k-1+2*k
    epsi_i = 2*k+6+1+psi+1
    si = 4+1+epsi_i
    h = 3*k-1+k*(si+1)
    phi1 = 10+1+h
    phi2 = 3+1+h
    phi3 = 3+1+h
    phi = 2+phi1+phi2+phi3
    w = 12+3+phi1+phi2+phi3+phi+3*h
    u = 3+1+w+h
    t0 = 1+u
    ti = 2+w+si

    final_count = 3*k+1+t0+k*(ti+1)
    return dict(psi=psi, epsi_i=epsi_i, si=si, h=h, phi1=phi1, phi2=phi2, phi3=phi3, phi=phi, w=w, u=u,
                t0=t0, ti=ti, rhs=final_count)

def weak_lengths(k=None):
    """The lengths of the terms of the weak construction, by name, as expressions in k."""
    if k is None:
        k = symbols("k")
    h = 5*k-1+2*k
    phi1 = 10+1+h
    phi2 = 3+1+h
    phi3 = 3+1+h
    phi = 2+phi1 + phi2 + phi3
    q = 11+4+phi+2*h
    omega1 = 3+phi3+q+phi
    omega2 = 6+1+phi2+q+2*h+phi
    omega3 = 6+2+phi1+q+h+phi
    omega = 2+omega1+omega2+omega3
    u = 4+q+1+omega+h
    psi1 = 1+u
    Psi1 = 3+2*u
    psi2 = 1+omega
    Psi2 = 3+2*omega
    psi3 = 1+q
    Psi3 = 3+2*q
    t_m1 = 2+psi1+psi2+Psi3
    t_0 = 2+Psi1+psi2+psi3
    ti = 5+1+psi1+Psi2+psi3

    lhs = 2+t_m1+1
    rhs = 3*k+1+t_0+k*(ti+1)
    return dict(h=h, phi1=phi1, phi2=phi2, phi3=phi3, phi=phi, q=q, omega1=omega1, omega2=omega2,
                omega3=omega3, omega=omega, u=u, psi1=psi1, Psi1=Psi1, psi2=psi2, Psi2=Psi2, psi3=psi3,
                Psi3=Psi3, t_m1=t_m1, t_0=t_0, ti=ti, lhs=lhs, rhs=rhs)

def spsatz(show=True):
    """The length of the right-hand side of the strict identity, a polynomial in k."""
    final_count = simplify(strict_lengths()["rhs"])

    if show:
        print(f"complex count of the strict psatz : {latex(final_count)}")
    return final_count

def wpsatz(show=True):
    """The lengths of the two sides of the weak identity, polynomials in k."""
    lengths = weak_lengths()
    lhs = simplify(lengths["lhs"])
    rhs = simplify(lengths["rhs"])

    if show:
        print(f"complexity count of the weak psatz : lhs = {latex(lhs)}, rhs = {latex(rhs)}")
    return lhs, rhs

if __name__ == '__main__':
    spsatz()
    wpsatz()
