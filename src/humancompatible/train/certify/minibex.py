"""A problem in the Minibex language of Ibex.

Only the parameters theta = (w, b, a) are variables.  ReLU is written
max(u, 0) and the sine sin(u); Ibex has no error function, so that GELU is not
available.  The data are binary floating-point numbers and are printed by
repr(), which gives decimal numerals that are read back as the same numbers.

    problem(prob)                  the constrained problem on Theta
    problem(prob, lo, hi)          the same on the box [lo, hi]
    lagrangian(prob, lam_max)      minimise g - lam . f, the multipliers lam
                                   being further variables in [0, lam_max]
                                   (to be fixed by the caller to intervals of
                                   width zero)

The variables are declared in the order of theta: w0_0, w0_1, ..., b0, ...,
a0, ...; the first index is that of the hidden unit.
"""


def num(x):
    x = float(x)
    s = repr(x)
    return s if x >= 0 else "(" + s + ")"


def names(prob):
    """The names of the variables, in the order of theta."""
    return ([f"w{i}_{j}" for i in range(prob.m) for j in range(prob.d)] + [f"b{i}" for i in range(prob.m)]
            + [f"a{i}" for i in range(prob.m)])


def output(prob, x):
    """The output of the network at the input x, as an expression."""
    if prob.act_name not in ("relu", "sin"):
        raise ValueError("Ibex has no error function: the activation " + prob.act_name + " cannot be written")
    units = []
    for i in range(prob.m):
        u = " + ".join(f"{num(x[j])}*w{i}_{j}" for j in range(prob.d)) + f" + b{i}"
        units.append(f"a{i}*max({u}, 0)" if prob.act_name == "relu" else f"a{i}*sin({u})")
    return units[0] if prob.m == 1 else "(" + " + ".join(units) + ")"


def risk(prob):
    """The objective g, as an expression."""
    terms = [f"({output(prob, prob.Z[n])} - {num(prob.y[n])})^2" for n in range(prob.N)]
    reg = " + ".join(f"{v}^2" for v in names(prob))
    return "(\n    " + "\n  + ".join(terms) + f")/{prob.N}\n  + {num(prob.mu)}*({reg})"


def difference(prob, i):
    """The difference of the outputs on the two inputs of the i-th pair, as an expression."""
    return f"({output(prob, prob.P[i])} - ({output(prob, prob.Q[i])}))"


def variables(prob, lo=None, hi=None):
    lo = prob.lo0 if lo is None else lo
    hi = prob.hi0 if hi is None else hi
    return "".join(f"  {v} in [{repr(float(l))}, {repr(float(h))}];\n" for v, l, h in zip(names(prob), lo, hi))


def problem(prob, lo=None, hi=None, constraints=True):
    """The problem, or the minimisation of g alone, on Theta or on the box [lo, hi]."""
    s = "variables\n" + variables(prob, lo, hi) + "minimize\n  " + risk(prob) + ";\n"
    if constraints:  # a file without constraints has no "end"
        s += "constraints\n" + "".join(f"  {difference(prob, i)}^2 <= {num(prob.eps2)};\n" for i in range(prob.k))
        s += "end\n"
    return s


def lagrangian(prob, lam_max=1.0):
    """g - sum_i l_i f_i with f_i = eps2 - D_i^2; variables theta, then l0, ..., l{k-1} in [0, lam_max].

    When Ibex looks for a point with a small value of the objective it moves
    the candidates into the domains declared here, so that lam_max must be at
    least as large as every multiplier that will be passed.
    """
    s = "variables\n" + variables(prob) + "".join(f"  l{i} in [0, {float(lam_max)!r}];\n" for i in range(prob.k))
    lag = "".join(f"\n  - l{i}*({num(prob.eps2)} - {difference(prob, i)}^2)" for i in range(prob.k))
    return s + "minimize\n  " + risk(prob) + lag + ";\n"
