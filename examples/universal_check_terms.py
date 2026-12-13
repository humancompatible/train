"""Exact-arithmetic checks for the paper of N. Kim, A. Gehret, S. Ma and J. Mareček,
"Axiomatic Positivstellensätze for Rings of Functions over Ordered Fields". An earlier version is
arXiv:2609.08736, under the title "Axiomatic Positivstellensätze for Function Algebras over
Ordered Fields"; the numbers of tables and statements below refer to the revised version of
December 2026.

The script uses Python's fractions module and nothing else, and checks
- the lengths of the universal terms (Table 1 and Proposition 7.1), by building the terms as trees;
- the identities of Theorems 4.1 and 4.2 at random rational points, with the interpretations of
  ReLU type over the rational numbers, together with the positivity of the terms and the
  condition on zero sets;
- the closed forms of the certificate of the rounding example (Section 6.1);
- the inequalities behind Lemma 3.6, Remark 5.7 and Propositions 9.3 and 9.4, at random rational
  points;
- the remainder of (1+4b)^s on division by 1+b, used in Proposition 9.5.

The module humancompatible.train.certify.universal builds the same terms in SymPy; this script is
a separate program and does not import it. Run it with
    python examples/universal_check_terms.py
(about ten seconds).
"""
from fractions import Fraction as Fr
import random, math, sys

# ---- terms as nested tuples -------------------------------------------------
def V(i): return ('var', i)
ZERO, ONE = ('c', 0), ('c', 1)
def neg(t): return ('neg', t)
def inv(t): return ('inv', t)
def sig(t): return ('sigma', t)
def rho(t): return ('rho', t)
def xi(t): return ('xi', t)
def dlt(t): return ('delta', t)
def add(s, t): return ('add', s, t)
def mul(s, t): return ('mul', s, t)
def nu(s, t): return ('nu', s, t)
def div(s, t): return mul(s, inv(t))
def sub(s, t): return add(s, neg(t))
def numeral(m):
    t = ONE
    for _ in range(m - 1): t = add(t, ONE)
    return t
def ssum(ts):
    t = ts[0]
    for u in ts[1:]: t = add(t, u)
    return t
def prod(*ts):
    t = ts[0]
    for u in ts[1:]: t = mul(t, u)
    return t

_lh = {}
def lh(t):
    key = id(t)
    if key in _lh: return _lh[key][0]
    if t[0] in ('var', 'c'): r = 1
    elif t[0] in ('neg', 'inv', 'sigma', 'rho', 'xi', 'delta'): r = 1 + lh(t[1])
    else: r = 1 + lh(t[1]) + lh(t[2])
    _lh[key] = (r, t)
    return r

def strict_terms(k):
    z = [V(i) for i in range(k + 1)]
    z0 = z[0]
    eps = lambda a, b, c: div(nu(a, b), dlt(c))
    psi = ssum([mul(xi(neg(z[i])), z[i]) for i in range(1, k + 1)])
    K = numeral(k)
    epsi = {i: eps(z0, div(neg(psi), K), z[i]) for i in range(1, k + 1)}
    s = {i: rho(add(xi(neg(z[i])), epsi[i])) for i in range(1, k + 1)}
    h = ssum([mul(sig(s[i]), z[i]) for i in range(1, k + 1)])
    p1 = xi(add(z0, mul(numeral(4), h)))
    p2 = xi(neg(add(z0, h)))
    p3 = xi(neg(mul(z0, h)))
    phi = ssum([p1, p2, p3])
    w = div(ssum([div(mul(z0, p1), add(z0, h)), div(mul(add(z0, h), p2), h), p3]), phi)
    u = sub(z0, mul(w, h))
    t = {0: rho(u)}
    for i in range(1, k + 1): t[i] = mul(rho(w), s[i])
    parts = dict(psi=psi, eps1=epsi[1], s1=s[1], h=h, phi1=p1, phi2=p2, phi3=p3,
                 phi=phi, w=w, u=u, t0=t[0], t1=t[1])
    rhs = add(sig(t[0]), ssum([mul(sig(t[i]), z[i]) for i in range(1, k + 1)]))
    return t, parts, rhs

def weak_terms(k):
    z = [V(i) for i in range(k + 1)]
    z0 = z[0]
    h = ssum([mul(sig(xi(neg(z[i]))), z[i]) for i in range(1, k + 1)])
    p1 = xi(add(z0, mul(numeral(4), h)))
    p2 = xi(neg(add(z0, h)))
    p3 = xi(neg(mul(z0, h)))
    phi = ssum([p1, p2, p3])
    q = prod(phi, xi(mul(z0, z0)), add(xi(neg(h)), mul(xi(z0), xi(add(z0, h)))))
    o1 = div(mul(p3, q), phi)
    o2 = div(prod(q, p2, add(z0, h)), mul(h, phi))
    o3 = div(prod(q, p1, z0), mul(add(z0, h), phi))
    om = ssum([o1, o2, o3])
    u = sub(mul(q, z0), mul(om, h))
    ps1, Ps1 = xi(u), mul(xi(u), rho(u))
    ps2, Ps2 = xi(om), mul(xi(om), rho(om))
    ps3, Ps3 = xi(q), mul(xi(q), rho(q))
    t = {-1: prod(ps1, ps2, Ps3), 0: prod(Ps1, ps2, ps3)}
    for i in range(1, k + 1): t[i] = prod(ps1, Ps2, ps3, xi(neg(z[i])))
    parts = dict(h=h, phi1=p1, phi2=p2, phi3=p3, phi=phi, q=q, om1=o1, om2=o2, om3=o3,
                 om=om, u=u, psi1=ps1, psi2=ps2, psi3=ps3, Psi1=Ps1, Psi2=Ps2, Psi3=Ps3,
                 tm1=t[-1], t0=t[0], t1=t[1])
    lhs = mul(sig(t[-1]), z0)
    rhs = add(sig(t[0]), ssum([mul(sig(t[i]), z[i]) for i in range(1, k + 1)]))
    return t, parts, lhs, rhs

# ---- lengths ------------------------------------------------------------------
table_strict = dict(psi=lambda k: 6*k-1, eps1=lambda k: 8*k+7, s1=lambda k: 8*k+12,
    h=lambda k: 8*k*k+16*k-1, phi1=lambda k: 8*k*k+16*k+10, phi2=lambda k: 8*k*k+16*k+3,
    phi3=lambda k: 8*k*k+16*k+3, phi=lambda k: 24*k*k+48*k+18, w=lambda k: 72*k*k+144*k+46,
    u=lambda k: 80*k*k+160*k+49, t0=lambda k: 80*k*k+160*k+50, t1=lambda k: 72*k*k+152*k+60)
table_weak = dict(h=lambda k: 7*k-1, phi1=lambda k: 7*k+10, phi2=lambda k: 7*k+3,
    phi3=lambda k: 7*k+3, phi=lambda k: 21*k+18, q=lambda k: 35*k+31, om1=lambda k: 63*k+55,
    om2=lambda k: 77*k+57, om3=lambda k: 70*k+66, om=lambda k: 210*k+180, u=lambda k: 252*k+215,
    psi1=lambda k: 252*k+216, psi2=lambda k: 210*k+181, psi3=lambda k: 35*k+32,
    Psi1=lambda k: 504*k+433, Psi2=lambda k: 420*k+363, Psi3=lambda k: 70*k+65,
    tm1=lambda k: 532*k+464, t0=lambda k: 749*k+648, t1=lambda k: 707*k+617)
ok = True
for k in range(1, 8):
    _, P, rhs = strict_terms(k)
    for n, f in table_strict.items():
        if lh(P[n]) != f(k): ok = False; print('strict', k, n, lh(P[n]), f(k))
    if lh(rhs) != 72*k**3+232*k**2+224*k+51: ok = False; print('strict rhs', k, lh(rhs))
    _, P, L, Rr = weak_terms(k)
    for n, f in table_weak.items():
        if lh(P[n]) != f(k): ok = False; print('weak', k, n, lh(P[n]), f(k))
    if lh(L) != 532*k+467: ok = False; print('weak lhs', k, lh(L))
    if lh(Rr) != 707*k*k+1370*k+649: ok = False; print('weak rhs', k, lh(Rr))
print('lengths agree with Table 1 and Prop. 7.1 for k=1..7:', ok)

# ---- evaluation ------------------------------------------------------------------
relu = lambda a: a if a > 0 else Fr(0)
QI = dict(sigma=relu, rho=relu, xi=lambda a: relu(a)**2, delta=lambda a: 2*relu(a)+1,
          nu=lambda a, b: max(a, b))
def ev(t, env, I=QI, memo=None):
    if memo is None: memo = {}
    key = id(t)
    if key in memo: return memo[key]
    op = t[0]
    if op == 'var': r = env[t[1]]
    elif op == 'c': r = Fr(t[1])
    elif op == 'neg': r = -ev(t[1], env, I, memo)
    elif op == 'inv':
        a = ev(t[1], env, I, memo); r = Fr(0) if a == 0 else 1 / a
    elif op in ('sigma', 'rho', 'xi', 'delta'): r = I[op](ev(t[1], env, I, memo))
    elif op == 'add': r = ev(t[1], env, I, memo) + ev(t[2], env, I, memo)
    elif op == 'mul': r = ev(t[1], env, I, memo) * ev(t[2], env, I, memo)
    elif op == 'nu': r = I['nu'](ev(t[1], env, I, memo), ev(t[2], env, I, memo))
    memo[key] = r
    return r

random.seed(1)
def rnd(): return Fr(random.randint(-30, 30), random.randint(1, 7))
bad = 0
for k in range(0, 5):
    ts, _, _ = strict_terms(k) if k > 0 else (None, None, None)
    if k == 0: continue
    tw, _, _, _ = weak_terms(k)
    for trial in range(3000):
        f = [rnd() for _ in range(k)]
        feas = all(a >= 0 for a in f)
        g = rnd()
        if trial % 3 == 0: g = Fr(0)
        env = [g] + f
        # strict: need F subset {g>0}, i.e. at a point: feasible => g>0
        if not feas or g > 0:
            memo = {}
            tv = {i: ev(ts[i], env, memo=memo) for i in ts}
            if not all(v > 0 for v in tv.values()): bad += 1; print('strict pos fail', env)
            rhs = relu(tv[0]) + sum(relu(tv[i]) * f[i-1] for i in range(1, k+1))
            if rhs != g: bad += 1; print('strict identity fail', env, rhs)
        if not feas or g >= 0:
            memo = {}
            tv = {i: ev(tw[i], env, memo=memo) for i in tw}
            if not all(v >= 0 for v in tv.values()): bad += 1; print('weak sign fail', env)
            lhs = relu(tv[-1]) * g
            rhs = relu(tv[0]) + sum(relu(tv[i]) * f[i-1] for i in range(1, k+1))
            if lhs != rhs: bad += 1; print('weak identity fail', env)
            if (tv[-1] == 0) != (g == 0): bad += 1; print('weak zero set fail', env)
print('random pointwise checks (ReLU interpretations over Q, k=1..4): failures =', bad)

# ---- rounding example -------------------------------------------------------------
def Qr(x): return Fr(math.floor(x + Fr(1, 2)))
tw, _, _, _ = weak_terms(1)
mism = 0
xs = set()
for _ in range(400):
    xs.add(Fr(random.randint(-60, 60), random.randint(1, 9)))
xs |= {Fr(1, 2), Fr(3, 2), Fr(1), Fr(0), Fr(-1, 2), Fr(5, 2), Fr(2)}
for x in sorted(xs):
    g, f = Qr(x) - 1, x - 1
    memo = {}
    p, t0, t1 = (ev(tw[i], [g, f], memo=memo) for i in (-1, 0, 1))
    if x < Fr(1, 2):
        P = (1-Qr(x))**28 * (1-x)**42 * (1-Qr(x)+(1-x)**3)**16
        T1 = (1-Qr(x))**28 * (1-x)**41 * (1-Qr(x)+(1-x)**3)**17
        T0 = (1-x)**3 * P
    elif x < Fr(3, 2):
        P = T1 = T0 = Fr(0)
    else:
        P = (Qr(x)-1)**72; T1 = Fr(0); T0 = (Qr(x)-1)*P
    if (p, t0, t1) != (P, T0, T1): mism += 1; print('rounding mismatch at', x)
print('rounding example: closed forms agree with the universal terms at', len(xs), 'points; mismatches =', mism)

# ---- inequalities of Lemma 3.6, Remark 5.7, Props. 9.3 and 9.4 -----------------------
relu = lambda a: max(a, Fr(0))
bad = 0; n_checked = 0
for _ in range(100000):
    a = Fr(random.randint(-50, 50), random.randint(1, 9))
    b = Fr(random.randint(-50, 50), random.randint(1, 9))
    if b >= 0 and a < 0: continue          # hypothesis: b >= 0 implies a >= 0
    n_checked += 1
    if a + 4*b > 0:                        # Lemma 3.6(1)
        ok = a >= 0 and a + b > 0 and a + b >= Fr(3, 4)*a and a + 4*b <= 4*(a + b)
        if not ok: bad += 1
    if a + b == 0 and a + 4*b >= 0 and not (a == 0 and b == 0): bad += 1   # Lemma 3.6(2)
    if a + b != 0:
        E1 = a*a * relu(a + 4*b) / (a + b)               # xi = ReLU (Remark 5.7, Prop. 9.4)
        E2 = a**4 * relu(a + 4*b)**2 / (a + b)           # xi = ReLU^2 (Prop. 9.3)
        if not (0 <= E1 <= 4*a*a): bad += 1
        if not (0 <= E2 <= 4*a**4*relu(a + 4*b)): bad += 1
    elif a + 4*b > 0: bad += 1
print('inequalities of Lemma 3.6, Remark 5.7, Props. 9.3, 9.4 at', n_checked, 'points: failures =', bad)

# ---- Prop. 9.5: (1+4b)^s = q(b)(1+b) + (-3)^s with q having integer coefficients -----------
def polymul(P, Q):
    R = [0]*(len(P) + len(Q) - 1)
    for i, x in enumerate(P):
        for j, y in enumerate(Q): R[i+j] += x*y
    return R
ok = True
for s_ in range(1, 9):
    P = [1]
    for _ in range(s_): P = polymul(P, [1, 4])          # coefficients of (1+4b)^s, low degree first
    # remainder on division by (1+b) is P(-1)
    ok &= sum(c*(-1)**i for i, c in enumerate(P)) == (-3)**s_
print('Prop. 9.5 remainder (1+4b)^s mod (1+b) = (-3)^s for s=1..8:', ok)
