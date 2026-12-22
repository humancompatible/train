"""Training of a network with one hidden layer under pairwise constraints.

The network is

    N_theta(z) = sum_j a_j act(w_j . z + b_j),   theta = (w, b, a) in R^p,

with m hidden units, p = m (d + 2), and act = ReLU, GELU or sin.  Given
inputs z_1, ..., z_N with labels y_n, and k pairs (z_i^+, z_i^-) of inputs
that the network should treat alike, the problem is

    minimize   g(theta) = (1/N) sum_n (N_theta(z_n) - y_n)^2 + mu |theta|^2
    subject to f_i(theta) = eps2 - (N_theta(z_i^+) - N_theta(z_i^-))^2 >= 0,   i = 1, ..., k,
               theta in Theta = [lo, hi],

a box in R^p.  The order of the coordinates of theta is: the m x d matrix
of the weights w, row by row; the m biases b; the m outer weights a.

The data and the constants are taken as the binary floating-point numbers
that are passed, each of which is a dyadic rational, so that the problem
certified is exactly the problem stored.  The factor 1/N is exact when N is
a power of two and is otherwise enclosed in an interval.

The class provides interval enclosures, over a batch of boxes, of g and the
f_i together with their gradients and (where they exist) Hessians, and
floating-point evaluations for local optimisation.  For use with PyTorch it
provides the objective and the constraints as differentiable tensors, the
constraints in the convention c_i(theta) = -f_i(theta) <= 0 of the dual
optimisers of this package, for which the Lagrangian is g + lambda . c.
"""
import copy

import numpy as np

from . import interval as ia


def _outer(G):
    """Interval enclosure of G G^T for an interval vector G (last axis)."""
    a = (G[0][..., :, None], G[1][..., :, None])
    b = (G[0][..., None, :], G[1][..., None, :])
    lo, hi = ia.mul(a, b)
    s = ia.sqr(G)
    i = np.arange(G[0].shape[-1])
    lo[..., i, i] = s[0]
    hi[..., i, i] = s[1]
    return lo, hi


def delta2(delta):
    """Enclosure of delta_j delta_l for an interval vector delta (squares on the diagonal)."""
    a = (delta[0][:, :, None], delta[1][:, :, None])
    b = (delta[0][:, None, :], delta[1][:, None, :])
    lo, hi = ia.mul(a, b)
    s = ia.sqr(delta)
    i = np.arange(delta[0].shape[1])
    lo[:, i, i] = s[0]
    hi[:, i, i] = s[1]
    return lo, hi


def _array(x, shape, name):
    if hasattr(x, "detach"):          # a tensor of PyTorch
        x = x.detach().cpu().numpy()
    a = np.array(x, dtype=float)
    try:
        a = a.reshape(shape)
    except ValueError:
        raise ValueError(f"{name} has shape {np.shape(x)}, which does not fit {shape}") from None
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} has entries that are not finite")
    return a


class ShallowProblem:
    """Training of a network with one hidden layer under pairwise constraints.

    :param Z: Inputs, an array or tensor of shape (N, d).
    :param y: Labels, of shape (N,).
    :param P: The first inputs of the k pairs, of shape (k, d).
    :param Q: The second inputs of the k pairs, of shape (k, d).
    :param m: Number of hidden units.
    :type m: int
    :param act: Activation: ``'relu'``, ``'gelu'`` or ``'sin'``.
    :type act: str
    :param eps2: The square of the largest difference allowed between the outputs on the two inputs of a pair.
    :type eps2: float
    :param mu: Coefficient of the squared Euclidean norm of the parameters in the objective.
    :type mu: float
    :param R: The parameters are confined to the box [-R, R]^p, unless ``lo`` and ``hi`` are given.
    :type R: float
    :param lo: Lower corner of the box of parameters, of shape (p,).
    :param hi: Upper corner of the box of parameters, of shape (p,).
    :param mode: ``'fast'`` or ``'arb'``: how GELU and the sine are enclosed (see :mod:`.interval`).
    :type mode: str
    """

    def __init__(self, Z, y, P, Q, m=1, act="relu", eps2=1.0 / 64, mu=1.0 / 128, R=2.0,
                 lo=None, hi=None, mode="fast"):
        y = _array(y, (-1,), "y")
        N = len(y)
        if N < 1:
            raise ValueError("there are no samples")
        Z = _array(Z, (N, -1), "Z")
        d = Z.shape[1]
        P = _array(P, (-1, d), "P")
        k = P.shape[0]
        Q = _array(Q, (k, d), "Q")
        if k < 1:
            raise ValueError("there are no pairs: at least one constraint is required")
        if m < 1 or d < 1:
            raise ValueError("m and d must be positive")
        self.d, self.m, self.N, self.k = int(d), int(m), int(N), int(k)
        self.p = self.m * (self.d + 2)
        self.eps2, self.mu, self.R = float(eps2), float(mu), float(R)
        if not (self.eps2 >= 0 and self.mu >= 0 and np.isfinite(self.eps2) and np.isfinite(self.mu)):
            raise ValueError("eps2 and mu must be nonnegative")
        self.Z, self.y, self.P, self.Q = Z, y, P, Q
        self.act_name = act
        self.act = ia.Activation(act, mode)
        if (lo is None) != (hi is None):
            raise ValueError("lo and hi must be given together")
        if lo is None:
            self.lo0 = np.full(self.p, -self.R)
            self.hi0 = np.full(self.p, self.R)
        else:
            self.lo0 = _array(lo, (self.p,), "lo")
            self.hi0 = _array(hi, (self.p,), "hi")
            self.R = float(max(np.abs(self.lo0).max(), np.abs(self.hi0).max()))
        if not np.all(self.lo0 < self.hi0):
            raise ValueError("the box of parameters must have a nonempty interior")
        self.c = 1.0 / self.N                       # correctly rounded; exact when N is a power of two
        exact = self.N & (self.N - 1) == 0
        self._c = (np.asarray(self.c if exact else ia.dn(self.c)), np.asarray(self.c if exact else ia.up(self.c)))
        self._tensors = {}
        self._prep()

    # ------------------------------------------------------------------
    # construction and storage
    # ------------------------------------------------------------------
    @classmethod
    def synthetic(cls, d=1, N=32, k=4, act="relu", eps2=1.0 / 64, mu=1.0 / 128, R=2.0, seed=0, m=1, mode="fast"):
        """A random instance.

        Draws N inputs uniformly from [-1, 1]^d, labels y_n = ReLU(w* . z_n + 1/8) + noise from a teacher
        whose first weight is large, and k pairs that differ only in the sign of the first coordinate, which
        plays the part of a protected attribute.  The data are rounded to multiples of 2^-20.
        """
        rng = np.random.default_rng(1000 * d + seed)
        Z = rng.uniform(-1.0, 1.0, size=(N, d))
        wstar = np.concatenate([[1.5], rng.normal(size=d - 1) / np.sqrt(max(d - 1, 1))])
        y = np.maximum(Z @ wstar + 0.125, 0.0) + 0.05 * rng.normal(size=N)
        P = rng.uniform(-1.0, 1.0, size=(k, d))
        P[:, 0] = np.abs(P[:, 0])
        q = 2.0 ** 20
        Z = np.round(Z * q) / q
        y = np.round(y * q) / q
        P = np.round(P * q) / q
        Q = -0.0 + P * np.where(np.arange(d) == 0, -1.0, 1.0)
        return cls(Z, y, P, Q, m=m, act=act, eps2=eps2, mu=mu, R=R, mode=mode)

    def spec(self):
        """The problem as a dictionary that can be written as JSON; :meth:`from_spec` inverts it."""
        data = dict(Z=self.Z.tolist(), y=self.y.tolist(), P=self.P.tolist(), Q=self.Q.tolist(),
                    lo=self.lo0.tolist(), hi=self.hi0.tolist())
        return dict(kind="shallow", d=self.d, m=self.m, N=self.N, k=self.k, act=self.act_name, eps2=self.eps2,
                    mu=self.mu, R=self.R, seed=0, data=data)

    @classmethod
    def from_spec(cls, spec, mode="fast"):
        """The problem described by a dictionary made by :meth:`spec`.

        A specification without data, which names a random instance by its dimensions and its seed, is
        also accepted; it is then generated by :meth:`synthetic`.
        """
        data = spec.get("data")
        common = dict(m=spec.get("m", 1), act=spec["act"], eps2=spec["eps2"], mu=spec["mu"], R=spec.get("R", 2.0),
                      mode=mode)
        if data is None:
            return cls.synthetic(d=spec["d"], N=spec["N"], k=spec["k"], seed=spec["seed"], **common)
        d = spec["d"]
        return cls(np.array(data["Z"], dtype=float).reshape(-1, d), data["y"],
                   np.array(data["P"], dtype=float).reshape(-1, d), np.array(data["Q"], dtype=float).reshape(-1, d),
                   lo=data.get("lo"), hi=data.get("hi"), **common)

    def with_mode(self, mode):
        """The same problem with GELU and the sine enclosed in another mode."""
        if mode == self.act.mode:
            return self
        other = copy.copy(self)
        other.act = ia.Activation(self.act_name, mode)
        return other

    def _prep(self):
        # V_n = (z_n, 1) and enclosures of V_n V_n^T, for the three point sets
        self._VV = {}
        for name, X in (("Z", self.Z), ("P", self.P), ("Q", self.Q)):
            V = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
            Vp = ia.point(V)
            VV = ia.mul((Vp[0][:, :, None], Vp[1][:, :, None]), (Vp[0][:, None, :], Vp[1][:, None, :]))
            self._VV[name] = (V, VV)

    def _mean(self, s, factor=1.0):
        """Enclosure of factor * s / N for an interval s; factor is a power of two."""
        return ia.mul((factor * self._c[0], factor * self._c[1]), s)

    # ------------------------------------------------------------------
    # interval enclosures
    # ------------------------------------------------------------------
    def out_iv(self, lo, hi, name, order):
        """Enclosures of N_theta(x) and its derivatives over boxes [lo, hi].

        lo, hi have shape (B, p); returns arrays of shape (B, n), (B, n, p) and
        (B, n, p, p) for the n points of the set `name` ('Z', 'P' or 'Q').
        """
        X = {"Z": self.Z, "P": self.P, "Q": self.Q}[name]
        V, VV = self._VV[name]
        B = lo.shape[0]
        m, d, p = self.m, self.d, self.p
        n = X.shape[0]
        W = (lo[:, :m * d].reshape(B, 1, m, d), hi[:, :m * d].reshape(B, 1, m, d))
        bb = (lo[:, m * d:m * d + m].reshape(B, 1, m), hi[:, m * d:m * d + m].reshape(B, 1, m))
        A = (lo[:, m * d + m:].reshape(B, 1, m), hi[:, m * d + m:].reshape(B, 1, m))
        U = ia.add(ia.isum(ia.scale(X[None, :, None, :], W), axis=3), bb)  # (B, n, m)
        acts = self.act.iv(U, order)
        H0 = acts[0]
        O = ia.isum(ia.mul(A, H0), axis=2)
        if order == 0:
            return (O,)
        H1 = acts[1]
        q = ia.mul(A, H1)
        gW = ia.scale(X[None, :, None, :], (q[0][..., None], q[1][..., None]))
        G = (np.concatenate([gW[0].reshape(B, n, m * d), q[0], H0[0]], axis=2),
             np.concatenate([gW[1].reshape(B, n, m * d), q[1], H0[1]], axis=2))
        if order == 1:
            return O, G
        r = ia.mul(A, acts[2])
        Hlo = np.zeros((B, n, p, p))
        Hhi = np.zeros((B, n, p, p))
        for j in range(m):
            idx = np.array(list(range(j * d, (j + 1) * d)) + [m * d + j])
            aj = m * d + m + j
            blk = ia.mul((r[0][:, :, j, None, None], r[1][:, :, j, None, None]), (VV[0][None], VV[1][None]))
            Hlo[:, :, idx[:, None], idx[None, :]] = blk[0]
            Hhi[:, :, idx[:, None], idx[None, :]] = blk[1]
            cr = ia.scale(V[None], (H1[0][:, :, j, None], H1[1][:, :, j, None]))
            Hlo[:, :, idx, aj] = cr[0]
            Hhi[:, :, idx, aj] = cr[1]
            Hlo[:, :, aj, idx] = cr[0]
            Hhi[:, :, aj, idx] = cr[1]
        return O, G, (Hlo, Hhi)

    def loss_iv(self, lo, hi, order):
        """Enclosures of g and, as far as `order`, of its gradient and Hessian over boxes [lo, hi]."""
        res = self.out_iv(lo, hi, "Z", order)
        E = ia.sub(res[0], ia.point(self.y[None, :]))
        th = (lo, hi)
        val = ia.add(self._mean(ia.isum(ia.sqr(E), 1)), ia.scale(self.mu, ia.isum(ia.sqr(th), 1)))
        out = [val]
        if order >= 1:
            G = res[1]
            gr = ia.isum(ia.mul((E[0][..., None], E[1][..., None]), G), 1)
            gr = ia.add(self._mean(gr, 2.0), ia.scale(2 * self.mu, th))
            out.append(gr)
        if order >= 2:
            Hs = res[2]
            t = ia.add(_outer(G), ia.mul((E[0][..., None, None], E[1][..., None, None]), Hs))
            H = self._mean(ia.isum(t, 1), 2.0)
            i = np.arange(self.p)
            H[0][:, i, i] = ia.dn(H[0][:, i, i] + 2 * self.mu)
            H[1][:, i, i] = ia.up(H[1][:, i, i] + 2 * self.mu)
            out.append(H)
        return out

    def cons_iv(self, lo, hi, order):
        """Enclosures of the f_i and, as far as `order`, of their gradients and Hessians over boxes [lo, hi]."""
        rp = self.out_iv(lo, hi, "P", order)
        rq = self.out_iv(lo, hi, "Q", order)
        D = ia.sub(rp[0], rq[0])
        val = ia.sub(ia.const(self.eps2, D[0].shape), ia.sqr(D))
        out = [val]
        if order >= 1:
            DG = ia.sub(rp[1], rq[1])
            out.append(ia.scale(-2.0, ia.mul((D[0][..., None], D[1][..., None]), DG)))
        if order >= 2:
            DH = ia.sub(rp[2], rq[2])
            t = ia.add(_outer(DG), ia.mul((D[0][..., None, None], D[1][..., None, None]), DH))
            out.append(ia.scale(-2.0, t))
        return out

    def enclose(self, lo, hi):
        """Enclosures over a batch of boxes, with composite forms.

        Each output o_n and each difference D_i = N(z_i^+) - N(z_i^-) is
        enclosed by the intersection of its natural, mean-value and (where it
        is twice differentiable on the box) Taylor forms about the centre c,
        before the squares are taken; the enclosures of g, f and of their
        derivatives over the box are then formed from these.  Returns the
        values and gradients at c (thin enclosures) and the values,
        gradients and Hessians over the box.
        """
        c = 0.5 * (lo + hi)
        delta = (ia.dn(lo - c), ia.up(hi - c))
        dd = delta2(delta)
        th = (lo, hi)
        thin = {nm: self.out_iv(c, c, nm, 1) for nm in ("Z", "P", "Q")}
        box = {nm: self.out_iv(lo, hi, nm, 2) for nm in ("Z", "P", "Q")}
        d3 = (delta[0][:, None, :], delta[1][:, None, :])
        dd4 = (dd[0][:, None], dd[1][:, None])

        def tighten(Oc, Gc, Ob, Gb, Hb):
            mv = ia.add(Oc, ia.isum(ia.mul(Gb, d3), 2))
            ta = ia.add(ia.add(Oc, ia.isum(ia.mul(Gc, d3), 2)),
                        ia.scale(0.5, ia.isum(ia.isum(ia.mul(Hb, dd4), 3), 2)))
            ok = ~(np.isnan(ta[0]) | np.isnan(ta[1]))
            lo_ = np.maximum(Ob[0], mv[0])
            hi_ = np.minimum(Ob[1], mv[1])
            lo_ = np.where(ok, np.maximum(lo_, np.where(ok, ta[0], -np.inf)), lo_)
            hi_ = np.where(ok, np.minimum(hi_, np.where(ok, ta[1], np.inf)), hi_)
            return lo_, hi_

        out = {"c": c, "delta": delta, "dd": dd}
        # objective
        Oc, Gc = thin["Z"]
        Ob, Gb, Hb = box["Z"]
        O = tighten(Oc, Gc, Ob, Gb, Hb)
        y = ia.point(self.y[None, :])
        Ec = ia.sub(Oc, y)
        E = ia.sub(O, y)
        ct = (c, c)
        out["gc"] = ia.add(self._mean(ia.isum(ia.sqr(Ec), 1)), ia.scale(self.mu, ia.isum(ia.sqr(ct), 1)))
        out["gcg"] = ia.add(self._mean(ia.isum(ia.mul((Ec[0][..., None], Ec[1][..., None]), Gc), 1), 2.0),
                            ia.scale(2 * self.mu, ct))
        out["gB"] = ia.add(self._mean(ia.isum(ia.sqr(E), 1)), ia.scale(self.mu, ia.isum(ia.sqr(th), 1)))
        out["gBg"] = ia.add(self._mean(ia.isum(ia.mul((E[0][..., None], E[1][..., None]), Gb), 1), 2.0),
                            ia.scale(2 * self.mu, th))
        t = ia.add(_outer(Gb), ia.mul((E[0][..., None, None], E[1][..., None, None]), Hb))
        H = self._mean(ia.isum(t, 1), 2.0)
        i = np.arange(self.p)
        H[0][:, i, i] = ia.dn(H[0][:, i, i] + 2 * self.mu)
        H[1][:, i, i] = ia.up(H[1][:, i, i] + 2 * self.mu)
        out["gBH"] = H
        # constraints
        Dc = ia.sub(thin["P"][0], thin["Q"][0])
        DGc = ia.sub(thin["P"][1], thin["Q"][1])
        Db = ia.sub(box["P"][0], box["Q"][0])
        DGb = ia.sub(box["P"][1], box["Q"][1])
        DHb = ia.sub(box["P"][2], box["Q"][2])
        D = tighten(Dc, DGc, Db, DGb, DHb)
        e2 = ia.const(self.eps2, Dc[0].shape)
        out["D"] = D
        out["fc"] = ia.sub(e2, ia.sqr(Dc))
        out["fcg"] = ia.scale(-2.0, ia.mul((Dc[0][..., None], Dc[1][..., None]), DGc))
        out["fB"] = ia.sub(e2, ia.sqr(D))
        out["fBg"] = ia.scale(-2.0, ia.mul((D[0][..., None], D[1][..., None]), DGb))
        t = ia.add(_outer(DGb), ia.mul((D[0][..., None, None], D[1][..., None, None]), DHb))
        out["fBH"] = ia.scale(-2.0, t)
        out["smooth"] = ~(np.isnan(out["gBH"][0]).any(axis=(1, 2)) | np.isnan(out["fBH"][0]).any(axis=(1, 2, 3)))
        return out

    # ------------------------------------------------------------------
    # floating point (for local optimisation only; never used in bounds)
    # ------------------------------------------------------------------
    def _fl_out(self, th, X):
        m, d = self.m, self.d
        W = th[:m * d].reshape(m, d)
        b = th[m * d:m * d + m]
        a = th[m * d + m:]
        U = X @ W.T + b
        h, h1 = self.act.fl(U)
        o = h @ a
        q = a * h1
        G = np.concatenate([(q[:, :, None] * X[:, None, :]).reshape(len(X), m * d), q, h], axis=1)
        return o, G

    def fl_out(self, th, X):
        """Floating-point outputs of the network with parameters th at the rows of X."""
        return self._fl_out(np.asarray(th, dtype=float), np.asarray(X, dtype=float))[0]

    def fl_loss(self, th):
        """Floating-point value and gradient of g at th."""
        o, G = self._fl_out(th, self.Z)
        e = o - self.y
        return self.c * e @ e + self.mu * th @ th, 2 * self.c * G.T @ e + 2 * self.mu * th

    def fl_cons(self, th):
        """Floating-point values and Jacobian of the f_i at th."""
        op, Gp = self._fl_out(th, self.P)
        oq, Gq = self._fl_out(th, self.Q)
        D = op - oq
        return self.eps2 - D * D, -2 * D[:, None] * (Gp - Gq)

    # ------------------------------------------------------------------
    # PyTorch: the same objective and constraints as differentiable tensors
    # ------------------------------------------------------------------
    def _data(self, like):
        import torch
        key = (like.dtype, like.device)
        if key not in self._tensors:
            self._tensors[key] = tuple(torch.as_tensor(a, dtype=like.dtype, device=like.device)
                                       for a in (self.Z, self.y, self.P, self.Q))
        return self._tensors[key]

    def objective(self, model):
        """The objective g at the parameters of ``model``, as a tensor that can be differentiated.

        The mean of the squared errors on the data of the problem, to which is added mu times the sum of the
        squares of all parameters.  The model must have the structure described in :mod:`.network`.
        """
        from .network import layers
        first, second = layers(model)
        Z, y, _, _ = self._data(first.weight)
        reg = first.weight.square().sum() + first.bias.square().sum() + second.weight.square().sum()
        return (model(Z).reshape(-1) - y).square().mean() + self.mu * reg

    def constraints(self, model):
        """The constraints at the parameters of ``model``, as a tensor of k entries c_i = -f_i.

        The i-th entry is the squared difference of the outputs on the two inputs of the i-th pair, less
        eps2; the parameters are feasible when every entry is at most zero.  This is the convention of the
        dual optimisers of this package (with ``is_ineq=True``), whose dual variables are then multipliers
        of the f_i in the sense of this module.
        """
        from .network import layers
        first, _ = layers(model)
        _, _, P, Q = self._data(first.weight)
        return (model(P).reshape(-1) - model(Q).reshape(-1)).square() - self.eps2
