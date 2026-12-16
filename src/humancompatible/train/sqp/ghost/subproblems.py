"""
The two convex subproblems solved at every iterate of the Ghost-penalty SQP
method (Facchinei & Kungurtsev, 2025). Both are solved exactly, in the full
n-dimensional space. ``solve_subproblem`` can also solve the QP through its
dual and/or without the trust region (see its options; :class:`.GhostConfig`
enables both by default, which departs from the paper).

* ``compute_kappa``    -- the ghost-penalty relaxation κ(x), via an LP.
* ``solve_subproblem`` -- the search-direction QP, via ``qpsolvers``.
"""

import numpy as np
import scipy.sparse as sparse
import torch
from qpsolvers import solve_qp
from scipy.optimize import linprog

def _qp(*args, solver, **kw):
    # qpsolvers returns None on failure; fail here rather than on arithmetic with None downstream
    x = solve_qp(*args, solver=solver, **kw)
    if x is None:
        raise RuntimeError(f"QP subproblem not solved by {solver!r}; try another qp_solver")
    return x


def _np(a):
    """Tensor or array -> float64 ndarray (copies device tensors to the host)."""
    return a.detach().cpu().numpy().astype(float) if torch.is_tensor(a) else np.asarray(a, dtype=float)


def compute_kappa(
        cval: np.ndarray,
        cgrad: np.ndarray,
        lamb: float,
        rho: float
    ) -> float:
    """Ghost-penalty relaxation κ(x):

        κ(x) = (1-λ) max_i {C_i(x)_+}
             + λ  min_d { max_i (C_i(x) + ∇C_i(x)^T d)_+  :  ||d||_∞ ≤ ρ }

    The inner minimization is the LP (variables t ≥ 0 and d):

        min_{t,d} t   s.t.   C_i + ∇C_i^T d ≤ t,   t ≥ 0,   -ρ ≤ d ≤ ρ .

    The relaxation inflates the right-hand side of the QP (3) so that its
    feasible region is always non-empty: κ(x) is at least the LP value, which
    some d with ||d||_∞ ≤ ρ ≤ β attains (exactly that value only at λ = 1).
    """
    cval = _np(cval).reshape(-1)
    if cval.max() <= 0:
        return 0.0  # d = 0 is LP-feasible with t = 0, and term1 = 0
    # all-zero columns don't enter the LP; drop them where cgrad lives (e.g. GPU) so only the rest is copied to host
    cgrad = _np(cgrad[:, (cgrad != 0).any(0)])

    m, n = cgrad.shape

    term1 = (1.0 - lamb) * np.maximum(cval, 0.0).max()

    c_obj = np.zeros(n + 1)
    c_obj[0] = 1.0  # minimize t
    # -t + ∇C_i^T d ≤ -C_i
    A_ub = np.hstack([-np.ones((m, 1)), cgrad])
    b_ub = -cval
    bounds = np.full((n + 1, 2), [-rho, rho])
    bounds[0] = [0.0, np.inf]

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    term2 = lamb * res.fun

    return term1 + term2


def solve_subproblem(
        grad_f: np.ndarray,
        cval: np.ndarray,
        cgrad: np.ndarray,
        kappa: float,
        beta: float,
        tau,
        qp_solver: str = "osqp",
        solve_dual: bool = False,
        solve_relaxed: bool = False,
        device=None
    )-> np.ndarray:
    """Search-direction QP:

        min_d  ∇F(x)^T d + (τ/2) ||d||^2
        s.t.   C(x) + ∇C(x)^T d ≤ κ(x) e            (m linear inequalities)
               ||d||_∞ ≤ β                          (box bounds)

    Cast into ``qpsolvers`` form  min ½ dᵀQ d + cᵀd  s.t.  A d ≤ b,  lb ≤ d ≤ ub
    with Q = diag(τ), c = ∇F, A = ∇C, b = κ e − C. The rows of A and b
    are normalized first, which leaves the feasible set unchanged. ``tau`` is a
    float or an (n,) array/tensor of per-coordinate τ_i > 0 (all divisions by τ
    below are elementwise).

    ``solve_relaxed=True`` drops the box ||d||_∞ ≤ β (``beta`` may then be
    None). ``solve_dual=True`` instead solves the dual
    min_{y ≥ 0} ½ yᵀ(A Aᵀ/τ) y + (A c/τ + b)ᵀ y, with the box rows appended
    to A unless relaxed, and recovers d = −(Aᵀ y + c)/τ. The relaxed dual builds
    AAᵀ/τ and A c/τ + b with torch on ``device``, so only m×m data reaches the
    solver, and solves it to tight tolerances.

    ``qp_solver="torch"`` ignores ``solve_dual`` and solves on ``device`` the
    m-dimensional dual over y ≥ 0 only, via :func:`_torch_dual`.

    Inputs may be ndarrays or tensors. Returns the direction ``d`` as an (n,)
    tensor on ``device`` (CPU if None), float32 for ``"torch"`` and the relaxed
    dual, float64 otherwise; raises if the solver fails.
    """

    if qp_solver == "torch":
        return _torch_dual(grad_f, cval, cgrad, kappa, None if solve_relaxed else beta, tau, device)

    if solve_dual and solve_relaxed:
        # the dual is m-dimensional: build G = AAᵀ/τ and p on device, send only those m² + m numbers to the solver
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        c, A, tau = t(grad_f).reshape(-1), t(cgrad), t(tau)
        b = kappa - t(cval).reshape(-1)
        row_norm = A.norm(dim=1)
        keep = row_norm > 0  # zero rows can't move d; kept, a b_i ≈ -1e-9 from the κ LP would make the dual unbounded
        if not keep.any():
            return (c / tau).neg_()
        A, b = A[keep] / row_norm[keep, None], b[keep] / row_norm[keep]
        # in-place / reused temporaries: each n-vector is ~4.6 GiB for an LLM; c and tau may alias caller tensors, so never write to them
        A_tau = A / tau
        G, p = A_tau @ A.T, A_tau @ c + b
        del A_tau
        y = _qp(sparse.csc_matrix(_np(G)), _np(p), lb=np.zeros(len(b)), solver=qp_solver,
                eps_abs=1e-9, eps_rel=1e-9, verbose=False)
        return (A.T @ t(y)).add_(c).div_(tau).neg_()

    # prepare the needed results
    grad_f = _np(grad_f).reshape(-1)
    cval = _np(cval).reshape(-1)
    cgrad = _np(cgrad)
    m, n = cgrad.shape
    tau = np.broadcast_to(_np(tau), (n,))
    d = None

    # create the primal problem
    Q = sparse.diags(tau, format="csc")
    c = grad_f
    A = sparse.csc_matrix(cgrad)
    b = kappa * np.ones(m) - cval

    # normalize rows of A and b to avoid numerical issues - this does not change the feasible set in any way
    row_norm = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    row_norm[row_norm == 0] = 1.0          # zero rows: kappa makes b_i >= 0, so the row is vacuous
    A = (sparse.diags(1.0 / row_norm) @ A).tocsc()
    b = b / row_norm

    if solve_dual:  # solve the dual problem with beta constraints (relaxed dual is handled above)

        # append the box constraints (beta)
        A = sparse.vstack([A, sparse.identity(n), -sparse.identity(n)], format="csc")
        b = np.concatenate([b, beta * np.ones(n), beta * np.ones(n)])

        # create the dual problem
        Q_dual = (A @ sparse.diags(1 / tau) @ A.T).tocsc()
        c_dual = A @ (c / tau) + b
        A_dual = -sparse.identity(m + 2*n, format="csc")
        b_dual = np.zeros(m + 2*n)

        # solve the dual problem
        lambda_optimal = _qp(Q_dual, c_dual, A_dual, b_dual, None, None, None, None, solver=qp_solver)

        # recover the primal solution from the dual solution
        d = -(A.T @ lambda_optimal + c) / tau


    else: # solve the primal problem

        if solve_relaxed:  # if relaxation is applied - beta is ignored in the subproblem - faster solution
            d = _qp(Q, c, A, b, None, None, None, None, solver=qp_solver)

        else:  # beta is not ignored in the subproblem - slower solution, but equal to the proposed stochastic ghost method
            lb = -beta * np.ones(n)
            ub = beta * np.ones(n)
            d = _qp(Q, c, A, b, None, None, lb, ub, solver=qp_solver)

    return torch.as_tensor(d, device=device)


def _torch_dual(grad_f, cval, cgrad, kappa, beta, tau, device, tol=1e-5, max_iter=500):
    """Direction QP via FISTA on its dual over y ≥ 0 (y ∈ R^m).

    Q = diag(τ) makes the Lagrangian minimizer over the box closed-form,
    d(y) = clip(−(c + Aᵀy)/τ, −β, β) elementwise, so only the m multipliers are
    iterated. The dual gradient is A d(y) − b with Lipschitz constant
    ≤ λ_max(A diag(1/τ) Aᵀ).
    Stops when y stops moving, ||Δy|| ≤ tol (1 + ||y||), or after ``max_iter``.
    A residual-based test (||A d(y) − b||) can stall forever at the float32
    rounding floor of length-n dot products; y still settles. Unlike the
    qpsolvers path, an infeasible QP does not raise: y diverges until ``max_iter``.

    Works in float32: the inputs are minibatch estimates, far noisier than
    float32 rounding.
    """
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # upcasts bf16/fp16 inputs
    c, A, tau = t(grad_f), t(cgrad), t(tau)
    b = kappa - t(cval)
    row_norm = A.norm(dim=1).clamp_min(1e-12)  # zero rows: b_i ≥ 0, so the row is vacuous
    A, b = A / row_norm[:, None], b / row_norm
    L = torch.linalg.eigvalsh((A / tau) @ A.T)[-1].clamp_min(1e-12)

    def d_of(y):
        d = -(c + A.T @ y) / tau
        return d if beta is None else d.clamp(-beta, beta)

    y = z = torch.zeros_like(b)
    s = 1.0
    for _ in range(max_iter):
        y_new = (z + (A @ d_of(z) - b) / L).clamp_min(0)
        s_new = (1 + (1 + 4 * s * s) ** 0.5) / 2
        z = y_new + (s - 1) / s_new * (y_new - y)
        done = (y_new - y).norm() <= tol * (1 + y.norm())
        y, s = y_new, s_new
        if done:
            break
    return d_of(y)
