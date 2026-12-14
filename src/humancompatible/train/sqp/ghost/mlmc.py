"""
Unbiased randomized-multilevel-Monte-Carlo estimate of the SCP search
direction (Facchinei & Kungurtsev, 2025).

A single-sample SAA solve of the QP (3) is a *biased* estimate of the true
direction d(x), because d(·) is a nonlinear function of the sampled data. The
randomized-MLMC estimator removes that bias:

    N ~ Geometric on {0, 1, 2, ...},   p(N) = α (1-α)^N
    Δ_N = d(S_{2^{N+1}}) - ½ [ d(S_even) + d(S_odd) ]
    d̃(x) = d(X_single) + Δ_N / p(N)

where ``X_single`` is a fresh batch of m0 = ``base_batch`` samples,
``S_{2^{N+1}}`` a fresh batch of m0·2^{N+1} samples and ``S_even`` / ``S_odd``
its index-parity halves (m0·2^N samples each).

Two details are essential for correctness:

* **Level support.** ``numpy``'s ``geometric(α)`` is supported on {1, 2, ...}
  with pmf α(1-α)^{N-1}. We draw ``geometric(α) - 1`` so that N lives on
  {0, 1, ...} with pmf α(1-α)^N -- this both matches the divisor ``p(N)`` and
  includes the level-0 increment (m0 → 2·m0 samples) that an off-by-one would drop.
* **Antithetic coupling.** The coarse solves use the even/odd halves of the
  *same* fine batch (not independent draws), so Var(Δ_N) decays geometrically
  and outpaces the 1/p(N) blow-up, giving the finite variance that the
  convergence analysis requires.
"""

import faulthandler

import numpy as np
import torch
from typing import Optional, Sequence, Dict, Callable

from .oracle import evaluate_oracle, evaluate_oracle_from_tensors
from .subproblems import compute_kappa, solve_subproblem


def direction(
        net,
        sampler,
        cfg,
        rng,
        objective: torch.Tensor | None = None,
        constraints: torch.Tensor | None = None,
        objective_fn: Callable[..., torch.Tensor] | None = None,
        constraint_fns: Callable[..., torch.Tensor] | Sequence[Callable[..., torch.Tensor]] | None = None
    ) -> tuple[torch.Tensor, Dict]:

    """Compute one search-direction estimate d̃(x).

    With ``cfg.monte_carlo_sampling`` this is the unbiased MLMC estimate
    (four subproblem solves on batches from ``sampler``, evaluated with
    ``objective_fn`` / ``constraint_fns``); passing ``objective`` /
    ``constraints`` tensors then raises ``ValueError``. Otherwise it is a
    single, biased SAA solve: on ``objective`` / ``constraints`` if both
    tensors are given, else on one batch of ``cfg.base_batch`` samples
    evaluated with ``objective_fn`` / ``constraint_fns``.

    Returns ``(d_tilde, info)`` where ``d_tilde`` is an (n,) tensor on the model's device and
    ``info`` holds per-step diagnostics (see :meth:`.GhostSQP.step`).
    """

    use_tensors = (objective is not None) and (constraints is not None)
    if use_tensors and cfg.monte_carlo_sampling:
        # each MLMC solve needs its own batch; precomputed tensors would be reused for all four
        raise ValueError(
            "MLMC (monte_carlo_sampling=True) draws its own batches; pass "
            "objective_fn/constraint_fns/sampler instead of loss/constraint tensors."
        )

    # define a solve function - solves the QP
    def solve(batch = None):

        if use_tensors:
            grad_f, cval, cgrad = evaluate_oracle_from_tensors(net, objective, constraints)
        else:
            grad_f, cval, cgrad = evaluate_oracle(net, objective_fn, constraint_fns, batch)

        kappa = compute_kappa(cval, cgrad, cfg.lambda_, cfg.rho)

        # hard wall-clock limit on the subproblem, including the setup/factorization that OSQP's
        # time_limit would not cover: a watchdog thread dumps the stack to stderr and exits the process
        if cfg.qp_time_limit is not None:
            faulthandler.dump_traceback_later(cfg.qp_time_limit, exit=True)
        try:
            d = solve_subproblem(grad_f, cval, cgrad, kappa, cfg.beta, cfg.tau, cfg.qp_solver,
                                solve_dual=cfg.solve_dual, solve_relaxed=cfg.solve_relaxed,
                                device=next(net.parameters()).device)
        finally:
            if cfg.qp_time_limit is not None:
                faulthandler.cancel_dump_traceback_later()
        return d, cval, kappa

    # if using monte carlo sampling - solve the subproblem 4x, see the paper for details
    if cfg.monte_carlo_sampling:

        # Geometric level on {0, 1, 2, ...} with p(N) = α (1-α)^N.
        N = int(rng.geometric(cfg.alpha)) - 1
        p_N = cfg.alpha * (1.0 - cfg.alpha) ** N
        base = cfg.base_batch
        J_fine = base * 2 ** (N + 1)  # fine batch; antithetic halves are base * 2^N each

        # Base term: level-0 direction d(x; X_base) on J_base fresh samples.
        d_single, _, _ = solve(sampler.draw(base, rng))

        # Level-N increment from a fresh fine batch and its antithetic halves.
        fine = sampler.draw(J_fine, rng)
        even, odd = sampler.split_even_odd(fine)
        d_fine, cval, kappa = solve(fine)
        d_even, _, _ = solve(even)
        d_odd, _, _ = solve(odd)

        delta_N = d_fine - 0.5 * (d_even + d_odd) # type: ignore
        d_tilde = d_single + delta_N / p_N

        info = {
            "N": N,
            "p_N": p_N,
            "kappa": kappa,
            "constraint_values": cval.cpu().numpy(),
            "n_samples": base + J_fine,  # distinct samples (even/odd reuse the fine batch)
            "fine_batch": J_fine,
        }

    # not using monte-carlo sampling - solve the subproblem once with base_batch samples
    else:
        if not use_tensors:
            base = cfg.base_batch
            batch = sampler.draw(base, rng)
        else:
            batch = None
            base = None

        # solve the subproblem with base_batch samples
        d_tilde, cval, kappa = solve(batch)

        info = {
            "N": base,
            "p_N": 1.0,
            "kappa": kappa,
            "constraint_values": cval.cpu().numpy(),
            "n_samples": base,  
            "fine_batch": base,
        }

    return d_tilde, info # type: ignore
