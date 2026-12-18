"""
Stochastic Ghost-penalty SQP for expectation-objective, expectation-inequality
constrained nonconvex optimization.

Implementation of Facchinei & Kungurtsev (2025), "Stochastic Approximation for
Expectation Objective and Expectation Inequality-Constrained Nonconvex
Optimization" (arXiv:2307.02943): the convex search-direction subproblems, the
unbiased randomized multilevel Monte Carlo (MLMC) estimate of the search direction,
and the diminishing-step stochastic approximation scheme.

The paper's method is ``GhostConfig(monte_carlo_sampling=True,
solve_relaxed=False)``; the defaults are a faster single-batch variant without
the trust region, which its convergence theorem does not cover.
"""

from .ghost_sqp import GhostConfig, GhostSQP
from .mlmc import direction
from .oracle import evaluate_oracle, n_params
from .sampler import Sampler, TensorSampler
from .subproblems import compute_kappa, solve_subproblem

__all__ = [
    "GhostConfig",
    "GhostSQP",
    "direction",
    "evaluate_oracle",
    "n_params",
    "Sampler",
    "TensorSampler",
    "compute_kappa",
    "solve_subproblem",
]
