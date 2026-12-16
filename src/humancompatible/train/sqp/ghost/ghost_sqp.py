"""
Stochastic ghost-penalty SQP (Facchinei & Kungurtsev, 2025).

Solves the expectation-constrained nonconvex problem

    min_x  F(x) = E[f(x, ξ)]   s.t.   G(x) = E[g(x, ζ)] ≤ 0   (m constraints)

with a diminishing-step scheme: at major iteration k it estimates
the SCP search direction d̃(x_k) and takes the step

    x_{k+1} = x_k + γ_k d̃(x_k),       γ_k = γ0 / k^p.

For p ∈ (0.5, 1], Σ γ_k = ∞ and Σ γ_k^2 < ∞; γ0 < 1 gives γ_1 < 1. No penalty
parameter is tuned and no line search is performed.

The method of the paper corresponds to
``GhostConfig(monte_carlo_sampling=True, solve_relaxed=False)``: the direction is
an unbiased MLMC estimate, the subproblem keeps the trust region, and under MFCQ
and the paper's assumptions every limit point is a KKT point. The
defaults are a faster variant that estimates the direction from a single batch
and drops the trust region; the convergence result does not cover it.
"""

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from .mlmc import direction


@dataclass
class GhostConfig:
    """Hyperparameters for :class:`GhostSQP`.

    ``qp_time_limit`` is a hard wall-clock limit, in seconds, on each
    direction-subproblem solve (:func:`.subproblems.solve_subproblem`),
    including matrix assembly and factorization, which a solver's own time
    limit does not cover. With MLMC each of the four solves per step is timed
    separately. On timeout the process prints ``Timeout (h:mm:ss)!`` and the
    stack of every thread to stderr, showing where the solve was stuck, and
    exits with code 1. No exception is raised, so the training loop cannot
    catch it. The limit uses :func:`faulthandler.dump_traceback_later`, which
    allows one timer per process, so it replaces any timer the caller has
    set. ``None`` disables it. The κ linear program
    (:func:`.subproblems.compute_kappa`) is not covered.

    When ``alpha`` (with MLMC) or ``beta`` (without ``solve_relaxed``) is left
    ``None``, its default is substituted and a warning is printed to stdout.
    """

    #: MLMC geometric level parameter α ∈ (0, 1). Must be None unless
    #: ``monte_carlo_sampling``, where None means 0.9.
    alpha: float | None = None
    #: Level-0 sample count m0: with MLMC, the base term uses m0 fresh samples
    #: and level N compares a fine batch of m0·2^(N+1) samples with its two
    #: halves. Without MLMC, the number of
    #: samples drawn per step in the self-contained mode. Unused when tensors
    #: are passed to :meth:`GhostSQP.step`.
    base_batch: int = 1
    #: QP regularization τ > 0: a float, or an (n,) tensor of per-coordinate τ_i
    #: (trainable parameters flattened in ``net.parameters()`` order), e.g. to
    #: give some parameter groups larger steps than others.
    tau: float | torch.Tensor = 1.0
    #: Trust-region bound ||d||_∞ ≤ β. Must be None if ``solve_relaxed``,
    #: otherwise None means 10.0.
    beta: float | None = None
    #: Ghost-penalty radius ρ > 0, at most β.
    rho: float = 0.8
    #: Ghost-penalty weight λ ∈ (0, 1).
    lambda_: float = 0.5
    #: Step-size scale γ0 of γ_k = γ0 / k^p (γ0 < 1 ⇒ γ_1 < 1).
    gamma0: float = 0.9
    #: Decay exponent p; any p ∈ (0.5, 1] gives Σγ = ∞, Σγ² < ∞.
    gamma_power: float = 1.0
    #: Solver name passed to ``qpsolvers``, or ``"torch"`` for the built-in
    #: dual solver on the model's device (ignores ``solve_dual``).
    qp_solver: str = "osqp"
    #: Hard wall-clock limit [s] per subproblem; exits the process on timeout
    #: (see above).
    qp_time_limit: float | None = None
    #: Solve the dual of the direction QP (True) or the primal (False).
    solve_dual: bool = True
    #: Drop the trust-region constraint ||d||_∞ ≤ β from the subproblem: faster,
    #: but not the method of the paper.
    solve_relaxed: bool = True
    #: Estimate the direction with randomized MLMC (the paper's unbiased
    #: estimator; requires ``objective_fn``/``constraint_fns``). If False, a
    #: single solve on one batch.
    monte_carlo_sampling: bool = False

    def __post_init__(self):
        if self.alpha is not None and self.monte_carlo_sampling is False:
            raise ValueError("alpha should be None if monte_carlo_sampling is False, the estimate is based only on base_batch samples")
        if self.alpha is not None and not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1) if monte_carlo_sampling is True, got {self.alpha}")
        if self.alpha is None and self.monte_carlo_sampling is True:
            self.alpha = 0.9
            print(f"Warning: alpha is not set, using default value of {self.alpha}")


        if self.beta is not None and self.solve_relaxed is True:
            raise ValueError("beta should be None if solve_relaxed is True, the beta constraint is ignored in the subproblem")
        if self.beta is None and self.solve_relaxed is False: 
            self.beta = 10.0
            print(f"Warning: beta is not set, using default value of {self.beta}")
        

        if self.beta is not None and self.beta < self.rho:
            raise ValueError(f"beta must be greater than or equal to rho, got beta={self.beta}, rho={self.rho}")

        if (torch.as_tensor(self.tau) <= 0).any():
            raise ValueError(f"tau must be positive, got {self.tau}")
        if self.beta is not None and self.beta <= 0.0:
            raise ValueError(f"beta must be positive, got {self.beta}")
        if self.rho <= 0.0:
            raise ValueError(f"rho must be positive, got {self.rho}")
        if self.lambda_ <= 0.0 or self.lambda_ >= 1.0:
            raise ValueError(f"lambda_ must be in (0, 1), got {self.lambda_}")

    

class GhostSQP:
    r"""Driver for the stochastic ghost-penalty SQP method.

    **In your own training loop (recommended).** Compute the objective and the
    constraints on your batch and pass them to :meth:`step`::

        solver = GhostSQP(model, objective_fn=None, constraint_fns=None,
                          sampler=None, cfg=cfg)
        for batch in loader:
            loss = objective(model, batch)
            constraints = constraint_values(model, batch)
            solver.step(loss, constraints)

    **As a self-contained loop.** Pass ``objective_fn``, ``constraint_fns`` and
    ``sampler``; :meth:`step` then draws its own batches and :meth:`train` runs
    the iterations. MLMC (``cfg.monte_carlo_sampling=True``), i.e. the
    paper's method, requires this mode.

    :param net: Model whose trainable parameters are updated in place.
    :type net: torch.nn.Module
    :param objective_fn: ``callable(net, batch) -> scalar tensor`` returning the
        mean objective over the batch, or ``None`` to pass the loss to
        :meth:`step`.
    :type objective_fn: Callable | None; defaults to None
    :param constraint_fns: One ``callable(net, batch) -> scalar tensor`` per
        constraint :math:`g_i \le 0`, or a single
        ``callable(net, batch) -> (m,) tensor`` (preferable for large :math:`m`,
        as it needs one forward pass instead of :math:`m`; see
        :func:`.oracle.evaluate_oracle`), or ``None`` to pass the
        constraints to :meth:`step`.
    :type constraint_fns: Callable | Sequence[Callable] | None; defaults to None
    :param sampler: Source of fresh i.i.d. mini-batches (see :mod:`.sampler`);
        used only when ``objective_fn`` and ``constraint_fns`` are given.
    :type sampler: Sampler | None; defaults to None
    :param cfg: Hyperparameters; defaults to ``GhostConfig()``.
    :type cfg: GhostConfig | None
    :param rng: Random generator used by the direction estimator; defaults to
        ``numpy.random.default_rng()``.
    :type rng: numpy.random.Generator | None
    """

    def __init__(
            self,
            net: torch.nn.Module,
            objective_fn: Callable[..., torch.Tensor] | None = None,
            constraint_fns: Callable[..., torch.Tensor] | Sequence[Callable[..., torch.Tensor]] | None = None,
            sampler = None,
            cfg: GhostConfig | None = None,
            rng=None
        ):
        self.net = net
        # TODO: set self.cfg first and validate it; list() conversion unneeded
        if (objective_fn is None or constraint_fns is None) and cfg is not None and cfg.monte_carlo_sampling:
            raise ValueError("MLMC direction estimation requires both objective and constraints to be passed as functions.")
        # allow None for both objective and constraint functions to allow user to supply calculated tensors (when not using mlmc)
        self.objective_fn = objective_fn
        self.constraint_fns = constraint_fns if (callable(constraint_fns) or constraint_fns is None) else list(constraint_fns)
        self.sampler = sampler
        self.cfg = cfg or GhostConfig()
        self.rng = rng if rng is not None else np.random.default_rng()
        self._nu = 0



    def gamma(self, nu):
        """Diminishing step size γ_k = γ0 / k^p at iteration k (``nu``)."""
        return self.cfg.gamma0 / nu ** self.cfg.gamma_power

    @torch.no_grad()
    # TODO: use parameters_to_vector/vector_to_parameters with one tensor conversion
    def _apply_direction(self, d, gamma):
        """In-place update x ← x + γ d, unflattening d across parameters."""
        i = 0
        for p in self.net.parameters():
            if not p.requires_grad:
                continue  # d covers trainable params only (see oracle.n_params)
            k = p.numel()
            chunk = torch.as_tensor(d[i:i + k], dtype=p.dtype, device=p.device).view_as(p)
            p.add_(chunk, alpha=gamma)
            i += k

    def step(self, loss=None, constraints=None):
        """Perform one major SA iteration, updating the model's parameters in place.

        :param loss: Scalar mean objective on the current batch, with its
            autograd graph. Pass it together with ``constraints``; if either is
            ``None``, the batch is drawn from ``sampler`` and evaluated with
            ``objective_fn`` / ``constraint_fns`` instead. Passing tensors with
            MLMC enabled raises ``ValueError``. Gradients are taken with
            :func:`torch.autograd.grad`, which consumes the graph; ``.grad`` is
            neither read nor zeroed, so do not call ``.backward()`` yourself.
        :param constraints: Tensor of the :math:`m` constraint values
            :math:`\\bar g_i \\le 0` (any shape; flattened), with its autograd graph.
            Unlike the dual optimizers, lists and mappings are not accepted.
        :return: Diagnostics dict with keys ``iter``, ``gamma``, ``step_norm``,
            ``kappa``, ``constraint_values``, and ``N``, ``p_N``,
            ``n_samples``, ``fine_batch``. With MLMC, ``N`` is the sampled level
            and ``p_N`` its probability, and ``kappa`` / ``constraint_values``
            come from the fine batch; without MLMC, ``N``, ``n_samples`` and
            ``fine_batch`` all hold ``base_batch`` (``None`` when tensors are
            passed) and ``p_N`` is 1.
        """
        self._nu += 1
        gamma = self.gamma(self._nu)
        d, info = direction(
            net=self.net,
            objective=loss,
            constraints=constraints,
            objective_fn=self.objective_fn,
            constraint_fns=self.constraint_fns,
            sampler=self.sampler,
            cfg=self.cfg,
            rng=self.rng,
            # TODO: pass a single oracle(batch) callable instead of net/loss/fns
        )
        self._apply_direction(d, gamma)
        info.update(iter=self._nu, gamma=gamma, step_norm=float(d.norm()))
        return info

    def train(self, n_iters, callback=None):
        """Run ``n_iters`` SA iterations; returns the list of per-step infos.

        Only in the self-contained mode (``objective_fn``, ``constraint_fns``
        and ``sampler`` given).

        :param n_iters: Number of iterations.
        :param callback: Optional ``callable(info)``, called after every step
            with that step's diagnostics dict (see :meth:`step`).
        """
        history = []
        for _ in range(n_iters):
            info = self.step()
            history.append(info)
            if callback is not None:
                callback(info)
        return history
