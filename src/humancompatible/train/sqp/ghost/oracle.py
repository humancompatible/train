"""
Sample-average-approximation (SAA) oracle for the Ghost-penalty SQP method.

Given a minibatch, returns the sample-average-approximation of the quantities
that define the search-direction subproblem of Facchinei & Kungurtsev (2025):

    grad_f = (1/J) Σ_j ∇f(x, ξ_j)        objective gradient
    cval   = (1/J) Σ_j c_i(x, ζ_j)       constraint values        (i = 1..m)
    cgrad  = (1/J) Σ_j ∇c_i(x, ζ_j)      constraint Jacobian rows

Because a *mean* loss over a minibatch back-propagates to the *averaged*
gradient, a single ``torch.autograd.grad`` call per quantity already yields the
SAA average -- no manual per-sample averaging is required.
"""

from typing import Callable, List, Sequence

import torch


def n_params(net):
    """Total number of (trainable) scalar parameters n of ``net``."""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def _flat_grad(scalar, params, retain_graph=False):
    """Flatten dL/dparams into a single detached 1-D tensor of length n.

    ``allow_unused=True`` lets a constraint depend on only part of the network
    (the unused parameters contribute a zero gradient block).
    """
    grads = torch.autograd.grad(scalar, params, allow_unused=True, retain_graph=retain_graph)
    flat = [
        (p.new_zeros(p.numel()) if g is None else g.reshape(-1))
        for p, g in zip(params, grads)
    ]
    return torch.cat(flat).detach()


def evaluate_oracle_from_tensors(
        model: torch.nn.Module,
        objective: torch.Tensor,
        constraints: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the oracle from already computed values.

    :param model: Model whose trainable parameters are differentiated.
    :param objective: Scalar (mean) objective, with its autograd graph.
    :param constraints: Constraint values :math:`c_i \\le 0`, any shape
        (flattened to :math:`m`), with their autograd graph.
    :return: ``(grad_f, cval, cgrad)``, detached tensors on the model's device,
        of shapes ``(n,)``, ``(m,)`` and ``(m, n)``. The Jacobian comes from
        one batched backward.
    """

    # frozen params get no autograd graph; parameters() order keeps this aligned with _apply_direction
    params = [p for p in model.parameters() if p.requires_grad]

    # constraint Jacobian from one batched backward; retained so the objective can share the graph
    m = constraints.numel()
    grads = torch.autograd.grad(
        constraints.reshape(-1),
        params,
        grad_outputs=torch.eye(m, dtype=constraints.dtype, device=constraints.device),
        is_grads_batched=True,
        allow_unused=True,
        retain_graph=True,
    )
    cgrad = torch.cat([
        (p.new_zeros(m, p.numel()) if g is None else g.reshape(m, -1))
        for p, g in zip(params, grads)
    ], dim=1)

    # objective last and without retain_graph, so its (typically large) graph is freed here,
    # not when the caller drops the loss tensor
    grad_f = _flat_grad(objective, params)

    return grad_f, constraints.detach().reshape(-1), cgrad.detach()


def evaluate_oracle(
        net: torch.nn.Module,
        objective_fn: Callable[..., torch.Tensor],
        constraint_fns: Sequence[Callable[..., torch.Tensor]] | Callable[..., torch.Tensor],
        batch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the SAA objective gradient, constraint values and Jacobian.

    :param net: The model whose parameters x are being optimized.
    :type net: torch.nn.Module
    :param objective_fn: ``callable(net, batch) -> scalar tensor``: the mean
        objective over ``batch`` (its gradient is the SAA average of ``∇f``).
    :param constraint_fns: A sequence of ``callable(net, batch) -> scalar
        tensor``, or a single ``callable(net, batch) -> (m,) tensor``. Each
        returns the mean of constraint ``c_i`` over ``batch``, interpreted as
        ``c_i(x) <= 0``. Both forms get the Jacobian from one batched backward;
        the vector form also shares one forward pass.
    :param batch: Whatever ``objective_fn`` / ``constraint_fns`` consume (e.g.
        an ``(X, y)`` tuple). The same ``batch`` is fed to every function.
    :return: ``(grad_f, cval, cgrad)`` as in :func:`evaluate_oracle_from_tensors`.
    """

    if callable(constraint_fns):
        cvals = constraint_fns(net, batch).reshape(-1)
    else:
        cvals = torch.stack([c_fn(net, batch) for c_fn in constraint_fns])

    fval = objective_fn(net, batch)

    grad_f, cval, cgrad = evaluate_oracle_from_tensors(net, fval, cvals)

    return grad_f, cval, cgrad
