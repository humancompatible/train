"""Networks of PyTorch with one hidden layer, and their parameters as a vector.

The certificates of this package concern the function

    N_theta(z) = sum_j a_j act(w_j . z + b_j),

that is, a module with exactly two linear layers: the first, from d inputs
to m hidden units, with a bias; the second, from the m hidden units to one
output, without a bias; and between them the activation.  The function
:func:`network` builds such a module, and :func:`get_parameters` reads
theta = (w, b, a) from any module of this structure, in the order used by
:class:`.problem.ShallowProblem`.

A parameter stored in single precision is a dyadic rational and is converted
to double precision without error.  The certificates concern the function
N_theta with these parameters in exact arithmetic, and not the result of the
forward pass in floating point.
"""
import numpy as np
import torch
from torch import nn


class Sine(nn.Module):
    """The activation sin."""

    def forward(self, x):
        return torch.sin(x)


_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "sin": Sine}


def network(d, m=1, act="relu", dtype=None):
    """A network with d inputs, m hidden units with the activation ``act`` and one output.

    :param d: Number of inputs.
    :type d: int
    :param m: Number of hidden units.
    :type m: int
    :param act: ``'relu'``, ``'gelu'`` (x times the normal distribution function, not an approximation) or ``'sin'``.
    :type act: str
    :param dtype: Type of the parameters; by default that of PyTorch (single precision).
    :type dtype: torch.dtype
    :return: ``Sequential(Linear(d, m), activation, Linear(m, 1, bias=False))``
    :rtype: torch.nn.Sequential
    """
    if act not in _ACTIVATIONS:
        raise ValueError(f"activation {act!r} is not one of {tuple(_ACTIVATIONS)}")
    return nn.Sequential(nn.Linear(d, m, dtype=dtype), _ACTIVATIONS[act](), nn.Linear(m, 1, bias=False, dtype=dtype))


def layers(model):
    """The two linear layers of a model of the structure described above."""
    lin = [mod for mod in model.modules() if isinstance(mod, nn.Linear)]
    if len(lin) != 2:
        raise ValueError(f"the model has {len(lin)} linear layers; exactly two are required")
    first, second = lin
    if first.bias is None:
        raise ValueError("the first linear layer must have a bias")
    if second.bias is not None:
        raise ValueError("the second linear layer must have no bias")
    if second.out_features != 1 or second.in_features != first.out_features:
        raise ValueError("the second linear layer must map the hidden units to one output")
    return first, second


def get_parameters(model):
    """The parameters theta = (w, b, a) of a model, as an array in double precision.

    :param model: A module with the structure described in this module.
    :type model: torch.nn.Module
    :return: The vector of the m d weights (row by row), the m biases and the m outer weights.
    :rtype: numpy.ndarray
    """
    first, second = layers(model)
    parts = [first.weight.detach().cpu().double().numpy().reshape(-1),
             first.bias.detach().cpu().double().numpy().reshape(-1),
             second.weight.detach().cpu().double().numpy().reshape(-1)]
    return np.concatenate(parts)


def set_parameters(model, theta):
    """Write the vector theta = (w, b, a) into the parameters of a model, in place.

    :param model: A module with the structure described in this module.
    :type model: torch.nn.Module
    :param theta: A vector of m (d + 2) numbers.
    """
    first, second = layers(model)
    m, d = first.out_features, first.in_features
    theta = np.asarray(theta, dtype=float).reshape(-1)
    if theta.shape != (m * (d + 2),):
        raise ValueError(f"theta has {theta.size} entries; the model has {m * (d + 2)} parameters")
    with torch.no_grad():
        for par, block in ((first.weight, theta[:m * d]), (first.bias, theta[m * d:m * d + m]),
                           (second.weight, theta[m * d + m:])):
            par.copy_(torch.as_tensor(block, dtype=par.dtype).reshape(par.shape))


def agreement(problem, model):
    """The largest difference between the outputs of the model and N_theta on the data of a problem.

    A model whose activation is not that of the problem, or whose structure is other than the one assumed,
    is revealed by a large value.  The comparison is made in floating point.
    """
    theta = get_parameters(model)
    first, _ = layers(model)
    worst = 0.0
    with torch.no_grad():
        for X in (problem.Z, problem.P, problem.Q):
            out = model(torch.as_tensor(X, dtype=first.weight.dtype, device=first.weight.device))
            out = out.reshape(-1).cpu().double().numpy()
            worst = max(worst, float(np.max(np.abs(out - problem.fl_out(theta, X)))))
    return worst
