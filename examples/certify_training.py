"""Train a small network under pairwise constraints, and certify the result.

A network with one hidden unit is trained by Adam with the dual optimiser ALM.  The certifier then
bounds the global minimum of the training problem from both sides, and states whether the trained
parameters are feasible and how far, at most, their value lies above the global minimum.

    python examples/certify_training.py
"""
import torch

from humancompatible.train.certify import ShallowProblem, certify, check
from humancompatible.train.certify.network import get_parameters, network, set_parameters
from humancompatible.train.dual_optim import ALM

# 32 inputs in [-1, 1] and four pairs of inputs that differ in the sign of the input only;
# the outputs on the two inputs of a pair may differ by at most 1/8 (eps2 is the square)
problem = ShallowProblem.synthetic(d=1, N=32, k=4, act="relu", eps2=1 / 64, mu=1 / 128)

torch.manual_seed(1)
model = network(problem.d, m=1, act="relu")
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
dual_optimizer = ALM(m=problem.k, lr=0.2, is_ineq=True)
margin = 1e-3          # the constraints are tightened a little, so that training ends at a feasible point

for _ in range(5000):
    loss = problem.objective(model)
    constraints = problem.constraints(model) + margin
    lgr = dual_optimizer.forward_update(loss, constraints)
    lgr.backward()
    optimizer.step()
    optimizer.zero_grad()

print("trained parameters (w, b, a):", get_parameters(model))
print("dual variables:              ", dual_optimizer.duals.numpy())

# the output of the solver is used by the search, and assessed by the checker
report = certify(problem, model=model, duals=dual_optimizer.duals)
print(report)

# the certificate can be stored and checked again, by anyone, without the search:
#     python -m humancompatible.train.certify certificate.npz
report.certificate.save("certificate.npz")
print("checked again:", check(report.certificate)["beta"])

# the point at which the upper bound is attained, in a model of double precision, which holds it exactly
best = network(problem.d, m=1, act="relu", dtype=torch.float64)
set_parameters(best, report.theta)
print("objective at the certified point:", float(problem.objective(best)))
