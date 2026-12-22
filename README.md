# humancompatible-train

[![PyPI](https://img.shields.io/pypi/v/humancompatible-train.svg)](https://pypi.org/project/humancompatible-train/) [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) [![Tests](https://github.com/humancompatible/train/actions/workflows/setup.yml/badge.svg)](https://github.com/humancompatible/train/actions/workflows/setup.yml) [![docs](https://app.readthedocs.org/projects/humancompatible-train/badge/?version=latest)](https://humancompatible-train.readthedocs.io/en/latest/?badge=latest)

**Constrained training of neural networks in PyTorch.** humancompatible-train provides
stochastic Lagrangian and SQP methods that add fairness, safety or physical constraints
to an existing training loop with a few lines of code. 

**[Documentation](https://humancompatible-train.readthedocs.io/en/latest/)** ·
[Tutorials](https://humancompatible-train.readthedocs.io/en/latest/tutorials/index.html) ·
[API reference](https://humancompatible-train.readthedocs.io/en/latest/api_reference/index.html)

## Installation

```bash
pip install humancompatible-train
```

Requires Python 3.11 or newer. The dependencies are PyTorch, NumPy, SciPy and
`qpsolvers` with the OSQP solver, which `GhostSQP` uses for its subproblems.

## Quick example

Train a classifier whose positive rate may differ by at most 0.05 between two groups:

```python
import torch
from humancompatible.train.dual_optim import ALM
from humancompatible.train.fairness import demographic_parity

optimizer = torch.optim.AdamW(model.parameters())
dual = ALM(m=2, lr=0.01, is_ineq=True)  # 2 groups -> 2 pairwise gaps, one multiplier each

for x, group, y in loader:  # group: one-hot group membership
    optimizer.zero_grad()
    logit = model(x)
    loss = criterion(logit, y)
    gaps = demographic_parity(logit.sigmoid(), group) - 0.05

    lagrangian = dual.update_forward(loss, gaps)
    lagrangian.backward()  # instead of loss.backward()
    optimizer.step()
```

The dual optimizer keeps track of the Lagrange multipliers; the model is still trained by
a standard PyTorch optimizer.

## Algorithms

| Method | Class | Paper |
|---|---|---|
| Augmented Lagrangian method | `ALM` | [Hestenes (1969)](https://doi.org/10.1007/BF00927673), Powell (1969), [Rockafellar (1973)](https://doi.org/10.1007/BF01580138) |
| Stochastic inexact augmented Lagrangian (Stoc-iALM) | `iALM` | [arXiv:2212.09513](https://arxiv.org/abs/2212.09513) |
| Stochastic penalty-barrier method (SPBM) | `PBM` | [arXiv:2605.18618](https://arxiv.org/abs/2605.18618) |
| PI-controlled multipliers | `nuPI` | [arXiv:2406.04558](https://arxiv.org/abs/2406.04558) |
| Stochastic ghost-penalty SQP | `GhostSQP` | [arXiv:2307.02943](https://arxiv.org/abs/2307.02943) |

The package also includes pre-implemented fairness constraints (demographic parity,
equal opportunity, false-positive-rate parity, loss parity) and group-aware batch samplers.
To add your own method, [subclass `DualOptimizer`](https://humancompatible-train.readthedocs.io/en/latest/tutorials/custom_algorithms.html).

For small problems, the subpackage `certify` computes checked bounds on the global minimum, which show how far
a trained model is from it, together with a certificate that anyone can check; see the
[tutorial](https://humancompatible-train.readthedocs.io/en/latest/tutorials/certify_training.html).

## Examples

The [tutorials](https://humancompatible-train.readthedocs.io/en/latest/tutorials/index.html)
include runnable notebooks on fairness constraints, physics-informed networks and DAG learning.
To run them locally, install the extra packages they use:

```bash
pip install "humancompatible-train[examples]"
```

## Citing

Please cite the benchmark paper if you build on its results, and the SPBM paper if
you use `PBM`:

```bibtex
@inproceedings{kliachkin2026benchmarking,
  title     = {Benchmarking Stochastic Approximation Algorithms for
               Fairness-Constrained Training of Deep Neural Networks},
  author    = {Kliachkin, Andrii and Lep{\v{s}}ov{\'a}, Jana and Bareilles, Gilles and
               Mare{\v{c}}ek, Jakub},
  booktitle = {14th International Conference on Learning Representations},
  url       = {https://arxiv.org/abs/2507.04033},
  year      = {2026}
}

@article{bosak2026stochastic,
  title   = {Stochastic Penalty-Barrier Method for Constrained Machine Learning},
  author  = {Bos{\'a}k, Adam and Kliachkin, Andrii and Bareilles, Gilles and
             Gehret, Allen and Shafiei, Allahkaram and Lep{\v{s}}ov{\'a}, Jana and
             Mare{\v{c}}ek, Jakub},
  journal = {arXiv preprint arXiv:2605.18618},
  url     = {https://arxiv.org/abs/2605.18618},
  year    = {2026}
}
```

## License

Apache 2.0. Bug reports and feature requests are welcome as
[GitHub issues](https://github.com/humancompatible/train/issues).
