"""Piecewise certificates and their storage.

A certificate consists of the specification of the problem and a bisection
tree of the box Theta: for each node its parent, the side (0 lower half,
1 upper half) and, for internal nodes, the coordinate bisected; for each leaf
either a multiplier vector lam >= 0 (a "bound leaf"), with the claim that
g - lam . f is at least beta on the leaf, or the index i of a constraint (an
"infeasibility leaf"), with the claim that f_i < 0 on the leaf.  It also
holds a point theta, claimed to be feasible, and the two numbers claimed:
the lower bound beta and the upper bound g(theta).

The claims are not trusted; :func:`.checker.check` and
:func:`.checker.upper_bound` derive the two bounds afresh.  A certificate is
stored as one ``.npz`` file of NumPy, which carries the problem with it.
"""
import json
from dataclasses import dataclass

import numpy as np

from .problem import ShallowProblem


@dataclass
class Certificate:
    """A piecewise certificate of a lower bound, with a point for the upper bound."""

    spec: dict
    parent: np.ndarray
    side: np.ndarray
    dim: np.ndarray
    infeas: np.ndarray
    lam: np.ndarray
    theta: np.ndarray
    beta: float = float("nan")
    upper: float = float("nan")

    @classmethod
    def from_search(cls, problem, result):
        """The certificate held in the dictionary returned by :func:`.search.solve`."""
        tr = result["tree"]
        theta = result["theta"]
        theta = np.full(problem.p, np.nan) if theta is None else np.asarray(theta, dtype=float)
        return cls(spec=problem.spec(), parent=tr["parent"], side=tr["side"], dim=tr["dim"],
                   infeas=tr["infeas"], lam=tr["lam"], theta=theta, beta=float(result["beta"]),
                   upper=float(result["UB"]))

    def problem(self, mode="fast"):
        """The problem that the certificate concerns."""
        return ShallowProblem.from_spec(self.spec, mode=mode)

    @property
    def nodes(self):
        """Number of nodes of the tree."""
        return len(self.parent)

    def save(self, path):
        """Write the certificate to a ``.npz`` file."""
        np.savez_compressed(path, parent=self.parent, side=self.side, dim=self.dim, infeas=self.infeas,
                            lam=self.lam, beta=self.beta, UB=self.upper, theta=self.theta,
                            spec=json.dumps(self.spec))

    @classmethod
    def load(cls, path):
        """Read a certificate from a ``.npz`` file; nothing is executed and nothing is trusted."""
        with np.load(path, allow_pickle=False) as z:
            return cls(spec=json.loads(str(z["spec"])), parent=z["parent"], side=z["side"], dim=z["dim"],
                       infeas=z["infeas"], lam=z["lam"], theta=z["theta"], beta=float(z["beta"]),
                       upper=float(z["UB"]))
