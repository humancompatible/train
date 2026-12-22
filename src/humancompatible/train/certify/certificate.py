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

The file records the version of its layout, :data:`FORMAT`, and the
specification of the problem records its kind (``"shallow"`` for
:class:`.ShallowProblem`).  :meth:`Certificate.load` refuses a file of another
format or of an unknown kind, so that no file is read with the wrong layout or
as the wrong problem.  A change of the layout increases :data:`FORMAT`; a new
class of problems adds a kind.
"""
import json
from dataclasses import dataclass
import numpy as np
from .checker import CertificateError
from .problem import ShallowProblem

FORMAT = 1
"""The version of the file format that :meth:`Certificate.save` writes and :meth:`Certificate.load` reads."""

_PROBLEMS = {"shallow": ShallowProblem}  # the class of the problem, by the "kind" of its specification


def _problem_class(spec):
    """The class of the problem that a specification describes."""
    kind = spec.get("kind")
    if kind not in _PROBLEMS:
        raise CertificateError(f"the certificate concerns a problem of unknown kind {kind!r}")
    return _PROBLEMS[kind]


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
        return _problem_class(self.spec).from_spec(self.spec, mode=mode)

    @property
    def nodes(self):
        """Number of nodes of the tree."""
        return len(self.parent)

    def save(self, path):
        """Write the certificate to a ``.npz`` file."""
        np.savez_compressed(path, format=FORMAT, parent=self.parent, side=self.side, dim=self.dim,
                            infeas=self.infeas, lam=self.lam, beta=self.beta, UB=self.upper, theta=self.theta,
                            spec=json.dumps(self.spec))

    @classmethod
    def load(cls, path):
        """Read a certificate from a ``.npz`` file; nothing is executed and nothing is trusted.

        :raises CertificateError: if the file is not of the format :data:`FORMAT`, or concerns a problem of
            an unknown kind.
        """
        with np.load(path, allow_pickle=False) as z:
            found = int(z["format"]) if "format" in z.files else None
            if found != FORMAT:
                raise CertificateError("the file records no certificate format" if found is None else
                                       f"the file has certificate format {found}; this version reads format {FORMAT}")
            cert = cls(spec=json.loads(str(z["spec"])), parent=z["parent"], side=z["side"], dim=z["dim"],
                       infeas=z["infeas"], lam=z["lam"], theta=z["theta"], beta=float(z["beta"]),
                       upper=float(z["UB"]))
        _problem_class(cert.spec)
        return cert
