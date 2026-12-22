"""Certificates of global optimality for small constrained training problems.

The tutorial "Certificates of Global Optimality" shows how to use the subpackage:
https://humancompatible-train.readthedocs.io/en/latest/tutorials/certify_training.html

Modules:

- :mod:`.api`: :func:`certify` and :class:`Report`
- :mod:`.problem`: :class:`ShallowProblem`, with its interval enclosures and PyTorch tensors
- :mod:`.network`: conversion between PyTorch models and weight vectors
- :mod:`.interval`: interval arithmetic with outward rounding, and enclosures of the activations
- :mod:`.search`: the branch-and-bound search that produces a certificate
- :mod:`.certificate`: the certificate and its file format
- :mod:`.checker`: the checker, which derives both bounds from a certificate alone
- :mod:`.ibex`, :mod:`.minibex`, :mod:`.maingo`: IbexOpt and MAiNGO as solvers, and as second checks of a
  certificate
- :mod:`.universal`: the universal terms of the strict and the weak Positivstellensatz (needs SymPy)

The modules :mod:`.network` (which needs PyTorch), :mod:`.ibex` and :mod:`.maingo` (which need the solvers
named) are imported on demand.
"""
from .api import Report, certify
from .certificate import Certificate
from .checker import CertificateError, assess, check, upper_bound
from .problem import ShallowProblem
from .search import solve

__all__ = ["certify", "Report", "ShallowProblem", "Certificate", "CertificateError", "check", "upper_bound",
           "assess", "solve"]
