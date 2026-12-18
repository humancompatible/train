"""Certificates of global optimality for small constrained training problems.

See the file README.md in this directory.  The modules :mod:`.network` (which needs PyTorch), :mod:`.ibex`
and :mod:`.maingo` (which need the solvers named) are imported on demand.
"""
from .api import Report, certify
from .certificate import Certificate
from .checker import CertificateError, assess, check, upper_bound
from .problem import ShallowProblem
from .search import solve

__all__ = ["certify", "Report", "ShallowProblem", "Certificate", "CertificateError", "check", "upper_bound",
           "assess", "solve"]
