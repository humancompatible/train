"""Certification of the output of a solver.

The function :func:`certify` takes a problem and whatever a solver has
returned: a trained model or a parameter vector, dual variables, a claimed
lower bound.  It returns checked bounds on the global minimum,

    beta <= min { g(theta) : f(theta) >= 0, theta in Theta } <= U,

together with a piecewise certificate of the lower bound, and states what
follows for the point of the solver: whether it is feasible, and by how
much, at most, its value exceeds the global minimum.

"A solver" may be a training algorithm of this package (the model trained
and the dual variables of the dual optimiser) or a global solver such as
IbexOpt or MAiNGO (a point and a lower bound; see :mod:`.ibex` and
:mod:`.maingo`).  Its output is used but is not trusted: both bounds are
derived afresh by :mod:`.checker` from the certificate alone.
"""
from dataclasses import dataclass, field

import numpy as np

from . import interval as ia
from .certificate import Certificate
from .checker import assess, check, upper_bound
from .search import solve


@dataclass
class Report:
    """The outcome of :func:`certify`.

    :ivar lower: Checked lower bound beta on the global minimum.
    :ivar upper: Checked upper bound U on the global minimum (``inf`` if no feasible point is known).
    :ivar theta: The point at which the upper bound is attained.
    :ivar complete: Whether the search reached its tolerance (or the bound it was asked to reach).
    :ivar rigorous: Whether the check used rigorous enclosures of the activation (always so for ReLU;
        for GELU and the sine only in the mode ``'arb'``).
    :ivar point: For the point supplied, if any, the dictionary of :func:`.checker.assess`.
    :ivar suboptimality: If the point supplied is feasible, an upper bound on g(point) less the global
        minimum; otherwise ``None``.
    :ivar suboptimality_at_least: If the point supplied is feasible, a lower bound on the same difference,
        which is positive when the point is shown not to be a global minimiser; otherwise ``None``.
    :ivar claim: If a lower bound was supplied: ``'confirmed'`` (the checked lower bound is at least as
        large), ``'refuted'`` (a feasible point with a smaller value has been verified) or ``'undecided'``.
    :ivar certificate: The certificate, which :func:`.checker.check` checks again and which can be saved.
    :ivar search: Statistics of the search (not verified).
    :ivar check: The dictionary returned by the checker.
    """

    lower: float
    upper: float
    theta: np.ndarray
    complete: bool
    rigorous: bool
    certificate: Certificate
    point: dict = None
    suboptimality: float = None
    suboptimality_at_least: float = None
    claim: str = None
    claimed_lower_bound: float = None
    search: dict = field(default_factory=dict)
    check: dict = field(default_factory=dict)

    @property
    def gap(self):
        """The difference of the checked bounds."""
        return self.upper - self.lower

    def __str__(self):
        lines = [f"checked lower bound  {self.lower:.8f}",
                 f"checked upper bound  {self.upper:.8f}   (gap {self.gap:.2e})"]
        if self.point is not None:
            pt = self.point
            lo, hi = pt["value"]
            if pt["feasible"]:
                lines.append(f"point supplied       feasible; objective in [{lo:.8f}, {hi:.8f}]; between "
                             f"{self.suboptimality_at_least:.2e} and {self.suboptimality:.2e} above the global minimum")
            elif not pt["inside"]:
                lines.append("point supplied       outside the box of parameters")
            elif pt["infeasible"]:
                lines.append(f"point supplied       infeasible: a constraint is violated by at least "
                             f"{pt['violation'][0]:.2e}; objective in [{lo:.8f}, {hi:.8f}]")
            else:
                lines.append(f"point supplied       feasibility not decided (violation at most "
                             f"{pt['violation'][1]:.2e}); objective in [{lo:.8f}, {hi:.8f}]")
        if self.claim is not None:
            lines.append(f"claimed lower bound  {self.claimed_lower_bound:.8f}: {self.claim}")
        lines.append(f"certificate          {self.check.get('leaves', 0)} leaves "
                     f"({self.check.get('infeasible_leaves', 0)} infeasible); "
                     f"search {self.search.get('time', float('nan')):.2f} s, "
                     f"check {self.check.get('time', float('nan')):.2f} s")
        if not self.complete and self.claim != "refuted":
            lines.append("the search stopped at a limit before reaching its tolerance; the bounds are valid all the same")
        if not self.rigorous:
            lines.append("the activation was enclosed without ball arithmetic (python-flint is needed): "
                         "the bounds are not rigorous")
        return "\n".join(lines)


def _vector(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.array(x, dtype=float)


def certify(problem, model=None, theta=None, duals=None, lower_bound=None, mode=None, **options):
    """Bound the global minimum of a problem, using and assessing the output of a solver.

    :param problem: The problem.
    :type problem: ShallowProblem
    :param model: A trained module of PyTorch with the structure described in :mod:`.network`; its parameters
        are the point to be assessed.
    :type model: torch.nn.Module
    :param theta: Alternatively, the point as a vector (w, b, a), for instance from a global solver.
    :param duals: Dual variables returned by a solver, one for each constraint, in the convention
        c_i = -f_i <= 0 with nonnegative duals (for example ``ALM(..., is_ineq=True).duals``); a vector, or
        several vectors.  They are tried as multipliers on every box.
    :param lower_bound: A lower bound on the global minimum claimed by a solver.  The search then stops as
        soon as this bound is certified, and the report states whether the claim was confirmed.
    :type lower_bound: float
    :param mode: How the check encloses GELU and the sine: ``'arb'`` or ``'fast'``.  By default ``'arb'``
        if python-flint is installed.
    :type mode: str
    :param options: Further arguments of :func:`.search.solve`, such as ``tol_abs``, ``tol_rel``,
        ``time_limit``, ``max_nodes`` and ``n_starts``.
    :return: The report.
    :rtype: Report
    """
    if model is not None:
        if theta is not None:
            raise ValueError("give either a model or theta, not both")
        from .network import agreement, get_parameters
        theta = get_parameters(model)
        if theta.shape != (problem.p,):
            raise ValueError(f"the model has {theta.size} parameters; the problem has {problem.p}")
        diff = agreement(problem, model)
        if not diff <= 1e-3 * (1.0 + float(np.abs(problem.y).max())):
            raise ValueError(f"the outputs of the model differ by {diff:.3g} from those of the network of the "
                             f"problem: the activation or the structure is not the one assumed")
    theta = _vector(theta)
    duals = _vector(duals)
    if mode is None:
        mode = "arb" if (problem.act_name != "relu" and ia.have_arb()) else "fast"
    multipliers = None if duals is None else duals.reshape(-1, problem.k)

    point = None if theta is None else assess(problem, theta, mode)
    target = None
    if lower_bound is not None:
        lower_bound = float(lower_bound)
        # the checker enlarges the leaves a little, which may cost a little of the bound
        target = lower_bound + 1e-7 * max(1.0, abs(lower_bound))
    result = solve(problem, points=None if theta is None else [theta.reshape(-1)], multipliers=multipliers,
                   target=target, **options)
    certificate = Certificate.from_search(problem, result)
    chk = check(certificate, mode=mode)
    best = certificate.theta
    U = upper_bound(problem, best, mode) if np.all(np.isfinite(best)) else np.inf
    if point is not None and point["upper"] < U:
        U, best = point["upper"], theta.reshape(-1)
    certificate.beta, certificate.upper, certificate.theta = chk["beta"], U, np.asarray(best, dtype=float)

    claim = None
    if lower_bound is not None:
        claim = "confirmed" if chk["beta"] >= lower_bound else ("refuted" if U < lower_bound else "undecided")
    suboptimality = at_least = None
    if point is not None and point["feasible"]:
        suboptimality = float(ia.up(point["upper"] - chk["beta"]))
        at_least = max(float(ia.dn(point["value"][0] - U)), 0.0)
    stats = {key: result[key] for key in ("nodes", "leaves", "time", "time_multistart", "local_optimisation",
                                           "stats", "beta", "UB", "lam_star")}
    return Report(lower=chk["beta"], upper=U, theta=certificate.theta, complete=bool(result["done"]),
                  rigorous=chk["rigorous"], certificate=certificate, point=point, suboptimality=suboptimality,
                  suboptimality_at_least=at_least,
                  claim=claim, claimed_lower_bound=lower_bound, search=stats, check=chk)
