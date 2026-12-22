import json
import os
import tempfile
import unittest

import numpy as np
import torch

from humancompatible.train.certify import (
    Certificate,
    CertificateError,
    ShallowProblem,
    assess,
    certify,
    check,
    solve,
    upper_bound,
)
from humancompatible.train.certify import ibex, maingo, minibex
from humancompatible.train.certify import interval as ia
from humancompatible.train.certify.network import agreement, get_parameters, layers, network, set_parameters
from humancompatible.train.dual_optim import ALM

# Bounds on the global minimum of ShallowProblem.synthetic(d=1, N=32), from a certificate checked elsewhere
KNOWN_LOWER = 0.15757176874364656
KNOWN_UPPER = 0.1576707554524163


class TestInterval(unittest.TestCase):
    def test_product_contains_products_of_the_ends(self):
        rng = np.random.default_rng(0)
        a = np.sort(rng.normal(size=(2, 500)), axis=0)
        b = np.sort(rng.normal(size=(2, 500)), axis=0)
        lo, hi = ia.mul((a[0], a[1]), (b[0], b[1]))
        for x in a:
            for y in b:
                self.assertTrue(np.all(lo <= x * y) and np.all(x * y <= hi))

    def test_activations_enclose_their_values(self):
        rng = np.random.default_rng(1)
        lo = rng.uniform(-4, 4, size=400)
        hi = lo + rng.uniform(0, 2, size=400)
        mid = lo + (hi - lo) * rng.uniform(size=400)
        for name in ia.ACTIVATIONS:
            act = ia.Activation(name)
            h, h1 = act.fl(mid)
            H, H1 = act.iv((lo, hi), 1)
            self.assertTrue(np.all(H[0] <= h) and np.all(h <= H[1]), name)
            self.assertTrue(np.all(H1[0] <= h1) and np.all(h1 <= H1[1]), name)

    def test_unknown_activation(self):
        with self.assertRaises(ValueError):
            ia.Activation("tanh")


class TestProblem(unittest.TestCase):
    def setUp(self):
        self.problems = [ShallowProblem.synthetic(d=1, N=16),
                         ShallowProblem.synthetic(d=2, N=12, act="gelu", m=2),      # N not a power of two
                         ShallowProblem.synthetic(d=2, N=8, act="sin", k=2)]

    def test_dimensions(self):
        p = self.problems[1]
        self.assertEqual((p.d, p.m, p.N, p.k, p.p), (2, 2, 12, 4, 8))
        self.assertTrue(np.array_equal(p.P[:, 0], -p.Q[:, 0]) and np.array_equal(p.P[:, 1], p.Q[:, 1]))

    def test_spec_round_trip(self):
        for p in self.problems:
            q = ShallowProblem.from_spec(p.spec())
            for name in ("Z", "y", "P", "Q", "lo0", "hi0"):
                self.assertTrue(np.array_equal(getattr(p, name), getattr(q, name)))
            self.assertEqual((p.act_name, p.eps2, p.mu, p.m), (q.act_name, q.eps2, q.mu, q.m))

    def test_spec_without_data_names_a_synthetic_instance(self):
        spec = dict(d=1, m=1, N=16, k=4, act="relu", eps2=1 / 64, mu=1 / 128, R=2.0, seed=0)
        self.assertTrue(np.array_equal(ShallowProblem.from_spec(spec).Z, self.problems[0].Z))

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            ShallowProblem(np.zeros((4, 2)), np.zeros(4), np.zeros((1, 3)), np.zeros((1, 3)))
        with self.assertRaises(ValueError):
            ShallowProblem(np.zeros((4, 2)), np.zeros(4), np.zeros((0, 2)), np.zeros((0, 2)))
        with self.assertRaises(ValueError):
            ShallowProblem(np.zeros((4, 2)), np.array([0, 1, np.nan, 0]), np.zeros((1, 2)), np.zeros((1, 2)))

    def test_enclosures_contain_floating_point_values(self):
        rng = np.random.default_rng(2)
        for p in self.problems:
            lo = rng.uniform(-2, 1.5, size=(20, p.p))
            hi = lo + rng.uniform(0, 0.5, size=(20, p.p)) * (rng.uniform(size=(20, 1)) < 0.7)
            g, gg = p.loss_iv(lo, hi, 1)
            f, fg = p.cons_iv(lo, hi, 1)
            e = p.enclose(lo, hi)
            for b in range(20):
                th = lo[b] + (hi[b] - lo[b]) * rng.uniform(size=p.p)
                v, dv = p.fl_loss(th)
                c, dc = p.fl_cons(th)
                tol = 1e-12
                self.assertTrue(g[0][b] - tol <= v <= g[1][b] + tol)
                self.assertTrue(e["gB"][0][b] - tol <= v <= e["gB"][1][b] + tol)
                self.assertTrue(np.all(gg[0][b] - tol <= dv) and np.all(dv <= gg[1][b] + tol))
                self.assertTrue(np.all(f[0][b] - tol <= c) and np.all(c <= f[1][b] + tol))
                self.assertTrue(np.all(e["fB"][0][b] - tol <= c) and np.all(c <= e["fB"][1][b] + tol))
                self.assertTrue(np.all(fg[0][b] - tol <= dc) and np.all(dc <= fg[1][b] + tol))

    def test_tensors_agree_with_floating_point(self):
        for p in self.problems:
            torch.manual_seed(0)
            model = network(p.d, p.m, p.act_name, dtype=torch.float64)
            th = get_parameters(model)
            self.assertAlmostEqual(float(p.objective(model)), p.fl_loss(th)[0], places=10)
            self.assertTrue(np.allclose(p.constraints(model).detach().numpy(), -p.fl_cons(th)[0], atol=1e-10))
            self.assertLess(agreement(p, model), 1e-10)

    def test_gradients_flow(self):
        p = self.problems[0]
        model = network(p.d, p.m, p.act_name)
        (p.objective(model) + p.constraints(model).sum()).backward()
        self.assertTrue(all(par.grad is not None for par in model.parameters()))


class TestNetwork(unittest.TestCase):
    def test_parameters_round_trip(self):
        model = network(3, 2, "gelu", dtype=torch.float64)
        theta = np.arange(10, dtype=float) / 8
        set_parameters(model, theta)
        self.assertTrue(np.array_equal(get_parameters(model), theta))
        first, second = layers(model)
        self.assertTrue(np.array_equal(first.weight.detach().numpy(), theta[:6].reshape(2, 3)))
        self.assertTrue(np.array_equal(second.weight.detach().numpy().ravel(), theta[8:]))

    def test_single_precision_is_read_exactly(self):
        model = network(2, 1)
        theta = get_parameters(model)
        self.assertEqual(theta.dtype, np.float64)
        self.assertTrue(np.array_equal(theta.astype(np.float32), theta))

    def test_other_structures_are_rejected(self):
        with self.assertRaises(ValueError):
            get_parameters(torch.nn.Sequential(torch.nn.Linear(2, 1)))
        with self.assertRaises(ValueError):
            get_parameters(torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1)))
        with self.assertRaises(ValueError):
            set_parameters(network(2, 1), np.zeros(5))

    def test_wrong_activation_is_detected(self):
        p = ShallowProblem.synthetic(d=1, N=16, act="relu")
        torch.manual_seed(0)
        model = network(1, 1, "sin", dtype=torch.float64)
        set_parameters(model, [1.5, -0.5, 1.0])
        with self.assertRaises(ValueError):
            certify(p, model=model)


class TestCertify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = ShallowProblem.synthetic(d=1, N=32)
        cls.report = certify(cls.problem)

    def test_bounds(self):
        r = self.report
        self.assertTrue(r.complete and r.rigorous)
        self.assertLessEqual(r.lower, r.upper)
        self.assertLessEqual(r.gap, 1.01e-4)
        # any two valid pairs of bounds on the same minimum are consistent
        self.assertLessEqual(r.lower, KNOWN_UPPER)
        self.assertGreaterEqual(r.upper, KNOWN_LOWER)
        self.assertIn("checked lower bound", str(r))

    def test_checker_derives_the_bounds_from_the_certificate_alone(self):
        cert = self.report.certificate
        self.assertEqual(check(cert)["beta"], self.report.lower)
        self.assertEqual(upper_bound(cert.problem(), cert.theta), self.report.upper)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "certificate.npz")
            self.report.certificate.save(path)
            cert = Certificate.load(path)
        self.assertEqual(check(cert)["beta"], self.report.lower)
        self.assertEqual(upper_bound(cert.problem(), cert.theta), self.report.upper)

    def test_file_records_its_format_and_the_kind_of_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "certificate.npz")
            self.report.certificate.save(path)
            with np.load(path, allow_pickle=False) as z:
                fields = {name: z[name] for name in z.files}
            spec = json.loads(str(fields["spec"]))
            self.assertEqual(int(fields["format"]), 1)
            self.assertEqual(spec["kind"], "shallow")
            for changes in (dict(format=2), dict(format=None), dict(spec=json.dumps({**spec, "kind": "deep"}))):
                altered = {name: value for name, value in {**fields, **changes}.items() if value is not None}
                np.savez_compressed(path, **altered)
                with self.assertRaises(CertificateError, msg=str(list(changes))):
                    Certificate.load(path)

    def _copy(self):
        c = self.report.certificate
        return Certificate(spec=c.spec, parent=c.parent.copy(), side=c.side.copy(), dim=c.dim.copy(),
                           infeas=c.infeas.copy(), lam=c.lam.copy(), theta=c.theta.copy())

    def test_wrong_multipliers_give_a_weaker_bound_and_not_a_false_one(self):
        cert = self._copy()
        cert.lam = cert.lam * 3.0 + 0.5
        self.assertLessEqual(check(cert)["beta"], KNOWN_UPPER)
        cert.lam[:] = 0.0
        self.assertLess(check(cert)["beta"], self.report.lower)

    def test_negative_multiplier_is_rejected(self):
        cert = self._copy()
        leaf = np.setdiff1d(np.arange(cert.nodes), cert.parent)
        cert.lam[leaf[cert.infeas[leaf] < 0][0], 0] = -1.0
        with self.assertRaises(CertificateError):
            check(cert)

    def test_false_infeasibility_is_rejected(self):
        cert = self._copy()
        leaf = np.setdiff1d(np.arange(cert.nodes), cert.parent)
        cert.infeas[leaf] = 0                       # every leaf is claimed to be infeasible
        with self.assertRaises(CertificateError):
            check(cert)

    def test_incomplete_tree_is_rejected(self):
        cert = self._copy()
        for name in ("parent", "side", "dim", "infeas", "lam"):
            setattr(cert, name, getattr(cert, name)[:-1])   # one leaf is removed: Theta is no longer covered
        with self.assertRaises(CertificateError):
            check(cert)

    def test_infeasible_point_is_not_an_upper_bound(self):
        self.assertEqual(upper_bound(self.problem, np.array([0.5, 0.3, 0.4])), np.inf)
        self.assertEqual(upper_bound(self.problem, np.array([0.0, 0.0, 3.0])), np.inf)   # outside the box
        self.assertEqual(upper_bound(self.problem, np.array([0.0, 0.0, np.nan])), np.inf)


class TestSolverOutput(unittest.TestCase):
    """The output of other solvers: points, dual variables and claimed lower bounds."""

    @classmethod
    def setUpClass(cls):
        cls.problem = ShallowProblem.synthetic(d=1, N=16)
        cls.reference = certify(cls.problem)

    def test_feasible_point(self):
        theta = np.array([1.0, 0.125, 0.0])        # the output is zero everywhere
        r = certify(self.problem, theta=theta)
        self.assertTrue(r.point["feasible"])
        self.assertGreaterEqual(r.suboptimality, r.point["value"][1] - r.upper)
        self.assertLessEqual(r.upper, r.point["upper"])
        self.assertLessEqual(r.lower, self.reference.upper)

    def test_infeasible_point(self):
        r = certify(self.problem, theta=[0.5, 0.3, 0.4])
        self.assertTrue(r.point["infeasible"] and not r.point["feasible"])
        self.assertGreater(r.point["violation"][0], 0)
        self.assertIsNone(r.suboptimality)
        self.assertIn("infeasible", str(r))

    def test_point_outside_the_box(self):
        a = assess(self.problem, [0.0, 0.0, 2.5])
        self.assertFalse(a["inside"] or a["feasible"])

    def test_good_point_and_duals_are_used(self):
        ref = self.reference
        r = certify(self.problem, theta=ref.theta, duals=torch.as_tensor(ref.search["lam_star"]), n_starts=0)
        self.assertTrue(r.complete)
        self.assertLessEqual(r.upper, ref.upper)
        self.assertLessEqual(r.suboptimality, 1.01e-4)

    def test_claimed_lower_bounds(self):
        ref = self.reference
        r = certify(self.problem, theta=ref.theta, lower_bound=ref.lower - 1e-3)
        self.assertEqual(r.claim, "confirmed")
        self.assertGreaterEqual(r.lower, ref.lower - 1e-3)
        r = certify(self.problem, theta=ref.theta, lower_bound=ref.upper + 1e-3)
        self.assertEqual(r.claim, "refuted")
        r = certify(self.problem, lower_bound=ref.upper - 1e-9, max_nodes=200, n_starts=0)
        self.assertIn(r.claim, ("undecided", "refuted"))

    def test_limits_leave_valid_bounds(self):
        r = certify(self.problem, max_nodes=300)
        self.assertFalse(r.complete)
        self.assertLessEqual(r.lower, self.reference.upper)
        self.assertGreaterEqual(r.upper, self.reference.lower)

    def test_training_with_a_dual_optimiser(self):
        p = self.problem
        torch.manual_seed(1)
        model = network(p.d, p.m, p.act_name)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        dual = ALM(m=p.k, lr=0.05, is_ineq=True)
        for _ in range(200):
            lgr = dual.forward_update(p.objective(model), p.constraints(model))
            lgr.backward()
            optimizer.step()
            optimizer.zero_grad()
        r = certify(p, model=model, duals=dual.duals)
        self.assertTrue(np.array_equal(get_parameters(model).astype(np.float32), get_parameters(model)))
        self.assertLessEqual(r.lower, self.reference.upper)
        self.assertGreaterEqual(r.upper, self.reference.lower)
        if r.point["feasible"]:
            self.assertGreaterEqual(r.point["value"][1], r.lower)

    def test_search_alone(self):
        res = solve(self.problem, max_nodes=100, n_starts=0)
        self.assertEqual(len(res["tree"]["parent"]), res["nodes"])


class TestSmoothActivations(unittest.TestCase):
    def test_gelu_and_sine(self):
        for act in ("gelu", "sin"):
            p = ShallowProblem.synthetic(d=1, N=8, act=act)
            r = certify(p, max_nodes=4000)
            self.assertEqual(r.rigorous, ia.have_arb())
            self.assertLessEqual(r.lower, r.upper)

    @unittest.skipUnless(ia.have_arb(), "python-flint is not installed")
    def test_modes_agree(self):
        p = ShallowProblem.synthetic(d=1, N=8, act="gelu")
        cert = certify(p, max_nodes=2000).certificate
        self.assertAlmostEqual(check(cert, mode="arb")["beta"], check(cert, mode="fast")["beta"], places=7)


class TestMinibex(unittest.TestCase):
    def test_text(self):
        p = ShallowProblem.synthetic(d=2, N=4, m=2, k=1)
        self.assertEqual(minibex.names(p), ["w0_0", "w0_1", "w1_0", "w1_1", "b0", "b1", "a0", "a1"])
        text = minibex.problem(p)
        self.assertTrue(text.startswith("variables\n") and text.endswith("end\n"))
        self.assertEqual(text.count("<="), 1)
        self.assertNotIn("end", minibex.lagrangian(p))
        with self.assertRaises(ValueError):
            minibex.problem(ShallowProblem.synthetic(d=1, N=4, act="gelu"))


@unittest.skipUnless(ibex.available(), "ibexopt was not found")
class TestIbexOpt(unittest.TestCase):
    def test_output_is_certified(self):
        p = ShallowProblem.synthetic(d=1, N=16)
        out = ibex.solve(p, time_limit=120)
        self.assertEqual(out["status"], "optimization successful")
        r = certify(p, theta=out["theta"], lower_bound=out["lower"])
        self.assertEqual(r.claim, "confirmed")
        self.assertGreaterEqual(out["upper"], r.lower)


@unittest.skipUnless(ibex.available(pieces=True), "ibex_pieces was not found")
class TestIbexPieces(unittest.TestCase):
    def test_pieces(self):
        p = ShallowProblem.synthetic(d=1, N=16)
        r = certify(p)
        for how in ibex.CHECKS:
            self.assertTrue(ibex.check_pieces(r.certificate, how)["all_proved"], how)
        self.assertEqual(ibex.evaluate(p, r.theta)["upper"] < np.inf, True)


@unittest.skipUnless(maingo.available(), "maingopy is not installed")
class TestMaingo(unittest.TestCase):
    def test_output_and_pieces(self):
        p = ShallowProblem.synthetic(d=1, N=16, act="gelu")
        out = maingo.solve(p, time_limit=120)
        r = certify(p, theta=out["theta"], lower_bound=out["lower"])
        self.assertEqual(r.claim, "confirmed")
        self.assertTrue(maingo.check_pieces(r.certificate, last=20)["all_proved"])


if __name__ == "__main__":
    unittest.main()
