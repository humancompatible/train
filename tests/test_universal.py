import os
import subprocess
import sys
import unittest
from fractions import Fraction

import numpy as np

from humancompatible.train.certify import ShallowProblem

try:
    import mpmath
    import sympy
    from humancompatible.train.certify.universal import complexity, evaluate, psatz, wpsatz
    from humancompatible.train.certify.universal import delta, make_function, nu, rho, sigma, xi
    from humancompatible.train.certify.universal.length import distinct_subterms, length, unevaluated
except ImportError:
    sympy = None

needs_sympy = unittest.skipIf(sympy is None, "SymPy is not installed")

# A lower bound on the global minimum of ShallowProblem.synthetic(d=1, N=32), from a checked certificate
KNOWN_LOWER = 0.15757176874364656


def points(k, n, seed):
    """Values of (z_0, ..., z_k) that are dyadic rationals, some of them zero and some of them small."""
    rng = np.random.default_rng(seed)
    z = np.round(rng.uniform(-2, 2, size=(k + 1, n)) * 1024) / 1024
    kind = rng.integers(0, 4, size=(k + 1, n))
    z[kind == 0] = 0.0
    small = np.round(rng.uniform(-1, 1, size=(k + 1, n)) * 64) / 65536
    z[kind == 1] = small[kind == 1]
    return z


def fractions(z):
    return np.frompyfunc(Fraction, 1, 1)(z)


class TestImport(unittest.TestCase):
    def test_certify_does_not_import_sympy(self):
        code = ("import sys; sys.modules['sympy'] = None; import humancompatible.train.certify as c; "
                "c.ShallowProblem.synthetic(d=1, N=8, k=1)")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


@needs_sympy
class TestSymbols(unittest.TestCase):
    def test_arity(self):
        x, y = sympy.symbols("x y")
        for f in (sigma, rho, xi, delta):
            self.assertEqual(f(x).args, (x,))
            with self.assertRaises(TypeError):
                f(x, y)
        self.assertEqual(nu(x, y).args, (x, y))
        with self.assertRaises(TypeError):
            nu(x)
        t = make_function("t", 3)
        with self.assertRaises(TypeError):
            t(x, y)

    def test_terms_are_not_rewritten(self):
        x = sympy.symbols("x")
        self.assertEqual(sigma(rho(x)).func, sigma)
        self.assertNotEqual(sigma(rho(x)), x)


@needs_sympy
class TestEvaluate(unittest.TestCase):
    def test_inverse_of_zero_is_zero(self):
        x = sympy.symbols("x")
        out = evaluate.evaluate(1 / x, {x: np.array([-2.0, 0.0, 4.0])})
        self.assertTrue(np.array_equal(out, [-0.5, 0.0, 0.25]))
        self.assertEqual(evaluate.evaluate(x ** -2, {x: 0}, arithmetic="fraction", functions="relu"), 0)
        self.assertEqual(evaluate.evaluate(x ** -2, {x: 2}, arithmetic="fraction", functions="relu"), Fraction(1, 4))
        with unevaluated():
            quotient = x / x
        self.assertEqual(evaluate.evaluate(quotient, {x: 0.0}), 0.0)
        self.assertEqual(evaluate.evaluate(quotient, {x: 3.0}), 1.0)

    def test_empty_sum(self):
        g = sympy.symbols("g")
        self.assertEqual(evaluate.evaluate(psatz.h(g, ()), {g: 1.0}), 0.0)

    def test_interpretations(self):
        x, y = sympy.symbols("x y")
        terms = [sigma(x), rho(x), xi(x), delta(x), nu(x, y)]
        main = evaluate.evaluate(terms, {x: -3.0, y: 4.0})
        self.assertEqual([float(v) for v in main], [9.0, np.sqrt(3.0), 0.0, 2 * np.sqrt(10.0), 2.0])
        relu = evaluate.evaluate(terms, {x: -3, y: 4}, functions="relu", arithmetic="fraction")
        self.assertEqual(relu, [0, 0, 0, 1, 4])
        high = evaluate.evaluate(rho(x), {x: 2}, arithmetic="mpmath", digits=60)
        self.assertLess(abs(high * high - 2), 1e-58)

    def test_errors(self):
        x, y = sympy.symbols("x y")
        with self.assertRaises(KeyError):
            evaluate.evaluate(sigma(x) + y, {x: 1.0})
        with self.assertRaises(ValueError):
            evaluate.evaluate(rho(x), {x: 2}, arithmetic="fraction")
        with self.assertRaises(TypeError):
            evaluate.evaluate(sympy.sin(x), {x: 1.0})


@needs_sympy
class TestStrict(unittest.TestCase):
    def test_residual_and_positivity_in_exact_arithmetic(self):
        # ReLU type: t_0 + sum_i t_i z_i - z_0 = 1_F (-z_0)^+, and all t_i > 0 iff the point is not in F or z_0 > 0
        for k in range(4):
            z = fractions(points(k, 200, k))
            t0, ts, residual = evaluate.strict(z[0], list(z[1:]), functions="relu", arithmetic="fraction")
            in_F = np.all(z[1:] >= 0, axis=0)
            expected = np.where(in_F & (z[0] < 0), -z[0], Fraction(0))
            self.assertTrue(np.all(residual == expected))
            positive = np.all(np.array([t0, *ts]) > 0, axis=0)
            self.assertTrue(np.array_equal(positive, ~in_F | (z[0] > 0)))

    def test_residual_and_positivity_in_the_main_example(self):
        for k in range(4):
            z = points(k, 100, 10 + k)
            t0, ts, residual = evaluate.strict(z[0], list(z[1:]), arithmetic="mpmath", digits=60)
            in_F = np.all(z[1:] >= 0, axis=0)
            expected = 2 * in_F * np.maximum(-z[0], 0)
            self.assertLess(max(abs(r - e) for r, e in zip(residual, expected)), 1e-40)
            # the identity holds with all t_i positive iff the point is not in F or z_0 > 0; without
            # constraints t_0 = sqrt|z_0| is positive where z_0 < 0, and it is the identity that fails there
            positive = np.all(np.array([t0, *ts]) > 0, axis=0)
            holds = np.array([abs(r) < 1e-40 for r in residual])
            self.assertTrue(np.array_equal(positive & holds, ~in_F | (z[0] > 0)))
            if k > 0:
                self.assertTrue(np.array_equal(positive, ~in_F | (z[0] > 0)))
            _, _, in_floats = evaluate.strict(z[0], list(z[1:]))
            self.assertLess(np.abs(in_floats - expected).max(), 1e-12)

    def test_on_a_training_problem(self):
        problem = ShallowProblem.synthetic(d=1, N=32, k=4)
        rng = np.random.default_rng(0)
        thetas = rng.uniform(problem.lo0, problem.hi0, size=(40, problem.p))
        g = np.array([problem.fl_loss(th)[0] for th in thetas])
        f = np.array([problem.fl_cons(th)[0] for th in thetas])
        beta = 0.15
        self.assertLess(beta, KNOWN_LOWER)
        t0, ts, residual = evaluate.strict(g - beta, list(f.T), arithmetic="mpmath", digits=40)
        self.assertLess(max(abs(r) for r in residual), 1e-30)
        self.assertTrue(all(t > 0 for t in t0) and all(t > 0 for row in ts for t in row))


@needs_sympy
class TestWeak(unittest.TestCase):
    def test_identity_and_zeros_in_exact_arithmetic(self):
        for k in range(4):
            z = fractions(points(k, 200, 20 + k))
            p, t0, ts, residual = evaluate.weak(z[0], list(z[1:]), functions="relu", arithmetic="fraction")
            self.assertTrue(np.all(residual == 0))
            self.assertTrue(np.all(p >= 0) and np.all(t0 >= 0) and all(np.all(t >= 0) for t in ts))
            in_F = np.all(z[1:] >= 0, axis=0)
            self.assertTrue(np.array_equal(p == 0, (z[0] == 0) | (in_F & (z[0] < 0))))

    def test_main_example(self):
        for k in range(3):
            z = points(k, 60, 30 + k)
            p, t0, ts, residual = evaluate.weak(z[0], list(z[1:]), digits=80)
            scale = [max(abs(a * a * b), abs(c * c), 1e-300) for a, b, c in zip(p, z[0], t0)]
            self.assertLess(max(abs(r) / s for r, s in zip(residual, scale)), 1e-40)
            in_F = np.all(z[1:] >= 0, axis=0)
            self.assertTrue(np.array_equal(p == 0, (z[0] == 0) | (in_F & (z[0] < 0))))
            # on F the term p is the 67th power of the positive part of z_0
            for value, z0 in zip(p[in_F & (z[0] > 0)], z[0][in_F & (z[0] > 0)]):
                with mpmath.workdps(80):
                    self.assertLess(abs(value / mpmath.mpf(z0) ** 67 - 1), 1e-40)

    def test_multipliers_have_the_gates(self):
        # the i-th multiplier is psi_1 Psi_2 psi_3 xi(-z_i); without the factor xi(-z_i) the identity fails
        g, fs = wpsatz.variables(2)
        common = wpsatz.psi_tilde_1(g, fs) * wpsatz.Psi_tilde_2(g, fs) * wpsatz.psi_tilde_3(g, fs)
        for t, f in zip(wpsatz.ttilde_is(g, fs), fs):
            self.assertEqual(t, common * xi(-f))
        one = Fraction(1)
        p, t0, ts, residual = evaluate.weak(one, [one], functions="relu", arithmetic="fraction")
        self.assertEqual((p, t0, ts[0], residual), (1, 1, 0, 0))
        self.assertEqual(evaluate.evaluate(common, {g: one, fs[0]: one, fs[1]: one}, functions="relu", arithmetic="fraction"), 1)


@needs_sympy
class TestLength(unittest.TestCase):
    def test_formulas(self):
        k = sympy.symbols("k")
        self.assertEqual(sympy.expand(complexity.spsatz(show=False) - (72 * k ** 3 + 232 * k ** 2 + 224 * k + 51)), 0)
        lhs, rhs = complexity.wpsatz(show=False)
        self.assertEqual(sympy.expand(lhs - (532 * k + 467)), 0)
        self.assertEqual(sympy.expand(rhs - (707 * k ** 2 + 1370 * k + 649)), 0)

    def test_terms_have_the_lengths_of_the_formulas(self):
        for k in (1, 2, 3):
            with unevaluated():
                g, fs = psatz.variables(k)
                strict = psatz.psatz(g, fs)
                lhs, rhs = wpsatz.sides(g, fs)
            self.assertEqual(length(strict), complexity.strict_lengths(k)["rhs"])
            self.assertEqual(length(lhs), complexity.weak_lengths(k)["lhs"])
            self.assertEqual(length(rhs), complexity.weak_lengths(k)["rhs"])

    def test_conventions(self):
        x, y = sympy.symbols("x y")
        with unevaluated():
            self.assertEqual(length(x / y), 4)
            self.assertEqual(length(x - y), 4)
            self.assertEqual(length(4 * x), 9)
            self.assertEqual(length(nu(x, sigma(y))), 4)
            self.assertEqual(length(sum([x, y, x])), 5)
        self.assertEqual(distinct_subterms(sigma(x) + sigma(x) * y), 5)


if __name__ == "__main__":
    unittest.main()
