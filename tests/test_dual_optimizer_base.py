"""
Tests for the shared DualOptimizer base class.

Covers constraint-input normalization and validation, group names, and
per-group state (checkpointing, momentum buffers).
"""

import unittest

import torch


from humancompatible.train.dual_optim import ALM, PBM, iALM, nuPI
from humancompatible.train.dual_optim.base import DualOptimizer

LOSS = torch.tensor(5.0)


def _all_optimizers(m=5, **kw):
    """One instance of every dual optimizer, each with a single group of size m."""
    return [
        ALM(m=m, lr=0.1, **kw),
        iALM(m=m, penalty=1.0, sigma=1.0, gamma=1.0, **kw),
        nuPI(m=m, nu=0.5, ki=0.1, kp=1.0, **kw),
        PBM(m=m, **kw),
    ]


def _two_group(cls):
    """A two-group optimizer of sizes 2 and 3, named 'a' and 'b'."""
    if cls is ALM:
        opt = ALM(m=2, lr=0.1)
        opt.add_constraint_group(m=3, lr=0.2, name="b")
    elif cls is iALM:
        opt = iALM(m=2, penalty=1.0, sigma=1.0, gamma=1.0)
        opt.add_constraint_group(m=3, penalty=1.0, sigma=1.0, gamma=1.0, name="b")
    elif cls is nuPI:
        opt = nuPI(m=2, nu=0.5, ki=0.1, kp=1.0)
        opt.add_constraint_group(m=3, nu=0.5, ki=0.1, kp=1.0, name="b")
    else:
        opt = PBM(m=2)
        opt.add_constraint_group(m=3, name="b")
    opt.param_groups[0]["name"] = "a"
    return opt


def _one_group(cls, **kw):
    """A single-group optimizer of `cls` with unit step sizes."""
    if cls is ALM:
        return ALM(m=1, lr=1.0, **kw)
    if cls is iALM:
        return iALM(m=1, penalty=1.0, sigma=1.0, gamma=1e6, **kw)
    if cls is nuPI:
        return nuPI(m=1, nu=0.0, ki=1.0, kp=0.0, **kw)
    return PBM(m=1, **kw)


class TestInheritance(unittest.TestCase):
    def test_all_dual_optimizers_share_the_base(self):
        for opt in _all_optimizers():
            self.assertIsInstance(opt, DualOptimizer)
            self.assertIsInstance(opt, torch.optim.Optimizer)

    def test_step_is_update_alias(self):
        c = torch.tensor([1.0, 2.0, 3.0])
        for via_step, via_update in zip(_all_optimizers(m=3), _all_optimizers(m=3)):
            via_step.step(c)
            via_update.update(c)
            self.assertTrue(
                torch.equal(via_step.duals, via_update.duals),
                type(via_step).__name__,
            )

    def test_m_and_names_properties(self):
        for cls in (ALM, iALM, nuPI, PBM):
            opt = _two_group(cls)
            self.assertEqual(opt.m, 5, cls.__name__)
            self.assertEqual(opt.names, ["a", "b"], cls.__name__)

    def test_groups_get_default_names(self):
        opt = ALM(m=2, lr=0.1)
        opt.add_constraint_group(m=3, lr=0.2)
        self.assertEqual(opt.names, ["group0", "group1"])


class TestGatherConstraints(unittest.TestCase):
    """The three accepted input forms must agree, and mistakes must be caught."""

    def test_sequence_form_matches_flat_form(self):
        flat = torch.tensor([1.0, 2.0, 10.0, 20.0, 30.0])
        parts = [torch.tensor([1.0, 2.0]), torch.tensor([10.0, 20.0, 30.0])]
        for cls in (ALM, iALM, nuPI, PBM):
            a, b = _two_group(cls), _two_group(cls)
            la = a.update_forward(LOSS, flat)
            lb = b.update_forward(LOSS, parts)
            self.assertTrue(torch.equal(la, lb), cls.__name__)
            self.assertTrue(torch.equal(a.duals, b.duals), cls.__name__)

    def test_mapping_form_matches_flat_form(self):
        flat = torch.tensor([1.0, 2.0, 10.0, 20.0, 30.0])
        mapping = {"b": torch.tensor([10.0, 20.0, 30.0]), "a": torch.tensor([1.0, 2.0])}
        for cls in (ALM, iALM, nuPI, PBM):
            a, b = _two_group(cls), _two_group(cls)
            la = a.update_forward(LOSS, flat)
            lb = b.update_forward(LOSS, mapping)
            self.assertTrue(torch.equal(la, lb), cls.__name__)
            self.assertTrue(torch.equal(a.duals, b.duals), cls.__name__)

    def test_mapping_is_order_independent(self):
        # The point of the mapping form: the caller's ordering cannot silently
        # attach a dual to the wrong constraint.
        forward = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0, 4.0, 5.0])}
        reverse = {"b": torch.tensor([3.0, 4.0, 5.0]), "a": torch.tensor([1.0, 2.0])}
        a, b = _two_group(ALM), _two_group(ALM)
        a.update(forward)
        b.update(reverse)
        self.assertTrue(torch.equal(a.duals, b.duals))

    def test_flat_form_is_not_copied(self):
        # The returned tensor must keep the caller's autograd graph.
        opt = ALM(m=3, lr=0.1)
        c = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        lagrangian = opt.forward(LOSS, c)
        lagrangian.backward()
        self.assertIsNotNone(c.grad)

    def test_wrong_flat_length_raises(self):
        for cls in (ALM, iALM, nuPI, PBM):
            opt = _two_group(cls)
            with self.assertRaises(ValueError, msg=cls.__name__):
                opt.update(torch.tensor([1.0, 2.0, 3.0]))
            with self.assertRaises(ValueError, msg=cls.__name__):
                opt.update(torch.ones(6))

    def test_wrong_sequence_arity_raises(self):
        opt = _two_group(ALM)
        with self.assertRaises(ValueError):
            opt.update([torch.ones(2)])
        with self.assertRaises(ValueError):
            opt.update([torch.ones(2), torch.ones(3), torch.ones(1)])

    def test_wrong_sequence_group_size_raises(self):
        opt = _two_group(ALM)
        with self.assertRaises(ValueError):
            opt.update([torch.ones(3), torch.ones(2)])

    def test_bad_mapping_keys_raise(self):
        opt = _two_group(ALM)
        with self.assertRaises(ValueError):
            opt.update({"a": torch.ones(2)})  # missing 'b'
        with self.assertRaises(ValueError):
            opt.update({"a": torch.ones(2), "b": torch.ones(3), "c": torch.ones(1)})

    def test_scalar_constraint_is_promoted(self):
        for opt in _all_optimizers(m=1):
            lagrangian = opt.update_forward(LOSS, torch.tensor(0.25))
            self.assertEqual(lagrangian.shape, ())
            self.assertEqual(len(opt.duals), 1)


class TestGroupState(unittest.TestCase):
    def test_multi_group_state_dict_roundtrips(self):
        # PyTorch numbers params globally across groups, so the second group's
        # state must not be looked up by its index within the group.
        for cls in (ALM, iALM, nuPI, PBM):
            src = _two_group(cls)
            src.update(torch.tensor([1.0, 2.0, 10.0, 20.0, 30.0]))
            state = src.state_dict()

            dst = _two_group(cls)
            dst.load_state_dict(state)
            self.assertTrue(torch.equal(dst.duals, src.duals), cls.__name__)
            if isinstance(src, PBM):
                self.assertTrue(torch.equal(dst.penalties, src.penalties))

    def test_defaults_carry_no_tensor_state(self):
        # A tensor left in `defaults` would be shared by reference with every
        # group added later, silently aliasing their momentum buffers.
        for opt in _all_optimizers(m=3, **{}):
            for key, value in opt.defaults.items():
                self.assertNotIsInstance(
                    value, torch.Tensor, f"{type(opt).__name__}.defaults[{key!r}]"
                )

    def test_momentum_buffers_are_not_shared_between_groups(self):
        opt = ALM(m=2, lr=0.1, momentum=0.9)
        opt.add_constraint_group(m=3, lr=0.1, momentum=0.9)
        a, b = opt.param_groups[0], opt.param_groups[1]
        self.assertIsNot(a["momentum_buffer"], b["momentum_buffer"])
        opt.update(torch.tensor([1.0, 1.0, 5.0, 5.0, 5.0]))
        self.assertFalse(torch.equal(a["momentum_buffer"], b["momentum_buffer"][:2]))


class TestInequalityPenalty(unittest.TestCase):
    """Inequality groups get the HPR term, equality groups the plain quadratic.

    A raw quadratic on an inequality constraint also penalises being strictly
    feasible and pulls feasible iterates back onto the boundary; HPR drops a
    constraint's pull once ``y + rho*c <= 0``.
    """

    LOSS = torch.tensor(1.0)
    C = torch.tensor([-1.0, 3.0])  # one satisfied, one violated

    def test_violated_inequality_does_get_penalty_gradient(self):
        opt = ALM(m=1, lr=0.1, penalty=2.0, init_duals=0.5, is_ineq=True)
        c = torch.tensor([3.0], requires_grad=True)
        opt.forward(self.LOSS, c).backward()
        # HPR gradient [y + rho*c]_+ = 0.5 + 2*3
        self.assertAlmostEqual(c.grad.item(), 6.5, places=6)


    def test_penalty_zero_short_circuits(self):
        for opt in (
            ALM(m=2, lr=0.1, penalty=0.0, init_duals=0.5, is_ineq=True),
            nuPI(m=2, nu=0.5, ki=0.1, kp=1.0, init_duals=0.5, is_ineq=True),
        ):
            got = opt.forward(self.LOSS, self.C)
            self.assertAlmostEqual(got.item(), 1.0 + 1.0, places=6, msg=type(opt).__name__)


class TestDistributedAvailableEverywhere(unittest.TestCase):
    """Every dual optimizer accepts a process group."""

    def setUp(self):
        # The sentinel process group cannot answer get_world_size.
        from unittest.mock import patch
        p = patch("torch.distributed.get_world_size", return_value=1)
        p.start()
        self.addCleanup(p.stop)

    def test_process_group_accepted_and_used(self):
        from unittest.mock import patch

        sentinel = object()
        reduced = torch.tensor([2.0, 4.0, 6.0])

        def fake_all_reduce(tensor, **kwargs):
            tensor.copy_(reduced)

        for cls, kw in (
            (ALM, dict(lr=0.1)),
            (iALM, dict(penalty=1.0, sigma=1.0, gamma=1.0)),
            (nuPI, dict(nu=0.5, ki=0.1, kp=1.0)),
            (PBM, dict()),
        ):
            opt = cls(m=3, process_group=sentinel, **kw)
            local = torch.tensor([1.0, 1.0, 1.0])
            with patch("torch.distributed.all_reduce", side_effect=fake_all_reduce) as mock:
                opt.update(local)
            mock.assert_called_once()
            # the caller's tensor must not be touched
            self.assertTrue(torch.equal(local, torch.ones(3)), cls.__name__)

    def test_lagrangian_uses_local_constraints(self):
        # Duals follow the reduced values; the surrogate must keep the local ones
        # so autograd still sees this rank's dependence on the parameters.
        from unittest.mock import patch

        reduced = torch.tensor([2.0, 4.0, 6.0])
        opt = nuPI(m=3, nu=0.0, ki=0.1, kp=0.0, process_group=object())
        local = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
        with patch("torch.distributed.all_reduce", side_effect=lambda t, **kw: t.copy_(reduced)):
            lagrangian = opt.update_forward(LOSS, local)
        expected = LOSS + opt.duals @ local
        self.assertTrue(torch.allclose(lagrangian, expected))


class TestAddedGroupSettings(unittest.TestCase):
    """Groups added later inherit the optimizer's settings, per group."""

    def test_equality_group_after_inequality_group_can_go_negative(self):
        # The first group's clipped lower bound (0) must not leak into an
        # equality group added after it.
        for cls in (ALM, iALM, nuPI):
            opt = _one_group(cls, is_ineq=True)
            opt.add_constraint_group(m=1, is_ineq=False)
            opt.update(torch.tensor([-1.0, -1.0]))
            self.assertEqual(opt.duals[0].item(), 0.0, cls.__name__)
            self.assertLess(opt.duals[1].item(), 0.0, cls.__name__)

    def test_added_group_follows_optimizer_device(self):
        for cls in (ALM, iALM, nuPI, PBM):
            opt = _one_group(cls, device="meta")
            opt.add_constraint_group(m=1)
            for group in opt.param_groups:
                for t in group["params"]:
                    self.assertEqual(t.device.type, "meta", cls.__name__)

    def test_ialm_added_group_inherits_settings(self):
        opt = iALM(m=1, penalty=0.05, sigma=1.5, gamma=2.0, momentum=0.9, is_ineq=True)
        opt.add_constraint_group(m=1)
        g = opt.param_groups[1]
        self.assertAlmostEqual(g["penalty"].item(), 0.05, places=6)
        self.assertAlmostEqual(g["sigma"].item(), 1.5, places=6)
        self.assertAlmostEqual(g["gamma"].item(), 2.0, places=6)
        self.assertEqual(g["momentum"], 0.9)
        self.assertEqual(g["dampening"], 0.9)  # EMA, as for the first group
        self.assertTrue(g["is_ineq"])

    def test_nupi_added_group_inherits_is_ineq(self):
        opt = nuPI(m=1, is_ineq=True)
        opt.add_constraint_group(m=1)
        self.assertTrue(opt.param_groups[1]["is_ineq"])


class TestConstraintAndDualInputs(unittest.TestCase):
    def test_column_vector_constraints_match_flat(self):
        for cls in (ALM, iALM, nuPI, PBM):
            a, b = _two_group(cls), _two_group(cls)
            flat = torch.tensor([1.0, 2.0, 10.0, 20.0, 30.0])
            la = a.update_forward(LOSS, flat)
            lb = b.update_forward(LOSS, flat.reshape(-1, 1))
            self.assertTrue(torch.equal(la, lb), cls.__name__)
            self.assertTrue(torch.equal(a.duals, b.duals), cls.__name__)

    def test_init_duals_tensor_is_copied(self):
        init = torch.zeros(2)
        opt = ALM(m=2, lr=1.0, init_duals=init)
        opt.update(torch.ones(2))
        self.assertTrue(torch.equal(init, torch.zeros(2)))
        self.assertTrue(torch.equal(opt.duals, torch.ones(2)))

    def test_list_of_tensors_keeps_the_graph(self):
        w = torch.tensor([0.3, 0.2], requires_grad=True)
        for form in ({"a": [2 * w[0], 2 * w[1]]}, [[2 * w[0], 2 * w[1]]]):
            w.grad = None
            opt = ALM(m=2, lr=0.1, init_duals=1.0, name="a")
            opt.forward(torch.tensor(0.0), form).backward()
            self.assertTrue(torch.equal(w.grad, torch.tensor([2.0, 2.0])))

    def test_numpy_scalar_init_duals_keeps_default_dtype(self):
        import numpy as np

        opt = ALM(m=2, init_duals=np.float64(0.5))
        self.assertEqual(opt.duals.dtype, torch.get_default_dtype())

    def test_init_duals_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ALM(m=5, init_duals=torch.zeros(3))

    def test_init_duals_dtype_and_device_are_kept(self):
        opt = ALM(m=2, init_duals=torch.zeros(2, dtype=torch.float64))
        self.assertEqual(opt.duals.dtype, torch.float64)
        loss, c = torch.tensor(1.0, dtype=torch.float64), torch.ones(2, dtype=torch.float64)
        opt.update_forward(loss, c)  # must not hit a Float/Double mismatch
        opt = ALM(m=2, init_duals=torch.zeros(2), device="meta")
        self.assertEqual(opt.duals.device.type, "meta")


class TestGroupNames(unittest.TestCase):
    def test_first_group_can_be_named(self):
        for cls in (ALM, iALM, nuPI, PBM):
            opt = _one_group(cls, name="first")
            opt.add_constraint_group(m=2, name="second")
            self.assertEqual(opt.names, ["first", "second"], cls.__name__)
            opt.update({"second": torch.zeros(2), "first": torch.zeros(1)})

    def test_duals_by_group_returns_live_tensors(self):
        opt = ALM(m=1, lr=1.0, name="a")
        opt.add_constraint_group(m=2, name="b")
        opt.update(torch.tensor([1.0, 2.0, 3.0]))
        by_group = opt.duals_by_group
        self.assertEqual(list(by_group), ["a", "b"])
        self.assertTrue(torch.equal(by_group["b"], torch.tensor([2.0, 3.0])))
        by_group["a"].fill_(7.0)
        self.assertEqual(opt.duals[0].item(), 7.0)

    def test_duplicate_group_name_raises(self):
        with self.assertRaises(ValueError):
            ALM(m=1, name="group1").add_constraint_group(m=1)


if __name__ == "__main__":
    unittest.main()
