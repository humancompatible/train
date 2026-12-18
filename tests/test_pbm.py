import unittest
import torch
from humancompatible.train.dual_optim import PBM
from humancompatible.train.dual_optim.barrier import quad_log, quad_log_der, quad_recipr, quad_recipr_der


class TestPBMInitialization(unittest.TestCase):
    """Test PBM initialization and error handling."""

    def test_init_with_scalar_duals(self):
        """Test initialization with scalar init_duals."""
        pbm = PBM(m=3, init_duals=0.5, init_penalties=10.0)
        self.assertTrue(torch.allclose(pbm.duals, torch.tensor([0.5, 0.5, 0.5])))
        self.assertTrue(torch.allclose(pbm.penalties, torch.tensor([10.0, 10.0, 10.0])))

    def test_init_with_tensor_duals(self):
        """Test initialization with tensor init_duals."""
        init_duals = torch.tensor([0.1, 0.2, 0.3])
        pbm = PBM(m=3, init_duals=init_duals, init_penalties=2.0)
        self.assertTrue(torch.allclose(pbm.duals, init_duals))

    def test_init_defaults_to_penalty_range(self):
        """Test that None init_penalties defaults to penalty_range upper bound."""
        pbm = PBM(m=3, penalty_range=(0.1, 50.0))
        self.assertTrue(torch.allclose(pbm.penalties, torch.tensor([50.0, 50.0, 50.0])))

    def test_init_missing_m_and_duals_raises_error(self):
        """Test that ValueError is raised when both m and init_duals are None."""
        with self.assertRaises(ValueError):
            PBM(m=None, init_duals=None)

    def test_init_with_device(self):
        """Test initialization on specific device."""
        device = 'cpu'
        pbm = PBM(m=3, device=device)
        self.assertEqual(pbm.duals.device.type, device)

    def test_init_invalid_pbf_raises_error(self):
        """Test that invalid pbf raises at construction, not at the first forward."""
        with self.assertRaises(ValueError):
            PBM(m=3, pbf='invalid_function')
        pbm = PBM(m=3)
        with self.assertRaises(ValueError):
            pbm.add_constraint_group(m=1, pbf='invalid_function')

    def test_init_nonpositive_penalties_raise(self):
        """A zero penalty gives NaN."""
        with self.assertRaises(ValueError):
            PBM(m=1, init_penalties=0.0)
        with self.assertRaises(ValueError):
            PBM(m=1, penalty_range=(0.0, 1.0))

    def test_init_duals_tensor_without_m(self):
        pbm = PBM(init_duals=torch.ones(3))
        self.assertEqual(len(pbm.duals), 3)
        self.assertEqual(len(pbm.penalties), 3)

    def test_augmented_lagrangian_pbf(self):
        pbm = PBM(m=2, pbf='augmented_lagrangian')
        lagrangian = pbm.update_forward(torch.tensor(1.0), torch.tensor([0.1, -0.1]))
        self.assertTrue(torch.isfinite(lagrangian))

    def test_init_invalid_penalty_update_raises_error(self):
        """Test that invalid penalty_update raises ValueError."""
        with self.assertRaises(ValueError):
            PBM(m=3, penalty_update='invalid_strategy')


class TestDualAndPenaltyBounds(unittest.TestCase):
    """Test that duals and penalties stay within specified bounds."""

    def test_penalties_clamped_to_range(self):
        """dimin with kappa=0.05 drops below the lower bound within three steps."""
        pbm = PBM(m=2, penalty_update='dimin', kappa=0.05, penalty_range=(0.1, 100.0))
        for _ in range(3):
            pbm.update_forward(torch.tensor(1.0), torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(pbm.penalties, torch.full((2,), 0.1))

    def test_duals_clamped_to_small_range(self):
        """A large violation pushes the duals past a small upper bound."""
        pbm = PBM(m=3, dual_range=(1e-6, 1e-3), init_duals=5e-4, init_penalties=1.0)
        pbm.update_forward(torch.tensor(1.0), torch.tensor([100.0, 100.0, 100.0]))
        torch.testing.assert_close(pbm.duals, torch.full((3,), 1e-3))



class TestPenaltyUpdateStrategies(unittest.TestCase):
    """Test different penalty update strategies."""

    def test_diminishing_penalty_is_geometric(self):
        """penalty_update='dimin' multiplies the penalties by kappa every step."""
        kappa = 0.8
        pbm = PBM(m=2, penalty_update='dimin', kappa=kappa, init_penalties=100.0, penalty_range=(0.1, 1000.0))
        for k in range(1, 6):
            pbm.update_forward(torch.tensor(1.0), torch.tensor([0.5, 0.5]))
            torch.testing.assert_close(pbm.penalties, torch.full((2,), 100.0 * kappa**k))

    def test_adaptive_penalty_responds_to_violations(self):
        """dimin_adapt: p <- kappa*p + (1-kappa)*p/phi'(c); const leaves p alone."""
        kappa, p0, c = 0.8, 10.0, torch.tensor([1.0])
        pbm_adapt = PBM(m=1, penalty_update='dimin_adapt', kappa=kappa, init_penalties=p0, penalty_range=(0.1, 100.0))
        pbm_const = PBM(m=1, penalty_update='const', init_penalties=p0, penalty_range=(0.1, 100.0))
        pbm_adapt.update_forward(torch.tensor(1.0), c)
        pbm_const.update_forward(torch.tensor(1.0), c)

        expected = kappa * p0 + (1 - kappa) * p0 / quad_log_der(c)
        torch.testing.assert_close(pbm_adapt.penalties, expected)
        torch.testing.assert_close(pbm_const.penalties, torch.tensor([p0]))



class TestBarrierFunctions(unittest.TestCase):
    """Test barrier function properties."""

    def test_quad_log_derivative_is_positive(self):
        """Test that quad_log derivative is positive on both sides of the boundary."""
        t = torch.tensor([-0.2, 0.0, 0.5])
        deriv = quad_log_der(t)
        self.assertTrue(torch.all(deriv > 0.0))

    def test_quad_recipr_derivative_is_positive(self):
        """Test that quad_recipr derivative is positive on both sides of the boundary."""
        t = torch.tensor([-0.2, 0.0, 0.3])
        deriv = quad_recipr_der(t)
        self.assertTrue(torch.all(deriv > 0.0))

    def test_barrier_functions_increase_with_violation(self):
        """Test that barrier functions penalize larger violations more."""
        t1 = torch.tensor([0.0])
        t2 = torch.tensor([0.5])
        
        log_v1 = quad_log(t1)
        log_v2 = quad_log(t2)
        self.assertTrue(log_v2 > log_v1)
        
        recipr_v1 = quad_recipr(t1)
        recipr_v2 = quad_recipr(t2)
        self.assertTrue(recipr_v2 > recipr_v1)

    def test_barrier_functions_zero_at_zero(self):
        """Test that barrier functions vanish at a zero constraint."""
        t = torch.tensor([0.0])
        log_val = quad_log(t)
        recipr_val = quad_recipr(t)
        
        # Both should be exactly 0 at t=0
        self.assertTrue(torch.allclose(log_val, torch.tensor([0.0]), atol=1e-6))
        self.assertTrue(torch.allclose(recipr_val, torch.tensor([0.0]), atol=1e-6))


class TestDualVariableUpdates(unittest.TestCase):
    """Test dual variable update mechanisms."""

    def test_dual_update_with_zero_gamma(self):
        """With gamma=0 the duals are replaced by phi'(c/p) * duals."""
        pbm = PBM(m=2, gamma=0.0, init_duals=1.0, init_penalties=10.0)
        c = torch.tensor([0.5, -8.0])  # one in each branch of quad_log
        pbm.update_forward(torch.tensor(1.0), c)
        torch.testing.assert_close(pbm.duals, quad_log_der(c / 10.0))

    def test_dual_smoothing_over_steps(self):
        """duals <- gamma*duals + (1-gamma)*phi'(c/p)*duals, step after step."""
        gamma, c = 0.8, torch.tensor([0.5, 0.5])
        pbm = PBM(m=2, gamma=gamma, penalty_update='const', init_penalties=1.0)
        duals = pbm.duals.clone()
        for _ in range(3):
            pbm.update_forward(torch.tensor(1.0), c)
            duals = gamma * duals + (1 - gamma) * quad_log_der(c) * duals
            torch.testing.assert_close(pbm.duals, duals)



class TestMultipleConstraintGroups(unittest.TestCase):
    """Test adding and managing multiple constraint groups."""

    def test_constraint_groups_independent_updates(self):
        """Each group's penalties follow its own kappa."""
        pbm = PBM(m=2, kappa=0.8, penalty_update='dimin')
        pbm.add_constraint_group(m=2, kappa=0.5, penalty_update='dimin', pbf='quadratic_logarithmic')
        pbm.update_forward(torch.tensor(1.0), torch.tensor([0.5, 0.5, 0.1, 0.1]))
        torch.testing.assert_close(pbm.penalties, torch.tensor([0.8, 0.8, 0.5, 0.5]))

    def test_multiple_groups_different_pbf(self):
        """Each group's dual update uses its own barrier derivative."""
        gamma = 0.9
        pbm = PBM(m=2, gamma=gamma, pbf='quadratic_logarithmic', init_duals=1.0, init_penalties=1.0)
        pbm.add_constraint_group(m=2, pbf='quadratic_reciprocal', init_duals=1.0, init_penalties=1.0)
        # -0.4 is on the quadratic branch of quad_log but past quad_recipr's threshold
        c = torch.full((4,), -0.4)
        pbm.update_forward(torch.tensor(1.0), c)
        torch.testing.assert_close(pbm.duals[:2], gamma + (1 - gamma) * quad_log_der(c[:2]))
        torch.testing.assert_close(pbm.duals[2:], gamma + (1 - gamma) * quad_recipr_der(c[2:]))

    def test_properties_concatenate_groups(self):
        pbm = PBM(m=3, init_duals=1.0, init_penalties=5.0)
        pbm.add_constraint_group(m=2, init_duals=2.0, init_penalties=10.0)
        torch.testing.assert_close(pbm.duals, torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0]))
        torch.testing.assert_close(pbm.penalties, torch.tensor([5.0, 5.0, 5.0, 10.0, 10.0]))


class TestLagrangianComputation(unittest.TestCase):
    """Test Lagrangian computation accuracy."""

    def test_lagrangian_zero_constraint_equals_loss(self):
        """Test that Lagrangian equals loss when constraints are zero."""
        pbm = PBM(m=2, init_duals=1.0, init_penalties=1.0)
        loss = torch.tensor(3.0)
        constraints = torch.tensor([0.0, 0.0])
        
        lagrangian = pbm.forward(loss, constraints)
        self.assertTrue(torch.allclose(lagrangian, loss))

    def test_update_forward_produces_same_lagrangian(self):
        """update_forward builds the surrogate from the pre-update state, as forward does."""
        def make():
            return PBM(m=2, gamma=0.8, init_duals=0.5, init_penalties=5.0)
        loss, c = torch.tensor(2.0), torch.tensor([0.3, 0.4])
        torch.testing.assert_close(make().update_forward(loss, c), make().forward(loss, c))

    def test_surrogate_uses_pre_update_state(self):
        """Each step's surrogate is loss + (duals*penalties) . phi(c/penalties) before the update."""
        pbm = PBM(m=1, gamma=0.7, init_duals=0.5, init_penalties=5.0)
        loss, c = torch.tensor(1.0), torch.tensor([0.5])
        for _ in range(3):
            lam, pen = pbm.duals.clone(), pbm.penalties.clone()
            lag = pbm.update_forward(loss, c)
            torch.testing.assert_close(lag, loss + (lam * pen) @ quad_log(c / pen))


class TestSerialization(unittest.TestCase):
    """Test state dict save and load."""

    def test_state_dict_contains_ranges(self):
        """Test that state_dict includes dual and penalty ranges."""
        pbm = PBM(m=3, dual_range=(0.01, 50.0), penalty_range=(0.5, 200.0))
        state = pbm.state_dict()
        
        self.assertEqual(state["state"]["dual_range"], (0.01, 50.0))
        self.assertEqual(state["state"]["penalty_range"], (0.5, 200.0))

    def test_state_dict_roundtrip_preserves_duals_and_penalties(self):
        """Test that save/load preserves duals and penalties."""
        pbm1 = PBM(m=3, init_duals=1.5, init_penalties=8.0, penalty_update='dimin')
        loss = torch.tensor(1.0)
        
        # Modify state
        constraints = torch.tensor([0.1, 0.2, 0.3])
        pbm1.update_forward(loss, constraints)
        
        duals_before = pbm1.duals.clone()
        penalties_before = pbm1.penalties.clone()
        
        # Save and load
        state = pbm1.state_dict()
        pbm2 = PBM(m=3, penalty_update='dimin')
        pbm2.load_state_dict(state)
        
        self.assertTrue(torch.allclose(pbm2.duals, duals_before))
        self.assertTrue(torch.allclose(pbm2.penalties, penalties_before))

    def test_state_dict_roundtrip_with_multiple_groups(self):
        """Test state dict roundtrip with multiple constraint groups."""
        pbm1 = PBM(m=2, init_duals=1.0, init_penalties=5.0, kappa=0.1, penalty_update='dimin')
        pbm1.add_constraint_group(m=3, init_duals=0.5, init_penalties=10.0, kappa=0.1, penalty_update='dimin', pbf='quadratic_logarithmic')
        loss = torch.tensor(1.0)
        
        # Update some
        constraints = torch.tensor([0.1, 0.1, 0.2, 0.2, 0.2])
        pbm1.update_forward(loss, constraints)
        
        state = pbm1.state_dict()
        pbm2 = PBM(m=2, kappa=0.1, penalty_update='dimin')
        pbm2.add_constraint_group(m=3, kappa=0.1, penalty_update='dimin', pbf='quadratic_logarithmic')
        pbm2.load_state_dict(state)
        
        self.assertTrue(torch.allclose(pbm2.duals, pbm1.duals))
        self.assertTrue(torch.allclose(pbm2.penalties, pbm1.penalties))



if __name__ == '__main__':
    unittest.main()
