import unittest
import torch
from humancompatible.train.dual_optim import iALM


class TestiALM(unittest.TestCase):
    def setUp(self):
        self.loss = torch.tensor(5.0)
        self.constraints = torch.tensor([1.0, 2.0, 3.0])

    def test_ialm_initialization(self):
        alm = iALM(m=3, penalty=1.0)
        self.assertEqual(len(alm.duals), 3)

    def test_ialm_forward(self):
        alm = iALM(m=3, penalty=1.0)
        lagrangian = alm.forward(self.loss, self.constraints)
        penalty = alm.param_groups[0]["penalty"]
        expected = (self.loss
                    + alm.duals @ self.constraints
                    + 0.5 * penalty * torch.dot(self.constraints, self.constraints))
        self.assertTrue(torch.allclose(lagrangian, expected))

    def test_ialm_update(self):
        # dual step size is min(penalty, gamma / ||c||)
        c = torch.tensor([3.0, 4.0])  # ||c|| = 5
        capped = iALM(m=2, penalty=1.0, gamma=0.1, sigma=1.0, init_duals=0.0)
        capped.update(c)
        torch.testing.assert_close(capped.duals, 0.02 * c)
        uncapped = iALM(m=2, penalty=0.5, gamma=1e6, sigma=1.0, init_duals=0.0)
        uncapped.update(c)
        torch.testing.assert_close(uncapped.duals, 0.5 * c)

    def test_sigma_schedule_on_inequality_group(self):
        # d_k = ([y + rho c]_+ - y) / rho, step = min(rho_k, gamma/||d_k||), rho_{k+1} = 2 rho_k.
        # surrogate (with updated y, rho): loss + (||[y + rho c]_+||^2 - ||y||^2) / (2 rho)
        # k  rho_k  d_k     step  y_{k+1}  rho_{k+1}  [y + rho c]_+  lagrangian
        # 0  1      [1,-1]  1     [2,0]    2          [4,0]          5 + 12/4   = 8
        # 1  2      [1, 0]  2     [4,0]    4          [8,0]          5 + 48/8   = 11
        # 2  4      [1, 0]  3*    [7,0]    8          [15,0]         5 + 176/16 = 16
        # * capped: gamma/||d|| = 3 < rho = 4
        c = torch.tensor([1.0, -3.0])
        alm = iALM(m=2, penalty=1.0, sigma=2.0, gamma=3.0, init_duals=1.0, is_ineq=True)
        for y, rho, lag in [([2.0, 0.0], 2.0, 8.0), ([4.0, 0.0], 4.0, 11.0), ([7.0, 0.0], 8.0, 16.0)]:
            out = alm.update_forward(self.loss, c)
            torch.testing.assert_close(alm.duals, torch.tensor(y))
            torch.testing.assert_close(alm.param_groups[0]["penalty"], torch.tensor(rho))
            torch.testing.assert_close(out, torch.tensor(lag))

    def test_max_penalty_caps_growth_and_is_inherited(self):
        alm = iALM(m=1, penalty=1.0, sigma=2.0, max_penalty=3.0)
        alm.add_constraint_group(m=1)
        for rho in [2.0, 3.0, 3.0]:
            alm.update(torch.tensor([1.0, 1.0]))
            for group in alm.param_groups:
                torch.testing.assert_close(group["penalty"], torch.tensor(rho))
        with self.assertRaises(ValueError):
            iALM(m=1, penalty=5.0, max_penalty=3.0)

    def test_forward_does_not_corrupt_momentum_buffer(self):
        # Calling forward() then update() must give the same duals as update() alone.
        c = torch.tensor([1.0, 2.0, 3.0])
        alm_direct = iALM(m=3, penalty=1.0, gamma=1e6, sigma=1.0, momentum=0.9)
        alm_via_forward = iALM(m=3, penalty=1.0, gamma=1e6, sigma=1.0, momentum=0.9)

        alm_direct.update(c)

        alm_via_forward.forward(self.loss, c)
        alm_via_forward.update(c)

        self.assertTrue(torch.allclose(alm_direct.duals, alm_via_forward.duals))

    def test_update_forward_and_separate_update_forward_agree(self):
        c = torch.tensor([1.0, 2.0, 3.0])
        alm_combined = iALM(m=3, penalty=1.0, gamma=1e6, sigma=1.0, momentum=0.9)
        alm_separate = iALM(m=3, penalty=1.0, gamma=1e6, sigma=1.0, momentum=0.9)

        alm_combined.update_forward(self.loss, c)
        alm_separate.update(c)
        alm_separate.forward(self.loss, c)

        self.assertTrue(torch.allclose(alm_combined.duals, alm_separate.duals))

    # --- multi-group constraint slicing ---

    def test_multi_group_update_slices_correctly(self):
        alm = iALM(m=2, penalty=1.0, gamma=1e6, sigma=1.0, init_duals=torch.zeros(2))
        alm.add_constraint_group(m=3, penalty=1.0, gamma=1e6, sigma=1.0, init_duals=torch.zeros(3))

        c = torch.tensor([1.0, 2.0, 10.0, 20.0, 30.0])
        alm.update(c)

        # With large gamma step ≈ 1.0 for both groups, so duals ≈ c_slice
        self.assertTrue(torch.allclose(alm.param_groups[0]["params"][0], c[:2], atol=1e-4))
        self.assertTrue(torch.allclose(alm.param_groups[1]["params"][0], c[2:], atol=1e-4))

    def test_multi_group_forward_lagrangian_correct(self):
        init0 = torch.tensor([1.0, 1.0])
        init1 = torch.tensor([1.0, 1.0, 1.0])
        alm = iALM(m=2, penalty=1.0, gamma=1.0, sigma=1.0, init_duals=init0)
        alm.add_constraint_group(m=3, penalty=1.0, gamma=1.0, sigma=1.0, init_duals=init1)

        c = torch.tensor([1.0, 2.0, 10.0, 20.0, 30.0])
        lagrangian = alm.forward(self.loss, c)

        penalty = alm.param_groups[0]["penalty"]
        expected = (self.loss
                    + init0 @ c[:2]
                    + init1 @ c[2:]
                    + 0.5 * penalty * torch.dot(c, c))
        self.assertTrue(torch.allclose(lagrangian, expected))


if __name__ == "__main__":
    unittest.main()
