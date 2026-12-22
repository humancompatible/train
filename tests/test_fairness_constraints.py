import unittest

import torch

from humancompatible.train.fairness import demographic_parity, equal_opportunity, fpr_parity, loss_parity

# 3 groups; group 2 is absent from the batch.
# positive rate = (0.9 + 0.7)/2 = 0.8, (0.2+0.4)/2 = 0.3, undefined; overall = 0.55
# TPR = 0.9/1, 0.2/1, undefined; overall = 0.55
# FPR = 0.7, 0.4, overall = 0.55
SENS = torch.tensor([[1., 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]])
PRED = torch.tensor([0.9, 0.7, 0.2, 0.4], requires_grad=True)
LABEL = torch.tensor([1., 0, 1, 0])


class TestRateConstraints(unittest.TestCase):
    def test_demographic_parity(self):
        c = demographic_parity(PRED, SENS)
        # ordered pairs (0,1),(0,2),(1,0),(1,2),(2,0),(2,1); rates 0.8, 0.3, absent
        expected = torch.tensor([0.5, 0, -0.5, 0, 0, 0])
        torch.testing.assert_close(c, expected)
        c[0].backward()
        self.assertTrue(PRED.grad.abs().sum() > 0)
        PRED.grad = None

    def test_demographic_parity_absolute(self):
        # unordered pairs (0,1),(0,2),(1,2)
        c = demographic_parity(PRED, SENS, absolute=True)
        torch.testing.assert_close(c, torch.tensor([0.5, 0, 0]).detach())

    def test_demographic_parity_overall(self):
        # rates 0.8, 0.3, absent; batch-wide rate 0.55
        c = demographic_parity(PRED, SENS, mode="overall")
        torch.testing.assert_close(c, torch.tensor([-0.25, 0.25, 0]))
        c = demographic_parity(PRED, SENS, mode="overall", ratio=True)
        torch.testing.assert_close(c, torch.tensor([-0.25, 0.25, 0]) / 0.55)
        with self.assertRaises(ValueError):
            demographic_parity(PRED, SENS, ratio=True)

    def test_group_weights(self):
        # only the batch-wide rate changes: (1.5 * 1.6 + 0.5 * 0.6) / (1.5 * 2 + 0.5 * 2) = 0.675
        gw = torch.tensor([1.5, 0.5, 1.0])
        c = demographic_parity(PRED, SENS, mode="overall", group_weights=gw)
        torch.testing.assert_close(c, torch.tensor([-0.125, 0.375, 0]))
        torch.testing.assert_close(demographic_parity(PRED, SENS, group_weights=gw), demographic_parity(PRED, SENS))
        # weighted label-1 count 0.3 + 0.3 < 1 must not be clamped to 1: equal weights keep the TPR at 0.55
        gw = torch.tensor([0.3, 0.3, 1.0])
        torch.testing.assert_close(
            equal_opportunity(PRED, SENS, LABEL, mode="overall", group_weights=gw),
            equal_opportunity(PRED, SENS, LABEL, mode="overall"),
        )

    def test_equal_opportinuty_pairwise(self):
        c = equal_opportunity(PRED, SENS, LABEL)
        self.assertEqual(c.numel(), 2 * 3)
        # TPR 0.9 vs 0.2; overall 0.55
        torch.testing.assert_close(
            c,
            torch.tensor([0.7, 0, -0.7, 0, 0, 0])
        )

    def test_equal_opportinuty_overall(self):
        c = equal_opportunity(PRED, SENS, LABEL, mode="overall")
        self.assertEqual(c.numel(), 3)
        # TPR 0.9 vs 0.2; overall 0.55
        torch.testing.assert_close(
            c,
            torch.tensor([-0.35, 0.35, 0])
        )

    def test_fpr_parity_pairwise(self):
        c = fpr_parity(PRED, SENS, LABEL)
        self.assertEqual(c.numel(), 2 * 3)
        # FPR 0.7 vs 0.4; overall 0.55
        torch.testing.assert_close(
            c,
            torch.tensor([0.3, 0, -0.3, 0, 0, 0])
        )

    def test_fpr_parity_overall(self):
        c = fpr_parity(PRED, SENS, LABEL, mode="overall")
        self.assertEqual(c.numel(), 3)
        # FPR 0.7 vs 0.4; overall 0.55. A lower FPR is better, so r_g - r: group 0 is penalized.
        torch.testing.assert_close(
            c,
            torch.tensor([0.15, -0.15, 0])
        )
        c = fpr_parity(PRED, SENS, LABEL, mode="overall", ratio=True)
        torch.testing.assert_close(c, torch.tensor([0.15, -0.15, 0]) / 0.55)

    def test_ratio_zero_reference_has_finite_grad(self):
        # No positive labels: the TPR reference is 0, so the ratio gaps must be 0 with a finite gradient.
        pred = PRED.detach().clone().requires_grad_()
        c = equal_opportunity(pred, SENS, torch.zeros(4), mode="overall", ratio=True)
        torch.testing.assert_close(c[:3], torch.zeros(3))
        c.sum().backward()
        self.assertTrue(pred.grad.isfinite().all())

    def test_bound_subtracted_correctly_pairwise(self):
        # With a non-zero bound, the function should subtract it from groups that are present but leave absent groups at 0
        c = demographic_parity(PRED, SENS, bound=0.1, mode="pairwise")
        torch.testing.assert_close(c, torch.tensor([0.4, 0., -0.6, 0, 0, 0]))

    def test_bound_subtracted_correctly_overall(self):
        # With a non-zero bound, the function should subtract it from groups that are present but leave absent groups at 0
        c = demographic_parity(PRED, SENS, bound=0.1, mode="overall")
        torch.testing.assert_close(c, torch.tensor([-0.35, 0.15, 0]))

    def test_bound_subtracted_when_lower_is_better(self):
        # fpr_parity and loss_parity reverse the overall gap; the bound must still be subtracted, not added
        c = fpr_parity(PRED, SENS, LABEL, bound=0.1, mode="overall")
        torch.testing.assert_close(c, torch.tensor([0.05, -0.25, 0]))
        c = fpr_parity(PRED, SENS, LABEL, bound=0.1, mode="overall", ratio=True)
        torch.testing.assert_close(c, torch.tensor([0.15, -0.15, 0]) / 0.55 - torch.tensor([0.1, 0.1, 0]))
        # group mean losses 1, 3, absent; batch mean 2
        loss = torch.tensor([0., 2, 4, 2])
        c = loss_parity(loss, SENS, bound=0.5, mode="overall")
        torch.testing.assert_close(c, torch.tensor([-1.5, 0.5, 0]))
        c = loss_parity(loss, SENS, bound=0.5, mode="overall", ratio=True)
        torch.testing.assert_close(c, torch.tensor([-1.0, 0.0, 0]))

class TestLossGap(unittest.TestCase):
    def test_loss_gap(self):
        loss = torch.tensor([1., 3, 2, 2])
        c = loss_parity(loss, SENS)
        torch.testing.assert_close(c, torch.tensor([0., 0, 0, 0, 0, 0]))
        c = loss_parity(torch.tensor([1., 3, 0, 0]), SENS)
        torch.testing.assert_close(c[[0, 2]], torch.tensor([2., -2]))
        c = loss_parity(torch.tensor([0., 0, 1, 3]), SENS, absolute=True)
        torch.testing.assert_close(c, torch.tensor([2., 0, 0]))

    def test_loss_gap_overall(self):
        # group means 1, 3, absent -> batch mean is 2
        loss = torch.tensor([0., 2, 4, 2])
        c = loss_parity(loss, SENS, mode="overall")
        torch.testing.assert_close(c, torch.tensor([-1., 1, 0]))
        # unequal group sizes: group means 8, 0; batch mean 2 (not their average 4)
        sens = torch.tensor([[1., 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]])
        loss = torch.tensor([8., 0, 0, 0])
        torch.testing.assert_close(loss_parity(loss, sens, mode="overall"), torch.tensor([6., -2, 0]))
        torch.testing.assert_close(loss_parity(loss, sens, mode="overall", ratio=True), torch.tensor([3., -1, 0]))
        torch.testing.assert_close(loss_parity(loss, sens, mode="overall", absolute=True), torch.tensor([6., 2, 0]))
        torch.testing.assert_close(
            loss_parity(loss, sens, mode="overall", absolute=True, ratio=True), torch.tensor([3., 1, 0])
        )


if __name__ == "__main__":
    unittest.main()
