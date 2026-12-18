import unittest
from collections import Counter

import torch

from humancompatible.train.fairness.utils import ProportionalBatchSampler


class TestProportionalBatchSampler(unittest.TestCase):
    def setUp(self):
        # sizes 10, 30, 60 -> exact shares 1, 3, 6 at batch size 10
        self.groups = [list(range(10)), list(range(10, 40)), list(range(40, 100))]
        self.group_of = {i: g for g, idx in enumerate(self.groups) for i in idx}

    def test_composition_and_no_repeats(self):
        sampler = ProportionalBatchSampler(group_indices=self.groups, batch_size=10)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        self.assertEqual(len(batches), 10)
        for batch in batches:
            counts = Counter(self.group_of[i] for i in batch)
            self.assertEqual([counts[g] for g in range(3)], [1, 3, 6])
        flat = [i for b in batches for i in b]
        self.assertEqual(len(set(flat)), len(flat))

    def test_large_group_fully_covered(self):
        # n = [1, 9]: tiny group would end the epoch after 5 batches; instead it is re-shuffled
        groups = [list(range(5)), list(range(5, 1000))]
        sampler = ProportionalBatchSampler(group_indices=groups, batch_size=10)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        self.assertEqual(len(sampler), 111)
        self.assertTrue(all(len(b) == 10 for b in batches))
        self.assertTrue(set(groups[1]) <= {i for b in batches for i in b})

    def test_epoch_length_minimised(self):
        # income FL+CA SEX x MAR sizes: with 1 slot, the 2033-group alone would set 2033 batches
        sizes = [51398, 860, 7578, 1392, 31252, 41580, 2482, 11122, 2033, 27057]
        starts = [sum(sizes[:g]) for g in range(len(sizes))]
        groups = [range(s, s + n) for s, n in zip(starts, sizes)]
        sampler = ProportionalBatchSampler(group_indices=groups, batch_size=128)
        self.assertEqual(sampler._n_per_group.sum(), 128)
        self.assertEqual(len(sampler), 1425)

    def test_rounding_sums_to_batch_size_and_keeps_tiny_group(self):
        # shares 0.07, 2.93, 4.0 at batch size 7: tiny group still gets 1
        groups = [list(range(1)), list(range(1, 43)), list(range(43, 100))]
        sampler = ProportionalBatchSampler(group_indices=groups, batch_size=7)
        self.assertEqual(sampler._n_per_group.sum(), 7)
        self.assertTrue((sampler._n_per_group >= 1).all())
        self.assertEqual(len(next(iter(sampler))), 7)

    def test_onehot_matches_indices(self):
        onehot = torch.zeros(100, 3)
        for g, idx in enumerate(self.groups):
            onehot[idx, g] = 1
        sampler = ProportionalBatchSampler(group_onehot=onehot, batch_size=10)
        self.assertEqual(sampler._n_per_group.tolist(), [1, 3, 6])
        self.assertTrue(torch.allclose(sampler.group_weights, torch.ones(3)))

    def test_batch_smaller_than_groups_raises(self):
        with self.assertRaises(ValueError):
            ProportionalBatchSampler(group_indices=self.groups, batch_size=2)

    def test_overlap_raises(self):
        with self.assertRaises(ValueError):
            ProportionalBatchSampler(group_indices=[[0, 1], [1, 2]], batch_size=2)


if __name__ == "__main__":
    unittest.main()
