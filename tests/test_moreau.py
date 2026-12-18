"""Tests for the Moreau-envelope smoothing: the MoreauEnvelope wrapper and the MoreauHook pre-hook."""

import copy
import unittest

import torch

from humancompatible.train.dual_optim import MoreauEnvelope, MoreauHook


class TestMoreauEnvelope(unittest.TestCase):
    def test_param_without_grad_is_skipped(self):
        a, b = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
        opt = MoreauEnvelope(torch.optim.SGD([a, b], lr=0.1))
        a.sum().backward()
        opt.step()
        self.assertIsNone(b.grad)

    def test_group_added_after_wrapping_gets_prox_term(self):
        w, s = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
        opt = MoreauEnvelope(torch.optim.SGD([w], lr=1.0), mu=1.0, beta=0.0)
        opt.add_param_group({"params": [s]})
        (w + s).sum().backward()
        opt.step()  # creates the prox centres at 0, then moves both to -1
        for p in (w, s):
            p.grad = torch.zeros(1)
        opt.step()  # only the prox term is left: grad = mu * (-1 - 0)
        self.assertTrue(torch.equal(w.detach(), s.detach()))
        self.assertEqual(s.item(), 0.0)

    def test_deepcopy_does_not_double_inner_hooks(self):
        p = torch.nn.Parameter(torch.ones(1))
        sgd = torch.optim.SGD([p], lr=0.1)
        calls = []
        sgd.register_step_post_hook(lambda *a: calls.append(1))
        opt = MoreauEnvelope(sgd)
        copy.deepcopy(MoreauEnvelope(torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)))
        p.grad = torch.ones(1)
        opt.step()
        self.assertEqual(len(calls), 1)

    def test_deepcopy_can_step(self):
        p = torch.nn.Parameter(torch.ones(2))
        opt = copy.deepcopy(MoreauEnvelope(torch.optim.SGD([p], lr=0.1)))
        q = opt.param_groups[0]["params"][0]
        q.sum().backward()
        opt.step()
        self.assertTrue(torch.allclose(q.detach(), torch.full((2,), 0.9)))

    def test_load_state_dict_reaches_inner_optimizer(self):
        p = torch.nn.Parameter(torch.zeros(1))
        env = MoreauEnvelope(torch.optim.SGD([p], lr=0.1))
        sd = env.state_dict()
        sd["param_groups"][0]["lr"] = 0.5
        env.load_state_dict(sd)
        self.assertEqual(env.optimizer.param_groups[0]["lr"], 0.5)
        self.assertNotIn("param_groups", env.__dict__)


class TestMoreauHook(unittest.TestCase):
    def test_matches_moreau_envelope(self):
        """Same trajectory, bit for bit, as the Optimizer-subclass wrapper."""
        def run(use_hook):
            torch.manual_seed(0)
            model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))
            adam = torch.optim.Adam(
                [{"params": model[0].parameters()}, {"params": model[1].parameters(), "lr": 0.05}],
                lr=0.01,
            )
            kw = dict(mu=1.5, beta=0.3, primal_update_process_length=2, blacklist=[1])
            if use_hook:
                MoreauHook(adam, **kw)
                opt = adam
            else:
                opt = MoreauEnvelope(adam, **kw)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
            x, y = torch.randn(16, 3), torch.randn(16, 1)
            for _ in range(12):
                opt.zero_grad()
                torch.nn.functional.mse_loss(model(x), y).backward()
                opt.step()
                sched.step()
            return [p.detach().clone() for p in model.parameters()]

        for a, b in zip(run(False), run(True)):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
