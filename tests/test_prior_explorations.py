"""CPU verification tests for prior diagnostic explorations (M0-M8, M1-E, M1-W, M1-EW)."""

import unittest
from types import SimpleNamespace

import torch

import models.models as models_mod
import models.networks as networks
from experiments.performance.candidates import Candidate, Temporal
from experiments.performance.electrode.model import build as build_electrode
from experiments.performance.electrode_time.model import GROUPS
from experiments.performance.window.model import build as build_window


def _cfg():
    return SimpleNamespace(
        input_shape=[1, 32, 512],
        target_rate=128,
        sampling_rate=128,
        pool=16,
        pool_step_rate=0.25,
        graph_type="fro",
        num_class=2,
        T=64,
        hidden=32,
        dropout=0.5,
    )


class PriorExplorationsTests(unittest.TestCase):
    def setUp(self):
        models_mod.DEVICE = "cpu"
        networks.DEVICE = "cpu"
        torch.manual_seed(3407)
        self.cfg = _cfg()
        self.graph = list(GROUPS)
        self.x = torch.randn(2, 1, 32, 512)

    def test_temporal_frontend_receptive_fields_and_electrode_isolation(self):
        expected = {"M2": 13, "M3": 127, "M4": 127, "M8": 8}
        for kind, expected_points in expected.items():
            op = Temporal(kind).double()
            z = torch.randn(1, 1, 2, 512, dtype=torch.double, requires_grad=True)
            op(z)[0, 0, 0, 256].backward()
            self.assertTrue((z.grad[0, 0, 1] == 0).all())
            offsets = z.grad[0, 0, 0].nonzero().flatten() - 256
            self.assertEqual(len(offsets), expected_points, f"Unexpected RF for {kind}")
            if kind in ("M2", "M3"):
                self.assertEqual(int(offsets.max()), 0, f"{kind} must be causal")

    def test_candidates_and_layout_window_variants_forward(self):
        for name in ("M0", "M1", "M2", "M3", "M4", "M8"):
            net = Candidate(name, self.cfg, self.graph).eval()
            with torch.no_grad():
                y = net(self.x)
            self.assertEqual(tuple(y.shape), (2, 2))
            self.assertTrue(torch.isfinite(y).all())

        for name in ("M1", "M1-E"):
            net = build_electrode(name, self.cfg, self.graph).eval()
            with torch.no_grad():
                y = net(self.x)
            self.assertEqual(tuple(y.shape), (2, 2))
            self.assertTrue(torch.isfinite(y).all())

        for name in ("M1-W", "M1-EW"):
            net = build_window(name, self.cfg, self.graph).eval()
            with torch.no_grad():
                y = net(self.x)
            self.assertEqual(tuple(y.shape), (2, 2))
            self.assertTrue(torch.isfinite(y).all())


if __name__ == "__main__":
    unittest.main()
