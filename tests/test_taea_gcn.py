"""CPU unit tests for TAEA-GCN (M11) core mechanisms and ablation arms."""

import unittest
from types import SimpleNamespace

import torch

import models.models as models_mod
import models.networks as networks
from experiments.performance.candidates import Candidate, signed_norm
from experiments.performance.electrode_time.model import (
    GROUPS,
    AlignedScaleFusion,
    ElectrodeWindows,
    build as build_m11,
)
from experiments.performance.m11_dev.arms import ARMS
from experiments.performance.m11_dev.model import build as build_m11_dev
from experiments.performance.p5.model import ORDER as P5_MODELS
from experiments.performance.p5.model import build as build_p5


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


class TaeagcnModelTests(unittest.TestCase):
    def setUp(self):
        models_mod.DEVICE = "cpu"
        networks.DEVICE = "cpu"
        torch.manual_seed(3407)
        self.cfg = _cfg()
        self.graph = list(GROUPS)
        self.x = torch.randn(2, 1, 32, 512)

    def test_aligned_scale_fusion_geometry_and_masking(self):
        fusion = AlignedScaleFusion(aligned=True, adaptive=True).eval()
        self.assertEqual(fusion.starts, (6, 2, 0))
        self.assertEqual(sum(p.numel() for p in fusion.gate.parameters()), 59)
        self.assertEqual(sum(p.numel() for p in fusion.project.parameters()), 6144)

        branches = [
            torch.randn(2, 64, 32, 109),
            torch.randn(2, 64, 32, 117),
            torch.randn(2, 64, 32, 121),
        ]
        with torch.no_grad():
            w = fusion.weights(branches)
            out = fusion(branches)

        self.assertEqual(tuple(w.shape), (2, 32, 121, 3))
        self.assertEqual(tuple(out.shape), (2, 32, 36, 32))
        # Boundary grid g=0 and g=120: only short branch (index 2) is valid
        self.assertTrue(torch.allclose(w[:, :, 0, 2], torch.ones(2, 32)))
        self.assertTrue(torch.allclose(w[:, :, 120, 2], torch.ones(2, 32)))
        self.assertTrue(torch.allclose(w[:, :, 0, :2], torch.zeros(2, 32, 2)))
        self.assertTrue(torch.allclose(w.sum(-1), torch.ones(2, 32, 121), atol=1e-5))

    def test_electrode_windows_coverage_and_parameter_count(self):
        ew = ElectrodeWindows(normalized=True).eval()
        self.assertEqual(ew.starts, (0, 8, 16, 20))
        self.assertEqual(sum(p.numel() for p in ew.parameters()), 8480)
        counts = ew.count.tolist()
        self.assertEqual(counts[0:8], [1] * 8)
        self.assertEqual(counts[8:20], [2] * 12)
        self.assertEqual(counts[20:24], [3] * 4)
        self.assertEqual(counts[24:32], [2] * 8)
        self.assertEqual(counts[32:36], [1] * 4)

    def test_signed_norm_prevents_negative_degree_nan(self):
        m0 = Candidate("M0", self.cfg, self.graph).eval()
        layer0 = m0.core.dynamic_gcn.layers[0]
        # Construct features whose inner-product rows have negative signed sum
        h = torch.zeros(1, 14, 1152)
        h[0, 0, 0] = 1.0
        h[0, 1:, 0] = -1.0
        adj_m0 = layer0.normalize_adjacency_matrix(h)
        adj_m1 = signed_norm(layer0, h)
        self.assertTrue(torch.isnan(adj_m0).any(), "Expected signed row-sum to trigger NaN on negative degree")
        self.assertTrue(torch.isfinite(adj_m1).all(), "Absolute-degree normalization must stay finite")

    def test_m11_params_shape_and_zero_cross_electrode_leakage(self):
        model = build_m11("M11", self.cfg, self.graph).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 929301)

        with torch.no_grad():
            logits = model(self.x)
            self.assertEqual(tuple(logits.shape), (2, 2))
            self.assertTrue(torch.isfinite(logits).all())

            x_imp = self.x.clone()
            x_imp[:, :, 7, :] += 5.0
            f1 = model.electrode_features(self.x)
            f2 = model.electrode_features(x_imp)
            diff = (f2 - f1).abs()
            mask = torch.ones(32, dtype=torch.bool)
            mask[7] = False
            self.assertEqual(float(diff[:, mask, :].max()), 0.0)
            self.assertGreater(float(diff[:, 7, :].max()), 0.0)

    def test_all_six_ablation_arms_and_twelve_models_forward(self):
        for arm in ARMS:
            net = build_m11_dev(arm, self.cfg, self.graph).eval()
            with torch.no_grad():
                y = net(self.x)
            self.assertEqual(tuple(y.shape), (2, 2))
            self.assertTrue(torch.isfinite(y).all())

        x_de = torch.randn(2, 1, 32, 5)
        for name in P5_MODELS:
            net = build_p5(name, self.cfg, self.graph).eval()
            with torch.no_grad():
                y = net(x_de if name == "DGCNN" else self.x)
            self.assertEqual(tuple(y.shape), (2, 2))
            self.assertTrue(torch.isfinite(y).all())


if __name__ == "__main__":
    unittest.main()
