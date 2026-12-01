"""Coordinate and algorithm contracts, not synthetic performance claims."""
import copy
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from bev_osm.vision import MIAVision, camera_ground_transform, warp_camera_bev, fuse_camera_bevs
from bev_osm.methods.star import StarGenerator, StructureDecoder, StarMethod, pack, render, targets


FRONT = dict(height=100, width=100, resolution=.5, origin_row=100, origin_col=50, frame='front_camera')
EGO = dict(height=200, width=200, resolution=.5, origin_row=100, origin_col=100, frame='ego')


def camera_extrinsic(angle=0., x=0., y=0.):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[s, 0, c, x], [-c, 0, s, y], [0, -1, 0, 1.5], [0, 0, 0, 1]], np.float32)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_front_preserves_original_features_exactly(self):
        f = torch.randn(1, 3, 100, 100)
        support = torch.randint(2, (1, 1, 100, 100)).float()
        out, valid = warp_camera_bev(f, support, FRONT)
        self.assertTrue(torch.equal(f, out))
        self.assertTrue(torch.equal(support, valid))

    def test_heading_and_lever_arm(self):
        T = camera_extrinsic(math.pi / 2, x=2, y=3)
        A = camera_ground_transform(T)
        point = A @ torch.tensor([0., 10., 1.])
        self.assertTrue(torch.allclose(point, torch.tensor([-13., 2., 1.]), atol=1e-5))

    def test_warp_landmark_metric_position_and_gradient(self):
        # Local camera landmark 10m forward, at x=0; camera looks left.
        f = torch.zeros(1, 1, 100, 100)
        f[0, 0, 80, 50] = 1
        f.requires_grad_()
        s = torch.ones(1, 1, 100, 100)
        out, valid = warp_camera_bev(f, s, EGO, camera_extrinsic(math.pi / 2))
        self.assertGreater(float(out[0, 0, 100, 80]), .999)
        self.assertEqual(int(valid[0, 0, 100, 80]), 1)
        out.sum().backward()
        self.assertGreater(float(f.grad.abs().sum()), 0)

    def test_surround_fusion_is_support_weighted(self):
        a = torch.full((1, 1, 100, 100), 2.)
        b = torch.full_like(a, 4.)
        s = torch.ones(1, 1, 100, 100)
        bev, support = fuse_camera_bevs([a, b], [s, s], EGO, [camera_extrinsic(), camera_extrinsic()])
        self.assertAlmostEqual(float(bev[0, 0, 80, 100]), 3.)
        self.assertEqual(float(support[0, 0, 140, 100]), 0.)

    def test_six_camera_fusion_retains_all_feature_gradients(self):
        # A calibrated synthetic rig checks autograd geometry only; it is not
        # a nuScenes accuracy experiment or a substitute visual backbone.
        features = [torch.randn(1, 128, 100, 100, requires_grad=True) for _ in range(6)]
        supports = [torch.ones(1, 1, 100, 100) for _ in range(6)]
        transforms = [camera_extrinsic(i * math.pi / 3, x=1., y=.5) for i in range(6)]
        bev, support = fuse_camera_bevs(features, supports, EGO, transforms)
        self.assertEqual(bev.shape, (1, 128, 200, 200))
        (bev.square() * support).mean().backward()
        for feature in features:
            self.assertIsNotNone(feature.grad)
            self.assertTrue(torch.isfinite(feature.grad).all())
            self.assertGreater(float(feature.grad.abs().sum()), 0.)

    def test_author_loader_does_not_reseed_experiment(self):
        from bev_osm import mia_runtime
        def loader(*unused):
            # TEST DOUBLE for the author loader's seed side effect only.
            torch.manual_seed(0)
            return torch.nn.Linear(2, 2), {}
        before_cpu = torch.get_rng_state().clone()
        before_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        before_mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
        source = mia_runtime.SOURCE
        try:
            with patch.object(mia_runtime, 'load_model', loader):
                MIAVision('.', 'unused-test-double-checkpoint')
        finally:
            mia_runtime.SOURCE = source
        self.assertTrue(torch.equal(before_cpu, torch.get_rng_state()))
        for old, new in zip(before_cuda, torch.cuda.get_rng_state_all() if before_cuda else []):
            self.assertTrue(torch.equal(old, new))
        if before_mps is not None:
            self.assertTrue(torch.equal(before_mps, torch.mps.get_rng_state()))


class StarGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_dynamic_grid_pack_and_zero_hints(self):
        g = torch.zeros(1, 4, 34)
        c = torch.zeros(1, 4, 17)
        p = pack(g, c, EGO)
        self.assertTrue(torch.equal(p[0, 0, 1:3], torch.tensor([99.5, 99.5])))
        hints = render(torch.zeros(1, 4, 51), torch.ones(1, 1, 200, 200))
        self.assertEqual(float(hints.abs().sum()), 0.)

    def test_candidate_capacity_never_silently_truncates(self):
        e = torch.zeros(1, 1, 34)
        with self.assertRaisesRegex(ValueError, 'exceed'):
            targets(e, [[{}, {}]], e, FRONT)

    def test_generator_has_original_dimensions(self):
        net = StarGenerator(4)
        geom, logits = net(torch.randn(2, 128, 100, 100), torch.ones(2, 1, 100, 100),
                           torch.randn(2, 4, 34), torch.tensor([0., 1.]))
        self.assertEqual(tuple(geom.shape), (2, 4, 34))
        self.assertEqual(tuple(logits.shape), (2, 4, 17))
        (geom.square().mean() + logits.square().mean()).backward()
        self.assertGreater(float(net.encoder[0].weight.grad.abs().sum()), 0.)

    def test_train_feature_statistics_are_required_and_checkpointed(self):
        # The decoder is deliberately an inert TEST DOUBLE: this checks only
        # normalization/checkpoint contracts and never represents a map model.
        net = StarMethod({}, torch.nn.Identity())
        bev = torch.full((1, 128, 4, 4), 5.)
        support = torch.ones(1, 1, 4, 4)
        support[..., 0, 0] = 0
        with self.assertRaisesRegex(RuntimeError, 'TRAIN-only'):
            net.normalized(bev, support)
        with self.assertRaises(ValueError):
            net.set_feature_stats(torch.zeros(128), torch.zeros(128))
        net.set_feature_stats(torch.full((128,), 3.), torch.full((128,), 2.))
        self.assertTrue(net.stats_ready)
        self.assertTrue(torch.equal(net.normalized(bev, support), support.expand_as(bev)))
        restored = StarMethod({}, torch.nn.Identity())
        restored.load_state_dict(net.state_dict(), strict=True)
        self.assertTrue(restored.stats_ready)
        self.assertTrue(torch.equal(restored.normalized(bev, support), net.normalized(bev, support)))


@unittest.skipUnless(os.environ.get('MIA_REPO') and (Path(os.environ.get('MIA_REPO', '.')) / 'mapper').is_dir(),
                     'Official MIA checkout is needed for decoder parity')
class OfficialDecoderTests(unittest.TestCase):
    def test_mia_author_loss_is_differentiable(self):
        from bev_osm.mia_runtime import setup_imports
        setup_imports()
        from mapper.models.segmentation_head import SegmentationHead
        from bev_osm.methods.mia import MIAMethod
        net = MIAMethod({}, SegmentationHead(128, 6)).train()
        bev = torch.randn(1, 128, 100, 100, requires_grad=True)
        condition = {'bev': bev, 'support': torch.ones(1, 1, 100, 100)}
        batch = {'target': torch.randint(2, (1, 6, 100, 100)).float()}
        loss = net.loss(batch, condition)['loss']
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(bev.grad.abs().sum()), 0.)

    def test_star_zero_adapters_preserve_full_official_decoder(self):
        from bev_osm.mia_runtime import setup_imports
        setup_imports()
        from mapper.models.segmentation_head import SegmentationHead
        torch.set_num_threads(2)
        decoder = SegmentationHead(128, 6).eval()
        adapted = StructureDecoder(copy.deepcopy(decoder)).eval()
        for size in (100, 200):
            bev = torch.randn(1, 128, size, size)
            hints = torch.rand(1, 3, size, size)
            with torch.no_grad():
                expected, actual = decoder(bev), adapted(bev, hints)
            self.assertTrue(torch.equal(expected, actual))

    def test_two_stage_training_and_gt_free_prediction(self):
        from bev_osm.mia_runtime import setup_imports
        setup_imports()
        from mapper.models.segmentation_head import SegmentationHead
        net = StarMethod({}, SegmentationHead(128, 6))
        net.set_feature_stats(torch.zeros(128), torch.ones(128))
        condition = {'bev': torch.randn(1, 128, 100, 100), 'support': torch.ones(1, 1, 100, 100)}
        node = {'center_rc': [50, 50], 'branch_presence': [1.] + [0.] * 15,
                'branch_valid': [1.] * 16, 'vector_valid': [1.] + [0.] * 15,
                'vector_m': [[-4., 0.]] + [[0., 0.]] * 15}
        batch = {'id': ['fixture'], 'grid': FRONT, 'stars': [[node]],
                 'target': torch.zeros(1, 6, 100, 100)}
        net.set_stage('structure'); net.train()
        net.loss(batch, condition, 'structure')['loss'].backward()
        self.assertGreater(float(net.generator.geometry.weight.grad.abs().sum()), 0.)
        self.assertTrue(all(p.grad is None for p in net.decoder.parameters()))
        net.zero_grad(set_to_none=True); net.set_stage('map'); net.train()
        net.loss(batch, condition, 'map')['loss'].backward()
        self.assertTrue(all(p.grad is None for p in net.generator.parameters()))
        self.assertGreater(float(net.decoder.adapters[0][-1].weight.grad.abs().sum()), 0.)
        net.eval()
        pred = net.predict({'id': ['fixture'], 'grid': FRONT}, condition, steps=2)
        self.assertEqual(tuple(pred['prob'].shape), (1, 6, 100, 100))
        self.assertTrue(torch.isfinite(pred['prob']).all())


if __name__ == '__main__':
    unittest.main()
