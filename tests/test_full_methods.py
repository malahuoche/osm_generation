"""Full-architecture shapes and sampler contracts, not accuracy experiments.

Run: python -m unittest discover -s tests -p test_full_methods.py -v
All full networks live on the meta device (no parameter storage is allocated).
Architecture/DDIM tests explicitly skip without the pinned LDPoly source.
No pretrained checkpoint, target dataset or training run is needed.
"""
from pathlib import Path
import os
import unittest

import numpy as np
import torch

from bev_osm.methods.diffmap_ddm import q, reverse, reverse_moments
from bev_osm.methods.diffmap_architecture import pad


REPO = Path(os.environ.get("LDPOLY_REPO",
    Path(__file__).resolve().parents[1] / "third_party" / "LDPoly"))
HAS_SOURCE = (REPO / "ldm/modules/diffusionmodules/openaimodel_original.py").is_file()
MISSING = "Full pinned LDPoly source is required: run setup or set LDPOLY_REPO"


class DDMContractTests(unittest.TestCase):
    def test_published_training_numbers_are_not_overridden_by_default_batch(self):
        from bev_osm.config import load_config
        config = load_config("diffmap", "kitti")
        codec, generator = (config["train"]["stages"][name] for name in ("codec", "generator"))
        self.assertEqual(codec["batch_size"], 8)
        self.assertEqual((codec["epochs"], generator["epochs"]), (30, 30))
        self.assertEqual((codec["lr"], generator["lr"]), (5e-6, 2e-4))
        self.assertEqual(codec["scheduler"]["gamma"], .95)
        self.assertEqual(generator["scheduler"]["fractions"], [.7, .9, 1.])
        self.assertAlmostEqual(generator["scheduler"]["gamma"], 1 / 3)
        self.assertEqual(config["train"]["optimizer"], "adamw")

    def test_forward_endpoints_and_interior(self):
        clean = torch.tensor([[[[2., 3.]]]])
        noise = torch.tensor([[[[-1., 1.]]]])
        self.assertTrue(torch.equal(q(clean, 0., noise), clean))
        self.assertTrue(torch.equal(q(clean, 1., noise), noise))
        self.assertTrue(torch.allclose(q(clean, .25, noise), .75 * clean + .5 * noise))

    def test_twenty_step_oracle_reconstructs_clean(self):
        rng = torch.Generator().manual_seed(19)
        clean = torch.randn((2, 4, 3, 3), generator=rng)
        state = torch.randn(clean.shape, generator=rng)
        for index in range(20):
            t = (20 - index) / 20
            step = t if index == 19 else .05
            epsilon = (state - (1 - t) * clean) / t ** .5
            state = reverse(state, clean, epsilon, t, step,
                torch.randn(clean.shape, generator=rng))
        self.assertLess(float((state - clean).abs().max()), 3e-6)

    def test_last_step_keeps_dual_head_residual(self):
        state = torch.full((1, 4, 2, 2), 3.)
        clean, eps = torch.ones_like(state), torch.zeros_like(state)
        mean, variance = reverse_moments(state, clean, eps, .05, .05)
        self.assertEqual(float(variance.max()), 0.)
        self.assertTrue(torch.allclose(mean, state + .05 * clean))
        self.assertFalse(torch.allclose(mean, clean))
        self.assertTrue(torch.equal(reverse(state, clean, eps, .05, .05,
            torch.full_like(state, 99.)), mean))

    def test_invalid_transition_is_rejected(self):
        state = torch.zeros(1, 4, 2, 2)
        for t, s in ((0., 0.), (.1, .2), (1.1, .05), (.5, -.1)):
            with self.subTest(t=t, s=s), self.assertRaises(ValueError):
                reverse_moments(state, state, state, t, s)

    def test_padding_preserves_metric_pixels(self):
        original = torch.arange(100 * 101).reshape(1, 1, 100, 101)
        padded = pad(original)
        self.assertEqual(tuple(padded.shape), (1, 1, 128, 128))
        self.assertTrue(torch.equal(padded[..., :100, :101], original))
        self.assertEqual(int(padded[..., 100:, :].sum()), 0)
        self.assertEqual(int(padded[..., :100, 101:].sum()), 0)

    def test_vq_equation7_stop_gradients_and_straight_through(self):
        from torch import nn
        from bev_osm.methods.diffmap_architecture import FullVQCodec
        # Test the real quantizer in isolation. This fixture creates no encoder
        # or decoder and is not a smaller model used for experiments.
        codec = FullVQCodec.__new__(FullVQCodec)
        nn.Module.__init__(codec)
        codec.latent_channels, codec.commitment = 2, .25
        codec.embedding = nn.Embedding.from_pretrained(torch.tensor([[0., 0.], [4., 4.]]), freeze=False)
        z = torch.tensor([[[[.2]], [[.4]]]], requires_grad=True)
        quantized, vq, ids = codec.quantize(z)
        self.assertEqual(ids.tolist(), [0])
        self.assertTrue(torch.equal(quantized, torch.zeros_like(z)))
        self.assertTrue(torch.allclose(vq, 1.25 * z.detach().square()))
        quantized.sum().backward(retain_graph=True)
        self.assertTrue(torch.equal(z.grad, torch.ones_like(z)))
        self.assertIsNone(codec.embedding.weight.grad)
        z.grad = None
        vq.sum().backward()
        self.assertTrue(torch.allclose(z.grad, .5 * z.detach()))
        self.assertTrue(torch.allclose(codec.embedding.weight.grad,
            torch.tensor([[-.4, -.8], [0., 0.]])))

    def test_hdmapnet_instance_separation_matches_reference_formula(self):
        from bev_osm.methods.diffmap_losses import instance_loss
        embedding = torch.tensor([[[[0., 2.]]]], requires_grad=True)
        ids = torch.tensor([[[1, 2]]])
        variance, distance = instance_loss(embedding, ids, torch.ones_like(ids).bool())
        # HDMapNet uses ordered pairs / (n*(n-1)) /2; at distance2, margin3,
        # the loss is .5. This protects the frequently mistaken factor of2.
        self.assertEqual(float(variance), 0.)
        self.assertEqual(float(distance), .5)
        distance.backward()
        self.assertTrue(torch.allclose(embedding.grad, torch.tensor([[[[1., -1.]]]])))

    def test_zero_sampling_steps_do_not_silently_use_default_twenty(self):
        from torch import nn
        from bev_osm.methods.diffmap import DiffMapMethod
        method = DiffMapMethod.__new__(DiffMapMethod)
        nn.Module.__init__(method)
        with self.assertRaisesRegex(ValueError, "positive"):
            method.predict(None, None, steps=0)


@unittest.skipUnless(HAS_SOURCE, MISSING)
class FullArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bev_osm.methods.diffmap import DiffMapMethod
        from bev_osm.methods.diffmap_vendor import load_operators
        cls.ops = load_operators(str(REPO))
        with torch.device("meta"):
            cls.diffmap = DiffMapMethod({"assets": {"ldpoly_repo": str(REPO)}}).eval()
            cls.ldpoly = cls.ops.CEFMUNet(image_size=32, in_channels=12, out_channels=8,
                model_channels=192, attention_resolutions=(1, 2, 4, 8),
                num_res_blocks=2, channel_mult=(1, 2, 2, 4, 4), num_heads=8,
                use_scale_shift_norm=True, resblock_updown=True, dropout=.2,
                use_spatial_transformer=False, use_checkpoint=True, num_classes=6).eval()

    def test_full_capacity_and_no_accidental_shared_parameters(self):
        model = self.diffmap
        self.assertTrue(all(p.device.type == "meta" for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_108_479_792)
        self.assertEqual(sum(p.numel() for p in model.codec.parameters()), 67_865_650)
        self.assertEqual(sum(p.numel() for p in model.baseline.parameters()), 8_052_283)
        # One encoder/middle; only two independent decoder paths, not two UNets.
        core = model.denoiser.backbone
        clean_ids = {id(p) for p in core.output_blocks.parameters()}
        noise_ids = {id(p) for p in model.denoiser.noise_output_blocks.parameters()}
        self.assertFalse(clean_ids & noise_ids)
        self.assertEqual(len(core.output_blocks), len(model.denoiser.noise_output_blocks))
        self.assertEqual(sum(p.numel() for _, p in model.named_parameters(remove_duplicate=False)),
            sum(p.numel() for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in self.ldpoly.parameters()), 295_988_744)

    def test_diffmap_front_and_surround_shapes(self):
        for size, latent_size in ((100, 16), (200, 32)):
            with self.subTest(size=size), torch.device("meta"):
                bev = torch.empty(1, 128, size, size)
                z = torch.empty(1, 4, latent_size, latent_size)
                pred = self.diffmap.denoiser(z, torch.empty(1), bev)
                self.assertEqual(tuple(pred["clean"].shape), tuple(z.shape))
                self.assertEqual(tuple(pred["epsilon"].shape), tuple(z.shape))
                features = self.diffmap.codec.decode_features(z, quantize=False)
                self.assertEqual(tuple(features.shape), (1, 128, latent_size * 8, latent_size * 8))
                maps = self.diffmap.map_heads(features, (size, size))
                for key, channels in (("semantic", 6), ("instance", 16), ("direction", 37)):
                    self.assertEqual(tuple(maps[key].shape), (1, channels, size, size))

    def test_full_resnet_baseline_all_tasks_and_grid_shapes(self):
        baseline = self.diffmap.baseline
        self.assertEqual([len(baseline.layer1), len(baseline.layer2), len(baseline.layer3)], [2, 2, 2])
        self.assertEqual(set(baseline.decoders), {"semantic", "instance", "direction"})
        for size in (100, 200):
            with self.subTest(size=size), torch.device("meta"):
                output = baseline(torch.empty(1, 128, size, size))
                for key, channels in (("semantic", 6), ("instance", 16), ("direction", 37)):
                    self.assertEqual(tuple(output[key].shape), (1, channels, size, size))
        branches = [{id(p) for p in decoder.parameters()} for decoder in baseline.decoders.values()]
        self.assertFalse(branches[0] & branches[1] | branches[1] & branches[2] | branches[0] & branches[2])

    def test_ldpoly_full_cefm_dual_latent_shapes(self):
        for size in (16, 32):
            with self.subTest(size=size), torch.device("meta"):
                output = self.ldpoly(torch.empty(1, 12, size, size),
                    timesteps=torch.empty(1, dtype=torch.long), y=torch.empty(1, dtype=torch.long))
                self.assertEqual(tuple(output.shape), (1, 8, size, size))

    def test_author_ddim_indices_and_twenty_step_oracle(self):
        ops = self.ops
        beta = np.asarray(ops.make_beta_schedule("linear", 1000, .0015, .0155))
        alpha_bar = np.cumprod(1 - beta)
        times = ops.make_ddim_timesteps("uniform", 20, 1000, verbose=False)
        sigma, alpha, previous = ops.make_ddim_sampling_parameters(alpha_bar, times, 0., verbose=False)
        np.testing.assert_array_equal(times, np.arange(1, 1000, 50))
        self.assertEqual(float(previous[0]), float(alpha_bar[0]))
        self.assertNotEqual(float(previous[0]), 1.)
        self.assertTrue(np.equal(sigma, 0.).all())
        rng = torch.Generator().manual_seed(23)
        clean = torch.randn((1, 8, 3, 3), generator=rng, dtype=torch.float64)
        eps = torch.randn(clean.shape, generator=rng, dtype=torch.float64)
        state = alpha[-1] ** .5 * clean + (1 - alpha[-1]) ** .5 * eps
        for index in reversed(range(20)):
            recovered = (state - (1 - alpha[index]) ** .5 * eps) / alpha[index] ** .5
            state = previous[index] ** .5 * recovered + (1 - previous[index]) ** .5 * eps
        expected = alpha_bar[0] ** .5 * clean + (1 - alpha_bar[0]) ** .5 * eps
        self.assertLess(float((state - expected).abs().max()), 1e-10)


if __name__ == "__main__":
    unittest.main()
