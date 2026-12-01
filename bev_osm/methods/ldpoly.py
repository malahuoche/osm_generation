"""Author LDPoly full width192 / KL-f8 / CEFM / four-L1 / DDIM adaptation.

The original two latent targets are preserved for each of the six OSM classes:
binary area mask and its polygon-vertex heatmap. Six class identities share one
full author U-Net through its existing class-embedding branch. No SDF or road
centerline is substituted for polygon vertices. Only visual BEV is conditioned.
"""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from .diffmap_architecture import pad, weighted_mean
from .diffmap_vendor import load_operators
from .ldpoly_codec import FullKLCodec, FullBEVCondition


class LDPolyMethod(nn.Module):
    stages = ("generator",)

    def __init__(self, config):
        super().__init__()
        self.config = config
        assets = config.get("assets", {})
        ops = load_operators(assets.get("ldpoly_repo"))
        self.make_ddim_timesteps = ops.make_ddim_timesteps
        self.make_ddim_sampling_parameters = ops.make_ddim_sampling_parameters
        self.codec = FullKLCodec(assets.get("kl_checkpoint", "weights/kl-f8/model.ckpt"),
            assets.get("ldpoly_repo"), assets.get("kl_sha256"))
        self.condition = FullBEVCondition(self.codec)
        self.unet = ops.CEFMUNet(image_size=32, in_channels=12, out_channels=8,
            model_channels=192, attention_resolutions=(1, 2, 4, 8),
            num_res_blocks=2, channel_mult=(1, 2, 2, 4, 4), num_heads=8,
            use_scale_shift_norm=True, resblock_updown=True, dropout=.2,
            use_spatial_transformer=False, use_checkpoint=True, num_classes=6)
        from ldm.modules.ema import LitEma
        self.model_ema = LitEma(self.unet)
        beta = torch.as_tensor(ops.make_beta_schedule("linear", 1000, .0015, .0155), dtype=torch.float32)
        self.register_buffer("alpha_bar", (1 - beta).cumprod(0))
        self.register_buffer("mask_scale", torch.tensor(1.))
        self.register_buffer("vertex_scale", torch.tensor(1.))
        self.register_buffer("scale_initialized", torch.tensor(False))
        self.stage = "generator"
        self.set_stage("generator")

    def set_stage(self, stage):
        if stage != "generator":
            raise ValueError("LDPoly uses pretrained frozen KL-f8; only generator stage is supported")
        self.stage = stage
        self.requires_grad_(True)
        self.codec.requires_grad_(False)
        self.codec.eval()
        return self

    def after_optimizer_step(self):
        self.model_ema(self.unet)

    @contextmanager
    def ema_scope(self):
        self.model_ema.store(self.unet.parameters())
        self.model_ema.copy_to(self.unet)
        try:
            yield
        finally:
            self.model_ema.restore(self.unet.parameters())

    def _condition(self, condition):
        return self.condition(condition["bev"], condition["support"].to(condition["bev"]))

    def loss(self, batch, condition, stage):
        if stage != self.stage or condition is None:
            raise ValueError("LDPoly generator loss requires image-derived BEV condition")
        target = batch["target"].float()
        support = batch["support"].float()
        heat = batch.get("extras", {}).get("vertex_heatmap")
        if heat is None:
            raise KeyError("extras.vertex_heatmap must contain six contour-vertex maps, not centerlines")
        heat = heat.float()
        if target.ndim != 4 or target.shape[1] != 6 or heat.shape != target.shape:
            raise ValueError("LDPoly area/vertex targets must both have shape Bx6xHxW")
        b, _, h, w = target.shape
        scalar_support = support[:, None].expand(b, 6, 1, h, w).reshape(b * 6, 1, h, w)
        vertex_valid = batch.get("extras", {}).get("vertex_valid", support)
        vertex_valid = vertex_valid.expand_as(target).reshape(b * 6, 1, h, w).float()
        scalar_target = target.reshape(b * 6, 1, h, w)
        scalar_heat = heat.reshape(b * 6, 1, h, w)
        with torch.no_grad():
            clean_mask = self.codec.sample_scalar(scalar_target, scalar_support)
            clean_vertex = self.codec.sample_scalar(scalar_heat, scalar_support)
        weight = F.avg_pool2d(pad(scalar_support, 128), 8, 8)
        vertex_weight = F.avg_pool2d(pad(vertex_valid * scalar_support, 128), 8, 8)
        if not bool(self.scale_initialized):
            if not self.training:
                raise RuntimeError("LDPoly latent scales must be initialized by TRAIN only")
            # Mirrors the author's first-training-batch scale_by_std policy.
            # Support-aware statistics are the explicit unknown-domain adaptation.
            for state, scale in ((clean_mask, self.mask_scale), (clean_vertex, self.vertex_scale)):
                selected = state[weight.expand_as(state) > 0]
                if selected.numel() < 2:
                    raise ValueError("TRAIN batch has insufficient observed latent cells")
                scale.copy_(selected.std().clamp_min(1e-6).reciprocal())
            self.scale_initialized.fill_(True)
        clean_mask = clean_mask * self.mask_scale
        clean_vertex = clean_vertex * self.vertex_scale
        noise_mask, noise_vertex = torch.randn_like(clean_mask), torch.randn_like(clean_vertex)
        t = torch.randint(0, 1000, (b * 6,), device=target.device)
        a = self.alpha_bar[t, None, None, None].to(clean_mask)
        noisy_mask = a.sqrt() * clean_mask + (1 - a).sqrt() * noise_mask
        noisy_vertex = a.sqrt() * clean_vertex + (1 - a).sqrt() * noise_vertex
        condition_latent = self._condition(condition).repeat_interleave(6, 0)
        classes = torch.arange(6, device=target.device).repeat(b)
        estimate = self.unet(torch.cat((noisy_mask, noisy_vertex, condition_latent), 1),
            timesteps=t, y=classes)
        predicted_mask, predicted_vertex = estimate.chunk(2, 1)
        recovered_mask = (noisy_mask - (1 - a).sqrt() * predicted_mask) / a.sqrt()
        recovered_vertex = (noisy_vertex - (1 - a).sqrt() * predicted_vertex) / a.sqrt()
        terms = {
            "mask_noise_l1": weighted_mean((predicted_mask - noise_mask).abs(), weight),
            "vertex_noise_l1": weighted_mean((predicted_vertex - noise_vertex).abs(), vertex_weight),
            "mask_clean_l1": weighted_mean((recovered_mask - clean_mask).abs(), weight),
            "vertex_clean_l1": weighted_mean((recovered_vertex - clean_vertex).abs(), vertex_weight),
        }
        return {"loss": sum(terms.values()), **terms}

    @torch.no_grad()
    def predict(self, batch, condition, steps=None, generator=None):
        # No target, vertices, source IDs, GPS or map reference is read here.
        if not bool(self.scale_initialized):
            raise RuntimeError("Checkpoint has no TRAIN-fitted LDPoly latent scales")
        steps = int(steps or 20)
        if not 1 <= steps <= 1000 or 1000 % steps:
            raise ValueError("Author uniform DDIM requires a step count dividing 1000 (default20)")
        time = self.make_ddim_timesteps("uniform", steps, 1000, verbose=False)
        if max(time) >= len(self.alpha_bar):
            raise ValueError("Author DDIM adds one to indices; 1000 sampling steps exceed the schedule")
        _, alphas, previous = self.make_ddim_sampling_parameters(
            self.alpha_bar.detach().cpu().numpy(), time, eta=0., verbose=False)
        latent = self._condition(condition)
        b, _, lh, lw = latent.shape
        size = condition["bev"].shape[-2:]
        probabilities, vertices = [], []
        with self.ema_scope():
            for cls in range(6):
                state = torch.randn((b, 8, lh, lw), device=latent.device,
                    dtype=latent.dtype, generator=generator)
                classes = torch.full((b,), cls, device=latent.device, dtype=torch.long)
                for index in reversed(range(len(time))):
                    t = torch.full((b,), int(time[index]), device=latent.device, dtype=torch.long)
                    eps = self.unet(torch.cat((state, latent), 1), timesteps=t, y=classes)
                    a, ap = state.new_tensor(alphas[index]), state.new_tensor(previous[index])
                    clean = (state - (1 - a).sqrt() * eps) / a.sqrt()
                    state = ap.sqrt() * clean + (1 - ap).sqrt() * eps
                mask, heat = state.chunk(2, 1)
                probabilities.append(self.codec.decode_scalar(mask / self.mask_scale, size))
                vertices.append(self.codec.decode_scalar(heat / self.vertex_scale, size))
        return {"prob": torch.cat(probabilities, 1), "vertex_heatmap": torch.cat(vertices, 1)}


LDPoly = LDPolyMethod
Model = LDPolyMethod
