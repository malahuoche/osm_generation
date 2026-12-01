"""Full-size paper-based DiffMap adaptation for six native OSM raster layers.

Not author code and not a claim to reproduce the unpublished author widths.
See docs/methods.md for the explicit LDM reference architecture and differences.
Inference reads visual BEV and calibration-derived support only; target maps,
source instances and source tangents are training supervision only.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .diffmap_architecture import FullVQCodec, FullDualUNet, MapHeads, pad, weighted_mean
from .diffmap_losses import semantic_loss, map_supervision
from .diffmap_ddm import q, reverse
from .diffmap_baseline import FullBEVBaseline


LABEL_KEYS = ("road_instance", "building_instance", "road_instance_valid",
    "building_instance_valid", "road_direction_fwd", "road_direction_bwd", "direction_valid")


class DiffMap(nn.Module):
    stages = ("codec", "generator")

    def __init__(self, config):
        super().__init__()
        self.config = config
        assets = config.get("assets", {})
        repo = assets.get("ldpoly_repo")
        self.codec = FullVQCodec(repo)
        self.denoiser = FullDualUNet(repo)
        self.map_heads = MapHeads(self.codec.semantic)
        self.baseline = FullBEVBaseline()
        self.register_buffer("heads_initialized", torch.tensor(False))
        self.register_buffer("codec_ready", torch.tensor(False))
        self.stage = "codec"
        self.set_stage("codec")

    def set_stage(self, stage):
        if stage not in self.stages:
            raise ValueError(f"DiffMap stages are {self.stages}, got {stage}")
        self.stage = stage
        self.requires_grad_(stage == "generator")
        self.codec.requires_grad_(stage == "codec")
        if stage == "generator":
            # Stage-wise freezing and semantic-head weight transfer are explicit
            # LDM-style choices: DiffMap publishes stages but not this policy.
            if not bool(self.heads_initialized):
                self.map_heads.semantic.load_state_dict(self.codec.semantic.state_dict())
                self.heads_initialized.fill_(True)
            self.codec.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.stage == "generator":
            self.codec.eval()
        return self

    def _targets(self, batch):
        target, support = batch["target"], batch["support"].float()
        if target.ndim != 4 or target.shape[1] != 6 or support.shape != target[:, :1].shape:
            raise ValueError("DiffMap expects native Bx6xHxW targets and Bx1xHxW support")
        return target.float(), support

    def loss(self, batch, condition, stage):
        if stage != self.stage:
            raise RuntimeError("Call set_stage(stage) before constructing its optimizer")
        target, support = self._targets(batch)
        if stage == "codec":
            logits, vq, _ = self.codec(target, support)
            # Eq.7 does not specify the map reconstruction likelihood. Independent
            # Bernoulli BCE is the six-overlapping-layer task likelihood; no GAN
            # or LPIPS term is added since DiffMap does not report either.
            reconstruction = semantic_loss(logits, target, support, positive_weight=1.)
            weights = F.avg_pool2d(pad(support), 8, 8)
            quantization = weighted_mean(vq, weights)
            self.codec_ready.fill_(True)
            return {"loss": reconstruction + quantization,
                "reconstruction": reconstruction, "vq_commitment": quantization}
        if condition is None:
            raise ValueError("Generator training requires visual BEV")
        if not bool(self.codec_ready):
            raise RuntimeError("Train/load the full VQ codec before generator training")
        labels = batch.get("extras", {})
        missing = [key for key in LABEL_KEYS if key not in labels]
        if missing:
            raise KeyError(f"Source entity/tangent labels missing: {missing}; run label preprocessing")
        labels = {key: labels[key] for key in LABEL_KEYS}
        for key in ("road_instance_valid", "building_instance_valid", "direction_valid"):
            labels[key] = labels[key].bool() & support[:, 0].bool()
        bev = condition["bev"] * condition["support"].to(condition["bev"])
        with torch.no_grad():
            clean = self.codec.encode(target, support)
        eps = torch.randn_like(clean)
        # DDM reference Algorithm1 samples continuous t uniformly. DiffMap v2
        # cites this method but leaves its own forward/time configuration absent.
        t = torch.rand(len(clean), device=clean.device, dtype=clean.dtype)
        noisy = q(clean, t, eps)
        pred = self.denoiser(noisy, t, bev)
        weights = F.avg_pool2d(pad(support), 8, 8)
        clean_loss = weighted_mean((pred["clean"] - clean).square(), weights)
        noise_loss = weighted_mean((pred["epsilon"] - eps).square(), weights)
        features = self.codec.decode_features(pred["clean"])
        maps = self.map_heads(features, target.shape[-2:])
        map_loss, terms = map_supervision(maps, target, support, labels)
        baseline_loss, baseline_terms = map_supervision(self.baseline(bev), target, support, labels)
        # Eq.8 explicitly weights the two MSEs equally. Map/head losses follow
        # HDMapNet; equal weighting of the generated-map and direct-BEV losses
        # is an explicit implementation choice because Eq.9 does not resolve
        # their separate coefficients in author code.
        return {"loss": clean_loss + noise_loss + map_loss + baseline_loss,
            "clean_mse": clean_loss, "noise_mse": noise_loss,
            "baseline": baseline_loss, **terms,
            **{f"baseline_{key}": value for key, value in baseline_terms.items()},
            "instance_valid_pixels": (labels["road_instance_valid"].sum() + labels["building_instance_valid"].sum()).float(),
            "direction_valid_pixels": labels["direction_valid"].sum().float()}

    @torch.no_grad()
    def predict(self, batch, condition, steps=None, generator=None):
        # Deliberately do not inspect batch, including its target/extras.
        steps = int(20 if steps is None else steps)
        if steps < 1:
            raise ValueError("steps must be positive")
        if not bool(self.codec_ready):
            raise RuntimeError("No trained full VQ codec in this checkpoint")
        bev = condition["bev"] * condition["support"].to(condition["bev"])
        b, _, h, w = bev.shape
        ph, pw = pad(bev).shape[-2:]
        probabilities = []
        for _ in range(3):
            z = torch.randn((b, 4, ph // 8, pw // 8), device=bev.device,
                dtype=bev.dtype, generator=generator)
            for j in range(steps):
                t = z.new_full((b,), (steps - j) / steps)
                dt = t if j == steps - 1 else z.new_full((b,), 1 / steps)
                pred = self.denoiser(z, t, bev)
                innovation = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
                # Keep the stochastic state precision under optional AMP.
                z = reverse(z, pred["clean"].to(z), pred["epsilon"].to(z), t, dt, innovation)
            maps = self.map_heads(self.codec.decode_features(z), (h, w))
            probabilities.append(maps["semantic"].sigmoid())
        # IV-A4 states mean of3 results, but not logits vs probabilities. Keep
        # this explicit probability-domain averaging (not claimed author detail).
        return {"prob": torch.stack(probabilities).mean(0),
            "baseline_prob": self.baseline(bev)["semantic"].sigmoid()}


DiffMapMethod = DiffMap
Model = DiffMap
