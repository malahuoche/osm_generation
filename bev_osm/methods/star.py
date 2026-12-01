"""Two-stage star geometry generation and full MIA map decoding.

Port of the referenced star-decoder experiment, with metric grid adaptation
for six-view ego maps. FM operates on junction geometry, not map pixels or a
map autoencoder. Candidate existence is a separate classification output.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from ..vision import grid_dict


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


class QueryBlock(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(3)])
        self.ff = nn.Sequential(nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width))

    def forward(self, q, kv, padding):
        n = self.norms[0](q)
        q = q + self.self_attn(n, n, n, need_weights=False)[0]
        q = q + self.cross_attn(self.norms[1](q), kv, kv, key_padding_mask=padding, need_weights=False)[0]
        return q + self.ff(self.norms[2](q))


class StarGenerator(nn.Module):
    def __init__(self, queries=4):
        super().__init__()
        self.queries_count = int(queries)
        if self.queries_count < 1:
            raise ValueError('Star candidate capacity must be positive')
        self.encoder = nn.Sequential(nn.Conv2d(131, 64, 1), nn.GroupNorm(8, 64), nn.SiLU(),
                                     nn.Conv2d(64, 64, 3, padding=1), nn.SiLU())
        self.queries = nn.Parameter(torch.randn(self.queries_count, 64) * .02)
        self.state = nn.Linear(34, 64)
        self.time = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64))
        self.blocks = nn.ModuleList([QueryBlock(), QueryBlock()])
        self.norm = nn.LayerNorm(64)
        self.geometry = nn.Linear(64, 34)
        self.classify = nn.Linear(64, 17)
        nn.init.constant_(self.classify.bias, -1.4)

    def encode(self, bev, support):
        small = F.avg_pool2d(bev, 4)
        s = F.avg_pool2d(support, 4)
        h, w = small.shape[-2:]
        rr, cc = torch.meshgrid(torch.linspace(-1, 1, h, device=bev.device, dtype=bev.dtype),
                                torch.linspace(-1, 1, w, device=bev.device, dtype=bev.dtype), indexing='ij')
        pos = torch.stack((rr, cc))[None].expand(len(bev), -1, -1, -1)
        x = self.encoder(torch.cat((small, s, pos), 1))
        padding = s[:, 0].flatten(1) <= 0
        if padding.all(1).any():
            raise ValueError('A star input has no geometric camera support')
        return x.flatten(2).transpose(1, 2), padding

    def forward_encoded(self, encoded, state, t):
        phase = torch.stack((t, t.square(), torch.sin(torch.pi * t), torch.cos(torch.pi * t)), -1)
        q = self.queries[None] + self.state(state) + self.time(phase)[:, None]
        for block in self.blocks:
            q = block(q, *encoded)
        q = self.norm(q)
        return self.geometry(q), self.classify(q)

    def forward(self, bev, support, state, t):
        return self.forward_encoded(self.encode(bev, support), state, t)


def centre_half(grid, tensor):
    grid = grid_dict(grid)
    return tensor.new_tensor([(grid['height'] - 1) / 2, (grid['width'] - 1) / 2])


def pack(geometry, logits, grid):
    b, k = geometry.shape[:2]
    vectors = geometry[..., 2:].reshape(b, k, 16, 2) * 4
    vectors = vectors / (vectors.norm(dim=-1, keepdim=True) / 4).clamp_min(1)
    centre = (geometry[..., :2] + 1) * centre_half(grid, geometry)
    return torch.cat((logits[..., :1].sigmoid(), centre, logits[..., 1:].sigmoid(), vectors.flatten(-2)), -1)


def targets(noise, nodes, assignment, grid):
    """Hungarian coupling is fixed before interpolation; unknowns stay masked."""
    target = noise.detach().clone()
    mask = torch.zeros_like(noise)
    present = noise.new_zeros(noise.shape[:2])
    stable = torch.ones_like(noise)
    branches = noise.new_zeros(*noise.shape[:2], 16)
    branch_valid = torch.zeros_like(branches)
    half = centre_half(grid, noise)
    for i, truth in enumerate(nodes):
        if len(truth) > noise.shape[1]:
            raise ValueError(f'{len(truth)} GT junctions exceed configured star_queries={noise.shape[1]}')
        if not truth:
            continue
        centres = noise.new_tensor([n['center_rc'] for n in truth]) / half - 1
        qi, gi = linear_sum_assignment(torch.cdist(assignment[i, :, :2].detach(), centres).cpu().numpy())
        for q, j in zip(qi, gi):
            node = truth[j]
            present[i, q] = 1
            stable[i, q] = 0
            target[i, q, :2] = centres[j]
            mask[i, q, :2] = 1
            vector_mask = noise.new_tensor(node['vector_valid'])[:, None].expand(-1, 2).flatten()
            absent = noise.new_tensor(np.asarray(node['branch_valid']) * (1 - np.asarray(node['branch_presence'])))
            absent = absent[:, None].expand(-1, 2).flatten()
            vectors = noise.new_tensor(node['vector_m']).flatten() / 4
            target[i, q, 2:] = torch.where(vector_mask > 0, vectors,
                torch.where(absent > 0, torch.zeros_like(vectors), target[i, q, 2:]))
            mask[i, q, 2:] = vector_mask
            stable[i, q, 2:] = absent
            branches[i, q] = noise.new_tensor(node['branch_presence'])
            branch_valid[i, q] = noise.new_tensor(node['branch_valid'])
    return target, mask, present, branches, branch_valid, stable


def render(candidates, support, resolution=.5):
    """Three differentiable soft hints: centres, branch segments, endpoints."""
    b, k = candidates.shape[:2]
    h, w = support.shape[-2:]
    rr, cc = torch.meshgrid(torch.arange(h, device=candidates.device, dtype=candidates.dtype),
                            torch.arange(w, device=candidates.device, dtype=candidates.dtype), indexing='ij')
    grid = torch.stack((rr, cc), -1) * float(resolution)
    delta = grid[None, None] - candidates[:, :, None, None, 1:3] * float(resolution)
    score = candidates[:, :, 0]
    centre = (torch.exp(-delta.square().sum(-1) / 18) * score[:, :, None, None]).amax(1)
    line, end = torch.zeros_like(centre), torch.zeros_like(centre)
    vectors = candidates[:, :, 19:].reshape(b, k, 16, 2)
    for j in range(16):
        v = vectors[:, :, j, None, None]
        fraction = ((delta * v).sum(-1) / v.square().sum(-1).clamp_min(1e-6)).clamp(0, 1)
        weight = (score * candidates[:, :, 3 + j])[:, :, None, None]
        line = torch.maximum(line, (torch.exp(-(delta - fraction[..., None] * v).square().sum(-1) / 2) * weight).amax(1))
        end = torch.maximum(end, (torch.exp(-(delta - v).square().sum(-1) / 2) * weight).amax(1))
    return torch.stack((centre, line, end), 1) * support


class StructureDecoder(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.adapters = nn.ModuleList([nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.SiLU(), nn.Conv2d(16, channels, 1, bias=False)) for channels in [64, 128, 256]])
        for module in self.adapters:
            nn.init.zeros_(module[-1].weight)

    def forward(self, bev, condition):
        d = self.decoder
        def add(x, k):
            return x + self.adapters[k](F.interpolate(condition, size=x.shape[-2:], mode='bilinear', align_corners=False))
        h1 = add(d.layer1(d.dropout(d.relu(d.bn1(d.first_conv(bev))))), 0)
        h2 = add(d.layer2(d.dropout(h1)), 1)
        h3 = add(d.layer3(d.dropout(h2)), 2)
        x = d.dropout(d.up3_skip(d.dropout(h3), h2))
        x = d.dropout(d.up2_skip(x, h1))
        x = d.dropout(d.up1_skip(x, bev))
        return d.segmentation_head(x)


class StarMethod(nn.Module):
    stages = ('structure', 'map')
    requires_feature_stats = True

    def __init__(self, config, decoder):
        super().__init__()
        self.config = dict(config or {})
        self.mode = self.config.get('star_mode', 'fm')
        if self.mode not in ('fm', 'direct'):
            raise ValueError('star_mode must be fm or direct')
        self.generator = StarGenerator(self.config.get('star_queries', 4))
        self.decoder = StructureDecoder(decoder)
        self.sampling_steps = int(self.config.get('sampling_steps', 8))
        self.register_buffer('feature_mean', torch.zeros(128))
        self.register_buffer('feature_std', torch.ones(128))
        self.register_buffer('feature_stats_ready', torch.tensor(False))
        self.set_stage('structure')

    @property
    def stats_ready(self):
        return bool(self.feature_stats_ready)

    def set_feature_stats(self, mean, std):
        mean = torch.as_tensor(mean, device=self.feature_mean.device, dtype=self.feature_mean.dtype)
        std = torch.as_tensor(std, device=self.feature_std.device, dtype=self.feature_std.dtype)
        if mean.shape != (128,) or std.shape != (128,) or not torch.isfinite(mean).all() or \
                not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError('Expected finite TRAIN-only 128-channel feature statistics')
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std.clamp_min(1e-3))
        self.feature_stats_ready.fill_(True)

    def normalized(self, bev, support):
        if not bool(self.feature_stats_ready):
            raise RuntimeError('Fit TRAIN-only BEV feature statistics before star training/prediction')
        return ((bev - self.feature_mean[None, :, None, None]) /
                self.feature_std[None, :, None, None]).clamp(-8, 8) * support

    def set_stage(self, stage):
        if stage not in self.stages:
            raise ValueError(f'Unknown star stage: {stage}')
        self.stage = stage
        self.generator.requires_grad_(stage == 'structure')
        self.decoder.requires_grad_(stage == 'map')

    def train(self, mode=True):
        super().train(mode)
        # Original star experiment keeps pretrained decoder normalization in
        # evaluation mode during map fine-tuning; InstanceNorm has no running stats.
        for module in self.decoder.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        if self.stage == 'map':
            self.generator.eval()
        return self

    def structure_loss(self, batch, condition):
        if 'stars' not in batch:
            raise ValueError('Star structure stage requires OSM-source stars from preprocessing')
        bev, support = condition['bev'], condition['support']
        x = self.normalized(bev, support)
        b, k = len(bev), self.generator.queries_count
        if self.mode == 'direct':
            g, logits = self.generator(x, support, bev.new_zeros(b, k, 34), bev.new_zeros(b))
            target, mask, present, branch, bv, stable = targets(g, batch['stars'], g, batch['grid'])
            stable = stable * present[..., None]
            endpoint, error = g, g - target
        else:
            eps = torch.randn(b, k, 34, device=bev.device, dtype=bev.dtype)
            target, mask, present, branch, bv, stable = targets(eps, batch['stars'], eps, batch['grid'])
            t = torch.rand(b, device=bev.device, dtype=bev.dtype)
            state = (1 - t[:, None, None]) * eps + t[:, None, None] * target
            v, logits = self.generator(x, support, state, t)
            endpoint = state + (1 - t[:, None, None]) * v
            error = v - (target - eps)
        geometry = masked_mean(error[..., :2].square(), mask[..., :2]) + masked_mean(error[..., 2:].square(), mask[..., 2:])
        stability = masked_mean(error.square(), stable)
        weights = torch.where(present > 0, 1., .1)
        valid = batch.get('star_valid')
        if valid is not None:
            half = centre_half(batch['grid'], endpoint)
            rc = ((endpoint[..., :2].detach() + 1) * half).round().long()
            h, w = support.shape[-2:]
            inside = (rc[..., 0] >= 0) & (rc[..., 0] < h) & (rc[..., 1] >= 0) & (rc[..., 1] < w)
            r, c = rc[..., 0].clamp(0, h - 1), rc[..., 1].clamp(0, w - 1)
            bi = torch.arange(b, device=bev.device)[:, None]
            ignored = inside & (support[bi, 0, r, c] > .5) & (valid.to(bev)[bi, 0, r, c] < .5) & (present == 0)
            weights = weights.masked_fill(ignored, 0)
        node = masked_mean(F.binary_cross_entropy_with_logits(logits[..., 0], present, reduction='none'), weights)
        bce = F.binary_cross_entropy_with_logits(logits[..., 1:], branch, reduction='none')
        branch_loss = masked_mean(bce, branch * bv) + masked_mean(bce, (1 - branch) * bv)
        scale = centre_half(batch['grid'], endpoint) * float(grid_dict(batch['grid'])['resolution'])
        centre = masked_mean(F.smooth_l1_loss(endpoint[..., :2] * scale, target[..., :2] * scale,
                                            beta=1., reduction='none'), mask[..., :2])
        vector = masked_mean(F.smooth_l1_loss(endpoint[..., 2:] * 4, target[..., 2:] * 4,
                                            beta=.5, reduction='none'), mask[..., 2:])
        loss = geometry + .1 * stability + node + branch_loss + .1 * centre + .25 * vector
        return {'loss': loss, 'geometry': geometry, 'node': node, 'branch': branch_loss,
                'centre_m': centre, 'vector_m': vector}

    @torch.no_grad()
    def generate(self, batch, condition, steps=None, generator=None):
        bev, support = condition['bev'], condition['support']
        encoded = self.generator.encode(self.normalized(bev, support), support)
        b, k = len(bev), self.generator.queries_count
        if self.mode == 'direct':
            g, logits = self.generator.forward_encoded(encoded, bev.new_zeros(b, k, 34), bev.new_zeros(b))
        else:
            nfe = self.sampling_steps if steps is None else int(steps)
            if nfe < 1:
                raise ValueError('Star Euler integration needs at least one step')
            if generator is None:
                ids = batch.get('id', batch.get('ids'))
                if ids is None or len(ids) != b:
                    raise ValueError('Sample IDs are required for reproducible star noise')
                g = torch.stack([torch.randn(k, 34, generator=torch.Generator().manual_seed(
                    int.from_bytes(hashlib.sha256(('star-decoder:' + str(s)).encode()).digest()[:8], 'little') % (2**63 - 1)))
                    for s in ids]).to(bev)
            else:
                g = torch.randn(b, k, 34, generator=generator, device=generator.device).to(bev)
            for step in range(nfe):
                v, _ = self.generator.forward_encoded(encoded, g, g.new_full((b,), step / nfe))
                g = g + v / nfe
            _, logits = self.generator.forward_encoded(encoded, g, g.new_ones(b))
        if not torch.isfinite(g).all() or not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite star geometry/classification')
        return pack(g, logits, batch['grid'])

    def loss(self, batch, condition, stage='map'):
        if stage == 'structure':
            return self.structure_loss(batch, condition)
        if stage != 'map':
            raise ValueError('Star stage must be structure or map')
        candidates = self.generate(batch, condition)
        hints = render(candidates, condition['support'], grid_dict(batch['grid'])['resolution'])
        logits = self.decoder(condition['bev'], hints)
        y = batch['target'].to(logits)
        support = condition['support'] * batch.get('support', torch.ones_like(condition['support'])).to(logits)
        weight = support.expand_as(y)
        bce = masked_mean(F.binary_cross_entropy_with_logits(logits, y, reduction='none'), weight)
        p = logits.sigmoid()
        dice = 1 - (2 * (p * y * weight).sum((0, 2, 3)) + 1) / ((p * weight + y * weight).sum((0, 2, 3)) + 1)
        return {'loss': bce + .5 * dice.mean(), 'bce': bce, 'dice': dice.mean()}

    @torch.no_grad()
    def predict(self, batch, condition, steps=None, generator=None):
        candidates = self.generate(batch, condition, steps, generator)
        hints = render(candidates, condition['support'], grid_dict(batch['grid'])['resolution'])
        logits = self.decoder(condition['bev'], hints)
        return {'prob': logits.sigmoid() * condition['support'], 'stars': candidates}
