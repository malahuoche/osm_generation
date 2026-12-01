"""MIA DINO visual encoder: native front projection or learned surround fusion."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def grid_dict(grid) -> dict:
    if is_dataclass(grid):
        grid = asdict(grid)
    elif hasattr(grid, 'to_dict'):
        grid = grid.to_dict()
    if not isinstance(grid, Mapping):
        raise TypeError('grid must be a mapping or dataclass')
    out = dict(grid)
    for key in ('height', 'width', 'resolution', 'origin_row', 'origin_col', 'frame'):
        if key not in out:
            raise ValueError(f'Missing metric-grid field: {key}')
    if min(int(out['height']), int(out['width'])) <= 0 or float(out['resolution']) <= 0:
        raise ValueError('Grid size and metres/cell must be positive')
    if out['frame'] not in ('front_camera', 'ego'):
        raise ValueError('Grid frame must be front_camera or ego')
    return out


def camera_ground_transform(T_ego_camera, *, dtype=torch.float32, device=None):
    """Camera-level (right,forward) -> ego-map (right=-ego_y,forward=ego_x).

The official image preprocessing removes the static camera roll/pitch. The
remaining 2-D rotation therefore uses the horizontal optical-axis heading.
Translation is the rig's horizontal lever arm, not geographic vehicle pose.
"""
    T = torch.as_tensor(T_ego_camera, dtype=dtype, device=device)
    if T.shape != (4, 4) or not torch.isfinite(T).all():
        raise ValueError('Expected finite static T_ego_camera 4x4')
    if not torch.allclose(T[3], T.new_tensor([0, 0, 0, 1]), atol=1e-5):
        raise ValueError('Invalid homogeneous camera extrinsic')
    R = T[:3, :3]
    if not torch.allclose(R.T @ R, torch.eye(3, dtype=R.dtype, device=R.device), atol=2e-4) or \
            not torch.isclose(torch.linalg.det(R), R.new_tensor(1.), atol=2e-4):
        raise ValueError('Camera extrinsic must contain a proper orthonormal rotation')
    forward = T[:2, 2]
    length = forward.norm()
    if float(length.detach()) < 1e-4:
        raise ValueError('Camera optical axis cannot be vertical for ground BEV')
    fx, fy = forward / length
    return torch.stack((
        torch.stack((fx, -fy, -T[1, 3])),
        torch.stack((fy, fx, T[0, 3])),
        T.new_tensor([0, 0, 1]),
    ))


def warp_camera_bev(features, support, grid, T_ego_camera=None):
    """Inverse-sample the official 100x100 camera grid, preserving gradients."""
    grid = grid_dict(grid)
    if features.ndim != 4 or features.shape[-2:] != (100, 100):
        raise ValueError('MIA camera features must use the original 100x100 grid')
    if support.shape != (len(features), 1, 100, 100):
        raise ValueError('Camera support must have shape Bx1x100x100')
    h, w = int(grid['height']), int(grid['width'])
    if grid['frame'] == 'front_camera':
        if (h, w) != (100, 100) or float(grid['resolution']) != .5 or \
                float(grid['origin_row']) != 100 or float(grid['origin_col']) != 50:
            raise ValueError('The camera-reference MIA grid is fixed at 50x50m, 0.5m/cell')
        return features, support.float()
    if T_ego_camera is None:
        raise ValueError('Surround fusion requires static camera-to-ego calibration')
    A = camera_ground_transform(T_ego_camera, dtype=features.dtype, device=features.device)
    rr, cc = torch.meshgrid(torch.arange(h, device=features.device, dtype=features.dtype),
                            torch.arange(w, device=features.device, dtype=features.dtype), indexing='ij')
    x = (cc - float(grid['origin_col'])) * float(grid['resolution'])
    y = (float(grid['origin_row']) - rr) * float(grid['resolution'])
    xy = torch.stack((x, y), -1)
    local = (xy - A[:2, 2]) @ A[:2, :2]
    # Official MIA sample positions: x=-25+0.5*col, y=50-0.5*row.
    col, row = local[..., 0] / .5 + 50, 100 - local[..., 1] / .5
    sampling = torch.stack(((col + .5) / 100 * 2 - 1,
                            (row + .5) / 100 * 2 - 1), -1)
    sampling = sampling[None].expand(len(features), -1, -1, -1)
    weights = F.grid_sample(support.float(), sampling, align_corners=False)
    valid = (weights >= 1 - 1e-4).to(features)
    value = F.grid_sample(features * support, sampling, align_corners=False)
    return value * valid, valid


def fuse_camera_bevs(features, supports, grid, transforms=None):
    if not features or len(features) != len(supports):
        raise ValueError('Provide matching nonempty camera feature/support lists')
    grid = grid_dict(grid)
    if grid['frame'] == 'front_camera' and len(features) != 1:
        raise ValueError('Camera-reference preprocessing expects exactly one front camera')
    transforms = [None] * len(features) if transforms is None else transforms
    if len(transforms) != len(features):
        raise ValueError('Every camera requires its own extrinsic')
    pairs = [warp_camera_bev(f, s, grid, t) for f, s, t in zip(features, supports, transforms)]
    weights = torch.stack([s for _, s in pairs]).sum(0)
    bev = torch.stack([f for f, _ in pairs]).sum(0) / weights.clamp_min(1)
    return bev, (weights > 0).to(bev)


class MIAVision(nn.Module):
    """Pinned, full author network; explicit visual training policy.

``official`` retains the author's frozen patch embedding/first ten DINO blocks
while training the final two blocks, projection and scale classifier. ``all``
unfreezes the full visual backbone; ``frozen`` disables pretrained visual
gradients. New surround view MLPs remain trainable, except Star's map stage.
The pretrained segmentation decoder is transferred to MIA/star by
``take_decoder`` or removed for generative methods with ``discard_decoder``.
"""
    channels = 128

    def __init__(self, repo, checkpoint, trainable='official', threads=4, surround='mia_warp'):
        super().__init__()
        if trainable not in ('official', 'frozen', 'all'):
            raise ValueError('Visual training policy: official, frozen, or all')
        from . import mia_runtime
        repo = Path(repo).expanduser().resolve()
        # Initializer bypass only avoids unrelated training/dataset imports;
        # all actual model and image-processing code remains the author's.
        mia_runtime.SOURCE = repo
        # The legacy loader seeds construction of the fully restored author
        # network. Do not let that overwrite the experiment's RNG for new heads.
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        mps_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                self.mapper, self.provenance = mia_runtime.load_model(checkpoint, threads)
        finally:
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)
        if surround not in ('mia_warp', 'hdmapnet_dino'):
            raise ValueError('Unknown surround frontend')
        self.surround_mode = surround
        if surround == 'hdmapnet_dino':
            from .surround import DinoSurround
            self.surround = DinoSurround()
        self.policy = trainable
        if trainable == 'frozen':
            self.mapper.requires_grad_(False)
        elif trainable == 'all':
            self.mapper.requires_grad_(True)
        if surround == 'hdmapnet_dino':
            self.mapper.scale_classifier.requires_grad_(False)
        self._preprocess = mia_runtime.preprocess

    def take_decoder(self):
        if not hasattr(self.mapper, 'decoder'):
            raise RuntimeError('The official decoder has already been transferred')
        decoder = self.mapper.decoder
        del self.mapper.decoder
        decoder.requires_grad_(True)
        return decoder

    def discard_decoder(self):
        if hasattr(self.mapper, 'decoder'):
            del self.mapper.decoder

    def train(self, mode=True):
        super().train(mode)
        if self.policy == 'frozen':
            self.mapper.eval()
        return self

    def _image_features(self, view):
        source = view['image']
        if isinstance(source, (str, Path)):
            with Image.open(source) as image:
                rgb = np.asarray(image.convert('RGB')).copy()
        else:
            rgb = np.asarray(source)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError('Raw image must be an RGB uint8 HxWx3 array or path')
        processed = self._preprocess(rgb, view['camera'], view.get('roll_pitch_degrees', [0., 0.]))
        device = next(self.mapper.parameters()).device
        processed = {k: v.to(device) for k, v in processed.items()}
        return self.mapper.image_encoder(processed)

    def _view(self, view):
        image_features, camera = self._image_features(view)
        scales = self.mapper.scale_classifier(image_features.moveaxis(1, -1))
        polar = self.mapper.projection_polar(image_features, scales, camera)
        bev, valid, _ = self.mapper.projection_bev(polar.float(), None, camera.float())
        return bev[..., :-1], valid[:, None, :, :-1].to(bev)

    def forward(self, batch):
        grid = grid_dict(batch['grid'])
        expected = 6 if grid['frame'] == 'ego' else 1
        results, supports = [], []
        for views in batch['views']:
            if len(views) != expected:
                raise ValueError(f'Expected {expected} calibrated views, received {len(views)}')
            if grid['frame'] == 'ego' and self.surround_mode == 'hdmapnet_dino':
                from .surround import ordered_views
                views = ordered_views(views)
                with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.policy != 'frozen'):
                    features = [self._image_features(v)[0] for v in views]
                # Frozen DINO does not freeze a newly initialized view transform.
                fused, support = self.surround(features, [v['T_ego_camera'] for v in views], grid)
                results.append(fused); supports.append(support)
                continue
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.policy != 'frozen'):
                pairs = [self._view(v) for v in views]
                fused, support = fuse_camera_bevs([v[0] for v in pairs], [v[1] for v in pairs],
                    grid, [v.get('T_ego_camera') for v in views])
            results.append(fused); supports.append(support)
        return {'bev': torch.cat(results), 'support': torch.cat(supports)}
