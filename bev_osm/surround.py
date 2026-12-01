"""HDMapNet-style learned view transform with explicit metric coordinates.

Architecture reference: Tsinghua-MARS-Lab/HDMapNet model/hdmapnet.py.
Independent task adaptation: MIA DINO features; 100m square ego ROI; levelled
camera-local feature grids in metres. No depth bins, RGB homography or LiDAR.
"""
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT')


def ordered_views(views):
    names = [v.get('channel') for v in views]
    if len(names) != 6 or set(names) != set(CHANNELS):
        raise ValueError('HDMapNet surround requires six unique named nuScenes cameras; re-preprocess old manifests')
    by_name = {v['channel']: v for v in views}
    return [by_name[name] for name in CHANNELS]


def warp_metric(features, grid, transform, bounds=(-80., 80., -5., 80.)):
    """Warp learned camera-level cells to ego cells, with no pixel/metre mixing.

bounds=(right_min,right_max,forward_min,forward_max), cell-centred local grid.
The local range covers the 70.7m ego corners plus rig offset. It is a learned
prediction domain, NOT an assertion that the camera observes that whole area.
"""
    from .vision import camera_ground_transform
    xmin, xmax, ymin, ymax = bounds
    h, w = features.shape[-2:]
    A = camera_ground_transform(transform, dtype=features.dtype, device=features.device)
    rr, cc = torch.meshgrid(torch.arange(grid['height'], device=features.device, dtype=features.dtype),
                            torch.arange(grid['width'], device=features.device, dtype=features.dtype), indexing='ij')
    xy = torch.stack(((cc-grid['origin_col'])*grid['resolution'],
                     (grid['origin_row']-rr)*grid['resolution']), -1)
    local = (xy-A[:2, 2]) @ A[:2, :2]
    # align_corners=False: -1/+1 are cell edges, not first/last cell centres.
    sampling = torch.stack((2*(local[..., 0]-xmin)/(xmax-xmin)-1,
                            2*(ymax-local[..., 1])/(ymax-ymin)-1), -1)
    sampling = sampling[None].expand(features.shape[0], -1, -1, -1)
    valid = ((sampling[..., 0].abs() <= 1-1/w+1e-6) &
             (sampling[..., 1].abs() <= 1-1/h+1e-6))[:, None]
    values = F.grid_sample(features, sampling, align_corners=False)
    return values, valid


def max_fuse(values, masks):
    mask = torch.stack(masks)
    valid = mask.any(0)
    value = torch.stack(values).masked_fill(~mask, -torch.inf).amax(0)
    return torch.where(valid, value, torch.zeros_like(value)), valid


def coarse_grid(grid):
    # align_corners=True maps both endpoint centres exactly. The intermediate
    # spacing is ~1.005m; only the final grid is specified to be 0.5m/cell.
    ratio = (100-1)/(200-1)
    return dict(grid, height=100, width=100, resolution=grid['resolution']/ratio,
                origin_row=grid['origin_row']*ratio, origin_col=grid['origin_col']*ratio)


class DinoSurround(nn.Module):
    """Per-camera two-layer spatial MLP → calibrated alignment → max → upsample.

The 128 feature channels share spatial weights, as in HDMapNet. All six view
MLPs start randomly; MIA's DINO encoder is the only pretrained visual part.
"""
    def __init__(self, feature_size=(36, 36), local_size=(40, 40)):
        super().__init__()
        self.feature_size, self.local_size = tuple(feature_size), tuple(local_size)
        n, m = feature_size[0]*feature_size[1], local_size[0]*local_size[1]
        self.views = nn.ModuleList([nn.Sequential(nn.Linear(n, m), nn.ReLU(),
                                                  nn.Linear(m, m), nn.ReLU()) for _ in CHANNELS])

    def forward(self, features, transforms, grid):
        if grid['frame'] != 'ego' or (grid['height'], grid['width'], grid['resolution'],
                grid['origin_row'], grid['origin_col']) != (200, 200, .5, 100, 100):
            raise ValueError('HDMapNet-DINO uses the fixed ±50m, 0.5m/cell ego grid')
        if len(features) != 6 or len(transforms) != 6:
            raise ValueError('Expected six camera feature tensors and extrinsics')
        coarse = coarse_grid(grid)
        values, masks = [], []
        for feat, transform, mlp in zip(features, transforms, self.views):
            if feat.ndim != 4 or feat.shape[-2:] != self.feature_size:
                raise ValueError(f'Expected DINO spatial size {self.feature_size}, got {tuple(feat.shape)}')
            local = mlp(feat.flatten(2)).reshape(*feat.shape[:2], *self.local_size)
            value, mask = warp_metric(local, coarse, transform)
            values.append(value); masks.append(mask)
        value, valid = max_fuse(values, masks)
        value = F.interpolate(value, (200, 200), mode='bilinear', align_corners=True)
        support = F.interpolate(valid.float(), (200, 200), mode='bilinear', align_corners=True) >= 1-1e-5
        return value * support, support.to(value)
