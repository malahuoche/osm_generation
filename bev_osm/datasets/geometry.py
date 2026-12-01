"""Metric grids and offline geographic geometry; never feed geolocation to a model."""

import hashlib
from pathlib import Path
import numpy as np
from pyproj import CRS, Transformer
from scipy.spatial.transform import Rotation

FRONT_GRID = dict(height=100, width=100, resolution=0.5, origin_row=100,
                  origin_col=50, frame="front_camera")
SURROUND_GRID = dict(height=200, width=200, resolution=0.5, origin_row=100,
                     origin_col=100, frame="ego")
NUSCENES_ORIGINS = {
    "boston-seaport": [42.336849169438615, -71.05785369873047],
    "singapore-onenorth": [1.2882100868743724, 103.78475189208984],
    "singapore-hollandvillage": [1.2993652317780957, 103.78217697143555],
    "singapore-queenstown": [1.2782562240223188, 103.76741409301758],
}
NUSCENES_EARTH_RADIUS_M = 6378137.0
NUSCENES_GEO_SOURCE = "https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/scripts/export_poses.py"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def grid_xy(grid):
    """MIA projection points, not half-cell shifted drawing coordinates."""
    required = ("height", "width", "resolution", "origin_row", "origin_col")
    if any(key not in grid for key in required):
        raise ValueError("Metric grid is missing size/resolution/origin fields")
    values = np.asarray([grid[key] for key in required], dtype=float)
    if not np.isfinite(values).all() or min(values[:3]) <= 0:
        raise ValueError("Grid size/resolution must be positive and all coordinates finite")
    if any(float(grid[key]) != int(grid[key]) for key in ("height", "width")):
        raise ValueError("Grid dimensions must be integers")
    if grid.get("frame") not in ("front_camera", "ego"):
        raise ValueError("Grid must use front_camera or ego coordinates")
    r, c = np.indices((int(grid["height"]), int(grid["width"])))
    return np.stack([(c - grid["origin_col"]) * grid["resolution"],
                     (grid["origin_row"] - r) * grid["resolution"]], -1)


def camera_dict(k, size):
    k = np.asarray(k, float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid rectified camera intrinsic matrix")
    if not np.allclose(k[2], [0., 0., 1.], rtol=0, atol=1e-9) or not np.allclose(k[[0, 1], [1, 0]], 0, rtol=0, atol=1e-9):
        raise ValueError("MIA PINHOLE requires a normalized zero-skew intrinsic matrix")
    dimensions = np.asarray(size, dtype=float)
    if dimensions.shape != (2,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0) or np.any(dimensions != np.floor(dimensions)):
        raise ValueError("Image width/height must be positive integers")
    return dict(model="PINHOLE", width=int(size[0]), height=int(size[1]),
                params=[float(k[0, 0]), float(k[1, 1]),
                        float(k[0, 2] + .5), float(k[1, 2] + .5)])


def quaternion_transform(rotation_wxyz, translation):
    q = np.asarray(rotation_wxyz, float)
    if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1, atol=1e-4):
        raise ValueError("Expected a unit nuScenes w,x,y,z quaternion")
    translation = np.asarray(translation, float)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Camera/ego translation must contain three finite metres")
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    t[:3, 3] = translation
    return t


def enu_transform(geo):
    return Transformer.from_pipeline(
        "+proj=pipeline +step +proj=cart +ellps=WGS84 +step +proj=topocentric "
        f"+ellps=WGS84 +lat_0={geo['latitude']} +lon_0={geo['longitude']} "
        f"+h_0={geo.get('altitude', 0)}")


def nuscenes_spherical_transform(location):
    """Official derive_latlon, expressed as invertible spherical AEQD.

    This has the same radial distance/bearing formula as get_coordinate with
    R=6378137. Unlike atan(x/y), projection handles y=0 and all quadrants.
    A sphere is the upstream approximation; audit WGS84 cell distances.
    """
    lat, lon = NUSCENES_ORIGINS[location]
    projection = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +R={NUSCENES_EARTH_RADIUS_M} +units=m +no_defs")
    spherical_lonlat = CRS.from_proj4(f"+proj=longlat +R={NUSCENES_EARTH_RADIUS_M} +no_defs")
    return Transformer.from_crs(projection, spherical_lonlat, always_xy=True)


def xy_to_latlon(xy, geo):
    """Reference x-right/y-forward -> WGS84 [latitude,longitude], offline only."""
    xy = np.asarray(xy, float)
    if geo["kind"] == "enu":
        basis = np.asarray(geo["basis_right_forward_enu"])
        world = xy @ basis.T + np.asarray(geo["origin_enu"])
        lon, lat, _ = enu_transform(geo).transform(
            world[..., 0], world[..., 1], world[..., 2], direction="INVERSE")
    elif geo["kind"] == "nuscenes_spherical":
        world = xy @ np.asarray(geo["basis_right_forward_map"]).T + geo["origin_map"]
        lon, lat = nuscenes_spherical_transform(geo["location"]).transform(world[..., 0], world[..., 1])
    elif geo["kind"] == "nuscenes_mercator":
        world = xy @ np.asarray(geo["basis_right_forward_map"]).T + geo["origin_map"]
        affine = np.asarray(geo["map_to_mercator"])
        mercator = world @ affine[:, :2].T + affine[:, 2]
        lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(
            mercator[..., 0], mercator[..., 1])
    else:
        raise ValueError(f"Unknown geographic transform {geo['kind']}")
    return np.stack([lat, lon], -1)


def latlon_to_xy(latlon, geo):
    latlon = np.asarray(latlon, float)
    if geo["kind"] == "enu":
        x, y, z = enu_transform(geo).transform(latlon[..., 1], latlon[..., 0],
            np.full(latlon.shape[:-1], geo.get("altitude", 0)))
        world = np.stack([x, y, z], -1) - geo["origin_enu"]
        return world @ np.asarray(geo["basis_right_forward_enu"])
    if geo["kind"] == "nuscenes_mercator":
        x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(
            latlon[..., 1], latlon[..., 0])
        affine = np.asarray(geo["map_to_mercator"])
        world = (np.stack([x, y], -1) - affine[:, 2]) @ np.linalg.inv(affine[:, :2]).T
        return (world - geo["origin_map"]) @ np.asarray(geo["basis_right_forward_map"])
    if geo["kind"] == "nuscenes_spherical":
        x, y = nuscenes_spherical_transform(geo["location"]).transform(
            latlon[..., 1], latlon[..., 0], direction="INVERSE")
        world = np.stack([x, y], -1)
        return (world - geo["origin_map"]) @ np.asarray(geo["basis_right_forward_map"])
    raise ValueError("Unknown geographic transform")


def native_bbox(geo, grid, margin=40):
    xy = grid_xy(grid)
    low, high = xy.reshape(-1, 2).min(0) - margin, xy.reshape(-1, 2).max(0) + margin
    corners = np.array([[low[0], low[1]], [low[0], high[1]],
                        [high[0], low[1]], [high[0], high[1]]])
    ll = xy_to_latlon(corners, geo)
    return [float(ll[:, 1].min()), float(ll[:, 0].min()),
            float(ll[:, 1].max()), float(ll[:, 0].max())]


def projection_support(views, grid):
    """Static horizontal frusta and local MIA range, NOT occlusion visibility.

    Conservatively exclude the half-pixel image border. The model's actual
    feature-valid support must also be intersected during training/evaluation.
    """
    xy = grid_xy(grid)
    support = np.zeros(xy.shape[:2], bool)
    for view in views:
        if grid["frame"] == "front_camera":
            local = xy
        else:
            transform = np.asarray(view["T_ego_camera"])
            f = transform[:2, 2]
            f = f / np.linalg.norm(f)
            right = np.array([f[1], -f[0]])
            ego = np.stack([xy[..., 1], -xy[..., 0]], -1)
            delta = ego - transform[:2, 3]
            local = np.stack([delta @ right, delta @ f], -1)
        fx, _, cx, _ = view["camera"]["params"]
        cx -= .5  # Camera.from_dict subtracts the COLMAP half-pixel once.
        z = local[..., 1]
        u = fx * local[..., 0] / np.maximum(z, 1e-9) + cx
        support |= ((z >= .5) & (z <= 50) & (local[..., 0] >= -25) &
                    (local[..., 0] <= 24.5) & (u >= .5) &
                    (u <= view["camera"]["width"] - 1.5))
    return support[None]


def corrected_nuscenes_georef(correction):
    affine = np.asarray(correction["map_to_epsg3857"], float)
    if affine.shape != (2, 3) or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:, :2])) < 1e-8:
        raise ValueError("Georeference must be an invertible 2x3 map-to-EPSG3857 affine")
    return affine.tolist()
