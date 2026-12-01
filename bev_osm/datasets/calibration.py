"""Published raw-dataset calibration conventions, without a legacy CLI.

KITTI: full rectified image_02-to-IMU calibration chain.
Boreas: passive Euler rotations and shared ENU basis from pyboreas.
MIA: camera gravity correction follows its original Z-X convention.
"""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def calibration(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, text = line.split(":", 1)
        try:
            values[key] = np.array([float(number) for number in text.split()])
        except ValueError:
            continue  # Non-numeric calibration timestamp/comment.
    return values


def validate_transform(transform, name="calibration"):
    """Reject malformed/nonrigid sensor matrices instead of silently projecting."""
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{name}: expected a finite 4x4 transform")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError(f"{name}: invalid homogeneous bottom row")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-6, rtol=0) or not np.isclose(np.linalg.det(rotation), 1, atol=2e-6, rtol=0):
        raise ValueError(f"{name}: rotation must be proper and orthonormal")
    return transform


def boreas_camera_geometry(calib_root):
    """Rectified K and static camera RDF -> ego FLU, using calibration only.

    Official pyboreas/odometry.py defines Applanix as right/forward/up.
    This is not the raw IMU body's backwards/left/down frame.
    """
    root = Path(calib_root)
    projection = np.loadtxt(root / "P_camera.txt")
    if projection.shape == (4, 4):
        if not np.allclose(projection[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
            raise ValueError("Boreas P_camera has invalid homogeneous bottom row")
        projection = projection[:3]
    if projection.shape != (3, 4) or not np.isfinite(projection).all() or not np.allclose(projection[:, 3], 0, atol=1e-8, rtol=0):
        raise ValueError("Boreas P_camera must be a rectified central 3x4/4x4 projection")
    camera_lidar = validate_transform(np.loadtxt(root / "T_camera_lidar.txt"), "T_camera_lidar")
    applanix_lidar = validate_transform(np.loadtxt(root / "T_applanix_lidar.txt"), "T_applanix_lidar")
    ego_applanix = np.eye(4)
    ego_applanix[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    ego_camera = ego_applanix @ applanix_lidar @ np.linalg.inv(camera_lidar)
    return projection[:, :3], validate_transform(ego_camera, "T_ego_camera")


def rigid(values):
    transform = np.eye(4)
    transform[:3, :3] = values["R"].reshape(3, 3)
    transform[:3, 3] = values["T"]
    return validate_transform(transform)


def camera_geometry(root, date):
    """Return K, T_rectified_camera2_from_imu, image dimensions."""
    root = Path(root)
    values = calibration(root / date / "calib_cam_to_cam.txt")
    projection = values["P_rect_02"].reshape(3, 4)
    intrinsic = projection[:, :3]
    rectification = np.eye(4)
    rectification[:3, :3] = values["R_rect_00"].reshape(3, 3)
    shift = np.eye(4)
    shift[:3, 3] = np.linalg.solve(intrinsic, projection[:, 3])
    transform = (shift @ rectification
        @ rigid(calibration(root / date / "calib_velo_to_cam.txt"))
        @ rigid(calibration(root / date / "calib_imu_to_velo.txt")))
    return intrinsic, validate_transform(transform, "KITTI rectified camera2 from IMU"), values["S_rect_02"].astype(int)


def level_camera(rotation):
    """Horizontal camera reference and MIA's roll/pitch image correction.

    The argument's frame determines provenance: use static camera-to-ego
    rotation for RGB preprocessing; full world rotation is for GT only.
    """
    rotation = np.asarray(rotation, float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("Expected a finite 3x3 camera rotation")
    homogeneous = np.eye(4)
    homogeneous[:3, :3] = rotation
    validate_transform(homogeneous, "camera rotation")
    forward = rotation[:, 2].copy()
    forward[2] = 0
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("A vertical camera has no horizontal forward direction")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    level = np.column_stack([right, [0, 0, -1], forward])
    correction = rotation.T @ level
    roll = np.arctan2(correction[1, 0], correction[0, 0])
    pitch = np.arctan2(correction[2, 1], correction[2, 2])
    reconstructed = Rotation.from_euler("ZX", [roll, pitch]).as_matrix()
    residual = float(np.max(abs(correction - reconstructed)))
    if residual > 1e-5:
        raise ValueError("Camera correction is not represented by MIA's Z-X convention")
    return level, np.rad2deg([roll, pitch]), residual


def enu_basis(lat, lon):
    """ECEF-from-ENU basis; geodetic latitude and longitude are radians."""
    s, c = np.sin, np.cos
    return np.array([[-s(lon), -s(lat)*c(lon), c(lat)*c(lon)],
                     [c(lon), -s(lat)*s(lon), c(lat)*s(lon)],
                     [0, c(lat), s(lat)]])


def boreas_rotation(roll, pitch, yaw):
    """pyboreas passive roll(roll) @ pitch(pitch) @ yaw(yaw)."""
    return Rotation.from_euler("XYZ", [-roll, -pitch, -yaw]).as_matrix()
