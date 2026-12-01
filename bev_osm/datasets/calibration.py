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


def rigid(values):
    transform = np.eye(4)
    transform[:3, :3] = values["R"].reshape(3, 3)
    transform[:3, 3] = values["T"]
    return transform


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
    return intrinsic, transform, values["S_rect_02"].astype(int)


def level_camera(rotation):
    """Horizontal camera reference and MIA's roll/pitch image correction.

    The argument's frame determines provenance: use static camera-to-ego
    rotation for RGB preprocessing; full world rotation is for GT only.
    """
    rotation = np.asarray(rotation, float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("Expected a finite 3x3 camera rotation")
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
