"""Boreas PNG + camera poses/GPS; no LiDAR/radar measurements are read."""

import csv
from pathlib import Path
import numpy as np
from PIL import Image
from .calibration import enu_basis, boreas_rotation, level_camera
from .geometry import FRONT_GRID, camera_dict, digest


def index(raw_root, assignments, *, frame_stride=1, max_frames=0,
          reference_gps=None, gps_files=None, **unused):
    root = Path(raw_root).resolve()
    reference = Path(reference_gps) if reference_gps else root / "boreas-2020-11-26-13-58/applanix/gps_post_process.csv"
    with reference.open() as stream:
        ref = next(csv.DictReader(stream))
    if np.linalg.norm([float(ref["easting"]), float(ref["northing"])]) > .1:
        raise ValueError("Boreas reference GPS must start at shared ENU origin")
    basis0 = enu_basis(float(ref["latitude"]), float(ref["longitude"]))
    reference_hash = digest(reference)
    rows = []
    for scene, selection in sorted(assignments.items()):
        seq = root / scene
        gps = Path((gps_files or {}).get(scene, seq / "applanix/gps_post_process.csv"))
        with gps.open() as stream:
            header = next(csv.reader(stream))
        columns = ["GPSTime", "easting", "northing", "altitude", "latitude", "longitude"]
        values = np.loadtxt(gps, delimiter=",", skiprows=1,
                           usecols=[header.index(key) for key in columns], ndmin=2)
        times, positions, latlons = values[:, 0], values[:, 1:4], values[:, 4:6]
        if not np.isfinite(values).all() or np.any(np.diff(times) <= 0) or np.max(abs(latlons[:, 0])) > np.pi / 2:
            raise ValueError("Invalid Boreas GPS time/coordinates (lat/lon must be radians)")
        pose_file = seq / "applanix/camera_poses.csv"
        with pose_file.open() as stream:
            poses = {row["GPSTime"]: row for row in csv.DictReader(stream)}
        gps_hash, poses_hash = digest(gps), digest(pose_file)
        calibration_hash = digest(seq / "calib/P_camera.txt")
        p = np.loadtxt(seq / "calib/P_camera.txt")
        if p.shape == (4, 4):
            np.testing.assert_allclose(p[3], [0, 0, 0, 1]); p = p[:3]
        if p.shape != (3, 4) or np.max(abs(p[:, 3])) > 1e-8:
            raise ValueError("Boreas P_camera must be rectified central 3x4/4x4")
        # Static camera-to-ENU mounting tilt from published calibration if
        # available. With only P_camera, keep the rectified image unchanged;
        # do not quietly obtain per-frame gravity from the GT trajectory.
        static_rp = [0., 0.]
        files = sorted((seq / "camera").glob("*.png"))[::frame_stride]
        if not files:
            raise FileNotFoundError(f"No Boreas RGB frames in {seq}/camera")
        for image in files:
            if max_frames and len(rows) >= max_frames:
                return rows
            tm = int(image.stem) / 1e6
            idx = np.searchsorted(times, tm)
            if idx == 0 or idx == len(times) or times[idx] - times[idx - 1] > .02:
                raise ValueError(f"GPS must bracket {image.name} within 20ms")
            if image.stem not in poses:
                raise ValueError(f"Missing exact camera_poses timestamp {image.stem}")
            alpha = (tm - times[idx - 1]) / (times[idx] - times[idx - 1])
            position = positions[idx - 1] * (1 - alpha) + positions[idx] * alpha
            ll = latlons[idx - 1] * (1 - alpha) + latlons[idx] * alpha
            local = enu_basis(*ll).T @ basis0
            pose = poses[image.stem]
            offset = local @ (np.array([float(pose[k]) for k in columns[1:4]]) - position)
            r = local @ boreas_rotation(*[float(pose[k]) for k in ["roll", "pitch", "heading"]])
            level, measured_rp, residual = level_camera(r)
            with Image.open(image) as opened:
                size = opened.size
            rows.append(dict(id=f"{scene}/{image.stem}", dataset="boreas", scene_id=scene,
                region=selection["region"], split=selection["split"], grid=dict(FRONT_GRID),
                views=[dict(image=str(image), camera=camera_dict(p[:, :3], size),
                    roll_pitch_degrees=static_rp, T_ego_camera=np.eye(4).tolist(),
                    timestamp_us=int(image.stem))],
                _geo=dict(kind="enu", latitude=float(np.rad2deg(ll[0])), longitude=float(np.rad2deg(ll[1])),
                    altitude=0., origin_enu=offset.tolist(), basis_right_forward_enu=level[:, [0, 2]].tolist()),
                _heading=float(np.rad2deg(np.arctan2(level[0, 2], level[1, 2])) % 360),
                _audit=dict(no_lidar_measurements=True, image_sha256=digest(image),
                    gps_sha256=gps_hash, reference_gps_sha256=reference_hash,
                    camera_poses_sha256=poses_hash, calibration_sha256=calibration_hash,
                    gps_bracket_seconds=float(times[idx] - times[idx - 1]),
                    measured_roll_pitch_gt_only=measured_rp.tolist(), rotation_residual=residual,
                    input_tilt_policy="zero static tilt: no per-frame trajectory gravity supplied",
                    altitude_policy="zero geographic datum, same as verified Boreas raw adapter")))
    return rows
