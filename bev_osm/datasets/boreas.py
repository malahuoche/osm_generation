"""Boreas PNG + camera poses/GPS; no LiDAR/radar measurements are read."""

import csv
from pathlib import Path
import numpy as np
from PIL import Image
from .splits import frame_selected
from .calibration import enu_basis, boreas_rotation, level_camera, boreas_camera_geometry
from .geometry import FRONT_GRID, camera_dict, digest


def index(raw_root, assignments, *, frame_stride=1, max_frames=0,
          reference_gps=None, gps_files=None, **unused):
    root = Path(raw_root).resolve()
    reference = Path(reference_gps) if reference_gps else root / "boreas-2020-11-26-13-58/applanix/gps_post_process.csv"
    with reference.open() as stream:
        ref = next(csv.DictReader(stream))
    ref_values = np.array([float(ref[key]) for key in ["easting", "northing", "latitude", "longitude"]])
    if not np.isfinite(ref_values).all() or abs(ref_values[2]) > np.pi/2 or abs(ref_values[3]) > np.pi:
        raise ValueError("Invalid Boreas reference GPS origin or lat/lon radians")
    if np.linalg.norm(ref_values[:2]) > .1:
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
        if len(times) < 2 or not np.isfinite(values).all() or np.any(np.diff(times) <= 0) or np.max(abs(latlons[:, 0])) > np.pi / 2 or np.max(abs(latlons[:, 1])) > np.pi:
            raise ValueError("Invalid Boreas GPS time/coordinates (lat/lon must be radians)")
        pose_file = seq / "applanix/camera_poses.csv"
        with pose_file.open() as stream:
            pose_rows = list(csv.DictReader(stream))
        poses = {row["GPSTime"]: row for row in pose_rows}
        if len(poses) != len(pose_rows):
            raise ValueError("Boreas camera_poses contains duplicate timestamps")
        gps_hash, poses_hash = digest(gps), digest(pose_file)
        calib_files = ["P_camera.txt", "T_camera_lidar.txt", "T_applanix_lidar.txt"]
        calibration_hash = {name: digest(seq / "calib" / name) for name in calib_files}
        intrinsic, ego_camera = boreas_camera_geometry(seq / "calib")
        static_rp = level_camera(ego_camera[:3, :3])[1].tolist()
        files = [p for p in sorted((seq / "camera").glob("*.png"))
                 if frame_selected(selection, p.stem)][::frame_stride]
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
            pose_values = np.asarray([float(pose[k]) for k in ["easting", "northing", "altitude", "roll", "pitch", "heading"]])
            if not np.isfinite(pose_values).all():
                raise ValueError(f"Nonfinite Boreas camera pose: {image.stem}")
            r = local @ boreas_rotation(*[float(pose[k]) for k in ["roll", "pitch", "heading"]])
            level, measured_rp, residual = level_camera(r)
            with Image.open(image) as opened:
                size = opened.size
            if size != (2448, 2048):
                raise ValueError(f"Boreas raw rectified PNG must be 2448x2048; resized images require updated calibration: {image}")
            rows.append(dict(id=f"{scene}/{image.stem}", dataset="boreas", scene_id=scene,
                region=selection["region"], split=selection["split"], grid=dict(FRONT_GRID),
                views=[dict(image=str(image), camera=camera_dict(intrinsic, size),
                    roll_pitch_degrees=static_rp, T_ego_camera=ego_camera.tolist(),
                    timestamp_us=int(image.stem))],
                _geo=dict(kind="enu", latitude=float(np.rad2deg(ll[0])), longitude=float(np.rad2deg(ll[1])),
                    altitude=0., origin_enu=offset.tolist(), basis_right_forward_enu=level[:, [0, 2]].tolist()),
                _heading=float(np.rad2deg(np.arctan2(level[0, 2], level[1, 2])) % 360),
                _audit=dict(no_lidar_measurements=True, image_sha256=digest(image),
                    gps_sha256=gps_hash, reference_gps_sha256=reference_hash,
                    camera_poses_sha256=poses_hash, calibration_sha256=calibration_hash,
                    gps_bracket_seconds=float(times[idx] - times[idx - 1]),
                    measured_roll_pitch_gt_only=measured_rp.tolist(), rotation_residual=residual,
                    input_tilt_policy="static calibrated mounting tilt only; per-frame trajectory gravity is GT-only",
                    static_roll_pitch_input=static_rp,
                    ego_frame="FLU, converted from official Applanix right-forward-up",
                    altitude_policy="zero geographic datum, same as verified Boreas raw adapter")))
    return rows
