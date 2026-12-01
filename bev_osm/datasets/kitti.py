"""KITTI raw synced/rectified image_02 adapter; OXTS is offline GT metadata."""

from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from .splits import frame_selected
from .calibration import camera_geometry, level_camera
from .geometry import FRONT_GRID, camera_dict, digest


def index(raw_root, assignments, *, frame_stride=1, max_frames=0, **unused):
    root = Path(raw_root).resolve()
    rows = []
    for scene, selection in sorted(assignments.items()):
        if not scene.endswith("_sync"):
            raise ValueError("KITTI requires raw synced+rectified sequences, not odometry images")
        date = scene[:10]
        sequence = root / date / scene
        k, camera_imu, expected_size = camera_geometry(root, date)
        image_times = (sequence / "image_02/timestamps.txt").read_text().splitlines()
        pose_times = (sequence / "oxts/timestamps.txt").read_text().splitlines()
        image_ns = np.asarray(image_times, dtype="datetime64[ns]")
        pose_ns = np.asarray(pose_times, dtype="datetime64[ns]")
        if np.isnat(image_ns).any() or np.isnat(pose_ns).any() or np.any(np.diff(image_ns) <= np.timedelta64(0, "ns")) or np.any(np.diff(pose_ns) <= np.timedelta64(0, "ns")):
            raise ValueError(f"KITTI timestamps must be finite and strictly increasing: {scene}")
        static_rp = level_camera(camera_imu[:3, :3].T)[1].tolist()
        files = [p for p in sorted((sequence / "image_02/data").glob("*.png"))
                 if frame_selected(selection, p.stem)][::frame_stride]
        if not files:
            raise FileNotFoundError(f"No KITTI RGB frames: {sequence}/image_02/data")
        for image in files:
            if max_frames and len(rows) >= max_frames:
                return rows
            frame = int(image.stem)
            pose = sequence / "oxts/data" / f"{image.stem}.txt"
            packet = np.loadtxt(pose)
            if packet.size != 30 or not np.isfinite(packet).all():
                raise ValueError(f"Invalid KITTI 30-field OXTS: {pose}")
            with Image.open(image) as opened:
                size = opened.size
            if size != tuple(expected_size):
                raise ValueError(f"KITTI calibration/image dimensions differ: {image}")
            if frame >= len(image_ns) or frame >= len(pose_ns):
                raise ValueError(f"Missing KITTI timestamp for {scene}/{image.stem}")
            dt = abs(image_ns[frame] - pose_ns[frame]) / np.timedelta64(1, "s")
            if dt > .05:
                raise ValueError(f"KITTI RGB/OXTS mismatch exceeds 50ms: {scene}/{image.stem} ({dt * 1000:.3f}ms)")
            lat, lon, alt, roll, pitch, yaw = packet[:6]
            if abs(lat) > 90 or abs(lon) > 180:
                raise ValueError(f"KITTI OXTS coordinates must be degrees: {pose}")
            rwimu = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
            rwcam = rwimu @ camera_imu[:3, :3].T
            offset = -rwcam @ camera_imu[:3, 3]
            level, measured_rp, residual = level_camera(rwcam)
            view = dict(image=str(image), camera=camera_dict(k, size),
                roll_pitch_degrees=static_rp, T_ego_camera=np.linalg.inv(camera_imu).tolist(),
                timestamp_us=int(np.datetime64(image_times[frame], "us").astype(np.int64)))
            rows.append(dict(id=f"{scene}/{image.stem}", dataset="kitti", scene_id=scene,
                region=selection["region"], split=selection["split"], views=[view],
                grid=dict(FRONT_GRID), _geo=dict(kind="enu", latitude=float(lat),
                    longitude=float(lon), altitude=float(alt), origin_enu=offset.tolist(),
                    basis_right_forward_enu=level[:, [0, 2]].tolist()),
                _heading=float(np.rad2deg(np.arctan2(level[0, 2], level[1, 2])) % 360),
                _audit=dict(sync_delta_seconds=float(dt), measured_roll_pitch_gt_only=measured_rp.tolist(),
                    static_roll_pitch_input=static_rp, rotation_residual=residual,
                    image_sha256=digest(image), pose_sha256=digest(pose),
                    calibration_sha256={name: digest(root / date / name) for name in
                        ["calib_cam_to_cam.txt", "calib_imu_to_velo.txt", "calib_velo_to_cam.txt"]},
                    no_lidar_measurements=True,
                    sync_linear_motion_estimate_m=float(dt * np.linalg.norm(packet[[6, 7, 10]])),
                    oxts_interpolated=bool(np.any(packet[-3:] < 0)),
                    sync_policy="same synced frame id; reject >50ms; recorded host timestamps are not exact exposure alignment",
                    pose_role="OXTS supplies offline label placement only; input uses static mounting tilt")))
    return rows
