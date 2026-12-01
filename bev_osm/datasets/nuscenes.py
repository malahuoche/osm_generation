"""nuScenes six keyframe RGB cameras; global poses used ONLY to place OSM GT."""

import json
from pathlib import Path
import warnings
import numpy as np
from PIL import Image
from .calibration import level_camera
from .geometry import (SURROUND_GRID, NUSCENES_GEO_SOURCE, corrected_nuscenes_georef,
                       camera_dict, digest, quaternion_transform)

CHANNELS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")


def official_assignments(version):
    try:
        from nuscenes.utils.splits import create_splits_scenes
    except ImportError as error:
        raise ImportError("Install nuscenes-devkit for official scene splits, or provide a split JSON") from error
    splits = create_splits_scenes()
    source = {"train": "mini_train", "val": "mini_val"} if version == "v1.0-mini" else (
        {"test": "test"} if version == "v1.0-test" else {"train": "train", "val": "val"})
    return {scene: dict(split=split, region="") for split, key in source.items() for scene in splits[key]}


def index(raw_root, assignments, *, version="v1.0-mini", frame_stride=1, max_frames=0,
          georef_mode="official_spherical", georef_file=None, **unused):
    root = Path(raw_root).resolve()
    table_root = root / version
    names = ["sample", "sample_data", "scene", "log", "sensor", "calibrated_sensor", "ego_pose"]
    tables = {name: {row["token"]: row for row in json.loads((table_root / f"{name}.json").read_text())} for name in names}
    metadata_hashes = {name: digest(table_root / f"{name}.json") for name in names}
    corrections = json.loads(Path(georef_file).read_text()) if georef_file else {}
    if georef_mode not in ("official_spherical", "corrected"):
        raise ValueError("nuScenes georef_mode must be official_spherical or corrected")
    if georef_mode == "corrected" and not corrections:
        raise ValueError("Corrected georeference needs per-location map_to_epsg3857 matrices")
    if georef_mode == "official_spherical":
        warnings.warn("nuScenes official spherical pose export gives approximate OSM georeferencing; inspect alignment audit", stacklevel=2)
    grouped = {}
    for data in tables["sample_data"].values():
        calibrated = tables["calibrated_sensor"][data["calibrated_sensor_token"]]
        sensor = tables["sensor"][calibrated["sensor_token"]]
        if sensor["modality"] == "camera" and data["is_key_frame"]:
            views = grouped.setdefault(data["sample_token"], {})
            if sensor["channel"] in views:
                raise ValueError("Duplicate camera keyframe in nuScenes sample")
            views[sensor["channel"]] = data
    rows, scene_counts = [], {}
    selected = set()
    for sample in sorted(tables["sample"].values(), key=lambda s: (s["scene_token"], s["timestamp"])):
        scene = tables["scene"][sample["scene_token"]]
        scene_name = scene["name"]
        if scene_name not in assignments:
            continue
        selected.add(scene_name)
        count = scene_counts.get(scene_name, 0); scene_counts[scene_name] = count + 1
        if count % frame_stride:
            continue
        if max_frames and len(rows) >= max_frames:
            break
        data_views = grouped.get(sample["token"], {})
        if set(data_views) != set(CHANNELS):
            raise ValueError(f"Need all six RGB camera keyframes: {scene_name}/{sample['token']}")
        location = tables["log"][scene["log_token"]]["location"]
        if georef_mode == "corrected" and location not in corrections:
            raise ValueError(f"Missing corrected georeference for {location}")
        views = []
        for channel in CHANNELS:
            data = data_views[channel]
            calibrated = tables["calibrated_sensor"][data["calibrated_sensor_token"]]
            transform = quaternion_transform(calibrated["rotation"], calibrated["translation"])
            image = root / data["filename"]
            with Image.open(image) as opened:
                if opened.size != (data["width"], data["height"]):
                    raise ValueError(f"Image dimensions disagree with nuScenes sample_data: {image}")
            # Ego x forward/y left/z up. This is STATIC mounting gravity only.
            static_rp = level_camera(transform[:3, :3])[1].tolist()
            views.append(dict(image=str(image), camera=camera_dict(calibrated["camera_intrinsic"],
                (data["width"], data["height"])), roll_pitch_degrees=static_rp,
                T_ego_camera=transform.tolist(), timestamp_us=int(data["timestamp"]), channel=channel))
        front_data = data_views["CAM_FRONT"]
        pose = tables["ego_pose"][front_data["ego_pose_token"]]
        global_ego = quaternion_transform(pose["rotation"], pose["translation"])
        forward = global_ego[:2, 0]; forward /= np.linalg.norm(forward)
        right = np.array([forward[1], -forward[0]])
        basis = np.column_stack([right, forward])
        selection = assignments[scene_name]
        geo = dict(kind="nuscenes_spherical", location=location,
            origin_map=global_ego[:2, 3].tolist(), basis_right_forward_map=basis.tolist())
        if georef_mode == "corrected":
            geo.update(kind="nuscenes_mercator", map_to_mercator=corrected_nuscenes_georef(corrections[location]))
        rows.append(dict(id=f"{scene_name}/{sample['token']}", dataset="nuscenes", scene_id=scene_name,
            region=selection["region"] or location, split=selection["split"], views=views,
            grid=dict(SURROUND_GRID), _geo=geo,
            _heading=float(np.rad2deg(np.arctan2(forward[0], forward[1])) % 360),
            _audit=dict(no_lidar_measurements=True, offline_pose_source="provided ego_pose localization metadata; never model input",
                georef_mode=georef_mode, georef_source=NUSCENES_GEO_SOURCE,
                georef_caveat="Official R6378137 spherical pose export; WGS84 cell scale differs slightly, and map/OSM registration is not surveyed",
                temporal_alignment="static extrinsics only; no ego-motion compensation across asynchronous cameras",
                max_camera_time_skew_us=max(v["timestamp_us"] for v in views)-min(v["timestamp_us"] for v in views),
                image_sha256={v["channel"]: digest(v["image"]) for v in views},
                metadata_sha256=metadata_hashes)))
    if not rows:
        raise ValueError("No selected nuScenes samples; verify version and split scene names")
    absent = set(assignments) - {s["name"] for s in tables["scene"].values()}
    if absent:
        raise ValueError(f"Selected scenes absent from nuScenes metadata: {sorted(absent)[:5]}")
    return rows
