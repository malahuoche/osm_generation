"""Versioned, editable TXT protocols; dataset tasks are never interchanged.

Each non-comment line is ``sequence`` or ``sequence first last`` (inclusive).
KITTI numbers are image frame indices; Boreas numbers are filename timestamps
in integer microseconds. nuScenes published presets select complete scenes.
"""

import copy
import hashlib
import json
from pathlib import Path
import re

PRESET_ROOT = Path(__file__).resolve().parents[2] / "configs" / "splits"
ROLES = ("train", "val", "test")


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_protocol(dataset, version="v1.0-trainval", protocol=None):
    """Resolve a checked-in protocol, without examining local data or shuffling."""
    dataset = dataset.lower()
    if dataset not in ("kitti", "boreas", "nuscenes"):
        raise ValueError("Split dataset must be kitti, boreas, or nuscenes")
    if protocol is None or protocol == "default":
        if dataset == "nuscenes":
            defaults = {"v1.0-mini": "official_mini", "v1.0-trainval": "mia_roddick", "v1.0-test": "official"}
            if version not in defaults:
                raise ValueError(f"Unsupported nuScenes version: {version}")
            protocol = defaults[version]
        else:
            protocol = {"kitti": "monolayout_author", "boreas": "public_pose_23_4_4"}[dataset]
    if not isinstance(protocol, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", protocol):
        raise ValueError("Protocol must be a preset name; pass a custom TXT directory as --splits")
    directory = PRESET_ROOT / dataset / protocol
    if not directory.is_dir():
        raise FileNotFoundError(f"Unknown split protocol {dataset}/{protocol}: {directory}")
    return directory


def _scene_valid(scene, dataset):
    patterns = {
        "kitti": r"\d{4}_\d{2}_\d{2}_drive_\d{4}_sync",
        "boreas": r"boreas-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}",
        "nuscenes": r"scene-\d{4}",
    }
    pattern = patterns.get(dataset, r"[A-Za-z0-9_.-]+")
    return isinstance(scene, str) and bool(re.fullmatch(pattern, scene))


def _read_txt(path, dataset):
    entries = {}
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        location = f"{path}:{number}"
        if len(fields) not in (1, 3) or not _scene_valid(fields[0], dataset):
            raise ValueError(f"{location}: expected canonical sequence ID, optionally first last inclusive frame numbers")
        scene = fields[0]
        interval = None
        if len(fields) == 3:
            if dataset == "nuscenes":
                raise ValueError(f"{location}: nuScenes TXT presets select full scenes; frame tokens are not integer indices")
            if not all(re.fullmatch(r"\d+", value) for value in fields[1:]):
                raise ValueError(f"{location}: frame bounds must be nonnegative integers")
            interval = [int(fields[1]), int(fields[2])]
            if interval[0] > interval[1]:
                raise ValueError(f"{location}: first frame exceeds last frame")
        if scene not in entries:
            entries[scene] = {"scene_id": scene}
            if interval is not None:
                entries[scene]["frame_ranges"] = [interval]
        elif interval is None or "frame_ranges" not in entries[scene]:
            raise ValueError(f"{location}: repeated complete sequence {scene}")
        else:
            ranges = entries[scene]["frame_ranges"]
            if any(max(first, interval[0]) <= min(last, interval[1]) for first, last in ranges):
                raise ValueError(f"{location}: duplicate/overlapping frame ranges for {scene}")
            ranges.append(interval)
            ranges.sort()
    return list(entries.values())


def load_split_directory(directory, dataset=None, version=None):
    """Return the existing JSON split schema plus provenance, with no resplit.

    All train/val/test TXT files must exist, but an unsupported role can be an
    empty commented file. Edits are accepted and their actual hashes recorded;
    an edited preset is explicitly no longer the untouched author list.
    """
    directory = Path(directory).resolve()
    metadata_path = directory / "sources.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError("sources.json must be a JSON object")
    declared = metadata.get("dataset")
    if dataset is not None and declared is not None and dataset != declared:
        raise ValueError(f"Split dataset mismatch: requested {dataset}, preset contains {declared}")
    dataset = dataset or declared
    if version is not None and dataset == "nuscenes":
        allowed = metadata.get("versions")
        if allowed and version not in allowed:
            raise ValueError(f"Split preset is incompatible with nuScenes {version}; supports {allowed}")
    spec, seen, hashes = {}, {}, {}
    for role in ROLES:
        path = directory / f"{role}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; use a comment-only file for a role not provided by this protocol")
        entries = _read_txt(path, dataset)
        for entry in entries:
            scene = entry["scene_id"]
            if scene in seen:
                raise ValueError(f"Sequence {scene} occurs in both {seen[scene]} and {role}; sequence-disjoint protocols required")
            seen[scene] = role
        spec[role], hashes[role] = entries, _digest(path)
    if not seen:
        raise ValueError("Split files contain no sequences")
    original_hashes = metadata.get("exported_txt_sha256", {})
    info = copy.deepcopy(metadata)
    info.update(directory=str(directory), actual_txt_sha256=hashes,
                modified_from_export=bool(original_hashes and original_hashes != hashes))
    if dataset == "nuscenes" and version in metadata.get("roles_by_version", {}):
        active = metadata["roles_by_version"][version]
        spec = {role: entries if role in active else [] for role, entries in spec.items()}
    if not any(spec.values()):
        raise ValueError("Selected version has no applicable sequences in this protocol")
    spec["_protocol"] = info
    return spec


def frame_selected(selection, frame):
    """Filter image filenames BEFORE stride/caps; no source poses are required."""
    ranges = selection.get("frame_ranges")
    if ranges is None:
        return True
    if isinstance(frame, bool) or not re.fullmatch(r"\d+", str(frame)):
        raise ValueError("A frame range requires an integer image filename/frame index")
    value = int(frame)
    return any(first <= value <= last for first, last in ranges)
