"""One entry point: raw RGB/calibration/poses + explicit OSM -> prepared data."""

import datetime
import importlib
import json
from pathlib import Path
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from pyproj import Geod
from .geometry import digest, grid_xy, native_bbox, projection_support, xy_to_latlon

CLASSES = ["road", "crossing", "sidewalk", "building", "terrain", "parking"]
NATIVE_CHANNELS = [0, 1, 2, 4, 6, 7]


def read_splits(split_file, dataset, version):
    if dataset == "nuscenes" and (split_file is None or str(split_file) == "official"):
        from .nuscenes import official_assignments
        return official_assignments(version)
    if split_file is None:
        raise ValueError("KITTI/Boreas require an explicit scene-disjoint split JSON")
    data = split_file if isinstance(split_file, dict) else json.loads(Path(split_file).read_text())
    assignments = {}
    for split in ("train", "val", "test"):
        for entry in data.get(split, []):
            scene = entry["scene_id"] if isinstance(entry, dict) else entry
            if scene in assignments:
                raise ValueError(f"Scene occurs in multiple splits: {scene}")
            region = entry.get("region", scene) if isinstance(entry, dict) else data.get("regions", {}).get(scene, scene)
            assignments[scene] = dict(split=split, region=region)
    if not assignments:
        raise ValueError("Split file contains no train/val/test scenes")
    return assignments


def validate_osm(path):
    root = ET.parse(path).getroot()
    if root.tag != "osm" or root.find("remark") is not None:
        raise ValueError(f"Invalid/incomplete OSM XML: {path}")
    elements = {(e.tag, e.get("id")) for e in root}
    for way in root.findall("way"):
        if any(("node", n.get("ref")) not in elements for n in way.findall("nd")):
            raise ValueError(f"Incomplete OSM way {way.get('id')}: {path}")
    for relation in root.findall("relation"):
        if any(t.get("k") == "type" and t.get("v") == "multipolygon" for t in relation.findall("tag")):
            if any((m.get("type"), m.get("ref")) not in elements for m in relation.findall("member")):
                raise ValueError(f"Incomplete OSM multipolygon {relation.get('id')}: {path}")
    if not root.findall("node"):
        raise ValueError(f"OSM source has no nodes: {path}")
    return root


def download_osm(bbox, out, provider="overpass", endpoint="https://overpass-api.de/api/interpreter"):
    """Download one bounded snapshot including complete source relations."""
    west, south, east, north = bbox
    query = (f"[out:xml][timeout:120];(node({south},{west},{north},{east});"
             f"way({south},{west},{north},{east});relation[type=multipolygon]({south},{west},{north},{east}););"
             "(._;>>;);out meta;")
    if provider == "osm-api":
        if (east-west)*(north-south) > .25:
            raise ValueError("OSM map API bbox exceeds 0.25 square degrees; supply regional XML or use Overpass")
        url = "https://api.openstreetmap.org/api/0.6/map?bbox=" + ",".join(map(str, bbox))
    elif provider == "overpass":
        url = endpoint + "?" + urllib.parse.urlencode({"data": query})
    else:
        raise ValueError("osm_provider must be overpass or osm-api")
    headers = {"User-Agent": "bev-osm-research-preprocessing/1.0"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as response:
        data = response.read()
    root = ET.fromstring(data)
    if root.tag != "osm" or root.find("remark") is not None:
        raise ValueError("OSM server returned incomplete/error response")
    requests = [url]
    if provider == "osm-api":
        known = {(e.tag, e.get("id")) for e in root}
        for relation in list(root.findall("relation")):
            if not any(t.get("k") == "type" and t.get("v") == "multipolygon" for t in relation.findall("tag")):
                continue
            if any((m.get("type"), m.get("ref")) not in known for m in relation.findall("member")):
                extra = f"https://api.openstreetmap.org/api/0.6/relation/{relation.get('id')}/full"
                with urllib.request.urlopen(urllib.request.Request(extra, headers=headers), timeout=120) as response:
                    fetched = ET.fromstring(response.read())
                requests.append(extra)
                for element in fetched:
                    key = (element.tag, element.get("id"))
                    if key not in known:
                        root.append(element); known.add(key)
        data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    validate_osm(out)
    out.with_suffix(".source.json").write_text(json.dumps(dict(provider=provider, requests=requests,
        bbox=bbox, retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        sha256=digest(out), note="Current OSM weak labels; not contemporaneous survey ground truth"), indent=2) + "\n")
    return out


def preprocess(dataset, raw_root, out, split_file, osm=None, **kwargs):
    """Return manifest.jsonl; model inputs contain RGB and STATIC calibration only.

    `osm`: XML path; dict region/location -> XML path; or None to download a
    bounded snapshot per region. `max_frames` is a debug cap, not a split rule.
    Other options: version, frame_stride, reference_gps, gps_files, georef_mode,
    georef_file, osm_provider, osm_endpoint, max_stars, strict_region_holdout.
    """
    dataset = dataset.lower()
    if dataset not in ("kitti", "boreas", "nuscenes"):
        raise ValueError("dataset must be kitti, boreas, or nuscenes")
    if int(kwargs.get("frame_stride", 1)) < 1:
        raise ValueError("frame_stride must be >=1")
    if int(kwargs.get("max_frames", 0)) < 0 or float(kwargs.get("vertex_sigma_m", 2.5)) <= 0:
        raise ValueError("max_frames must be nonnegative and vertex_sigma_m must be positive")
    if kwargs.get("max_stars") is not None and int(kwargs["max_stars"]) < 1:
        raise ValueError("max_stars must be positive")
    out = Path(out).resolve()
    if (out / "manifest.jsonl").exists() or (out / "complete.json").exists():
        raise FileExistsError("Prepared output already exists; choose a fresh output directory")
    assignments = read_splits(split_file, dataset, kwargs.get("version", "v1.0-mini"))
    if kwargs.get("strict_region_holdout", False):
        by_region = {}
        for item in assignments.values():
            by_region.setdefault(item["region"], set()).add(item["split"])
        if any(len(s) > 1 for s in by_region.values()):
            raise ValueError("strict_region_holdout: a region appears in more than one split")
    adapter = importlib.import_module(f".{dataset}", __package__)
    rows = adapter.index(raw_root, assignments, **kwargs)
    if not rows:
        raise ValueError("No selected raw frames")
    from ..data_audit import validate_visual_record
    for row in rows:
        # Validate actual decoding as well as the independent shared geometry
        # contract before expensive raster generation can produce paired GT.
        validate_visual_record(row, check_images=True)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("targets", "metadata", "osm"):
        (out / name).mkdir(exist_ok=True)
    sources, source_bounds, source_hashes = {}, {}, {}
    regions = sorted({row["region"] for row in rows})
    for region in regions:
        region_rows = [row for row in rows if row["region"] == region]
        source = (osm.get(region) or osm.get(region_rows[0].get("_geo", {}).get("location", ""))) if isinstance(osm, dict) else osm
        if source is None and osm is not None:
            raise ValueError(f"No explicit OSM source configured for region {region}")
        if source is None:
            boxes = np.array([native_bbox(row["_geo"], row["grid"], margin=80) for row in region_rows])
            bbox = [float(boxes[:, 0].min()), float(boxes[:, 1].min()), float(boxes[:, 2].max()), float(boxes[:, 3].max())]
            source = download_osm(bbox, out / "osm" / f"{len(sources):03d}.osm",
                kwargs.get("osm_provider", "overpass"), kwargs.get("osm_endpoint", "https://overpass-api.de/api/interpreter"))
        source = Path(source).resolve()
        xml = validate_osm(source)
        bounds = xml.find("bounds")
        if bounds is not None:
            source_bounds[region] = [float(bounds.get(k)) for k in ("minlon", "minlat", "maxlon", "maxlat")]
        else:
            source_info = source.with_suffix(".source.json")
            if source_info.exists():
                source_bounds[region] = json.loads(source_info.read_text()).get("bbox")
        sources[region] = source
        source_hashes[region] = digest(source)
    from .. import native_renderer as native
    from .structure import extract
    manifests, audits = [], []
    for index, row in enumerate(rows):
        grid = row["grid"]
        geo = row["_geo"]
        points = xy_to_latlon(grid_xy(grid), geo)
        bounds = source_bounds.get(row["region"])
        if bounds and (points[..., 1].min() < bounds[0] or points[..., 0].min() < bounds[1] or
                       points[..., 1].max() > bounds[2] or points[..., 0].max() > bounds[3]):
            raise ValueError(f"{row['id']}: target grid extends beyond explicit OSM extract bounds; supply a larger source")
        _, _, ground_x = Geod(ellps="WGS84").inv(points[0, 0, 1], points[0, 0, 0],
                                                points[0, 1, 1], points[0, 1, 0])
        _, _, ground_y = Geod(ellps="WGS84").inv(points[0, 0, 1], points[0, 0, 0],
                                                points[1, 0, 1], points[1, 0, 0])
        if max(abs(ground_x/grid["resolution"]-1), abs(ground_y/grid["resolution"]-1)) > .02:
            raise ValueError("Georeference violates metric grid by >2%; check projection units and correction scale")
        bbox = native_bbox(geo, grid)
        source = sources[row["region"]]
        rendered = native.render_at_points(source, bbox, row["_heading"], points, mpp=grid["resolution"])
        target = rendered["layers"][NATIVE_CHANNELS].astype(bool)
        support = projection_support(row["views"], grid)
        if target.shape != (6, grid["height"], grid["width"]) or not support.any():
            raise ValueError("Invalid native raster shape or empty calibrated camera support")
        extras, metadata = extract(native, source, bbox, row["_heading"], points, rendered,
            target, support, geo, grid, vertex_sigma_m=float(kwargs.get("vertex_sigma_m", 2.5)))
        capacity = kwargs.get("max_stars", 4 if grid["frame"] == "front_camera" else 16)
        if len(metadata["stars"]) > capacity:
            raise ValueError(f"{row['id']}: {len(metadata['stars'])} actual source junctions exceed max_stars={capacity}; raise query capacity, never silently truncate")
        target_path = out / "targets" / f"{index:07d}.npz"
        np.savez_compressed(target_path, target=target, support=support, target_valid=support, **extras)
        metadata_path = out / "metadata" / f"{index:07d}.json"
        metadata.update(id=row["id"], offline_geographic_transform=geo, raw_audit=row["_audit"],
            heading_degrees=row["_heading"], render_bbox=bbox, renderer=rendered["metadata"],
            geodesic_cell_size_m=[float(ground_x), float(ground_y)],
            nominal_cell_size_m=grid["resolution"],
            source_bounds_verified=bounds is not None,
            osm_source=str(source), osm_sha256=source_hashes[row["region"]], target_sha256=digest(target_path))
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        record = {key: value for key, value in row.items() if not key.startswith("_")}
        record.update(target=str(target_path.relative_to(out)),
            structure_metadata=str(metadata_path.relative_to(out)), stars=str(metadata_path.relative_to(out)),
            target_sha256=digest(target_path), structure_metadata_sha256=digest(metadata_path), supervision="native_osm_weak_reference",
            strict_region_holdout=bool(kwargs.get("strict_region_holdout", False)))
        manifests.append(record)
        audits.append(dict(id=row["id"], split=row["split"], region=row["region"],
            positive_pixels=target.sum((1, 2)).tolist(), support_pixels=int(support.sum()), structure=metadata["audit"]))
        print(f"Prepared {index+1}/{len(rows)} {row['id']}", flush=True)
    manifest_path = out / "manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(record) + "\n" for record in manifests))
    audit = dict(dataset=dataset, records=len(manifests), classes=CLASSES,
        grid=rows[0]["grid"], native_channels=NATIVE_CHANNELS,
        split_counts={split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")},
        split_scope="explicit scene/sequence split; geographic separation not implied",
        input_policy="RGB + static intrinsics/extrinsics only; OSM and global pose are training/label construction only",
        support_policy="static horizontal camera projection/range; not occlusion or proof of observation",
        ground_truth_caveat="OSM incompleteness, acquisition-date mismatch, native style widths and georeference error remain",
        preprocessing_sources_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        osm_sources={region: dict(path=str(path), sha256=digest(path)) for region, path in sources.items()},
        records_audit=audits)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (out / "complete.json").write_text(json.dumps(dict(manifest_sha256=digest(manifest_path),
        audit_sha256=digest(out / "audit.json"), records=len(rows)), indent=2) + "\n")
    return manifest_path
