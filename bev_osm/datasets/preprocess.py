"""One command: calibrated RGB -> automatic OSM download -> audited native labels."""

import importlib
import json
import hashlib
from pathlib import Path
import numpy as np
from pyproj import Geod
from .geometry import digest, grid_xy, native_bbox, projection_support, xy_to_latlon

CLASSES = ["road", "crossing", "sidewalk", "building", "terrain", "parking"]
NATIVE_CHANNELS = [0, 1, 2, 4, 6, 7]


def read_splits(split_file, dataset, version):
    if dataset == "nuscenes" and str(split_file) == "official":
        from .nuscenes import official_assignments
        return official_assignments(version)
    if split_file is None:
        from .splits import resolve_protocol
        split_file = resolve_protocol(dataset, version)
    if not isinstance(split_file, dict) and Path(split_file).is_dir():
        from .splits import load_split_directory
        data = load_split_directory(split_file, dataset, version)
    else:
        data = split_file if isinstance(split_file, dict) else json.loads(Path(split_file).read_text())
    assignments = {}
    for split in ("train", "val", "test"):
        for entry in data.get(split, []):
            scene = entry["scene_id"] if isinstance(entry, dict) else entry
            if scene in assignments:
                raise ValueError(f"Scene occurs in multiple splits: {scene}")
            region = entry.get("region", scene) if isinstance(entry, dict) else data.get("regions", {}).get(scene, scene)
            assignments[scene] = dict(split=split, region=region)
            if isinstance(entry, dict) and 'frame_ranges' in entry:
                assignments[scene]['frame_ranges'] = entry['frame_ranges']
    if not assignments:
        raise ValueError("Split file contains no train/val/test scenes")
    return assignments


# Public imports preserved for existing callers/tests.
from .osm_download import validate_osm, download_osm, download_region_osm, boxes_cover_bbox


def _canonical(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {str(key): _canonical(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(child) for child in value]
    return value


def _request_record(dataset, raw_root, assignments, rows, osm, options):
    def describe(path):
        return dict(path=str(Path(path).resolve()),sha256=digest(path))
    explicit_sources = ({str(region):describe(path) for region,path in osm.items()}
                        if isinstance(osm,dict) else (describe(osm) if osm else None))
    semantic_options = {k:v for k,v in options.items() if k not in ('offline','osm_cache')}
    payload = _canonical(dict(dataset=dataset,raw_root=Path(raw_root),assignments=assignments,
        inputs=rows,options=semantic_options,
        explicit_osm=explicit_sources,
        source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
        renderer_sha256=digest(Path(__file__).parents[1]/'native_renderer.py')))
    encoded = json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return dict(schema_version=1,sha256=hashlib.sha256(encoded).hexdigest(),dataset=dataset,
        raw_root=str(Path(raw_root).resolve()),records=len(rows),assignments=assignments,
        note='Fingerprint includes selected raw image/pose/calibration content hashes and effective request; downloaded OSM is pinned in output audit')


def preprocess(dataset, raw_root, out, split_file=None, osm=None, **kwargs):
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
    from .auto_prepare import resolve_splits
    split_file = resolve_splits(dataset, raw_root, split_file, kwargs.get("version", "v1.0-mini"))
    from .splits import load_split_directory
    if not isinstance(split_file, dict) and Path(split_file).is_dir():
        split_file = load_split_directory(split_file, dataset, kwargs.get("version", "v1.0-mini"))
    assignments = read_splits(split_file, dataset, kwargs.get("version", "v1.0-mini"))
    from .auto_prepare import select_available
    assignments, availability = select_available(dataset, raw_root, assignments,
        kwargs.get("version", "v1.0-mini"), kwargs.get("allow_partial_split", False))
    protocol = dict(split_file.get('_protocol', {})) if isinstance(split_file, dict) else {}
    protocol.update(availability=availability, frame_stride=kwargs.get('frame_stride', 1),
                    max_frames=kwargs.get('max_frames', 0))
    protocol['limited'] = bool(availability['partial'] or protocol['frame_stride'] != 1 or protocol['max_frames'])
    kwargs['split_protocol'] = protocol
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
    from ..data_audit import validate_visual_record, audit_prepared
    from ..manifest import save_json
    request = _request_record(dataset, raw_root, assignments, rows, osm, kwargs)
    request_path = out/'request.json'
    if out.exists() and any(out.iterdir()):
        if not request_path.is_file() or json.loads(request_path.read_text()).get('sha256') != request['sha256']:
            raise FileExistsError('Output belongs to another request or older preprocessing; choose a fresh --out directory')
        if (out/'complete.json').is_file():
            audit_prepared(out/'manifest.jsonl')
            print(f'Already prepared and audited: {out}', flush=True)
            return out/'manifest.jsonl'
        print('Resuming the same preparation request; valid OSM cache will be reused.', flush=True)
    for row in rows:
        # Validate actual decoding as well as the independent shared geometry
        # contract before expensive raster generation can produce paired GT.
        validate_visual_record(row, check_images=True)
    out.mkdir(parents=True, exist_ok=True)
    save_json(request_path, request)
    save_json(out/"splits.resolved.json", assignments)
    save_json(out/"split-protocol.json", protocol)
    split_out = out/'splits'; split_out.mkdir(exist_ok=True)
    for role in ('train', 'val', 'test'):
        # Exact prepared sample IDs make the executed subset reproducible.
        (split_out/f'{role}.txt').write_text(''.join(row['id']+'\n' for row in rows if row['split'] == role))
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
            source = download_region_osm(boxes.tolist(), out / "osm" / f"{len(sources):03d}.osm",
                provider=kwargs.get("osm_provider", "overpass"), endpoint=kwargs.get("osm_endpoint", "https://overpass-api.de/api/interpreter"),
                cache_dir=kwargs.get("osm_cache") or out.parent/".osm-cache", offline=kwargs.get("offline",False))
        source = Path(source).resolve()
        xml = validate_osm(source)
        bounds = xml.find("bounds")
        source_info = source.with_suffix(".source.json")
        if source_info.exists():
            info = json.loads(source_info.read_text())
            if info.get('sha256') != digest(source):
                raise ValueError(f'OSM source differs from its download metadata: {source}')
            source_bounds[region] = info.get('coverage_boxes') or ([info['bbox']] if info.get('bbox') else [])
        elif bounds is not None:
            source_bounds[region] = [[float(bounds.get(k)) for k in ("minlon", "minlat", "maxlon", "maxlat")]]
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
        required_bbox = native_bbox(geo, grid)
        if bounds and not boxes_cover_bbox(bounds, required_bbox):
            raise ValueError(f"{row['id']}: complete rendering extent exceeds verified OSM coverage; supply a larger source")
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
        projection = projection_support(row["views"], grid)
        # Surround labels cover the learned rectangular output domain. The old
        # camera range mask is retained separately and is not visibility GT.
        support = np.ones_like(projection) if dataset == "nuscenes" else projection
        if target.shape != (6, grid["height"], grid["width"]) or not support.any():
            raise ValueError("Invalid native raster shape or empty calibrated camera support")
        extras, metadata = extract(native, source, bbox, row["_heading"], points, rendered,
            target, support, geo, grid, vertex_sigma_m=float(kwargs.get("vertex_sigma_m", 2.5)))
        capacity = kwargs.get("max_stars", 4 if grid["frame"] == "front_camera" else 16)
        if len(metadata["stars"]) > capacity:
            raise ValueError(f"{row['id']}: {len(metadata['stars'])} actual source junctions exceed max_stars={capacity}; raise query capacity, never silently truncate")
        target_path = out / "targets" / f"{index:07d}.npz"
        np.savez_compressed(target_path, target=target, support=support, target_valid=support, projection_support=projection, **extras)
        metadata_path = out / "metadata" / f"{index:07d}.json"
        metadata.update(id=row["id"], offline_geographic_transform=geo, raw_audit=row["_audit"],
            heading_degrees=row["_heading"], render_bbox=bbox, renderer=rendered["metadata"],
            geodesic_cell_size_m=[float(ground_x), float(ground_y)],
            nominal_cell_size_m=grid["resolution"],
            source_bounds_verified=bool(bounds), required_render_bbox=required_bbox,
            coverage_check="render_bbox_containment" if bounds else "unverified_external_xml",
            osm_source=str(source), osm_sha256=source_hashes[row["region"]], target_sha256=digest(target_path))
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        record = {key: value for key, value in row.items() if not key.startswith("_")}
        record.update(support_policy="full_ego_roi" if dataset == "nuscenes" else "mia_projection", target=str(target_path.relative_to(out)),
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
        split_protocol=protocol,
        input_policy="RGB + static intrinsics/extrinsics only; OSM and global pose are training/label construction only",
        support_policy="nuScenes: full ego ROI; front: MIA range mask. projection_support is geometric only, not visibility",
        ground_truth_caveat="OSM incompleteness, acquisition-date mismatch, native style widths and georeference error remain",
        preprocessing_sources_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        osm_sources={region: dict(path=str(path), sha256=digest(path)) for region, path in sources.items()},
        records_audit=audits)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    checked = audit_prepared(manifest_path)
    save_json(out/"validation.json", checked)
    save_json(out/"complete.json", dict(manifest_sha256=digest(manifest_path),
        audit_sha256=digest(out/"audit.json"),records=len(rows)))
    print(f"Validated {checked['checked_camera_images']} camera images and {len(rows)} six-layer targets.", flush=True)
    return manifest_path
