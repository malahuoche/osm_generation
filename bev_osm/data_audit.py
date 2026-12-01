"""Strict prepared-data integrity and calibrated visual-input audit.

This checks recorded geometry/contracts; it cannot certify OSM completeness,
physical calibration accuracy or unseen global registration errors.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from .manifest import read_records, PreparedDataset, sha256
from .datasets.calibration import level_camera
from .datasets.geometry import FRONT_GRID, SURROUND_GRID, camera_dict, grid_xy


def validate_visual_record(row, check_images=True):
    dataset = row['dataset']
    if dataset not in ('kitti', 'boreas', 'nuscenes'):
        raise ValueError('Unknown dataset protocol')
    expected_grid = SURROUND_GRID if dataset == 'nuscenes' else FRONT_GRID
    grid_xy(row['grid'])
    if row['grid'] != expected_grid:
        raise ValueError(f'{dataset}: grid disagrees with the calibrated MIA protocol')
    views = row['views']
    if len(views) != (6 if dataset == 'nuscenes' else 1):
        raise ValueError('Wrong number of calibrated camera views')
    if len({str(view['image']) for view in views}) != len(views):
        raise ValueError('A surround sample cannot repeat one image as different cameras')
    if dataset == 'nuscenes' and any('channel' in view for view in views):
        from .datasets.nuscenes import CHANNELS
        if {view.get('channel') for view in views} != set(CHANNELS):
            raise ValueError('nuScenes camera channel names must contain each of the six cameras exactly once')
    for view in views:
        cam = view['camera']
        if cam['model'] != 'PINHOLE':
            raise ValueError('Prepared images must use a rectified PINHOLE camera')
        params = np.asarray(cam['params'], dtype=float)
        if params.shape != (4,) or not np.isfinite(params).all():
            raise ValueError('Camera must specify finite fx,fy,cx,cy')
        fx, fy, cx, cy = params
        camera_dict([[fx,0,cx-.5],[0,fy,cy-.5],[0,0,1]], (cam['width'],cam['height']))
        rp = np.asarray(view.get('roll_pitch_degrees', [0.,0.]), dtype=float)
        if rp.shape != (2,) or not np.isfinite(rp).all() or np.any(abs(rp)>180):
            raise ValueError('Static roll/pitch must be two finite degree values')
        if dataset == 'nuscenes' and 'T_ego_camera' not in view:
            raise ValueError('Surround camera is missing static camera-to-ego calibration')
        if 'T_ego_camera' in view:
            t = np.asarray(view['T_ego_camera'], dtype=float)
            if t.shape != (4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1],atol=1e-7,rtol=0):
                raise ValueError('Malformed static homogeneous transform')
            r = t[:3,:3]
            if not np.allclose(r.T@r,np.eye(3),atol=2e-4,rtol=0) or not np.isclose(np.linalg.det(r),1.,atol=2e-4,rtol=0):
                raise ValueError('Camera rotation must be proper orthonormal; reflection/shear is not calibration')
            expected_rp = level_camera(r)[1]
            angle_error = (rp - expected_rp + 180.) % 360. - 180.
            if np.max(abs(angle_error)) > 1e-3:
                raise ValueError('Recorded roll/pitch disagrees with static camera rotation; regenerate preprocessing')
        if check_images:
            with Image.open(view['image']) as image:
                if image.size != (cam['width'],cam['height']):
                    raise ValueError(f'Image dimensions differ from calibration: {view["image"]}')
                image.load()
    return len(views)


def _finite_structure(value):
    if isinstance(value, dict):
        for child in value.values():
            _finite_structure(child)
    elif isinstance(value, list):
        for child in value:
            _finite_structure(child)
    elif isinstance(value, (int, float)) and not np.isfinite(value):
        raise ValueError('Nonfinite star structure label')


def _validate_stars(stars):
    if not isinstance(stars, list):
        raise ValueError('Star labels must be a list')
    _finite_structure(stars)
    for star in stars:
        if not isinstance(star, dict):
            raise ValueError('Malformed star structure label')
        expected = {'center_rc': (2,), 'branch_presence': (16,), 'branch_valid': (16,),
                    'vector_m': (16, 2), 'vector_valid': (16,)}
        for key, shape in expected.items():
            if np.asarray(star.get(key)).shape != shape:
                raise ValueError(f'Star {key} must have shape {shape}')
        for key in ('branch_presence', 'branch_valid', 'vector_valid'):
            if not np.isin(star[key], [0, 1]).all():
                raise ValueError(f'Star {key} must be binary')


def audit_prepared(manifest):
    manifest = Path(manifest).resolve()
    completion = manifest.parent/'complete.json'
    checked_osm_hashes = 0
    if completion.exists():
        recorded = json.loads(completion.read_text())
        if recorded.get('manifest_sha256') != sha256(manifest):
            raise ValueError('Manifest changed after preprocessing completed')
        if 'audit_sha256' in recorded:
            audit_file = manifest.parent/'audit.json'
            if sha256(audit_file) != recorded['audit_sha256']:
                raise ValueError('Audit provenance changed after preprocessing completed')
    audit_file = manifest.parent/'audit.json'
    if audit_file.is_file():
        for source in json.loads(audit_file.read_text()).get('osm_sources',{}).values():
            if sha256(source['path']) != source['sha256']:
                raise ValueError('OSM snapshot changed after preprocessing completed')
            checked_osm_hashes += 1
    rows = list(read_records(manifest))
    if any(row['dataset'] != rows[0]['dataset'] or row['grid'] != rows[0]['grid'] for row in rows):
        raise ValueError('A manifest must use one dataset and metric grid across all splits')
    checked_views = 0
    checked_hashes = 0
    checked_structure_hashes = 0
    for row in rows:
        checked_views += validate_visual_record(row)
        if 'target_sha256' in row:
            if sha256(row['target']) != row['target_sha256']:
                raise ValueError(f'Target bytes changed: {row["id"]}')
            checked_hashes += 1
        if 'structure_metadata_sha256' in row:
            structure = row.get('stars', row.get('stars_file'))
            if not isinstance(structure, str) or sha256(structure) != row['structure_metadata_sha256']:
                raise ValueError(f'Structure metadata bytes changed: {row["id"]}')
            checked_structure_hashes += 1
    counts = {}
    for split in ('train','val','test'):
        if not any(row['split'] == split for row in rows):
            continue
        dataset = PreparedDataset(manifest, split)
        for index in range(len(dataset)):
            item = dataset[index]
            if not item['support'].any():
                raise ValueError(f'Empty label/projection support: {item["id"]}')
            _validate_stars(item['stars'])
            for name, value in item['extras'].items():
                array = value.numpy()
                if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                    raise ValueError(f'Nonfinite structural target {name}: {item["id"]}')
        counts[split] = len(dataset)
    return {'status':'passed', 'counts':counts, 'grid':rows[0]['grid'],
            'checked_camera_images':checked_views, 'verified_target_hashes':checked_hashes,
            'verified_structure_metadata_hashes':checked_structure_hashes,
            'verified_osm_source_hashes':checked_osm_hashes,
            'structure_hashes_missing':len(rows)-checked_structure_hashes,
            'checks':['scene split isolation','metric grid','camera count and unique channels',
                      'intrinsics and image dimensions','static proper rigid rotations',
                      'image decoding/integrity','six native binary target layers',
                      'nonempty support and finite structural labels','recorded manifest/target hashes'],
            'scope':'Input and coordinate contracts only; not a claim of perfect OSM registration or visibility'}
