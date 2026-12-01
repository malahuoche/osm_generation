"""Published dataset splits and renderer-only setup; no image/checkpoint downloads."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import warnings


_DATASETS = ('kitti', 'boreas', 'nuscenes')
def resolve_splits(dataset, raw_root, split_file=None, version='v1.0-mini'):
    """Use explicit assignments, or the versioned published TXT protocol.

    Missing downloads never change membership; availability is checked before
    indexing. ``raw_root`` is kept in this API for existing callers.
    """
    if dataset not in _DATASETS:
        raise ValueError(f'Unknown dataset {dataset!r}; expected {_DATASETS}')
    if split_file is not None:
        return split_file
    from .splits import resolve_protocol
    return resolve_protocol(dataset, version)


def select_available(dataset, raw_root, assignments, version='v1.0-mini', allow_partial=False):
    """Validate selected downloads and report any explicit protocol subset.

    Full official layouts are required. KITTI published frame intervals are
    checked exactly; nuScenes requires all six images of each selected sample.
    """
    import csv
    import json
    from .splits import frame_selected
    root = Path(raw_root).expanduser().resolve()
    available, missing, missing_frames = {}, [], {}
    if dataset == 'nuscenes':
        tables = {name: json.loads((root/version/f'{name}.json').read_text())
                  for name in ('scene', 'sample', 'sample_data', 'calibrated_sensor', 'sensor')}
        scenes = {row['token']:row['name'] for row in tables['scene']}
        sensors = {row['token']:row for row in tables['sensor']}
        camera_tokens = {row['token'] for row in tables['calibrated_sensor']
                         if sensors[row['sensor_token']]['modality'] == 'camera'}
        samples = {row['token']:scenes[row['scene_token']] for row in tables['sample']}
        views = {}
        for row in tables['sample_data']:
            if row['is_key_frame'] and row['calibrated_sensor_token'] in camera_tokens:
                views.setdefault(row['sample_token'], []).append(root/row['filename'])
        good = {scene:[] for scene in scenes.values()}
        for token, scene in samples.items():
            if scene not in assignments:
                continue
            paths = views.get(token, [])
            if len(paths) == 6 and all(path.is_file() for path in paths):
                good[scene].append(token)
            else:
                missing_frames[scene] = missing_frames.get(scene, 0)+1
        for scene, selection in assignments.items():
            tokens = good.get(scene, [])
            if not tokens:
                missing.append(scene)
            else:
                available[scene] = dict(selection)
                if allow_partial and scene in missing_frames:
                    available[scene]['sample_tokens'] = sorted(tokens)
    else:
        for scene, selection in assignments.items():
            directory = (root/scene[:10]/scene/'image_02/data' if dataset == 'kitti'
                         else root/scene/'camera')
            ids = {int(p.stem) for p in directory.glob('*.png') if p.stem.isdigit()}
            selected = {number for number in ids if frame_selected(selection, number)}
            if not selected:
                missing.append(scene)
                continue
            available[scene] = dict(selection)
            if 'frame_ranges' in selection:
                expected = sum(last-first+1 for first,last in selection['frame_ranges'])
                # Boreas timestamps are not continuous frame indices.
                if dataset == 'kitti' and len(selected) < expected:
                    missing_frames[scene] = expected-len(selected)
            elif dataset == 'kitti':
                timestamps = directory.parent/'timestamps.txt'
                if timestamps.is_file():
                    expected = len(timestamps.read_text().splitlines())
                    absent = expected-len({i for i in selected if i < expected})
                    if absent:missing_frames[scene] = absent
            if dataset == 'boreas':
                poses = root/scene/'applanix/camera_poses.csv'
                if poses.is_file():
                    with poses.open() as stream:
                        expected = {int(row['GPSTime']) for row in csv.DictReader(stream)
                                    if frame_selected(selection, row['GPSTime'])}
                    absent = len(expected-selected)
                    if absent:missing_frames[scene] = absent
    report = dict(missing_sequences=sorted(missing), missing_frames=missing_frames,
                  expected_sequences=len(assignments), available_sequences=len(available),
                  partial=bool(missing or missing_frames))
    if report['partial'] and not allow_partial:
        details = ', '.join(missing[:8]) or str(missing_frames)
        raise FileNotFoundError(
            f'Incomplete {dataset} split: {len(missing)} sequences missing/empty, '
            f'{sum(missing_frames.values())} selected frames/samples unavailable. {details}. '
            'Use the official raw-root layout and download the selected data; '
            'for a diagnostic subset explicitly add --allow-partial-split.')
    if not available:
        raise FileNotFoundError(f'No selected {dataset} camera data under {root}; verify raw-root and TXT split')
    if report['partial']:
        warnings.warn('Using a partial split, not the complete published benchmark; original split membership is preserved.', stacklevel=2)
    return available, report


def preflight_render_dependencies():
    """Check Python modules and usable Cairo/PROJ before any source/OSM fetch.

    Use the same optional shared-Cairo library override as native_renderer.
    Imports are not sufficient: render a one-pixel SVG and construct a real
    projection so missing shared libraries / PROJ data are caught early.
    """
    failures, modules = [], {}
    if os.environ.get('BEV_OSM_CAIRO_LIBRARY'):
        import ctypes
        try:
            ctypes.CDLL(os.environ['BEV_OSM_CAIRO_LIBRARY'])
        except OSError as exc:
            failures.append(f'BEV_OSM_CAIRO_LIBRARY: {exc}')
    for name in ('numpy', 'PIL', 'scipy', 'yaml', 'pyproj', 'cairo', 'cairosvg',
                 'svgwrite', 'colour', 'shapely', 'portolan', 'urllib3'):
        try:
            modules[name] = importlib.import_module(name)
        except (ImportError, OSError, RuntimeError) as exc:
            failures.append(f'{name}: {exc}')
    if not failures:
        try:
            surface = modules['cairo'].ImageSurface(modules['cairo'].FORMAT_ARGB32, 1, 1)
            surface.finish()
            svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><rect width="1" height="1" fill="black"/></svg>'
            png = modules['cairosvg'].svg2png(bytestring=svg)
            if not png.startswith(b'\x89PNG\r\n\x1a\n'):
                raise RuntimeError('CairoSVG did not return a PNG')
            projected = modules['pyproj'].Transformer.from_crs(4326, 3857, always_xy=True).transform(0., 0.)
            if not modules['numpy'].isfinite(projected).all():
                raise RuntimeError('PROJ returned nonfinite coordinates')
        except Exception as exc:
            failures.append(f'Cairo/PROJ runtime check: {exc}')
    if failures:
        raise RuntimeError(
            'OSM rendering dependencies are unavailable; no renderer sources or OSM data were downloaded.\n'
            + '\n'.join(f'- {item}' for item in failures)
            + '\nInstall the project geographic dependencies: python -m pip install -e ".[geo]"\n'
              'On Debian/Ubuntu install system Cairo first: sudo apt-get install libcairo2-dev pkg-config python3-dev\n'
              'On macOS: brew install cairo pkg-config\n'
              'Then rerun the same preprocessing command.')
    return {name: str(getattr(module, '__version__', getattr(module, 'version', 'available')))
            for name, module in modules.items()}


def ensure_render_sources(config, offline=False):
    """Ensure only the two pinned native-renderer source repositories exist.

    offline=True never clones. Existing checkouts are still verified by the
    shared source verifier (commit and tracked modifications). No checkpoint
    path, download(), or model setup() is consulted.
    """
    dependencies = preflight_render_dependencies()
    from .. import assets
    names = ('mia_repo', 'map_machine_repo')
    paths = {name: Path(os.path.expandvars(str(config['assets'][name]))).expanduser().resolve()
             for name in names}
    if offline:
        missing = [str(path) for path in paths.values() if not path.is_dir()]
        if missing:
            raise FileNotFoundError('Offline preprocessing requires the pinned MIA and MapMachine source checkouts. Missing: '
                                    + ', '.join(missing) + '. Run preprocessing once with network access or copy the pinned sources; model weights are not required.')
    sources = {name: assets.fetch_source(paths[name], *assets.SOURCES[name]) for name in names}
    return {'sources': sources, 'dependencies': dependencies, 'weights_downloaded': False}
