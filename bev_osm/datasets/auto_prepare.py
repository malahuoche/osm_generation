"""Bounded raw-sequence discovery and renderer-only setup for preprocessing.

Automatic discovery is an explicit train-only convenience, not a benchmark
split. No sequence or adjacent frame is randomly assigned to validation/test.
This module never downloads camera data or neural-network checkpoints.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import re
import warnings


_DATASETS = ('kitti', 'boreas', 'nuscenes')
_KITTI_DATE = re.compile(r'^\d{4}_\d{2}_\d{2}$')
_BOREAS_SCENE = re.compile(r'^boreas-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}$')


def _has_png(directory):
    return directory.is_dir() and any(path.is_file() for path in directory.glob('*.png'))


def resolve_splits(dataset, raw_root, split_file=None, version='v1.0-mini'):
    """Keep explicit splits, otherwise discover train-only scenes at one level.

    KITTI raw_root must contain date/scene/image_02/data. Boreas raw_root must
    contain scene/camera. A date, scene, or camera directory passed as raw_root
    is rejected; this function never silently climbs or recursively searches.
    nuScenes retains its official split protocol, resolved by read_splits.
    """
    if dataset not in _DATASETS:
        raise ValueError(f'Unknown dataset {dataset!r}; expected {_DATASETS}')
    if split_file is not None:
        return split_file
    if dataset == 'nuscenes':
        return 'official'
    root = Path(raw_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Raw dataset root does not exist: {root}')
    scenes = []
    if dataset == 'kitti':
        layout = 'raw_root/YYYY_MM_DD/YYYY_MM_DD_drive_NNNN_sync/image_02/data/*.png'
        if _KITTI_DATE.fullmatch(root.name) or (root/'image_02').is_dir():
            raise ValueError(f'KITTI raw_root must be the parent of date directories, not a date/scene directory. Expected {layout}; received {root}')
        for date in sorted(root.iterdir()):
            if not date.is_dir() or not _KITTI_DATE.fullmatch(date.name):
                continue
            pattern = re.compile(r'^' + re.escape(date.name) + r'_drive_\d{4}_sync$')
            for scene in sorted(date.iterdir()):
                if scene.is_dir() and pattern.fullmatch(scene.name) and _has_png(scene/'image_02/data'):
                    scenes.append(scene.name)
    else:
        layout = 'raw_root/boreas-YYYY-MM-DD-HH-MM/camera/*.png'
        if _BOREAS_SCENE.fullmatch(root.name) or (root/'camera').is_dir():
            raise ValueError(f'Boreas raw_root must be the parent of sequence directories, not a sequence/camera directory. Expected {layout}; received {root}')
        for scene in sorted(root.iterdir()):
            if scene.is_dir() and _BOREAS_SCENE.fullmatch(scene.name) and _has_png(scene/'camera'):
                scenes.append(scene.name)
    if not scenes:
        raise FileNotFoundError(f'No {dataset} sequences with actual front-camera PNG files at the required layout: {layout}. Received {root}. Reference GPS/calibration-only directories are not training scenes.')
    warnings.warn(
        f'No split file supplied: discovered {len(scenes)} {dataset} sequence(s); ALL are assigned to train. '
        'There is NO validation or test set, and this does not measure unseen-scene generalization. '
        'Provide explicit scene/region splits before evaluating generalization; frames are never randomly split.',
        UserWarning, stacklevel=2)
    return {'train': scenes, 'val': [], 'test': []}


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
