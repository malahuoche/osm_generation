"""Automatic preprocessing conveniences must preserve strict data boundaries."""
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

from bev_osm.datasets.auto_prepare import resolve_splits, ensure_render_sources, preflight_render_dependencies


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


class AutomaticSplitDiscovery(unittest.TestCase):
    def test_explicit_splits_are_returned_unchanged_without_discovery(self):
        for explicit in ({'train': ['chosen']}, Path('explicit.json'), 'official'):
            self.assertIs(resolve_splits('kitti', '/does/not/exist', explicit), explicit)

    def test_nuscenes_keeps_official_splits(self):
        self.assertEqual(resolve_splits('nuscenes', '/not/scanned', version='v1.0-trainval'), 'official')

    def test_kitti_discovers_only_synced_front_images_sorted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenes = ['2011_09_26_drive_0013_sync', '2011_09_26_drive_0005_sync']
            for scene in scenes:
                touch(root/'2011_09_26'/scene/'image_02/data/0000000000.png')
            touch(root/'2011_09_26/2011_09_26_drive_0018_sync/image_03/data/0000000000.png')
            touch(root/'2011_09_26/2011_09_26_drive_0020_extract/image_02/data/0000000000.png')
            touch(root/'2011_09_30/2011_09_26_drive_0001_sync/image_02/data/0000000000.png')
            touch(root/'2011_09_26/2011_09_26_drive_0009_sync/oxts/data/0000000000.txt')
            with self.assertWarnsRegex(UserWarning, 'NO validation or test set'):
                result = resolve_splits('kitti', root)
            self.assertEqual(result, {'train': sorted(scenes), 'val': [], 'test': []})

    def test_boreas_ignores_gps_reference_without_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = 'boreas-2020-11-26-13-58'
            scene = 'boreas-2021-01-26-11-22'
            touch(root/reference/'applanix/gps_post_process.csv')
            touch(root/reference/'calib/P_camera.txt')
            touch(root/scene/'camera/1611660123456789.png')
            touch(root/'boreas-2021-02-09-12-55/camera/not-a-png.txt')
            with self.assertWarns(UserWarning):
                result = resolve_splits('boreas', root)
            self.assertEqual(result, {'train': [scene], 'val': [], 'test': []})

    def test_wrong_root_depth_is_never_repaired_silently(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            date=root/'2011_09_26'; scene=date/'2011_09_26_drive_0005_sync'
            touch(scene/'image_02/data/0000000000.png')
            for wrong in (date, scene, scene/'image_02'):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    resolve_splits('kitti', wrong)
            sequence=root/'boreas-2020-11-26-13-58';touch(sequence/'camera/123.png')
            with self.assertRaisesRegex(ValueError, 'parent of sequence'):
                resolve_splits('boreas', sequence)

    def test_empty_or_missing_roots_fail_without_a_fake_split(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'No kitti sequences'):
                resolve_splits('kitti', directory)
        with self.assertRaises(FileNotFoundError):
            resolve_splits('boreas', '/does/not/exist')

    def test_unknown_dataset_rejected(self):
        with self.assertRaises(ValueError):
            resolve_splits('unknown', '.')


class RendererOnlySetup(unittest.TestCase):
    def config(self, root):
        # Checkpoint keys deliberately absent: rendering must not require them.
        return {'assets': {'mia_repo': str(root/'mia'), 'map_machine_repo': str(root/'map-machine')}}

    def test_only_two_sources_are_fetched_and_never_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('bev_osm.datasets.auto_prepare.preflight_render_dependencies', return_value={'cairo':'ready'}) as check, \
                 patch('bev_osm.assets.fetch_source', return_value={'commit':'pinned'}) as fetch, \
                 patch('bev_osm.assets.download') as download, patch('bev_osm.assets.setup') as model_setup:
                result = ensure_render_sources(self.config(root))
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(set(result['sources']), {'mia_repo','map_machine_repo'})
            self.assertFalse(result['weights_downloaded'])
            check.assert_called_once(); download.assert_not_called();model_setup.assert_not_called()
            from bev_osm.assets import SOURCES
            for call, name in zip(fetch.call_args_list, ('mia_repo','map_machine_repo')):
                self.assertEqual(call.args[1:], SOURCES[name])

    def test_dependencies_checked_before_network_or_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('bev_osm.datasets.auto_prepare.preflight_render_dependencies', side_effect=RuntimeError('Cairo missing')), \
                 patch('bev_osm.assets.fetch_source') as fetch:
                with self.assertRaisesRegex(RuntimeError, 'Cairo missing'):
                    ensure_render_sources(self.config(Path(directory)))
            fetch.assert_not_called()

    def test_offline_missing_source_fails_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);(root/'mia').mkdir()
            with patch('bev_osm.datasets.auto_prepare.preflight_render_dependencies', return_value={}), \
                 patch('bev_osm.assets.fetch_source') as fetch:
                with self.assertRaisesRegex(FileNotFoundError, 'Offline preprocessing'):
                    ensure_render_sources(self.config(root), offline=True)
            fetch.assert_not_called()

    def test_offline_existing_sources_are_still_commit_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'mia').mkdir();(root/'map-machine').mkdir()
            with patch('bev_osm.datasets.auto_prepare.preflight_render_dependencies', return_value={}), \
                 patch('bev_osm.assets.fetch_source', side_effect=ValueError('wrong commit')):
                with self.assertRaisesRegex(ValueError, 'wrong commit'):
                    ensure_render_sources(self.config(root), offline=True)

    def test_missing_geo_dependency_has_install_instructions(self):
        original = importlib.import_module
        def import_checked(name):
            if name == 'pyproj':
                raise ImportError('No module named pyproj')
            return original(name)
        with patch('bev_osm.datasets.auto_prepare.importlib.import_module', side_effect=import_checked):
            with self.assertRaisesRegex(RuntimeError, r'pip install -e.*geo') as caught:
                preflight_render_dependencies()
        self.assertIn('libcairo2-dev', str(caught.exception))
        self.assertIn('pyproj', str(caught.exception))
        self.assertIn('no renderer sources or OSM data were downloaded',str(caught.exception))


if __name__ == '__main__':
    unittest.main()
