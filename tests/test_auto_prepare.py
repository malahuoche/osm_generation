"""Automatic preprocessing conveniences must preserve strict data boundaries."""
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

from bev_osm.datasets.auto_prepare import resolve_splits, select_available, ensure_render_sources, preflight_render_dependencies


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


class PublishedSplitSelection(unittest.TestCase):
    def test_explicit_splits_are_returned_unchanged(self):
        for explicit in ({'train': ['chosen']}, Path('explicit.json'), 'official'):
            self.assertIs(resolve_splits('kitti', '/does/not/exist', explicit), explicit)

    def test_defaults_are_published_not_local_train_discovery(self):
        self.assertEqual(resolve_splits('kitti', '/not/scanned').name, 'monolayout_author')
        self.assertEqual(resolve_splits('boreas', '/not/scanned').name, 'public_pose_23_4_4')
        self.assertEqual(resolve_splits('nuscenes', '/not/scanned', version='v1.0-trainval').name, 'mia_roddick')
        self.assertEqual(resolve_splits('nuscenes', '/not/scanned', version='v1.0-mini').name, 'official_mini')

    def test_missing_sequence_fails_before_processing_even_with_local_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); scene='2011_09_26_drive_0005_sync'
            touch(root/scene[:10]/scene/'image_02/data/0000000000.png')
            choices={scene:dict(split='val',region=scene),'2011_09_26_drive_0013_sync':dict(split='train',region='train')}
            with self.assertRaisesRegex(FileNotFoundError,'allow-partial-split'):
                select_available('kitti',root,choices)
            with self.assertWarnsRegex(UserWarning,'partial split'):
                selected,report=select_available('kitti',root,choices,allow_partial=True)
            self.assertEqual(set(selected),{scene});self.assertEqual(selected[scene]['split'],'val')
            self.assertTrue(report['partial']);self.assertEqual(report['expected_sequences'],2)

    def test_published_kitti_frame_range_is_checked_not_just_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);scene='2011_09_26_drive_0005_sync'
            for number in (0,2,3):touch(root/scene[:10]/scene/f'image_02/data/{number:010d}.png')
            choices={scene:dict(split='train',region=scene,frame_ranges=[[0,2]])}
            with self.assertRaisesRegex(FileNotFoundError,'1 selected frames'):
                select_available('kitti',root,choices)
            with self.assertWarns(UserWarning):
                _,report=select_available('kitti',root,choices,allow_partial=True)
            self.assertEqual(report['missing_frames'][scene],1)

    def test_boreas_timestamps_are_not_continuous_frame_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);scene='boreas-2020-11-26-13-58'
            touch(root/scene/'camera/1606417097547313.png')
            choices={scene:dict(split='test',region=scene,frame_ranges=[[1606417097547313,1606417098547313]])}
            _,report=select_available('boreas',root,choices)
            self.assertFalse(report['partial'])

    def test_nuscenes_partial_keeps_only_complete_six_view_samples(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);meta=root/'v1.0-mini';meta.mkdir()
            tables={'scene':[{'token':'s','name':'scene-0061'}],
                    'sample':[{'token':token,'scene_token':'s'} for token in ('a','b')],
                    'sensor':[{'token':'sensor','modality':'camera'}],
                    'calibrated_sensor':[{'token':'calib','sensor_token':'sensor'}],
                    'sample_data':[]}
            for token in ('a','b'):
                for i in range(6):
                    path=f'samples/{token}-{i}.jpg'
                    tables['sample_data'].append(dict(sample_token=token,is_key_frame=True,calibrated_sensor_token='calib',filename=path))
                    if token=='a' or i<5:touch(root/path)
            for name,value in tables.items():(meta/f'{name}.json').write_text(json.dumps(value))
            choices={'scene-0061':dict(split='val',region='')}
            with self.assertRaises(FileNotFoundError):select_available('nuscenes',root,choices)
            with self.assertWarns(UserWarning):selected,report=select_available('nuscenes',root,choices,allow_partial=True)
            self.assertEqual(selected['scene-0061']['sample_tokens'],['a'])
            self.assertEqual(selected['scene-0061']['split'],'val')
            self.assertEqual(report['missing_frames'],{'scene-0061':1})

    def test_wrong_root_does_not_climb_to_find_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);scene='2011_09_26_drive_0005_sync'
            touch(root/scene[:10]/scene/'image_02/data/0000000000.png')
            with self.assertRaises(FileNotFoundError):
                select_available('kitti',root/scene[:10],{scene:dict(split='train',region=scene)})

    def test_unknown_dataset_rejected(self):
        with self.assertRaises(ValueError):resolve_splits('unknown','.')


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
