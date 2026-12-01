"""Manifest, leakage, and resume contracts; no weights or datasets required.

Tiny classes below are TEST DOUBLES only, exercising the shared training
engine. They are not published model alternatives or performance evidence.
"""
import json
import contextlib
import io
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from bev_osm import engine
from bev_osm.manifest import PreparedDataset, collate, to_device, visual_inputs


GRID = dict(height=4, width=4, resolution=.5, origin_row=4, origin_col=2, frame='front_camera')


def fixture(directory, include_val=False):
    root = Path(directory)
    records = []
    for i in range(4 + int(include_val)):
        target = np.zeros((6, 4, 4), np.float32)
        target[i % 6, 1:3, 1:3] = 1
        valid = np.ones((1, 4, 4), bool)
        star_valid = valid.copy(); star_valid[:, 0] = False
        np.savez(root/f'{i}.npz', target=target, support=valid, target_valid=valid,
                 star_valid=star_valid, instance_road=np.zeros((4, 4), np.int64))
        Image.new('RGB', (4, 4), color=(i, 0, 0)).save(root/f'{i}.png')
        records.append(dict(id=f'fixture/{i}', dataset='kitti',
            split='val' if i == 4 else 'train', scene_id='val-scene' if i == 4 else 'train-scene',
            region='same-city', grid=GRID, target=f'{i}.npz', stars=[],
            world_pose='GT_ONLY', views=[dict(image=f'{i}.png', camera={'fixture': True},
            T_ego_camera=np.eye(4).tolist(), roll_pitch_degrees=[0, 0],
            ego_pose='MUST_NOT_REACH_MODEL', timestamp_us=42)]))
    path = root/'manifest.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in records))
    return path


class ManifestContracts(unittest.TestCase):
    def test_six_layers_structural_extras_and_visual_whitelist(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = fixture(directory)
            dataset = PreparedDataset(manifest, 'train')
            sample = dataset[0]
            self.assertEqual(sample['target'].shape, (6, 4, 4))
            self.assertEqual(set(sample['views'][0]), {'image', 'camera', 'T_ego_camera', 'roll_pitch_degrees'})
            batch = to_device(collate([sample, dataset[1]]), 'cpu')
            self.assertEqual(batch['target'].shape, (2, 6, 4, 4))
            self.assertEqual(batch['extras']['star_valid'].shape, (2, 1, 4, 4))
            self.assertEqual(batch['extras']['instance_road'].dtype, torch.int64)
            self.assertEqual(set(visual_inputs(batch)), {'id', 'views', 'grid'})
            self.assertEqual(batch['stars'], [[], []])

    def test_image_only_loader_never_opens_gt_files(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = fixture(directory)
            for path in Path(directory).glob('*.npz'):
                path.unlink()
            item = PreparedDataset(manifest, 'train', labels=False)[0]
            self.assertEqual(set(item), {'id', 'views', 'grid'})

    def test_scene_holdout_can_share_city_without_claiming_geographic_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = fixture(directory, include_val=True)
            self.assertEqual(len(PreparedDataset(manifest, 'train')), 4)
            self.assertEqual(len(PreparedDataset(manifest, 'val')), 1)

    def test_duplicate_scene_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(directory, include_val=True)
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            rows[-1]['scene_id'] = rows[0]['scene_id']
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError, '[Ss]cene'):
                PreparedDataset(path, 'train')


class ConfigurationContracts(unittest.TestCase):
    def test_four_methods_three_datasets_and_visual_policies(self):
        from bev_osm.config import METHODS, DATASETS, load_config
        self.assertEqual(set(METHODS), {'mia', 'diffmap', 'ldpoly', 'star'})
        self.assertEqual(set(DATASETS), {'kitti', 'boreas', 'nuscenes'})
        policies = dict(mia='official', diffmap='all', ldpoly='all', star='frozen')
        for method in METHODS:
            for dataset in DATASETS:
                with self.subTest(method=method, dataset=dataset):
                    cfg = load_config(method, dataset)
                    self.assertEqual(cfg['vision']['policy'], policies[method])
                    self.assertEqual(len(cfg['dataset_protocol']['views']), 6 if dataset == 'nuscenes' else 1)
                    grid = cfg['dataset_protocol']['grid']
                    self.assertEqual(grid['resolution'], .5)
                    self.assertEqual(grid['height'], 200 if dataset == 'nuscenes' else 100)
                    self.assertEqual(grid['frame'], 'ego' if dataset == 'nuscenes' else 'front_camera')
                    for key, value in cfg['assets'].items():
                        if not key.endswith('sha256'):
                            self.assertTrue(Path(value).is_absolute())

    def test_star_top_level_geometry_and_original_optimizer(self):
        from bev_osm.config import load_config
        for dataset, queries in [('kitti', 4), ('boreas', 4), ('nuscenes', 16)]:
            cfg = load_config('star', dataset)
            self.assertEqual(cfg['star_queries'], queries)
            self.assertEqual(cfg['star_mode'], 'fm')
            self.assertEqual(cfg['sampling_steps'], 8)
            self.assertEqual(cfg['train']['batch_size'], 5)
            self.assertEqual(cfg['train']['optimizer'], 'adamw')
            self.assertEqual(cfg['train']['scheduler']['type'], 'none')
            for stage in ('structure', 'map'):
                self.assertEqual(cfg['train']['stages'][stage]['lr'], 3e-4)
                self.assertEqual(cfg['train']['stages'][stage]['weight_decay'], 1e-4)

    def test_star_cannot_silently_train_with_stale_frozen_feature_statistics(self):
        from bev_osm.config import load_config
        with tempfile.TemporaryDirectory() as directory:
            override = Path(directory)/'override.yaml'
            override.write_text('vision:\n  policy: all\n')
            with self.assertRaisesRegex(ValueError, 'frozen'):
                load_config('star', 'kitti', override)

    def test_missing_shipped_config_never_falls_back_to_generic_model(self):
        from bev_osm import config as configuration
        with tempfile.TemporaryDirectory() as directory, patch.object(configuration, 'ROOT', Path(directory)):
            with self.assertRaises(FileNotFoundError):
                configuration.load_config('star', 'kitti')

    def test_cli_training_overrides_apply_to_every_stage(self):
        from bev_osm.cli import main
        with patch.object(engine, 'train', return_value=Path('test-double-output.pt')) as train:
            main(['train', '--method', 'diffmap', '--dataset', 'kitti', '--data', 'not-read',
                  '--out', 'not-created', '--epochs', '3', '--lr', '.005'])
        cfg = train.call_args.args[0]
        self.assertEqual(cfg['train']['epochs'], 3)
        for stage in cfg['train']['stages'].values():
            self.assertEqual(stage['epochs'], 3)
            self.assertEqual(stage['lr'], .005)
            self.assertFalse(stage['scale_lr'])

    def test_cli_predict_selects_the_no_label_loading_path(self):
        from bev_osm.cli import main
        with patch.object(engine, 'evaluate', return_value=Path('test-double-output.json')) as evaluate:
            main(['predict', '--checkpoint', 'not-read.pt', '--data', 'not-read', '--out', 'not-created'])
        self.assertFalse(evaluate.call_args.args[6])

    def test_cli_osm_map_passes_region_mapping_and_rejects_two_sources(self):
        from bev_osm.cli import main, parser
        with tempfile.TemporaryDirectory() as directory:
            region_map = Path(directory)/'regions.json'
            sources = {'boston-seaport': '/data/osm/boston.osm'}
            region_map.write_text(json.dumps(sources))
            with patch('bev_osm.datasets.preprocess.preprocess',return_value=Path('test-double-manifest.jsonl')) as prepare, \
                 patch('bev_osm.datasets.auto_prepare.ensure_render_sources') as sources_setup, patch.dict(os.environ):
                main(['preprocess', '--dataset', 'nuscenes', '--raw-root', '/data/raw',
                      '--out', '/not-created', '--osm-map', str(region_map)])
            self.assertEqual(prepare.call_args.args[4], sources)
            self.assertEqual(prepare.call_args.args[3].name, 'official_mini')
            sources_setup.assert_called_once()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            parser().parse_args(['preprocess', '--dataset', 'kitti', '--raw-root', 'raw',
                '--out', 'out', '--osm', 'one.osm', '--osm-map', 'two.json'])
        self.assertEqual(error.exception.code, 2)

    def test_export_mia_records_original_zero_update_origin(self):
        from bev_osm.config import load_config
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)/'original.pt'
            with patch.object(engine, 'Pipeline', ResumePipeline):
                engine.export_mia(load_config('mia', 'kitti'), destination)
            checkpoint = torch.load(destination, weights_only=False)
            self.assertEqual(checkpoint['step'], 0)
            self.assertEqual(checkpoint['epoch'], 0)
            self.assertEqual(checkpoint['completed_stages'], ['map'])
            self.assertIn('zero local training', checkpoint['origin'])
            self.assertEqual(int(checkpoint['method']['updates']), 0)
            self.assertEqual(checkpoint['config']['grid']['frame'], 'front_camera')
            with self.assertRaises(FileExistsError):
                engine.export_mia(load_config('mia', 'kitti'), destination)


class RecordingVision(nn.Module):
    """TEST DOUBLE that records every input key seen by visual prediction."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.2))
        self.seen = None

    def forward(self, batch):
        self.seen = batch
        b = len(batch['id'])
        return dict(bev=self.weight.expand(b, 128, 4, 4), support=self.weight.new_ones(b, 1, 4, 4))


class RecordingMethod(nn.Module):
    """TEST DOUBLE that records every input key seen by map prediction."""
    def predict(self, batch, condition, **unused):
        self.seen = batch
        return {'prob': condition['bev'][:, :6].sigmoid()}

    def loss(self, batch, condition, stage):
        self.seen = batch
        return {'loss': condition['bev'].sum()}


class PipelineContracts(unittest.TestCase):
    def test_prediction_strips_all_gt_before_both_modules(self):
        pipeline = engine.Pipeline.__new__(engine.Pipeline)
        nn.Module.__init__(pipeline)
        pipeline.vision, pipeline.method = RecordingVision(), RecordingMethod()
        batch = {'id': ['fixture'], 'views': [[{'image': 'not-opened'}]], 'grid': GRID,
                 'target': torch.ones(1, 6, 4, 4), 'support': torch.zeros(1, 1, 4, 4),
                 'stars': [['GT_ONLY']], 'extras': {'GT': 'ONLY'}, 'world_pose': 'GT_ONLY'}
        result = pipeline.predict(batch)
        self.assertEqual(set(pipeline.vision.seen), {'id', 'views', 'grid'})
        self.assertEqual(set(pipeline.method.seen), {'id', 'views', 'grid'})
        self.assertTrue(result['support'].all())

    def test_star_valid_reaches_structure_loss(self):
        pipeline = engine.Pipeline.__new__(engine.Pipeline)
        nn.Module.__init__(pipeline)
        pipeline.vision, pipeline.method = RecordingVision(), RecordingMethod()
        with tempfile.TemporaryDirectory() as directory:
            batch = collate([PreparedDataset(fixture(directory), 'train')[0]])
            pipeline.training_loss(batch, 'structure')
            self.assertIn('star_valid', pipeline.method.seen)
            self.assertTrue(torch.equal(pipeline.method.seen['star_valid'], batch['extras']['star_valid']))

    def test_feature_statistics_use_train_and_supported_pixels_only(self):
        from bev_osm.methods.star import StarMethod
        class StatsVision(RecordingVision):
            # TEST DOUBLE gives known supported values and an invalid outlier.
            def forward(self, batch):
                result = super().forward(batch)
                values = [2 + int(s.rsplit('/', 1)[-1]) for s in batch['id']]
                result['bev'] = torch.tensor(values, dtype=torch.float32)[:, None, None, None].expand(-1, 128, 4, 4).clone()
                result['bev'][..., 0, 0] = 1e6
                result['support'][..., 0, 0] = 0
                return result
        pipeline = nn.Module()
        pipeline.vision = StatsVision()
        # Inert TEST DOUBLE decoder; only actual StarMethod buffers are used.
        pipeline.method = StarMethod({}, nn.Identity())
        with tempfile.TemporaryDirectory() as directory:
            manifest = fixture(directory, include_val=True)
            engine.fit_feature_stats(pipeline, PreparedDataset(manifest, 'train'), 'cpu')
        self.assertTrue(pipeline.method.stats_ready)
        self.assertTrue(torch.allclose(pipeline.method.feature_mean, torch.full((128,), 3.5)))
        self.assertTrue(torch.allclose(pipeline.method.feature_std, torch.full((128,), np.sqrt(1.25))))


class ResumeMethod(nn.Module):
    """TEST DOUBLE, two scalar stages; cannot produce OSM predictions."""
    stages = ('codec', 'map')
    def __init__(self):
        super().__init__()
        self.codec = nn.Parameter(torch.randn(()))
        self.mapping = nn.Parameter(torch.randn(()))
        self.register_buffer('updates', torch.tensor(0))

    def set_stage(self, stage):
        self.codec.requires_grad_(stage == 'codec')
        self.mapping.requires_grad_(stage == 'map')

    def loss(self, batch, condition, stage):
        parameter = self.codec if stage == 'codec' else self.mapping + condition['bev'].mean()
        # All three RNG streams must resume exactly, not just the minibatch index.
        noise = torch.rand(()) + float(np.random.rand()) + random.random()
        label = batch['target'][:, 0].mean()
        return {'loss': (parameter - noise - label).square()}

    def after_optimizer_step(self):
        self.updates.add_(1)

    def predict(self, batch, condition, **unused):
        return {'prob': condition['bev'][:, :6].sigmoid()}


class ResumePipeline(nn.Module):
    """TEST DOUBLE passed only through mock.patch inside resume tests."""
    training_loss = engine.Pipeline.training_loss
    predict = engine.Pipeline.predict
    def __init__(self, config, include_vision=True):
        super().__init__()
        self.config = config
        self.method = ResumeMethod()
        self.vision = None
        if include_vision:
            self.ensure_vision()

    def ensure_vision(self):
        if self.vision is None:
            self.vision = RecordingVision()
        return self.vision


def config():
    return dict(method='diffmap', dataset='kitti', assets={}, vision={'policy': 'all'},
        train=dict(threads=1, seed=7, batch_size=2, workers=0, lr=.01,
                   weight_decay=0., clip_grad=1., epochs=2, optimizer='Adam',
                   scheduler={'type': 'cosine', 'eta_min': 1e-7},
                   stages={'codec': {'epochs': 1, 'scheduler': {
                       'type': 'warmup', 'steps': 2, 'start_factor': .1}}}))


class ResumeContracts(unittest.TestCase):
    def assert_state_identical(self, left, right):
        for section in ('method', 'vision'):
            self.assertEqual(set(left[section]), set(right[section]))
            for key in left[section]:
                self.assertTrue(torch.equal(left[section][key], right[section][key]), f'{section}.{key}')
        self.assertEqual(left['completed_stages'], ['codec', 'map'])
        self.assertEqual(right['completed_stages'], ['codec', 'map'])
        self.assertEqual(left['scheduler'], right['scheduler'])
        self.assertEqual(left['optimizer']['param_groups'], right['optimizer']['param_groups'])

    def run_resume_case(self, boundary):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = fixture(root)
            with patch.object(engine, 'Pipeline', ResumePipeline):
                reference = engine.train(config(), manifest, root/'reference', device='cpu')
                if boundary:
                    engine.train(config(), manifest, root/'resume', device='cpu', stage='codec')
                else:
                    engine.train(config(), manifest, root/'resume', device='cpu', max_steps=1)
                    interrupted = torch.load(root/'resume/last.pt', weights_only=False)
                    self.assertEqual(interrupted['batch_in_epoch'], 1)
                    self.assertEqual(interrupted['completed_stages'], [])
                resumed = engine.train(config(), manifest, root/'resume', device='cpu', resume=True)
            self.assert_state_identical(torch.load(reference, weights_only=False), torch.load(resumed, weights_only=False))

    def test_resume_mid_epoch_is_identical(self):
        self.run_resume_case(False)

    def test_resume_at_stage_boundary_is_identical(self):
        self.run_resume_case(True)

    def test_nonpositive_epochs_cannot_complete_an_untrained_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = fixture(root)
            bad = config(); bad['train']['stages'] = {}; bad['train']['epochs'] = 0
            with patch.object(engine, 'Pipeline', ResumePipeline), self.assertRaises(ValueError):
                engine.train(bad, manifest, root/'bad', device='cpu')

    def test_nonpositive_smoke_budget_rejected_before_any_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = fixture(root)
            with patch.object(engine, 'Pipeline', ResumePipeline), self.assertRaises(ValueError):
                engine.train(config(), manifest, root/'bad', device='cpu', max_steps=0)

    def test_evaluation_accepts_an_existing_empty_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = fixture(root)
            with patch.object(engine, 'Pipeline', ResumePipeline):
                checkpoint = engine.train(config(), manifest, root/'training', device='cpu')
                (root/'evaluation').mkdir()
                summary = engine.evaluate(checkpoint, manifest, root/'evaluation', split='train', device='cpu')
            self.assertEqual(json.loads(summary.read_text())['count'], 4)
            self.assertTrue((root/'evaluation/index.html').is_file())

    def test_partial_prepared_protocol_remains_limited_in_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = fixture(root)
            (manifest.parent/'split-protocol.json').write_text(json.dumps({'limited': True, 'title': 'partial source protocol'}))
            with patch.object(engine, 'Pipeline', ResumePipeline):
                checkpoint = engine.train(config(), manifest, root/'training', device='cpu')
                summary = engine.evaluate(checkpoint, manifest, root/'evaluation', split='train', device='cpu')
            metadata = json.loads(summary.read_text())
            self.assertTrue(metadata['limited'])
            self.assertEqual(metadata['split_protocol']['title'], 'partial source protocol')

    def test_evaluation_rejects_nonpositive_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = fixture(root)
            with patch.object(engine, 'Pipeline', ResumePipeline):
                checkpoint = engine.train(config(), manifest, root/'training', device='cpu')
                with self.assertRaises(ValueError):
                    engine.evaluate(checkpoint, manifest, root/'bad', split='train', device='cpu', limit=0)


if __name__ == '__main__':
    unittest.main()
