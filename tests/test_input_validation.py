"""Reject silently misinterpreted calibration, grid, and override inputs."""
import unittest
import json
import tempfile
from pathlib import Path
from PIL import Image
from unittest.mock import patch
import numpy as np
from bev_osm.datasets.geometry import camera_dict, grid_xy, FRONT_GRID, quaternion_transform
from bev_osm.cli import main


class CalibrationInputValidation(unittest.TestCase):
    def test_pinhole_rejects_skew_and_wrong_homogeneous_row(self):
        for matrix in (np.array([[700., 2., 320.], [0., 700., 180.], [0., 0., 1.]]),
                       np.array([[700., 0., 320.], [0., 700., 180.], [0., .1, 1.]]),
                       np.array([[700., 0., 320.], [0., 700., 180.], [0., 0., 2.]])):
            with self.subTest(matrix=matrix.tolist()), self.assertRaises(ValueError):
                camera_dict(matrix, (640, 360))

    def test_rejects_invalid_image_dimensions(self):
        for shape in ((0, 360), (640.5, 360), (640, float('nan')), (640, 360, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                camera_dict(np.eye(3), shape)

    def test_rigid_transform_rejects_bad_translation(self):
        for translation in ([0, 0], [0, np.nan, 0], [0, np.inf, 0]):
            with self.subTest(translation=translation), self.assertRaises(ValueError):
                quaternion_transform([1, 0, 0, 0], translation)

    def test_grid_rejects_nonfinite_fractional_and_nonpositive_axes(self):
        for key, value in [('height', 2.5), ('width', 0), ('resolution', -1),
                           ('origin_row', float('nan')), ('origin_col', float('inf')), ('frame', 'world')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                grid_xy(dict(FRONT_GRID, **{key: value}))

    def test_explicit_batch_size_overrides_each_stage_paper_default(self):
        # In particular DiffMap codec has a published batch8. A user's explicit
        # --batch-size1 must not silently allocate batch8 on a smaller device.
        from bev_osm.config import load_config
        config = load_config('diffmap', 'kitti')
        config['train']['stages']['codec']['batch_size'] = 8
        with patch('bev_osm.cli.load_config', return_value=config), patch('bev_osm.engine.train') as run:
            main(['train','--method','diffmap','--dataset','kitti','--data','unused',
                  '--out','unused','--batch-size','1'])
        called = run.call_args.args[0]
        self.assertEqual(called['train']['batch_size'], 1)
        self.assertTrue(all(stage['batch_size'] == 1 for stage in called['train']['stages'].values()))


class PreparedIntegrityAudit(unittest.TestCase):
    def prepare(self, directory):
        from bev_osm.manifest import sha256
        root = Path(directory)
        image = root/'rgb.png'; Image.new('RGB',(16,12)).save(image)
        target = root/'target.npz'
        np.savez(target, target=np.zeros((6,100,100),bool), support=np.ones((1,100,100),bool))
        row = dict(id='scene/frame',dataset='kitti',scene_id='scene',split='train',grid=dict(FRONT_GRID),
            views=[dict(image=str(image),camera=camera_dict([[10,0,8],[0,10,6],[0,0,1]],(16,12)))],
            target=str(target),target_sha256=sha256(target))
        manifest=root/'manifest.jsonl'; manifest.write_text(json.dumps(row)+'\n')
        (root/'complete.json').write_text(json.dumps({'manifest_sha256':sha256(manifest)}))
        return root,manifest,row

    def test_real_image_decode_calibration_and_six_layer_integrity(self):
        from bev_osm.data_audit import audit_prepared
        with tempfile.TemporaryDirectory() as directory:
            root,manifest,row=self.prepare(directory)
            result=audit_prepared(manifest)
            self.assertEqual(result['counts'],{'train':1})
            self.assertEqual(result['verified_target_hashes'],1)
            self.assertEqual(result['checked_camera_images'],1)
            Image.new('RGB',(15,12)).save(root/'rgb.png')
            with self.assertRaisesRegex(ValueError,'dimensions'):
                audit_prepared(manifest)

    def test_mutated_target_and_manifest_are_not_silently_accepted(self):
        from bev_osm.data_audit import audit_prepared
        with tempfile.TemporaryDirectory() as directory:
            root,manifest,row=self.prepare(directory)
            with (root/'target.npz').open('ab') as stream:stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'Target bytes changed'):
                audit_prepared(manifest)
            manifest.write_text(json.dumps(dict(row,split='test'))+'\n')
            with self.assertRaisesRegex(ValueError,'Manifest changed'):
                audit_prepared(manifest)

    def test_reflected_extrinsic_is_rejected(self):
        from bev_osm.data_audit import validate_visual_record
        with tempfile.TemporaryDirectory() as directory:
            root,manifest,row=self.prepare(directory)
            row['views'][0]['T_ego_camera']=np.diag([-1.,1.,1.,1.]).tolist()
            with self.assertRaisesRegex(ValueError,'proper orthonormal'):
                validate_visual_record(row)

    def test_identity_placeholder_and_inconsistent_tilt_are_rejected(self):
        from bev_osm.data_audit import validate_visual_record
        with tempfile.TemporaryDirectory() as directory:
            root,manifest,row=self.prepare(directory)
            view=row['views'][0]
            view['T_ego_camera']=np.eye(4).tolist()
            with self.assertRaisesRegex(ValueError,'vertical camera'):
                validate_visual_record(row)
            view['T_ego_camera']=[[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]]
            view['roll_pitch_degrees']=[120,120]
            with self.assertRaisesRegex(ValueError,'roll/pitch disagrees'):
                validate_visual_record(row)

    def test_nonfinite_star_labels_are_rejected(self):
        from bev_osm.data_audit import audit_prepared
        with tempfile.TemporaryDirectory() as directory:
            root,manifest,row=self.prepare(directory)
            (root/'complete.json').unlink()
            row['stars']=[dict(center_rc=[float('nan'),2])]
            manifest.write_text(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'Nonfinite star'):
                audit_prepared(manifest)

    def test_mixed_datasets_across_splits_are_rejected(self):
        from bev_osm.data_audit import audit_prepared
        with tempfile.TemporaryDirectory() as directory:
            root,manifest,row=self.prepare(directory)
            (root/'complete.json').unlink()
            second=dict(row,dataset='boreas',id='other/frame',scene_id='other',split='test')
            manifest.write_text(json.dumps(row)+'\n'+json.dumps(second)+'\n')
            with self.assertRaisesRegex(ValueError,'one dataset'):
                audit_prepared(manifest)

    def test_structure_metadata_hash_is_checked(self):
        from bev_osm.data_audit import audit_prepared
        from bev_osm.manifest import sha256
        with tempfile.TemporaryDirectory() as directory:
            root,manifest,row=self.prepare(directory)
            (root/'complete.json').unlink()
            metadata=root/'metadata.json'; metadata.write_text('{"stars": []}')
            row.update(stars=str(metadata),structure_metadata_sha256=sha256(metadata))
            manifest.write_text(json.dumps(row)+'\n')
            self.assertEqual(audit_prepared(manifest)['verified_structure_metadata_hashes'],1)
            metadata.write_text('{"stars": [], "changed": true}')
            with self.assertRaisesRegex(ValueError,'Structure metadata bytes changed'):
                audit_prepared(manifest)


if __name__ == '__main__':
    unittest.main()
