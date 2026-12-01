"""Projection diagnostics must not fabricate heights or model features."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from bev_osm.inspection import (intrinsic,direction_rays,project_camera,ground_projection,
    ground_roundtrip,direction_roundtrip,sample_ipm,feature_pca,inspect_dataset,DARK)
from bev_osm.datasets.geometry import FRONT_GRID,SURROUND_GRID,camera_dict


def view():
    return dict(image='unused',camera=camera_dict([[100,0,200],[0,100,120],[0,0,1]],(400,240)),
        roll_pitch_degrees=[0.,0.],T_ego_camera=[[0,0,1,0],[-1,0,0,0],[0,-1,0,1.5],[0,0,0,1]])


class ProjectionDiagnostics(unittest.TestCase):
    def test_colmap_half_pixel_is_removed_once(self):
        np.testing.assert_array_equal(intrinsic(view()),[[100,0,200],[0,100,120],[0,0,1]])

    def test_positive_bearing_is_right_and_down_angle_is_down(self):
        rays=direction_rays(view(),[-20,0,20],[10,10,10]);uv,valid=project_camera(rays,view())
        self.assertTrue(valid.all());self.assertTrue(np.all(np.diff(uv[:,0])>0))
        self.assertTrue(np.all(uv[:,1]>120));self.assertAlmostEqual(uv[1,0],200)
        self.assertLess(direction_roundtrip(view())['max_reprojection_error_px'],1e-10)

    def test_front_ground_ipm_never_infers_height_from_static_lever_arm(self):
        with self.assertRaisesRegex(ValueError,'explicit positive camera_height'):
            ground_projection(view(),FRONT_GRID)
        uv,valid,_=ground_projection(view(),FRONT_GRID,camera_height_m=2)
        np.testing.assert_allclose(uv[80,50],[200,140],atol=1e-12)
        self.assertTrue(valid[80,50]);self.assertLess(uv[80,40,0],uv[80,60,0])
        check=ground_roundtrip(view(),FRONT_GRID,uv,valid,2,None)
        self.assertLess(check['max_ground_roundtrip_error_m'],1e-10)

    def test_surround_uses_explicit_ground_and_camera_translation(self):
        with self.assertRaisesRegex(ValueError,'explicit ground_z_ego'):
            ground_projection(view(),SURROUND_GRID)
        uv,valid,_=ground_projection(view(),SURROUND_GRID,ground_z_ego=0)
        np.testing.assert_allclose(uv[80,100],[200,135],atol=1e-12)
        self.assertTrue(valid[80,100]);self.assertFalse(valid[120,100])
        self.assertLess(ground_roundtrip(view(),SURROUND_GRID,uv,valid,None,0)['max_ground_roundtrip_error_m'],1e-10)
        with self.assertRaisesRegex(ValueError,'below each camera'):
            ground_projection(view(),SURROUND_GRID,ground_z_ego=2)

    def test_resampling_preserves_pixel_coordinates_and_marks_invalid(self):
        y,x=np.indices((5,6));rgb=np.stack([x*10,y*10,np.zeros_like(x)],-1).astype(np.uint8)
        uv=np.array([[[2.,3.],[4.,1.]]]);valid=np.array([[True,False]])
        out=sample_ipm(rgb,uv,valid)
        np.testing.assert_array_equal(out[0,0],[20,30,0]);np.testing.assert_array_equal(out[0,1],DARK)

    def test_pca_masks_only_support_and_handles_constant_features(self):
        features=np.zeros((128,4,4));support=np.zeros((4,4),bool);support[1:3,1:3]=1
        out=feature_pca(features,support)
        self.assertEqual(out.dtype,np.uint8);np.testing.assert_array_equal(out[~support],np.broadcast_to(DARK,(12,3)))


class InspectionArtifact(unittest.TestCase):
    def fixture(self,directory):
        root=Path(directory);im=root/'rgb.png';Image.new('RGB',(400,240),(60,90,120)).save(im)
        v=view();v['image']=str(im)
        target=np.zeros((6,100,100),bool)
        for k in range(6):target[k,10*k:10*k+8,30:50]=1
        np.savez(root/'target.npz',target=target,support=np.ones((1,100,100),bool))
        row=dict(id='test/frame',dataset='kitti',scene_id='scene',split='train',grid=FRONT_GRID,views=[v],target='target.npz')
        manifest=root/'manifest.jsonl';manifest.write_text(json.dumps(row)+'\n');return manifest

    def test_actual_labels_and_images_without_model_or_assumed_ipm(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=self.fixture(root);out=root/'inspection'
            with patch('bev_osm.vision.MIAVision',side_effect=AssertionError('Default inspect must not load model weights')):
                page=inspect_dataset(manifest,out,limit=1)
            self.assertTrue(page.is_file());self.assertTrue((out/'000/main.png').is_file())
            self.assertFalse((out/'000/assumed-ground-ipm.png').exists())
            data=json.loads((out/'inspection.json').read_text());row=data['records'][0]
            self.assertEqual(row['six_layer_pixels'],[160]*6)
            self.assertNotIn('actual_mia',row);self.assertNotIn('ground_ipm',row)
            self.assertTrue((out/'000/angular-check.png').is_file())
            self.assertIn('没有提供可靠的相机离地高度',page.read_text())

    def test_explicit_height_produces_labeled_ipm(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=self.fixture(root);out=root/'inspection'
            inspect_dataset(manifest,out,limit=1,camera_height_m=1.65)
            self.assertTrue((out/'000/assumed-ground-ipm.png').is_file())
            data=json.loads((out/'inspection.json').read_text());check=data['records'][0]['ground_ipm'][0]
            self.assertIn('ASSUMED flat ground',check['assumption'])
            self.assertLess(check['max_ground_roundtrip_error_m'],1e-10)

    def test_unrelated_output_and_wrong_height_protocol_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);manifest=self.fixture(root);out=root/'occupied';out.mkdir();(out/'keep.txt').write_text('user file')
            with self.assertRaises(FileExistsError):inspect_dataset(manifest,out,limit=1)
            self.assertEqual((out/'keep.txt').read_text(),'user file')
            with self.assertRaisesRegex(ValueError,'not ground_z_ego'):inspect_dataset(manifest,root/'wrong',ground_z_ego=0)
            with self.assertRaisesRegex(ValueError,'positive integer'):inspect_dataset(manifest,root/'wrong',limit=0)


if __name__=='__main__':unittest.main()
