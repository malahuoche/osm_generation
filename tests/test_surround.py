"""Metric landmark, learned fusion and training contracts (not accuracy tests)."""
import math
import unittest
import torch
from bev_osm.surround import DinoSurround, CHANNELS, ordered_views, warp_metric, max_fuse, coarse_grid
from bev_osm.engine import validate_frontend_data
from test_vision_star import EGO, camera_extrinsic
from types import SimpleNamespace


class SurroundTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_metric_coordinate_field_rotation_and_translation(self):
        # Feature channels store exact local right and forward metres. Bilinear
        # interpolation of this affine field has an analytic world-space answer.
        rr, cc = torch.meshgrid(torch.arange(40.), torch.arange(40.), indexing='ij')
        field = torch.stack((-80+(cc+.5)*4, 80-(rr+.5)*85/40))[None]
        for angle in (0., math.pi/2, -math.pi/3):
            t = camera_extrinsic(angle, x=2., y=3.)
            out, mask = warp_metric(field, EGO, t)
            row, col = 70, 90  # world right=-5, forward=15
            # Independent coordinate derivation in ego X-forward/Y-left.
            dx, dy = 15-2, 5-3
            expected = torch.tensor([dx*math.sin(angle)-dy*math.cos(angle),
                                     dx*math.cos(angle)+dy*math.sin(angle)])
            self.assertTrue(mask[0,0,row,col])
            torch.testing.assert_close(out[0,:,row,col], expected, atol=2e-5, rtol=1e-5)

    def test_upsampling_preserves_metric_endpoints_and_interior(self):
        coarse=coarse_grid(EGO)
        rr,cc=torch.meshgrid(torch.arange(100.),torch.arange(100.),indexing='ij')
        field=torch.stack(((cc-coarse['origin_col'])*coarse['resolution'],
                           (coarse['origin_row']-rr)*coarse['resolution']))[None]
        fine=torch.nn.functional.interpolate(field,(200,200),mode='bilinear',align_corners=True)
        rr,cc=torch.meshgrid(torch.arange(200.),torch.arange(200.),indexing='ij')
        expected=torch.stack(((cc-100)*.5,(100-rr)*.5))[None]
        torch.testing.assert_close(fine,expected,rtol=0,atol=2e-5)

    def test_fusion_max_not_average_and_empty_cells(self):
        values = [torch.full((1,2,2,2),-4.), torch.full((1,2,2,2),-2.)]
        masks = [torch.ones(1,1,2,2,dtype=torch.bool) for _ in values]
        masks[1][...,0,0]=False
        masks[0][...,1,1]=False; masks[1][...,1,1]=False
        result, support = max_fuse(values,masks)
        self.assertEqual(result[0,0,0,0],-4.)
        self.assertEqual(result[0,0,0,1],-2.)
        self.assertEqual(result[0,0,1,1],0.)
        self.assertFalse(support[0,0,1,1])

    def test_six_mlps_gradients_full_domain_and_state(self):
        torch.manual_seed(9)
        net=DinoSurround(feature_size=(4,4))
        inputs=[torch.randn(1,8,4,4) for _ in CHANNELS]
        ts=[camera_extrinsic(i*math.pi/3) for i in range(6)]
        out,mask=net(inputs,ts,EGO)
        self.assertEqual(out.shape,(1,8,200,200))
        self.assertTrue(mask.bool().all())
        out.square().mean().backward()
        for mlp in net.views:
            self.assertEqual(sum(isinstance(m,torch.nn.Linear) for m in mlp),2)
            for p in mlp.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(p.grad.abs().sum()),0.)
        other=DinoSurround(feature_size=(4,4))
        other.load_state_dict(net.state_dict(),strict=True)
        torch.testing.assert_close(other(inputs,ts,EGO)[0],out)

    def test_camera_order_and_missing_channel(self):
        views=[{'channel':c} for c in reversed(CHANNELS)]
        self.assertEqual([v['channel'] for v in ordered_views(views)],list(CHANNELS))
        with self.assertRaises(ValueError):ordered_views(views[:-1]+[views[0]])

    def test_old_labels_rejected_without_affecting_image_only(self):
        cfg={'vision':{'surround':'hdmapnet_dino'}}
        ds=SimpleNamespace(labels=True,rows=[{}])
        with self.assertRaisesRegex(ValueError,'rerun preprocess'):validate_frontend_data(cfg,ds)
        ds.labels=False;validate_frontend_data(cfg,ds)
        ds.labels=True;ds.rows=[{'support_policy':'full_ego_roi'}];validate_frontend_data(cfg,ds)

    def test_nuscenes_default_only(self):
        from bev_osm.config import load_config
        for method in ('mia','star','diffmap','ldpoly'):
            self.assertEqual(load_config(method,'nuscenes')['vision']['surround'],'hdmapnet_dino')
            self.assertNotIn('surround',load_config(method,'kitti')['vision'])
            self.assertNotIn('surround',load_config(method,'boreas')['vision'])
