"""One-command workflow boundaries using tiny local images and controlled OSM.

Renderer replacement here tests orchestration; real renderer checks are separate.
"""
from copy import deepcopy
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from bev_osm.datasets.geometry import FRONT_GRID, camera_dict, native_bbox, digest
from bev_osm.datasets.preprocess import preprocess
from bev_osm.data_audit import audit_prepared  # Load torch before scoped sys.modules fixtures.

MODULE = 'bev_osm.datasets.preprocess'
SCENE = '2011_09_26_drive_0005_sync'


class PreparationWorkflow(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.enterContext = self.stack.enter_context
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        image = self.root/SCENE[:10]/SCENE/'image_02/data/0000000000.png'
        image.parent.mkdir(parents=True); Image.new('RGB',(32,24)).save(image)
        self.row = dict(id=SCENE+'/0000000000',dataset='kitti',scene_id=SCENE,region=SCENE,split='train',
            grid=dict(FRONT_GRID),views=[dict(image=str(image),camera=camera_dict([[30,0,16],[0,30,12],[0,0,1]],(32,24)))],
            _geo=dict(kind='enu',latitude=49.,longitude=8.,altitude=0.,origin_enu=[0.,0.,0.],
                basis_right_forward_enu=[[1.,0.],[0.,1.],[0.,0.]]),_heading=0.,_audit=dict(image_sha256=digest(image)))
        self.out=self.root/'prepared'
        self.index=self.enterContext(patch('bev_osm.datasets.kitti.index',side_effect=lambda *a,**k:[deepcopy(self.row)]))
        self.render=self.enterContext(patch.object(SimpleNamespace(), 'render', create=True))
        self.render.return_value={'layers':np.zeros((8,100,100),bool),'metadata':{}}
        native=SimpleNamespace(render_at_points=self.render)
        self.enterContext(patch.dict('sys.modules',{'bev_osm.native_renderer':native}))
        self.enterContext(patch.object(importlib.import_module('bev_osm'),'native_renderer',native,create=True))
        self.extract=self.enterContext(patch('bev_osm.datasets.structure.extract',return_value=({},dict(stars=[],audit={}))))
        self.fetch=self.enterContext(patch(MODULE+'.download_region_osm',side_effect=self.download))

    def download(self, boxes, path, **kwargs):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('<osm version="0.6"><node id="1" lat="49" lon="8"/></osm>')
        path.with_suffix('.source.json').write_text(json.dumps(dict(sha256=digest(path),coverage_boxes=boxes)))
        return path

    def run_prepare(self, **kwargs):
        return preprocess('kitti',self.root,self.out,{'train':[SCENE]},**kwargs)

    def test_automatic_osm_and_same_request_offline_noop(self):
        manifest=self.run_prepare()
        self.assertTrue((self.out/'validation.json').is_file())
        self.assertEqual(self.fetch.call_count,1)
        self.run_prepare(offline=True)
        self.assertEqual(self.fetch.call_count,1)
        self.assertEqual(self.render.call_count,1)
        row=json.loads(manifest.read_text())
        self.assertIn('structure_metadata_sha256',row)
        validation=json.loads((self.out/'validation.json').read_text())
        self.assertEqual(validation['verified_osm_source_hashes'],1)

    def test_changed_raw_input_does_not_reuse_previous_outputs(self):
        self.run_prepare()
        self.row['_audit']['image_sha256']='changed'
        with self.assertRaisesRegex(FileExistsError,'another request'):
            self.run_prepare()

    def test_interrupted_identical_request_can_restart(self):
        good=self.render.return_value
        self.render.side_effect=[RuntimeError('interrupted'),good]
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            self.run_prepare()
        self.assertFalse((self.out/'complete.json').exists())
        self.run_prepare()
        self.assertTrue((self.out/'complete.json').exists())

    def test_existing_unrelated_output_is_never_overwritten(self):
        self.out.mkdir();(self.out/'keep.txt').write_text('user file')
        with self.assertRaisesRegex(FileExistsError,'another request'):
            self.run_prepare()
        self.assertEqual((self.out/'keep.txt').read_text(),'user file')
        self.fetch.assert_not_called()

    def test_render_margin_must_fit_not_only_target_grid(self):
        def narrow(boxes,path,**kwargs):
            return self.download([native_bbox(self.row['_geo'],self.row['grid'],margin=0)],path,**kwargs)
        self.fetch.side_effect=narrow
        with self.assertRaisesRegex(ValueError,'rendering extent'):
            self.run_prepare()
        self.render.assert_not_called()
        self.assertFalse((self.out/'complete.json').exists())

    def test_modified_osm_is_rejected_on_repeat(self):
        self.run_prepare()
        with (self.out/'osm/000.osm').open('a') as stream:stream.write(' ')
        with self.assertRaisesRegex(ValueError,'OSM snapshot changed'):
            self.run_prepare()

    def test_failed_final_audit_does_not_publish_completion(self):
        self.extract.return_value=({},dict(stars=[{'center_rc':[float('nan'),2]}],audit={}))
        with self.assertRaisesRegex(ValueError,'Nonfinite star'):
            self.run_prepare()
        self.assertFalse((self.out/'complete.json').exists())

    def test_region_to_osm_assignment_is_part_of_request_identity(self):
        from bev_osm.datasets.preprocess import _request_record
        a=self.root/'a.osm'; b=self.root/'b.osm'
        a.write_text('same'); b.write_text('same')
        first=_request_record('kitti',self.root,{},[self.row],{'region_a':a,'region_b':b},{})
        second=_request_record('kitti',self.root,{},[self.row],{'region_b':a,'region_a':b},{})
        self.assertNotEqual(first['sha256'],second['sha256'])


if __name__ == '__main__':
    unittest.main()
