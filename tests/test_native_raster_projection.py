"""Native MIA renderer versus independently geodesically placed OSM landmarks.

These are calibration fixtures, not generated-dataset performance results.
Source polygon coordinates use WGS84 direct geodesics; expected pixel locations
are specified in metres independently of the renderer's Mercator/rotation path.
"""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from pyproj import Geod
from scipy.ndimage import label, center_of_mass
from bev_osm.datasets.geometry import FRONT_GRID, SURROUND_GRID, grid_xy, xy_to_latlon

ROOT = Path(__file__).resolve().parents[1]
MIA = Path(os.environ.get('MIA_REPO', ROOT/'third_party/MapItAnywhere'))
MACHINE = Path(os.environ.get('MAP_MACHINE_REPO', ROOT/'third_party/map-machine'))
READY = ((MIA/'mia/bev/get_bev.py').is_file() and (MACHINE/'map_machine').is_dir()
         and importlib.util.find_spec('cairo') is not None)


@unittest.skipUnless(READY, 'Pinned MIA/MapMachine and Cairo bindings required for native raster integration')
class NativeRasterProjection(unittest.TestCase):
    def check_landmarks(self, latitude, longitude, heading, grid, centres):
        from bev_osm import native_renderer
        theta = np.deg2rad(heading)
        basis = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)], [0., 0.]])
        geo = dict(kind='enu', latitude=latitude, longitude=longitude, altitude=0.,
                   origin_enu=[0.,0.,0.], basis_right_forward_enu=basis.tolist())
        geod = Geod(ellps='WGS84')
        def geographic(x, y):
            east, north = basis[:2] @ [x,y]
            lon, lat, _ = geod.fwd(longitude, latitude, np.rad2deg(np.arctan2(east,north)), np.hypot(east,north))
            return lat, lon
        xml = ET.Element('osm', version='0.6', generator='independent_projection_fixture')
        next_node = 1
        for instance, (cx, cy) in enumerate(centres):
            refs=[]
            for dx,dy in [(-3,-3),(3,-3),(3,3),(-3,3)]:
                lat,lon=geographic(cx+dx,cy+dy)
                ET.SubElement(xml,'node',id=str(next_node),lat=str(lat),lon=str(lon))
                refs.append(next_node);next_node+=1
            way=ET.SubElement(xml,'way',id=str(100+instance))
            for ref in refs+[refs[0]]:ET.SubElement(way,'nd',ref=str(ref))
            ET.SubElement(way,'tag',k='building',v='yes')
        perimeter=np.array([geographic(x,y) for x,y in [(-110,-110),(-110,110),(110,-110),(110,110)]])
        bbox=[perimeter[:,1].min(),perimeter[:,0].min(),perimeter[:,1].max(),perimeter[:,0].max()]
        result=native_renderer.render_at_points(ET.tostring(xml),bbox,heading,xy_to_latlon(grid_xy(grid),geo),mpp=.5)
        mask=result['layers'][4].astype(bool)
        components,count=label(mask)
        self.assertEqual(count,len(centres),'Buildings must remain separate in the true metre grid')
        measured=np.array(center_of_mass(mask,components,range(1,count+1)))
        for x,y in centres:
            expected=np.array([grid['origin_row']-y/.5,grid['origin_col']+x/.5])
            distances=np.linalg.norm(measured-expected,axis=1)
            self.assertLessEqual(float(distances.min()),1.,'Native geographic raster misses independently placed landmark by >0.5m')
            r,c=np.round(expected).astype(int)
            self.assertTrue(mask[r,c])
        # 6x6m squares should preserve area up to one-cell antialias/perimeter
        # sampling; a missing latitude scale would alter area substantially.
        for size in np.bincount(components.ravel())[1:]:
            self.assertGreaterEqual(size, 121)
            self.assertLessEqual(size, 196)

    def test_front_cardinal_diagonal_headings_and_three_latitudes(self):
        for latitude,longitude,heading in [(49.,8.,0.),(43.78,-79.47,90.),(1.29,103.78,237.)]:
            with self.subTest(latitude=latitude, heading=heading):
                self.check_landmarks(latitude,longitude,heading,FRONT_GRID,[(-12,22),(9,37)])

    def test_surround_front_back_left_right_metric_landmarks(self):
        self.check_landmarks(42.34,-71.05,127.,SURROUND_GRID,[(-23,31),(22,24),(-18,-27),(26,-22)])


if __name__ == '__main__':
    unittest.main()
