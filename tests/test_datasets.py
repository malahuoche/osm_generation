"""Independent geometry, split, and raw-format tests; no point cloud is needed."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import warnings
import numpy as np
from pyproj import Geod, Transformer
from PIL import Image
from scipy.spatial.transform import Rotation
from bev_osm.datasets.geometry import (FRONT_GRID, SURROUND_GRID, camera_dict,
    corrected_nuscenes_georef, grid_xy, latlon_to_xy, projection_support,
    quaternion_transform, xy_to_latlon, NUSCENES_ORIGINS, nuscenes_spherical_transform)
from bev_osm.datasets.preprocess import read_splits, validate_osm
from bev_osm.datasets.structure import partition, source_stars, tangent_bins, vertex_heatmaps


class DatasetGeometry(unittest.TestCase):
    def setUp(self):
        self.geo = dict(kind="enu", latitude=49., longitude=8., altitude=100.,
            origin_enu=[1., 2., 0.], basis_right_forward_enu=[[1., 0.], [0., 1.], [0., 0.]])

    def test_grid_is_exact_mia_points(self):
        points = grid_xy(FRONT_GRID)
        np.testing.assert_array_equal(points[0, 0], [-25, 50])
        np.testing.assert_array_equal(points[-1, -1], [24.5, .5])
        np.testing.assert_array_equal(grid_xy(SURROUND_GRID)[100, 100], [0, 0])

    def test_metric_geographic_roundtrip_and_heading(self):
        xy = np.array([[0., 0.], [10., 0.], [0., 10.]])
        ll = xy_to_latlon(xy, self.geo)
        np.testing.assert_allclose(latlon_to_xy(ll, self.geo), xy, atol=1e-6)
        self.assertGreater(ll[1, 1], ll[0, 1])
        self.assertGreater(ll[2, 0], ll[0, 0])

    def test_nuscenes_quaternion_and_corrected_georef(self):
        t = quaternion_transform([np.sqrt(.5), 0, 0, np.sqrt(.5)], [2, 3, 4])
        np.testing.assert_allclose(t @ [1, 0, 0, 1], [2, 4, 4, 1], atol=1e-12)
        affine = corrected_nuscenes_georef(dict(map_to_epsg3857=[[1.35, 0, -7910000], [0, 1.35, 5210000]]))
        geo = dict(kind="nuscenes_mercator", origin_map=[50, 100],
            basis_right_forward_map=[[0., 1.], [-1., 0.]], map_to_mercator=affine)
        xy = np.array([[0., 0.], [25., 50.], [-25., -50.]])
        np.testing.assert_allclose(latlon_to_xy(xy_to_latlon(xy, geo), geo), xy, atol=1e-6)
        bad = dict(map_to_epsg3857=[[0, 0, 0], [0, 0, 0]])
        with self.assertRaises(ValueError):
            corrected_nuscenes_georef(bad)

    def test_nuscenes_official_sphere_all_quadrants_and_metric_spacing(self):
        for location, (lat, lon) in NUSCENES_ORIGINS.items():
            transform = nuscenes_spherical_transform(location)
            # Independent forward-geodesic formula, matching official
            # get_coordinate/derive_latlon but correcting atan2's quadrants.
            for x, y in [(0, 0), (100, 0), (-100, 0), (0, -100), (600, 1600)]:
                phi, lam = np.deg2rad([lat, lon])
                bearing, distance = np.arctan2(x, y), np.hypot(x, y)/6378137.
                p = np.arcsin(np.sin(phi)*np.cos(distance)+np.cos(phi)*np.sin(distance)*np.cos(bearing))
                l = lam+np.arctan2(np.sin(bearing)*np.sin(distance)*np.cos(phi),np.cos(distance)-np.sin(phi)*np.sin(p))
                np.testing.assert_allclose(transform.transform(x, y), np.rad2deg([l, p]), atol=1e-10)
            lon0, lat0 = transform.transform(600, 1600)
            lon1, lat1 = transform.transform(600.5, 1600)
            _, _, dx = Geod(ellps="WGS84").inv(lon0, lat0, lon1, lat1)
            lon1, lat1 = transform.transform(600, 1600.5)
            _, _, dy = Geod(ellps="WGS84").inv(lon0, lat0, lon1, lat1)
            self.assertLess(abs(dx-.5), .005)
            self.assertLess(abs(dy-.5), .005)

    def test_nuscenes_published_boston_example(self):
        # Official issue960 supplies the origin, an earlier UTM-converted
        # lat/lon and the corrected derive_latlon output. Recover the raw XY
        # by inverting that documented UTM operation (not by inverting our
        # spherical result), then check the independently published answer.
        utm = Transformer.from_crs(4326, 32619, always_xy=True)
        origin = np.asarray(utm.transform(-71.05785369873047, 42.336849169438615))
        earlier = np.asarray(utm.transform(-71.05105567530991, 42.35180763288225))
        lon, lat = nuscenes_spherical_transform("boston-seaport").transform(*(earlier-origin))
        np.testing.assert_allclose([lat, lon], [42.351648599736414, -71.05055898203881], atol=1e-10)

    def test_static_support_and_half_pixel_conversion(self):
        k = np.array([[100., 0, 50], [0, 100, 25], [0, 0, 1]])
        camera = camera_dict(k, [100, 50])
        self.assertEqual(camera["params"][2], 50.5)
        support = projection_support([dict(camera=camera)], FRONT_GRID)[0]
        self.assertTrue(support[60, 50])
        self.assertFalse(support[99, 0])

    def test_split_rejects_same_sequence_train_val(self):
        with self.assertRaises(ValueError):
            read_splits({"train": ["scene-1"], "val": ["scene-1"]}, "kitti", "")

    def test_osm_rejects_missing_way_members(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.osm"
            path.write_text('<osm><node id="1" lat="49" lon="8"/><way id="2"><nd ref="9"/></way></osm>')
            with self.assertRaises(ValueError):
                validate_osm(path)

    def test_ambiguous_instances_never_get_a_fabricated_id(self):
        a = np.array([[1, 1], [0, 0]], bool)
        b = np.array([[0, 1], [1, 0]], bool)
        labels, valid, count = partition([a, b], a | b, np.ones_like(a))
        self.assertEqual(labels[0, 1], -1)
        self.assertFalse(valid[0, 1])
        self.assertEqual(labels[1, 1], 0)
        self.assertEqual(count[0, 1], 2)

    def test_tangent_36_bins_opposite_and_conflicts(self):
        locations = np.array([[[0., -2.], [0., 2.]]])
        bins, ambiguous = tangent_bins(np.array([[0., 5.], [0., -5.]]), locations, 0)
        np.testing.assert_array_equal(bins, [[1, 1]])
        self.assertFalse(ambiguous.any())
        self.assertEqual(int((bins[0, 0]-1+18) % 36+1), 19)

    def test_contour_vertices_do_not_use_fov_boundary(self):
        target = np.zeros((6, 30, 30), bool)
        target[0, 5:25, 5:25] = True
        support = np.ones((1, 30, 30), bool)
        support[:, :, :15] = False
        heat, valid, counts = vertex_heatmaps(target, support, sigma=1)
        self.assertEqual(counts[0], 4)
        self.assertLess(float(heat[0, 15, 15]), 1e-6)
        self.assertFalse(valid[0, 15, 10])

    def test_stars_require_real_shared_source_nodes(self):
        positions = np.array([[0, 20], [0, 30], [0, 10], [-10, 20], [10, 20]])
        ll = xy_to_latlon(positions, self.geo)
        nodes = [SimpleNamespace(id_=i, coordinates=p) for i, p in enumerate(ll)]
        roads = [SimpleNamespace(nodes=[nodes[0], node]) for node in nodes[1:]]
        stars, audit = source_stars(roads, self.geo, FRONT_GRID, np.ones((100, 100), bool))
        self.assertEqual(len(stars), 1)
        self.assertEqual(sum(stars[0]["branch_presence"]), 4)
        np.testing.assert_allclose(stars[0]["center_rc"], [60, 50], atol=1e-6)
        self.assertLessEqual(np.linalg.norm(stars[0]["vector_m"], axis=1).max(), 4.000001)


class NuScenesRawFixture(unittest.TestCase):
    def test_six_camera_schema_static_input_and_gt_pose_separation(self):
        from bev_osm.datasets import nuscenes
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tables = {name: [] for name in ["sample", "sample_data", "scene", "log", "sensor", "calibrated_sensor", "ego_pose"]}
            tables["sample"] = [dict(token="sample", scene_token="scene", timestamp=1000000)]
            tables["scene"] = [dict(token="scene", name="scene-0001", log_token="log")]
            tables["log"] = [dict(token="log", location="boston-seaport")]
            for i, channel in enumerate(nuscenes.CHANNELS):
                heading = -i * np.pi / 3
                forward = np.array([np.cos(heading), np.sin(heading), 0])
                right = np.array([np.sin(heading), -np.cos(heading), 0])
                r = np.column_stack([right, [0, 0, -1], forward])
                quat = Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]].tolist()
                tables["sensor"].append(dict(token=f"sensor{i}", modality="camera", channel=channel))
                tables["calibrated_sensor"].append(dict(token=f"calib{i}", sensor_token=f"sensor{i}",
                    rotation=quat, translation=[1, 0, 1.5], camera_intrinsic=[[3, 0, 2], [0, 3, 1.5], [0, 0, 1]]))
                tables["ego_pose"].append(dict(token=f"pose{i}", rotation=[1, 0, 0, 0], translation=[100+i, 200, 0], timestamp=1000000+i*1000))
                filename = f"samples/{channel}/image.jpg"
                (root / filename).parent.mkdir(parents=True)
                Image.new("RGB", (4, 3)).save(root / filename)
                tables["sample_data"].append(dict(token=f"data{i}", sample_token="sample", calibrated_sensor_token=f"calib{i}",
                    ego_pose_token=f"pose{i}", filename=filename, width=4, height=3, timestamp=1000000+i*1000, is_key_frame=True))
            metadata = root / "v1.0-mini"; metadata.mkdir()
            for name, rows in tables.items():
                (metadata / f"{name}.json").write_text(json.dumps(rows))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rows = nuscenes.index(root, {"scene-0001": dict(split="train", region="")})
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]["views"]), 6)
            self.assertEqual(rows[0]["grid"]["frame"], "ego")
            self.assertEqual(rows[0]["_audit"]["max_camera_time_skew_us"], 5000)
            self.assertEqual(rows[0]["_geo"]["origin_map"], [100, 200])
            for view in rows[0]["views"]:
                self.assertNotIn("ego_pose", view)
                np.testing.assert_allclose(np.array(view["T_ego_camera"])[:3, 3], [1, 0, 1.5])
                np.testing.assert_allclose(view["roll_pitch_degrees"], [0, 0], atol=1e-10)
            # Wrong quaternion convention or geographic coordinates in input
            # would violate these checks without needing a LiDAR file.


if __name__ == "__main__":
    unittest.main()
