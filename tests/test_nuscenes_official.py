"""nuScenes schema safeguards and independent comparisons with the official SDK.

Real-data tests run when NUSCENES_TEST_ROOT is set, or the locally downloaded
official camera-only mini sample exists. They explicitly skip otherwise.
No point clouds are opened. Native map generation is checked separately.
"""

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
import warnings
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from bev_osm.datasets.nuscenes import CHANNELS, index, load_tables, official_assignments
from bev_osm.datasets.geometry import FRONT_GRID, SURROUND_GRID, grid_xy, xy_to_latlon


def write_fixture(root):
    names = ["sample", "sample_data", "scene", "log", "sensor", "calibrated_sensor", "ego_pose"]
    tables = {name: [] for name in names}
    tables["sample"] = [dict(token="sample", scene_token="scene", timestamp=1000000)]
    tables["scene"] = [dict(token="scene", name="scene-0001", log_token="log")]
    tables["log"] = [dict(token="log", location="boston-seaport")]
    for i, channel in enumerate(CHANNELS):
        angle = -i * np.pi / 3
        f = np.array([np.cos(angle), np.sin(angle), 0])
        right = np.array([np.sin(angle), -np.cos(angle), 0])
        rotation = np.column_stack([right, [0, 0, -1], f]) @ Rotation.from_euler("ZX", [1.2, -2.4], degrees=True).as_matrix()
        q = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]].tolist()
        timestamp = 1000000 + i * 1000
        tables["sensor"].append(dict(token=f"sensor{i}", modality="camera", channel=channel))
        tables["calibrated_sensor"].append(dict(token=f"calib{i}", sensor_token=f"sensor{i}",
            rotation=q, translation=[1., .2, 1.5], camera_intrinsic=[[8, 0, 4], [0, 8, 3], [0, 0, 1]]))
        tables["ego_pose"].append(dict(token=f"pose{i}", rotation=[1, 0, 0, 0], translation=[100+i*.01, 200, 0], timestamp=timestamp))
        filename = f"samples/{channel}/image.jpg"
        (root/filename).parent.mkdir(parents=True)
        Image.new("RGB", (8, 6)).save(root/filename)
        tables["sample_data"].append(dict(token=f"data{i}", sample_token="sample", calibrated_sensor_token=f"calib{i}",
            ego_pose_token=f"pose{i}", filename=filename, width=8, height=6, timestamp=timestamp, is_key_frame=True))
    directory = root/"v1.0-mini"; directory.mkdir()
    for name, values in tables.items():
        (directory/f"{name}.json").write_text(json.dumps(values))
    return tables


class NuScenesSchema(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tables = write_fixture(self.root)
        self.assignment = {"scene-0001": dict(split="train", region="boston-seaport")}

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name):
        (self.root/"v1.0-mini"/f"{name}.json").write_text(json.dumps(self.tables[name]))

    def get_rows(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return index(self.root, self.assignment)

    def test_duplicate_json_token_is_rejected(self):
        self.tables["sensor"].append(copy.deepcopy(self.tables["sensor"][0])); self.write("sensor")
        with self.assertRaisesRegex(ValueError, "duplicate token"):
            load_tables(self.root, "v1.0-mini")

    def test_dangling_calibration_link_is_rejected(self):
        self.tables["sample_data"][0]["calibrated_sensor_token"] = "missing"; self.write("sample_data")
        with self.assertRaisesRegex(ValueError, "missing calibrated_sensor_token"):
            self.get_rows()

    def test_pose_timestamp_must_match_camera_exposure(self):
        self.tables["ego_pose"][0]["timestamp"] += 1; self.write("ego_pose")
        with self.assertRaisesRegex(ValueError, "timestamp mismatch"):
            self.get_rows()

    def test_large_sample_to_camera_time_error_is_rejected(self):
        self.tables["sample"][0]["timestamp"] += 1000000; self.write("sample")
        with self.assertRaisesRegex(ValueError, "too far from sample"):
            self.get_rows()

    def test_camera_filename_cannot_use_other_channel(self):
        self.tables["sample_data"][0]["filename"] = self.tables["sample_data"][1]["filename"]; self.write("sample_data")
        with self.assertRaisesRegex(ValueError, "not a relative keyframe path"):
            self.get_rows()

    def test_duplicate_keyframe_channel_is_rejected(self):
        row = copy.deepcopy(self.tables["sample_data"][0]); row["token"] = "duplicate"
        self.tables["sample_data"].append(row); self.write("sample_data")
        with self.assertRaisesRegex(ValueError, "Duplicate camera keyframe"):
            self.get_rows()

    def test_missing_camera_is_not_silently_a_single_view(self):
        self.tables["sample_data"].pop(); self.write("sample_data")
        with self.assertRaisesRegex(ValueError, "Need all six"):
            self.get_rows()

    def test_unknown_version_is_not_treated_as_trainval(self):
        with self.assertRaisesRegex(ValueError, "Unsupported nuScenes version"):
            official_assignments("v1.0-typo")

    def test_dynamic_global_pose_cannot_change_static_visual_inputs(self):
        before = self.get_rows()[0]
        for row in self.tables["ego_pose"]:
            row["rotation"] = Rotation.from_euler("ZYX", [20, 2, 3], degrees=True).as_quat()[[3, 0, 1, 2]].tolist()
            row["translation"] = [500, 700, 0]
        self.write("ego_pose")
        after = self.get_rows()[0]
        self.assertEqual(before["views"], after["views"])
        self.assertNotEqual(before["_geo"], after["_geo"])
        self.assertEqual([view["channel"] for view in after["views"]], list(CHANNELS))
        self.assertEqual(after["grid"], SURROUND_GRID)


class OfficialMiniSDK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[1]/"data/nuscenes-official-audit/raw"
        cls.root = Path(os.environ.get("NUSCENES_TEST_ROOT", default))
        if not (cls.root/"v1.0-mini/sample.json").is_file():
            raise unittest.SkipTest("Real official mini metadata/camera sample is not available")
        try:
            from nuscenes.nuscenes import NuScenes
            from nuscenes.utils.geometry_utils import transform_matrix, view_points, BoxVisibility
            from pyquaternion import Quaternion
        except ImportError as error:
            raise unittest.SkipTest(f"Official nuscenes-devkit needed for independent oracle: {error}")
        cls.nusc = NuScenes(version="v1.0-mini", dataroot=str(cls.root), verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.record = index(cls.root, {"scene-0061": dict(split="train", region="singapore-onenorth")}, max_frames=1)[0]
        cls.sample = cls.nusc.get("sample", cls.record["id"].split("/")[-1])
        cls.tm, cls.vp, cls.Q, cls.none = staticmethod(transform_matrix), staticmethod(view_points), Quaternion, BoxVisibility.NONE

    def test_source_images_and_intrinsics_match_official_lookup(self):
        for view in self.record["views"]:
            sd = self.nusc.get("sample_data", self.sample["data"][view["channel"]])
            path, _, intrinsic = self.nusc.get_sample_data(sd["token"], box_vis_level=self.none)
            self.assertEqual(Path(view["image"]).resolve(), Path(path).resolve())
            fx, fy, cx, cy = view["camera"]["params"]
            actual = np.array([[fx, 0, cx-.5], [0, fy, cy-.5], [0, 0, 1]])
            np.testing.assert_array_equal(actual, intrinsic)

    def test_static_camera_transform_matches_pyquaternion_sdk(self):
        for view in self.record["views"]:
            sd = self.nusc.get("sample_data", self.sample["data"][view["channel"]])
            calibration = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            official = self.tm(calibration["translation"], self.Q(calibration["rotation"]))
            np.testing.assert_allclose(view["T_ego_camera"], official, atol=1e-14)

    def test_full_global_camera_chain_and_pixels_match_official_boxes(self):
        annotation = self.nusc.get("sample_annotation", self.sample["anns"][0])
        for view in self.record["views"]:
            sd = self.nusc.get("sample_data", self.sample["data"][view["channel"]])
            pose = self.nusc.get("ego_pose", sd["ego_pose_token"])
            _, boxes, intrinsic = self.nusc.get_sample_data(sd["token"], box_vis_level=self.none)
            official = next(box for box in boxes if box.token == annotation["token"])
            world_camera = self.tm(pose["translation"], self.Q(pose["rotation"])) @ np.asarray(view["T_ego_camera"])
            point = np.linalg.inv(world_camera) @ np.r_[annotation["translation"], 1]
            np.testing.assert_allclose(point[:3], official.center, atol=1e-10)
            uv = intrinsic @ point[:3]; uv = uv[:2]/uv[2]
            official_uv = self.vp(official.center[:, None], intrinsic, normalize=True)[:2, 0]
            np.testing.assert_allclose(uv, official_uv, atol=1e-6)

    def test_capture_skew_is_measured_and_not_called_synchronous(self):
        audit = self.record["_audit"]
        self.assertEqual(audit["reference_camera"], "CAM_FRONT")
        self.assertEqual(audit["max_camera_time_skew_us"], 42579)
        self.assertAlmostEqual(audit["max_ego_translation_between_camera_exposures_m"], .32303957795327687, places=9)
        for view in self.record["views"]:
            sd = self.nusc.get("sample_data", self.sample["data"][view["channel"]])
            pose = self.nusc.get("ego_pose", sd["ego_pose_token"])
            self.assertEqual(view["timestamp_us"], pose["timestamp"])
            self.assertNotIn("ego_pose", view)

    def test_geographic_anchor_matches_official_derive_latlon(self):
        from nuscenes.scripts.export_poses import derive_latlon
        sd = self.nusc.get("sample_data", self.sample["data"]["CAM_FRONT"])
        pose = self.nusc.get("ego_pose", sd["ego_pose_token"])
        official = derive_latlon("singapore-onenorth", [pose])[0]
        expected = [official["latitude"], official["longitude"]]
        np.testing.assert_allclose(xy_to_latlon(np.array([[0., 0.]]), self.record["_geo"])[0], expected, atol=1e-11)

    def test_all_six_camera_bev_warps_preserve_metric_coordinates(self):
        import torch
        from bev_osm.vision import warp_camera_bev
        local = grid_xy(FRONT_GRID)
        features = torch.from_numpy(local.transpose(2, 0, 1).copy()).float()[None]
        support = torch.ones((1, 1, 100, 100))
        target = grid_xy(SURROUND_GRID)
        ego_xy = np.stack([target[..., 1], -target[..., 0]], -1)
        for view in self.record["views"]:
            t = np.asarray(view["T_ego_camera"])
            forward = t[:2, 2]/np.linalg.norm(t[:2, 2])
            right = np.array([forward[1], -forward[0]])
            delta = ego_xy-t[:2, 3]
            expected = np.stack([delta @ right, delta @ forward], 0)
            result, valid = warp_camera_bev(features, support, SURROUND_GRID, t)
            mask = valid[0, 0].numpy().astype(bool)
            self.assertGreater(int(mask.sum()), 1000)
            np.testing.assert_allclose(result[0].numpy()[:, mask], expected[:, mask], atol=2e-5)


if __name__ == "__main__":
    unittest.main()
