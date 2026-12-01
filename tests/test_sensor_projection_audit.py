"""Independent sensor geometry checks; optional real-data audit is opt-in.

The synthetic points are projection probes, never measured scene landmarks.
Run BEV_OSM_SENSOR_AUDIT=1 for all locally available KITTI/Boreas records.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from bev_osm.datasets.calibration import (
    camera_geometry, boreas_camera_geometry, boreas_rotation,
    level_camera, validate_transform,
)
from bev_osm.datasets.geometry import camera_dict, FRONT_GRID, grid_xy, projection_support

ROOT = Path(__file__).resolve().parents[1]


def independent_calib(path):
    fields = {}
    for line in Path(path).read_text().splitlines():
        key, _, text = line.partition(':')
        try:
            fields[key] = np.array(text.split(), dtype=np.float64)
        except ValueError:
            pass
    return fields


def homogeneous(fields):
    return np.vstack((np.column_stack((fields['R'].reshape(3, 3), fields['T'])), [0, 0, 0, 1]))


def official_boreas_rotation(r, p, y):
    # Independent transcription of the three explicit matrices in pyboreas.
    c, s = np.cos, np.sin
    rx = np.array([[1, 0, 0], [0, c(r), s(r)], [0, -s(r), c(r)]])
    ry = np.array([[c(p), 0, -s(p)], [0, 1, 0], [s(p), 0, c(p)]])
    rz = np.array([[c(y), s(y), 0], [-s(y), c(y), 0], [0, 0, 1]])
    return rx @ ry @ rz


class CalibrationContracts(unittest.TestCase):
    def test_kitti_complete_projection_including_y_z_baselines(self):
        # Equation 8 of the KITTI paper is the independent 3x4 oracle.
        with tempfile.TemporaryDirectory() as directory:
            date = '2011_09_26'; path = Path(directory) / date; path.mkdir()
            k = np.array([[720., 0, 610], [0, 721, 170], [0, 0, 1]])
            p = k @ np.column_stack((np.eye(3), [.06, -.002, .004]))
            r = Rotation.from_euler('xyz', [.01, -.02, .005]).as_matrix()
            (path / 'calib_cam_to_cam.txt').write_text(
                'P_rect_02: ' + ' '.join(map(str, p.ravel())) + '\nR_rect_00: ' +
                ' '.join(map(str, r.ravel())) + '\nS_rect_02: 1242 375\n')
            for name, trans in [('calib_velo_to_cam.txt', [.2, .3, .4]), ('calib_imu_to_velo.txt', [.5, -.6, .7])]:
                (path / name).write_text('R: 1 0 0 0 1 0 0 0 1\nT: ' + ' '.join(map(str, trans)))
            actual_k, actual_t, size = camera_geometry(directory, date)
            rectify = np.eye(4); rectify[:3, :3] = r
            expected = p @ rectify @ homogeneous(independent_calib(path / 'calib_velo_to_cam.txt')) @ homogeneous(independent_calib(path / 'calib_imu_to_velo.txt'))
            np.testing.assert_allclose(actual_k @ actual_t[:3], expected, atol=1e-12)
            np.testing.assert_equal(size, [1242, 375])

    def test_boreas_static_calibration_and_axis_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Canonical camera RDF -> Applanix RFU: right->right, down->-up, forward->forward.
            applanix_camera = np.array([[1., 0, 0, .2], [0, 0, 1, .6], [0, -1, 0, -.1], [0, 0, 0, 1]])
            np.savetxt(root/'P_camera.txt', np.column_stack((np.diag([100., 100., 1.]), [0, 0, 0])))
            np.savetxt(root/'T_applanix_lidar.txt', np.eye(4))
            np.savetxt(root/'T_camera_lidar.txt', np.linalg.inv(applanix_camera))
            _, t = boreas_camera_geometry(root)
            np.testing.assert_allclose(t[:3, 2], [1, 0, 0], atol=1e-12)
            np.testing.assert_allclose(t[:3, 0], [0, -1, 0], atol=1e-12)
            np.testing.assert_allclose(t[:3, 3], [.6, -.2, -.1], atol=1e-12)
            np.testing.assert_allclose(level_camera(t[:3, :3])[1], [0, 0], atol=1e-12)
            (root/'T_camera_lidar.txt').unlink()
            with self.assertRaises(FileNotFoundError):
                boreas_camera_geometry(root)

    def test_nonrigid_and_nonfinite_calibration_rejected(self):
        for bad in (np.diag([2, 1, 1, 1]), np.diag([-1, 1, 1, 1]), np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                validate_transform(bad)

    def test_boreas_passive_rotations_many_poses(self):
        for r, p, y in np.random.default_rng(18).uniform(-np.pi, np.pi, (50, 3)):
            np.testing.assert_allclose(boreas_rotation(r, p, y), official_boreas_rotation(r, p, y), atol=7e-16)


@unittest.skipUnless((ROOT/'third_party/MapItAnywhere/mapper').is_dir(), 'Run setup to install official MIA')
class AuthorProjectionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from bev_osm import mia_runtime
        mia_runtime.SOURCE = ROOT/'third_party/MapItAnywhere'; mia_runtime.setup_imports()
        from mapper.utils.wrappers import Camera
        from mapper.models.bev_projection import CartesianProjection
        cls.torch, cls.runtime, cls.Camera, cls.Projection = torch, mia_runtime, Camera, CartesianProjection
        torch.set_num_threads(2)

    def test_metric_grid_equals_author_projection_without_half_cell_shift(self):
        actual = self.Projection(50, 25, 2).grid_xz.numpy()[:, :-1]
        np.testing.assert_array_equal(actual, grid_xy(FRONT_GRID))
        self.assertEqual(tuple(actual[0, 50]), (0., 50.))
        self.assertEqual(tuple(actual[-1, 50]), (0., .5))

    def test_principal_point_and_padding_use_author_pixel_centres(self):
        k = np.array([[721., 0, 609.5], [0, 721., 172.8], [0, 0, 1.]])
        cam = self.Camera.from_dict(camera_dict(k, [1242, 375])).double()
        np.testing.assert_allclose(cam.c.numpy(), k[:2, 2], atol=1e-5)
        scaled = cam.scale(512/1242)
        np.testing.assert_allclose(scaled.c.numpy(), (k[:2, 2]+.5)*512/1242-.5, atol=1e-5)
        image = np.zeros((375, 1242, 3), np.uint8)
        out = self.runtime.preprocess(image, camera_dict(k, [1242, 375]), [0, 0])
        self.assertEqual(tuple(out['image'].shape), (1, 3, 512, 512))
        np.testing.assert_allclose(out['camera'].c.numpy()[0], scaled.c.numpy(), atol=3e-5)
        # Padding is below/right; a centred-pad shift here would be a geometry bug.
        self.assertFalse(out['valid'][0, 155:].any())
        projected = self.Projection(50, 25, 2)
        _, valid, _ = projected(self.torch.ones(1, 1, 100, 36), None, out['camera'].scale(36/512))
        metadata = projection_support([dict(camera=camera_dict(k, [1242, 375]))], FRONT_GRID)[0]
        self.assertFalse((valid.numpy()[0, :, :-1] & ~metadata).any())

    def test_rectification_matches_independent_projective_homography(self):
        # Coordinate-ramp image returns source (u,v) at sampled output pixels.
        from mapper.data.image import rectify_image
        torch = self.torch
        h, w = 140, 220
        k = np.array([[180., 0, 105.2], [0, 182., 69.3], [0, 0, 1]])
        v, u = np.indices((h, w)); image = torch.tensor(np.stack((u, v, np.ones_like(u))), dtype=torch.float64)
        cam = self.Camera.from_dict(camera_dict(k, [w, h])).double()
        output, _ = rectify_image(image, cam, 3.5, -5.2)
        r, p = np.deg2rad([3.5, -5.2]); c, s = np.cos, np.sin
        rz = np.array([[c(r), -s(r), 0], [s(r), c(r), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, c(p), -s(p)], [0, s(p), c(p)]])
        homography = k @ rz @ rx @ np.linalg.inv(k)
        probes = np.array([[70, 60, 1], [140, 80, 1], [100, 100, 1]])
        raw = probes @ homography.T; raw = raw[:, :2]/raw[:, 2:]
        samples = np.array([output[:2, y, x].numpy() for x, y, _ in probes])
        np.testing.assert_allclose(samples, raw, atol=1e-6)


@unittest.skipUnless(os.environ.get('BEV_OSM_SENSOR_AUDIT') == '1', 'Set BEV_OSM_SENSOR_AUDIT=1 for local raw-data integration')
class RealSensorAudit(unittest.TestCase):
    def test_all_available_raw_records_and_independent_oracles(self):
        from bev_osm.datasets import kitti, boreas
        records, stats = [], {'kitti': [], 'boreas': {}}
        for relative in ['data/raw-kitti-check', 'data/micro-raw-0013', 'data/micro-raw-0018', 'data/micro-raw-0930-0028-qc']:
            root = ROOT/relative
            for scene in root.glob('*/*_sync'):
                date = scene.name[:10]
                rows = kitti.index(root, {scene.name: dict(region='audit', split='train')})
                k, t, _ = camera_geometry(root, date)
                calibration_root = root/date
                raw = independent_calib(calibration_root/'calib_cam_to_cam.txt')
                rectify = np.eye(4); rectify[:3, :3] = raw['R_rect_00'].reshape(3, 3)
                oracle = raw['P_rect_02'].reshape(3, 4) @ rectify @ homogeneous(independent_calib(calibration_root/'calib_velo_to_cam.txt')) @ homogeneous(independent_calib(calibration_root/'calib_imu_to_velo.txt'))
                points = np.random.default_rng(29).normal(size=(100, 4)); points[:, 0] += 20; points[:, 3] = 1
                a = points @ oracle.T; b = points @ (k @ t[:3]).T
                error = float(np.max(abs(a[:, :2]/a[:, 2:] - b[:, :2]/b[:, 2:])))
                self.assertLess(error, 1e-9)
                stats['kitti'].append(dict(scene=scene.name, frames=len(rows), max_projection_error_px=error, max_camera_oxts_delta_seconds=max(x['_audit']['sync_delta_seconds'] for x in rows)))
                records.extend(rows)
        self.assertGreaterEqual(len(records), 100)
        # Existing quality-control guard must reject the actually misaligned first frame.
        with self.assertRaisesRegex(ValueError, '70.559ms'):
            kitti.index(ROOT/'data/micro-raw-0930-0028', {'2011_09_30_drive_0028_sync': dict(region='audit', split='train')}, max_frames=1)
        stats['kitti_rejected'] = dict(id='2011_09_30_drive_0028_sync/0000000000', reason='70.559488ms camera/OXTS difference exceeds50ms')
        raw_root = Path(os.environ['BEV_OSM_BOREAS_RAW'])
        gps = ROOT/'data/sensor-projection-audit-20261201/gps_post_process.csv'; seq='boreas-2020-11-26-13-58'
        rows = boreas.index(raw_root, {seq: dict(region='audit', split='train')}, reference_gps=gps, gps_files={seq:str(gps)})
        self.assertGreaterEqual(len(rows), 100)
        import csv
        with (raw_root/seq/'applanix/camera_poses.csv').open() as stream:
            poses = {x['GPSTime']:x for x in csv.DictReader(stream)}
        with gps.open() as stream:
            gps_header = next(csv.reader(stream))
        names = ['GPSTime','easting','northing','altitude','roll','pitch','heading']
        gps_values = np.loadtxt(gps, delimiter=',', skiprows=1, usecols=[gps_header.index(key) for key in names])
        calib_path = raw_root/seq/'calib'
        a_cam = np.loadtxt(calib_path/'T_applanix_lidar.txt') @ np.linalg.inv(np.loadtxt(calib_path/'T_camera_lidar.txt'))
        r_errors, chain_rotation, chain_translation = [], [], []
        for row in rows:
            pose = poses[str(row['views'][0]['timestamp_us'])]
            r,p,y = [float(pose[key]) for key in ['roll','pitch','heading']]
            r_errors.append(float(np.max(abs(boreas_rotation(r,p,y)-official_boreas_rotation(r,p,y)))))
            timestamp = row['views'][0]['timestamp_us']/1e6
            j = np.searchsorted(gps_values[:, 0], timestamp)
            pair = gps_values[j-1:j+1]
            alpha = (timestamp-pair[0,0])/(pair[1,0]-pair[0,0])
            from scipy.spatial.transform import Slerp
            gps_rotations = np.stack([official_boreas_rotation(*sample[4:7]) for sample in pair])
            interp_r = Slerp([0, 1], Rotation.from_matrix(gps_rotations))([alpha]).as_matrix()[0]
            interp_t = pair[0,1:4]*(1-alpha)+pair[1,1:4]*alpha
            predicted_camera = np.eye(4); predicted_camera[:3,:3] = interp_r; predicted_camera[:3,3] = interp_t
            predicted_camera = predicted_camera @ a_cam
            chain_rotation.append(float(Rotation.from_matrix(predicted_camera[:3,:3].T @ official_boreas_rotation(r,p,y)).magnitude()))
            chain_translation.append(float(np.linalg.norm(predicted_camera[:3,3]-[float(pose[key]) for key in ['easting','northing','altitude']])))
        self.assertLess(max(r_errors), 1e-14)
        self.assertLess(max(chain_translation), .01)
        self.assertLess(max(chain_rotation), 1e-3)
        stats['boreas'] = dict(scene=seq, frames=len(rows), max_rotation_matrix_error=max(r_errors), camera_pose_vs_gps_static_chain_max_translation_m=max(chain_translation), camera_pose_vs_gps_static_chain_max_rotation_degrees=float(np.rad2deg(max(chain_rotation))), static_roll_pitch_degrees=rows[0]['views'][0]['roll_pitch_degrees'], max_gps_bracket_seconds=max(x['_audit']['gps_bracket_seconds'] for x in rows), T_ego_camera=rows[0]['views'][0]['T_ego_camera'])
        records.extend(rows)
        destination = ROOT/'data/sensor-projection-audit-20261201'; destination.mkdir(exist_ok=True)
        (destination/'results.json').write_text(json.dumps(stats, indent=2)+'\n')
        (destination/'records.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    unittest.main()
