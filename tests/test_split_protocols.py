"""No network: exact exported memberships, inclusive filtering and provenance."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from bev_osm.datasets.splits import (
    PRESET_ROOT, ROLES, frame_selected, load_split_directory, resolve_protocol,
)


def names(spec, role):
    return [entry["scene_id"] for entry in spec[role]]


class SplitProtocols(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def custom(self, train="", val="", test=""):
        for role, text in zip(ROLES, (train, val, test)):
            (self.directory / f"{role}.txt").write_text(text)
        return self.directory

    def test_direct_preprocess_split_default_matches_mia_protocol(self):
        from bev_osm.datasets.preprocess import read_splits
        selected = read_splits(None, 'nuscenes', 'v1.0-trainval')
        self.assertEqual(sum(v['split']=='train' for v in selected.values()), 698)
        self.assertEqual(sum(v['split']=='val' for v in selected.values()), 148)

    def test_defaults_are_source_protocols_not_local_all_train(self):
        self.assertEqual(resolve_protocol("kitti").name, "monolayout_author")
        self.assertEqual(resolve_protocol("boreas").name, "public_pose_23_4_4")
        self.assertEqual(resolve_protocol("nuscenes", "v1.0-trainval").name, "mia_roddick")
        self.assertEqual(resolve_protocol("nuscenes", "v1.0-mini").name, "official_mini")
        self.assertEqual(resolve_protocol("nuscenes", "v1.0-test").name, "official")

    def test_official_nuscenes_counts_and_disjoint_union(self):
        spec = load_split_directory(resolve_protocol("nuscenes", protocol="official"))
        self.assertEqual([len(spec[r]) for r in ROLES], [700, 150, 150])
        self.assertEqual(len(set().union(*(set(names(spec, r)) for r in ROLES))), 1000)
        self.assertFalse(spec["_protocol"]["modified_from_export"])

    def test_official_nuscenes_version_selects_correct_roles(self):
        directory = resolve_protocol("nuscenes", protocol="official")
        trainval = load_split_directory(directory, "nuscenes", "v1.0-trainval")
        test = load_split_directory(directory, "nuscenes", "v1.0-test")
        self.assertEqual([len(trainval[r]) for r in ROLES], [700, 150, 0])
        self.assertEqual([len(test[r]) for r in ROLES], [0, 0, 150])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            load_split_directory(directory, "nuscenes", "v1.0-mini")

    def test_mini_exact_scene_names_no_fabricated_test(self):
        spec = load_split_directory(resolve_protocol("nuscenes", "v1.0-mini"))
        self.assertEqual(names(spec, "train"), ["scene-0061", "scene-0553", "scene-0655", "scene-0757",
                                                 "scene-0796", "scene-1077", "scene-1094", "scene-1100"])
        self.assertEqual(names(spec, "val"), ["scene-0103", "scene-0916"])
        self.assertEqual(spec["test"], [])

    def test_mia_roddick_exact_counts_exclusions_and_no_relabel(self):
        spec = load_split_directory(resolve_protocol("nuscenes"))
        official = load_split_directory(resolve_protocol("nuscenes", protocol="official"))
        self.assertEqual([len(spec[r]) for r in ROLES], [698, 148, 0])
        excluded = set(names(official, "train") + names(official, "val")) - set(names(spec, "train") + names(spec, "val"))
        self.assertEqual(excluded, {"scene-0410", "scene-0641", "scene-0805", "scene-0910"})

    def test_all_presets_have_exact_count_hashes_sources_and_disjoint_roles(self):
        found = sorted(PRESET_ROOT.glob("*/*/sources.json"))
        self.assertGreaterEqual(len(found), 6)
        for path in found:
            with self.subTest(protocol=path.parent):
                spec = load_split_directory(path.parent)
                info = spec["_protocol"]
                self.assertEqual({r: len(spec[r]) for r in ROLES}, info["scene_counts"])
                self.assertFalse(info["modified_from_export"])
                self.assertEqual(info["actual_txt_sha256"], info["exported_txt_sha256"])
                self.assertTrue(info["sources"])
                self.assertTrue((path.parent / "README.md").is_file())
                self.assertEqual(sum(len(spec[r]) for r in ROLES), len(set().union(*(set(names(spec, r)) for r in ROLES))))

    def test_kitti_compressed_ranges_reconstruct_original_author_file_hashes(self):
        spec = load_split_directory(resolve_protocol("kitti"), "kitti")
        self.assertEqual([len(spec[r]) for r in ROLES], [30, 8, 0])
        for role, count in (("train", 15167), ("val", 2063)):
            paths = []
            for entry in spec[role]:
                scene = entry["scene_id"]
                for first, last in entry["frame_ranges"]:
                    paths.extend(f"{scene[:10]}/{scene}/image_02/data/{i:010d}.png" for i in range(first, last+1))
            self.assertEqual(len(paths), count)
            source = next(s for s in spec["_protocol"]["sources"] if s["url"].endswith(f"/{role}_files.txt"))
            digest = hashlib.sha256(("\n".join(paths)+"\n").encode()).hexdigest()
            self.assertEqual(digest, source["sha256"])

    def test_boreas_roles_actual_arrays_not_stale_docstring(self):
        for protocol, expected in (("official_odometry", [31, 0, 13]), ("official_localization", [28, 0, 10])):
            spec = load_split_directory(resolve_protocol("boreas", protocol=protocol), "boreas")
            self.assertEqual([len(spec[r]) for r in ROLES], expected)
            self.assertEqual(spec["val"], [])
            self.assertIn("boreas-2020-11-26-13-58", names(spec, "train"))
            self.assertEqual(spec["_protocol"]["authority"], "official_dataset_other_task")

    def test_boreas_default_only_public_training_pool_and_no_official_test(self):
        spec = load_split_directory(resolve_protocol("boreas"), "boreas")
        official = load_split_directory(resolve_protocol("boreas", protocol="official_odometry"))
        self.assertEqual([len(spec[r]) for r in ROLES], [23, 4, 4])
        combined = set().union(*(set(names(spec, r)) for r in ROLES))
        self.assertEqual(combined, set(names(official, "train")))
        self.assertFalse(combined & set(names(official, "test")))
        self.assertEqual(spec["_protocol"]["authority"], "project_adaptation_of_official_train_pool")
        self.assertEqual(names(spec, "test"), ["boreas-2020-12-18-13-44", "boreas-2021-03-23-12-43",
                                              "boreas-2021-06-17-17-52", "boreas-2021-09-14-20-00"])

    def test_comments_blank_lines_and_disjoint_inclusive_ranges(self):
        path = self.custom("# comment\n\n2011_09_26_drive_0005_sync 0 5 # inclusive\n2011_09_26_drive_0005_sync 10 11\n")
        spec = load_split_directory(path, "kitti")
        selection = spec["train"][0]
        self.assertEqual(selection["frame_ranges"], [[0, 5], [10, 11]])
        self.assertTrue(frame_selected(selection, "0000000005"))
        self.assertFalse(frame_selected(selection, 6))
        self.assertTrue(frame_selected(selection, 10))
        self.assertTrue(frame_selected({"scene_id": "x"}, "any-opaque-token"))

    def test_boreas_integer_microsecond_range(self):
        spec = load_split_directory(self.custom("boreas-2021-09-02-11-42 1630582966010000 1630582966020000\n"), "boreas")
        entry = spec["train"][0]
        self.assertTrue(frame_selected(entry, "1630582966010000"))
        self.assertFalse(frame_selected(entry, "1630582966009999"))

    def test_duplicate_overlapping_or_cross_role_sequence_is_rejected(self):
        scene = "2011_09_26_drive_0005_sync"
        for train, val in [(f"{scene}\n{scene}\n", ""),
                           (f"{scene} 0 10\n{scene} 10 12\n", ""),
                           (f"{scene}\n", f"{scene}\n"),
                           (f"{scene} 0 10\n", f"{scene} 11 20\n")]:
            with self.subTest(train=train, val=val):
                with self.assertRaises(ValueError):
                    load_split_directory(self.custom(train, val), "kitti")

    def test_invalid_dataset_ids_and_frame_formats_rejected(self):
        for text, dataset in [("scene-0010", "kitti"), ("2013_05_28_drive_0000_sync", "nuscenes"),
                              ("2011_09_26_drive_0005_sync -1 5", "kitti"),
                              ("2011_09_26_drive_0005_sync 6 5", "kitti"),
                              ("2011_09_26_drive_0005_sync 0.5 5", "kitti"),
                              ("../unsafe", None), ("scene-0010 0 5", "nuscenes")]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    load_split_directory(self.custom(text), dataset)

    def test_missing_role_and_all_empty_are_explicit_errors(self):
        path = self.custom()
        with self.assertRaisesRegex(ValueError, "no sequences"):
            load_split_directory(path)
        (path / "test.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "comment-only"):
            load_split_directory(path)

    def test_custom_edits_are_allowed_but_marked(self):
        origin = resolve_protocol("nuscenes", "v1.0-mini")
        for filename in ("sources.json", "train.txt", "val.txt", "test.txt"):
            (self.directory / filename).write_bytes((origin / filename).read_bytes())
        with (self.directory / "train.txt").open("a") as stream:
            stream.write("scene-0001\n")
        spec = load_split_directory(self.directory, "nuscenes")
        self.assertEqual(len(spec["train"]), 9)
        self.assertTrue(spec["_protocol"]["modified_from_export"])

    def test_dataset_mismatch_and_unknown_protocol_fail(self):
        with self.assertRaisesRegex(ValueError, "dataset mismatch"):
            load_split_directory(resolve_protocol("kitti"), "boreas")
        with self.assertRaises(FileNotFoundError):
            resolve_protocol("kitti", protocol="imaginary")
        with self.assertRaises(ValueError):
            resolve_protocol("kitti", protocol="../../unsafe")
        with self.assertRaises(ValueError):
            resolve_protocol("nuscenes", version="v9")

    def test_mia_export_matches_pinned_author_source_when_installed(self):
        source = PRESET_ROOT.parents[1] / "third_party/MapItAnywhere/mapper/data/nuscenes/splits_roddick.py"
        if not source.is_file():
            self.skipTest("Pinned MIA author source is not installed")
        spec = load_split_directory(resolve_protocol("nuscenes"))
        expected = spec["_protocol"]["sources"][0]["sha256"]
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), expected)
        constants = {}
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = ast.literal_eval(node.value)
        self.assertEqual(names(spec, "train"), constants["train_roddick_scenes"])
        self.assertEqual(names(spec, "val"), constants["val_roddick_scenes"])
        self.assertTrue(set(constants["calibration_roddick_scenes"]).issubset(names(spec, "train")))

    def test_nuscenes_export_matches_installed_official_sdk(self):
        if importlib.util.find_spec("nuscenes") is None:
            self.skipTest("Optional nuscenes-devkit is not installed")
        from nuscenes.utils.splits import create_splits_scenes
        source = create_splits_scenes()
        official = load_split_directory(resolve_protocol("nuscenes", protocol="official"))
        mini = load_split_directory(resolve_protocol("nuscenes", "v1.0-mini"))
        for role in ROLES:
            self.assertEqual(names(official, role), source[role])
        self.assertEqual(names(mini, "train"), source["mini_train"])
        self.assertEqual(names(mini, "val"), source["mini_val"])


if __name__ == "__main__":
    unittest.main()
