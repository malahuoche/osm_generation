# nuScenes official

Exact SDK scene membership: **700 train / 150 validation / 150 test**. Source and hashes are in `sources.json`. The 700 training scenes are the SDK's sorted union of `train_detect` and `train_track`.

`v1.0-trainval` loads train/val only; `v1.0-test` loads test only. The official detection test annotations are withheld. Our OSM weak-reference evaluation on test RGB, if constructed, is a different task and is not a nuScenes official score. Do not use test for choosing checkpoints.

These are scene-disjoint lists, not a promise that map footprints do not overlap. The task uses six RGB cameras and our OSM renderer, unlike MIA's monocular evaluation. For MIA's actual nuScenes split use `mia_roddick`, not this preset.
