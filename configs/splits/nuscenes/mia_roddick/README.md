# MIA / Roddick nuScenes

**698 train / 148 validation / no independent test**, copied from the pinned MIA author's `splits_roddick.py`. MIA's loader maps both evaluation/`test` and validation to its `val` list. We preserve that public evaluation list as **val**, rather than duplicating it into test. Use `evaluate --split val` for this protocol.

The 50 `calibration` scenes in the source are a subset of training scenes, so they are **not** a held-out test set. Compared with official trainval, this list excludes scenes 0410, 0641, 0805 and 0910. The MIA paper §5 identifies the Roddick split as geographically non-overlapping. We faithfully export the membership, without claiming a new geographic-footprint audit.

This is the full `v1.0-trainval` default for map generation comparisons. MIA uses the front camera, while this project's nuScenes pipeline uses six cameras and different OSM labels; matching split membership alone does not reproduce MIA's published metric. See `sources.json` for original code, paper, commit and hashes.
