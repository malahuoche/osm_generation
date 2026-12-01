# KITTI Raw: MonoLayout author-code membership

Exact published frame membership, compressed losslessly into inclusive ranges: **15,167 training frames across 30 drives / 2,063 validation frames across 8 drives / no third test set**. Only `image_02` front RGB is selected. All listed drives are synchronized **KITTI Raw**, not KITTI-360, detection or odometry IDs.

MonoLayout's README says it follows Schulter et al. for Raw training/evaluation. However, the released files and paper §4.1 have different counts: source files are 15,167/2,063; paper text says 10,156/5,074. We follow the traceable files and disclose the mismatch. This preset must not be described as an exact reproduction of the reported paper split.

The author public evaluation list remains `val`. `test.txt` is empty because an independent third set is not supplied. Use validation for public evaluation; do not claim it is a sealed test if used for model selection. Sequences are disjoint; geographic non-overlap is not proven.

MIA uses **KITTI-360-BEV**, so its KITTI lists cannot be applied to this Raw dataset. This reuse changes the targets to native six-layer OSM and does not use LiDAR. See `sources.json` for pinned author files, hashes and frame counts.
