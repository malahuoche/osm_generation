# Boreas public-pose OSM adaptation: 23 / 4 / 4

This is the default **project-defined camera-to-OSM split**, not the official Boreas benchmark and not a geographic holdout. It uses exactly the 31 sequences in the official `odom_train` array, whose poses are public. The official README states that test ground-truth poses are withheld. Since we need metric poses to render aligned OSM supervision, the official odometry test list cannot simply be used as a fully reproducible OSM GT test set from the public download.

Complete recordings are assigned to **23 train / 4 validation / 4 test**, with fixed date-separated recordings covering several seasons. No adjacent frames from one recording are distributed between roles. This project chose the held-out dates; the Boreas authors did not publish this 23/4/4 split.

Test: 2020-12-18-13-44, 2021-03-23-12-43, 2021-06-17-17-52, 2021-09-14-20-00. Validation: 2021-01-15-12-17, 2021-04-13-14-49, 2021-07-27-14-43, 2021-10-22-11-36. The remaining 23 official training recordings are train. Full IDs are in the TXT files; provenance and hashes are in `sources.json`.

Tune/checkpoint selection uses validation only. The test recordings are final evaluation. Boreas revisits common routes across seasons, so this evaluates recording/condition generalization, **not unseen geography**. A region-held-out experiment would need a separate spatial protocol. Official 31/0/13 and localization presets remain available as reference, with their different benchmark purpose and withheld-pose limitation explicitly documented.
