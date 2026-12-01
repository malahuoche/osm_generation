# Boreas official localization

Exact executable pyboreas membership: **28 train / 0 validation / 10 test**. Source, pinned commit and hashes are in `sources.json`. The source docstring has outdated training counts (32/30); the actual arrays contain 31 odometry / 28 localization training sequences.

The author does not provide a validation role for this task. `val.txt` is intentionally empty. For tuning, make an explicitly named adaptation that removes complete sequences from train into val; never tune on the official test list. The default training budget must otherwise be fixed before test evaluation.

Boreas repeatedly drives the same environment across seasons. The split evaluates different recordings/conditions, **not guaranteed unseen geographic roads**. Here the sequence lists are reused for camera-to-OSM generation; the labels/metrics differ from the official odometry/localization benchmark. No LiDAR or radar measurements are model inputs.

For original odometry test recordings, ground-truth poses may be withheld. OSM label creation still requires an independently available suitable georeference. Membership alone does not guarantee preprocessing can construct all test GT; missing required raw metadata must be reported, never fabricated.
