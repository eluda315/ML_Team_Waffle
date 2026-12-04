# Dataset folder

The data is not included in this repository. Place the course-provided files here:

```
DataSet/
├── mon.zip      # monitored: 95 sites x 200 visits x 6 files (join + split_0..4)  = 114,000 files
├── unmon.zip    # unmonitored: 19,000 visits x 6 files                            = 114,000 files
├── preprocess_cells.py
└── cache/       # created by preprocess_cells.py (not committed)
```

File names: monitored `SITE-VISIT_VIEW.cell` (e.g. `45-97_split_4.cell`, SITE = 0..94), unmonitored `VISIT_VIEW.cell` (VISIT = 0..18999). VIEW is `join` or `split_0` ... `split_4`.

Do not unzip the archives: `preprocess_cells.py` reads them directly.

The course also provides reduced archives (`mon_25.zip`, `mon_50.zip`, `mon_75.zip`, `unmon_5000.zip`, `unmon_10000.zip`, `unmon_15000.zip`) for machines with little RAM. They contain only the first sites / visits, so the closed-world task would have fewer classes. We use the full archives, which the script handles with almost no RAM.
