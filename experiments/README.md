# Experiment scripts

These scripts were written after the paper's first draft, to follow its Section IV-G. They are not the
original scripts, so update the paper to match their output.

## Run
From the repository root (Python 3.11.9):

```bash
pip install -r requirements.txt
git clone https://github.com/udacity/CarND-LaneLines-P1 experiments/data/CarND-LaneLines-P1
python experiments/run_all.py
```

| Script | Produces |
|---|---|
| `01_lane_stage.py` | Tables III-VI, Figs. 2, 3, 6, 8 |
| `02_sensitivity.py` | Tables VII-XI, Figs. 4, 5, 7 |
| `03_detection.py` | Detection log, Tables XII-XIV, XX, XXI, Figs. 12, 15, 16 |
| `04_latency_scenarios.py` | Tables XIX, XXV, Figs. 11, 13, 14 |
| `05_distance.py` | Tables XV-XVIII, XXII, XXIII, Figs. 9, 10 |
| `06_make_tables.py` | `results/tables/*.tex`, `results/macros.tex` |

Tables I, II and Fig. 1 are descriptive and Table XXIV is the output of `test_distance.py`, so no script makes them.
Timings depend on the machine. `results/environment.json` records versions and the weights checksum.
