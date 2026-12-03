# Real-world dataset sources (Section 4.6)

Raw files are NOT included in this repository. Download each dataset under its
own terms; the entries marked `VERIFY` must be confirmed by the authors before
public release.

| Paper label | Series | Expected local file | Source | Licence / citation |
|---|---|---|---|---|
| A1 / traffic | Road occupancy, sensor 0, hourly (17,544 points) | `data/real/traffic/traffic.csv` | PEMS / Time-Series-Library convention — exact download page `VERIFY` | `VERIFY` |
| B5 / sunspot_zs | Monthly total sunspot number, 2505 months | `data/real/sunspot/sunspot_monthly.npy` | SILSO V2.0 https://www.sidc.be/silso/datafiles (standard file has 3319 months — the paper's 2505-month series and its preprocessing are `VERIFY`) | CC BY-NC. "Source: WDC-SILSO, Royal Observatory of Belgium, Brussels, DOI: 10.24414/qnza-ac80" |
| B6 / laser_zs | Santa Fe laser, Dataset A (10,093 points) | `data/real/laser/laser.npy` | Santa Fe Time Series Competition — historical URL http://www-psych.stanford.edu/~andreas/Time-Series/SantaFe.html (may be offline; current mirror `VERIFY`) | `VERIFY` |
| B8 / eeg_zs | Resting EEG, Cz channel, 160 Hz, 1–45 Hz (9,760 points) | `data/real/eeg/S001R01.edf` | PhysioNet EEGMMIDB v1.0.0 https://physionet.org/content/eegmmidb/1.0.0/ | PhysioNet terms |

## Splits (paper Section 4.6)

- traffic: chronological 70/10/20; scaler fitted on the training segment only.
- sunspot / laser / EEG: contiguous equal-length blocks; even-indexed blocks
  form train/validation (last even block held out), odd blocks form the test
  set (temporally unseen). Windows are cut inside blocks only; standardisation
  fitted on training blocks alone. Block sizes: sunspot 132 months, laser and
  EEG 400 points.

`data_real.py` implements loading and train-only standardisation;
`aggregate_unified.py` / `extract_selected.py` reproduce the four result
tables from the frozen per-run CSVs in `results/exp08/`.
