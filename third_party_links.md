# Third-party code and data sources

This repository redistributes **only the FDON method, its frozen results, and
the windowed ESN adaptation used in Section 4.4**. The comparison baselines
below are third-party work; their code is **not** included here. Obtain them
from their official sources if you want to re-run those baseline rows.

URLs were checked on 2026-12-03. Items marked `VERIFY` need the authors to
confirm the exact version / source before publication.

## Baseline models (code not included)

| Model | Official source | Notes |
|---|---|---|
| LSTM | https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html | `torch.nn.LSTM`, standard implementation |
| GRU | https://pytorch.org/docs/stable/generated/torch.nn.GRU.html | `torch.nn.GRU`, standard implementation |
| TCN | https://github.com/locuslab/TCN | Original implementation; the paper used a local adaptation — exact source `VERIFY` |
| N-BEATS | https://github.com/ServiceNow/N-BEATS | Original implementation; the paper used a local adaptation — exact source `VERIFY` |
| TimesNet | https://github.com/thuml/Time-Series-Library/blob/main/models/TimesNet.py | Time-Series-Library, MIT (Copyright 2021 THUML @ Tsinghua University) |
| TimeXer | https://github.com/thuml/Time-Series-Library/blob/main/models/TimeXer.py | Same repository |
| iTransformer | https://github.com/thuml/Time-Series-Library/blob/main/models/iTransformer.py | Same repository |
| Time-Series-Library (framework) | https://github.com/thuml/Time-Series-Library | MIT; note its `models/` directory lists TimesNet/TimeXer/iTransformer but **not** TCN/N-BEATS |

For the eight-model comparison (Section 4.5), the exact repository commit /
version used for each baseline is `VERIFY` by the authors. The numbers in
`results/exp07/` are frozen per-seed artifacts that can be checked but not
regenerated from this repository alone.

## ESN baseline (code included, adapted)

- `fdon/esn_window_model.py` and `experiments/exp06_esn/esn_model.py` are adapted
  from William Norden's
  `Echo_State_Chaotic_Time-Series` (https://github.com/WillForEternity/Echo_State_Chaotic_Time-Series),
  which is also reference [42] of the paper. The reservoir equations and weight
  initialisation follow the standard echo-state / leaky-integrator formulation
  (Jaeger; Lukoševičius). The adaptation changes the fitting unit from a whole
  trajectory with washout to an independent 196-step window with teacher
  forcing; see the module docstrings.
- The upstream repository page did not show a LICENSE file at the time of
  checking. **Licence applicability and copyright holder: `VERIFY` by the
  authors.** See `experiments/exp06_esn/NOTICE.md`.

## Real-world datasets (not redistributed)

| Data | Source | Licence / citation |
|---|---|---|
| traffic (road occupancy, sensor 0, hourly) | `VERIFY` exact download page | PEMS / Time-Series-Library convention |
| sunspot | https://www.sidc.be/silso/datafiles (SILSO V2.0 monthly total sunspot number) | **CC BY-NC**. Cite: "Source: WDC-SILSO, Royal Observatory of Belgium, Brussels, DOI: 10.24414/qnza-ac80". Note: the paper's 2505-month series is not the standard 3319-month `SN_m_tot_V2.0` file; preprocessing `VERIFY` |
| laser (Santa Fe Dataset A, 10093 points) | http://www-psych.stanford.edu/~andreas/Time-Series/SantaFe.html (historical; may be offline) | Current mirror `VERIFY` |
| EEG (resting, Cz, 160 Hz, 1–45 Hz) | https://physionet.org/content/eegmmidb/1.0.0/ (S001R01.edf, Cz) | PhysioNet terms; channel/preprocessing per paper Section 4.6 |

Real-data rows in the paper can be checked against frozen CSV results in
`results/exp08/`; reproducing them from scratch requires downloading the data
under their own terms and applying the documented splits (`experiments/exp08_real_world/DATA_SOURCES.md`).
