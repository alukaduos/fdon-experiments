# Third-party notices

This file records third-party components and their licence status. See also
`third_party_links.md` (pointers to external code/data) and
`experiments/exp06_esn/NOTICE.md` (ESN-specific notice).

## 1. ESN implementation (included, adapted) — ACTION REQUIRED BEFORE RELEASE

- Files: `fdon/esn_window_model.py`, `experiments/exp06_esn/esn_model.py`
- Derived from: William Norden, *Echo_State_Chaotic_Time-Series*,
  https://github.com/WillForEternity/Echo_State_Chaotic_Time-Series (2025),
  also reference [42] of the paper.
- Adaptations by the FDON authors: sliding-window interface, streaming Ridge
  readout, teacher-forced window training, seed handling.
- **Licence status (verified 2026-12-03): upstream declares no licence.** The
  GitHub API reports `license = null`, `/license` returns 404, and no LICENSE
  file appears anywhere in the upstream commit history. Under the default
  "all rights reserved" position, redistribution of the adapted code requires
  the copyright holder's permission.
- **The authors must resolve this before public release** by one of:
  - (A) obtaining written permission from the upstream author to redistribute
    the adaptation under this repository's MIT licence (record date, channel
    and a copy of the permission here); or
  - (B) removing the ESN files and shipping only the frozen ESN results in
    `results/exp06/` with a link to the upstream repository; or
  - (C) replacing them with a clean-room implementation written from published
    equations only (Jaeger 2001; Lukoševičius & Jaeger 2009), with no copied
    expression, and restating the file headers.
- Until one of the above is complete: **do not claim that all code in this
  repository is MIT-licensed without exception**, and do not publish the ESN
  files publicly.

Template once path (A) is complete:

```
Adapted from William Norden, Echo_State_Chaotic_Time-Series,
https://github.com/WillForEternity/Echo_State_Chaotic_Time-Series (2025).
Adaptations by the FDON authors: sliding-window interface, streaming Ridge
readout, teacher-forced window training, seed handling. Upstream licence:
<INSERT PERMISSION REFERENCE>. The MIT licence of this repository applies to
these files only to the extent permitted by that permission.
```

## 2. Third-party baselines (code NOT redistributed)

The following are referenced by link only; their code is not part of this
repository and remains under their own licences:

- Time-Series-Library (TimesNet, TimeXer, iTransformer) — MIT, Copyright 2021
  THUML @ Tsinghua University — https://github.com/thuml/Time-Series-Library
- TCN — https://github.com/locuslab/TCN
- N-BEATS — **CC BY-NC 4.0 (limited, non-commercial)**, Copyright 2020 Element
  AI Inc. — https://github.com/ServiceNow/N-BEATS — commercial use requires
  separate permission. Not MIT; do not describe it as MIT.
- LSTM / GRU — `torch.nn.LSTM` / `torch.nn.GRU`, PyTorch documentation.

## 3. Real-world datasets (not redistributed)

Sunspot data: SILSO V2.0, https://www.sidc.be/silso/datafiles — **CC BY-NC**.
Required attribution: "Source: WDC-SILSO, Royal Observatory of Belgium,
Brussels, DOI: 10.24414/qnza-ac80". Traffic, laser and EEG sources and their
terms are listed in `third_party_links.md`. No real-world data file is included
in this repository.

## 4. Licence for FDON's own contributions

The FDON method code, synthetic MG/Lorenz data and released weights are
released under the MIT licence in `LICENSE`, subject to item 1 above and to the
data/weight note in the README "License" section. Copyright holder and year:
`<YEAR> <AUTHOR NAME>` — **to be filled in by the authors before release**.
