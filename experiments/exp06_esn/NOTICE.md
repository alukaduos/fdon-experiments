# NOTICE — ESN baseline code (Section 4.4)

The files `fdon/esn_window_model.py` and `experiments/exp06_esn/esn_model.py`
are **adapted from** William Norden's `Echo_State_Chaotic_Time-Series`:

    https://github.com/WillForEternity/Echo_State_Chaotic_Time-Series

which is reference [42] of the paper. The reservoir equations, weight
initialisation order and Ridge readout follow that reference implementation;
the adaptation changes the fitting unit from a whole trajectory (washout) to
an independent 196-step window with teacher forcing.

**Licence status (checked 2026-12-03): the upstream repository declares no
licence** (no LICENSE file, GitHub API `license = null`). Under the default
"all rights reserved" position, redistribution of adapted code requires the
copyright holder's permission.

> AUTHORS — before public release, complete one of:
>   (A) obtain written permission from the upstream author to redistribute the
>       adaptation under this repository's MIT licence, record the date and
>       channel here, and keep a copy of the permission; or
>   (B) remove these ESN files and ship only the frozen ESN results in
>       `results/exp06/`, pointing readers to the upstream URL; or
>   (C) replace them with a clean-room implementation written from published
>       equations (Jaeger 2001; Lukoševičius & Jaeger 2009) only, with no copied
>       expression, and restate the file headers accordingly.
>
> Until one of the above is done, do not claim that "all code in this
> repository is MIT-licensed without exception."

Once path (A) is complete, use this attribution text:

    Adapted from William Norden, Echo_State_Chaotic_Time-Series,
    https://github.com/WillForEternity/Echo_State_Chaotic_Time-Series (2025).
    Adaptations by the FDON authors: sliding-window interface, streaming Ridge
    readout, teacher-forced window training, seed handling. Upstream licence:
    <INSERT PERMISSION REFERENCE>. The MIT licence of this repository applies
    to these files only to the extent permitted by that permission.
