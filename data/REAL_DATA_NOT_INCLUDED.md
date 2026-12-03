# Real-world data are not included

The paper's Section 4.6 uses four univariate real-world series: traffic,
sunspot, laser and EEG. Their raw files are **not redistributed** here because
they carry their own licences (notably SILSO sunspot data, CC BY-NC, which is
incompatible with unrestricted commercial reuse under MIT).

To reproduce those rows, download each dataset under its own terms, place it
as documented in `experiments/exp08_real_world/DATA_SOURCES.md`, and apply the
splits/preprocessing implemented in `experiments/exp08_real_world/data_real.py`.
All paper numbers for these four series are frozen in `results/exp08/` and can
be checked without the raw data.

Sources and required citations are listed in `third_party_links.md`.
Several exact download sources / versions are marked `<TO BE VERIFIED BY THE
AUTHOR>`; the authors must fill these in before public release.
