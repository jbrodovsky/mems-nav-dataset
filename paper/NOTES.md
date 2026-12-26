# Open items for the authors

A plain white paper that goes on Zenodo with the dataset, for the citable DOI. It isn't submitted to a journal. It is
written in Markdown, in `template.md`. Every **TODO** in it is listed in section 1, and none may remain when it is published.

## 1. Placeholders and things to confirm

| Where | What is needed |
|---|---|
| At a glance, Repository layout, Availability | the Zenodo DOI, once it is reserved |
| Collection | the text says that how each phone was held was not recorded, and that the dataset includes no external reference receiver. Correct it if you know more |
| Acknowledgements | whether the volunteers want to be named, now that the text says that drives start at residences |

## 2. Zenodo release (author action)

The release is built by `memsnav package` (`src/memsnav/release.py`), which applies the
pre-release checks in code:

- every trimmed recording, one zip each, **including** the empty `2025-06-13_14-55-15` (the text
  counts it and says it has no data)
- only `*.csv` and `StudyMetadata.json` are archived, so the stray (and corrupt) zip in
  `2023-08-06_14-48-05/` is left out
- `StudyMetadata.json`: **17 files held volunteers' names and e-mail addresses**. Every answer
  except "Type Of Vehicle" is removed
- `Metadata.csv`: `device id` is replaced by `device-01` ... `device-08`, numbered by first
  appearance in time order
- `processed.zip` is the real arm only; a directory carrying strapdown-rs's `synthetic.json`
  is refused
- archives are deterministic (sorted members, fixed timestamps), so MD5s reproduce

Still to do by hand:

- Create the Zenodo record as a **new concept DOI** (dataset), not a new version of the
  preprint record doi:10.5281/zenodo.17582434. Reserve the DOI, write it into
  `src/memsnav/manifest.json`, `CITATION.cff`, the README and the placeholders here, then
  upload and publish.
- Licence: CC BY 4.0 for the data (`LICENSE-DATA`), MIT for the code.
- Map tiles are third-party products (SRTM15+, Sandwell et al. free-air anomaly, WDMAM) fetched
  through GMT. Confirm that redistributing the cropped tiles is permitted. If it is not, leave
  `maps.zip` out of the record (`memsnav preprocess --getmaps` rebuilds them) and edit
  "Repository layout" and "Map tiles".

## 3. Ethics and privacy (author confirmation needed)

- Most drives start or end at residences. `memsnav trim` cuts both ends off every recording, and `memsnav package` refuses recordings that haven't been through it. The processed tier, its maps, the benchmark, and the tables, numbers and figures here were made again from the trimmed recordings.
- Two short recordings are withheld, because nothing in them is far enough from both their ends: `2025-06-11_20-34-24` and `2025-06-14_21-17-02`. The second was the only usable one from the Samsung SM-A146U.
- Volunteer consent and any IRB determination are unknown to me. The paper makes no claim about either.

## 4. Device list (confirm)

The models are as logged: Pixel 6a, Pixel 9 Pro, Pixel 9 Pro XL, SM-S921U, iPhone 12 mini and iPhone 13 mini. The paper names the Samsung by its model code only. If you want marketing names, SM-S921U is (I believe) the US Galaxy S24; please verify. The iPhone 12 mini appears under two different app device ids (4 recordings, and 2025-06-26). Say whether that is one phone after a reinstall or two phones. Table 2 groups by model either way.

## 5. Numbers that differ from the brief, or were not recomputed

Everything in the text comes from `values.json` (generated) or from a source given below. Discrepancies with the brief:

- **Gravity norm.** The dissertation says "85% of samples within 1 mGal on the median trajectory", which is at 10 Hz. At the raw rate every sample is within 1 mGal of its recording's maximum; the 85% is an artefact of averaging vectors over 0.1 s. The text reports both.
- **Cited from the dissertation, not recomputed:**
  - the 56 µT body-fixed horizontal field
  - the 57% of intensity variance explained by heading
- **Read from the pipeline, not recomputed:** the gravity and magnetic SNRs come from `benchmark/geo_stats_pooled.json`.
- **Recomputed and matching the dissertation:** the hard-iron correction of 67–332 µT, as the median uncalibrated minus calibrated field over the 18 processed recordings that have `MagnetometerUncalibrated`.
- **New finding, worth checking before release.** iPhone GNSS altitude is lower than the Pixel 9 Pro's on shared road cells. The median difference is -62 m with an interquartile range of -113 to 0 m (1,782 cells). Other Android phones agree with the Pixel 9 Pro to within 7 m. A pure MSL-versus-ellipsoid datum difference would have the opposite sign (geoid about -33 m here), so that isn't the cause. A likely one, which the text names, is that iPhones write a height of 0 for fixes from a car's receiver (strapdown-rs PR #547).

Numbers written literally in the prose, and their sources:

| Value | Source |
|---|---|
| 10 Hz, 0.1 s bins, 5 s gap, 300 s minimum | `src/memsnav/preprocess.py` |
| 10 ms request; 0 for barometer and location | `Metadata.csv` |
| Sensor Logger 1.18.0–1.48.0 | `Metadata.csv` |
| 147 s | `segments.json` of the untrimmed recordings |
| 17 trajectories at 1 Hz | `mems-nav-dataset/data/input` |
| 1 and 3 arc-min (about 1.9 and 5.6 km); 15 arc-sec | `preprocess.download_maps` |
| 60 s, 35 m / 500 s, 1.5 m/s / 100 s, ×5 (×25), seed 42 | `conf/real/*_degraded.toml` |
| 2,000 and 1,000 particles | `benchmark/conf/` in the release: `conf/real/rbpf_*.toml` moved to the keys of strapdown-rs 98b4d9a. The degraded results of before the trim come out the same only with 1,000 |
| 14 of 25 trajectories; two RBPF runs above 50 m; the worst degraded run | Table 2, Figure 5, `benchmark/` |
| 999 m sentinel threshold | chosen by me |
| 0.002° cells, 15 m/s | chosen by me, defined in `build.py` |
| heading error of about 50°, changing by more than 90° (Limitations) | a one-off check of the relabelled 10 Hz data, not in `build.py`: the turn that best fits the IMU's horizontal velocity changes over 5 s to those of the GNSS, per 5-minute window, at the GNSS lag that fits each recording best. Median absolute turn 51° on iPhones (116 windows, 4 recordings) and 55° on Android (118 windows, 15 recordings), counting windows with a normalized correlation above 0.6 |
| 56 and 60 Hz | Table 3 |

## 6. References to verify

These were added from memory or from the brief, and need their details checked:

- `fu2020android`: ION GNSS+ 2020 pages and DOI
- `herath2020ronin`: ICRA 2020 pages and DOI
- `tozer2019srtm15`
- `wessel2019gmt`
- `sensorlogger`: author name, URL and year
- `memsnav-preprint`: title, authors and year of the Zenodo record were **not** checked against Zenodo
- `strapdown-rs`: year. Do not cite it as a published 1.0.
- `brodovsky2026dissertation`: the title and the 2026 date come from `~/Code/dissertation/0-dissertation.tex`. Confirm the defence and acceptance status.
- The characterizations of other datasets in Background need confirming: which use navigation-grade references, the "last minutes" claim for the aerial and handheld sets, and the "dedicated inertial units" wording for ANSFL and the Yampolsky et al. dataset.
- Carried-over entries had abstracts, local file paths and URL-form DOIs stripped. `groves` was corrected to the 2nd edition (2013).

## 7. Housekeeping

- `scripts/_shared.py` holds the loaders and matplotlib style that `build.py` used to import from strapdown-rs's `papers/anom_combined/scripts/{stats,build_figures}.py`, cut down to what this article uses and pointed at the release layout.
- `scripts/raw_inventory.csv` and `scripts/trajectory_stats.csv` are build by-products (per-file rates and spans, and per-trajectory statistics). `device_id` is dropped from the latter.
