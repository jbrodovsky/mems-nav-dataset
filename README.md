# MEMS-Nav

<p align="center">
  <a href="https://github.com/jbrodovsky/mems-nav-dataset/actions/workflows/python.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/jbrodovsky/mems-nav-dataset/python.yml?branch=main&style=flat-square&logo=github&label=CI"></a>
  <a href="pyproject.toml"><img alt="Python 3.13 or newer" src="https://img.shields.io/badge/python-3.13%2B-3776AB?style=flat-square&logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="code: MIT" src="https://img.shields.io/badge/code-MIT-blue?style=flat-square"></a>
  <a href="LICENSE-DATA"><img alt="data: CC BY 4.0" src="https://img.shields.io/badge/data-CC%20BY%204.0-blue?style=flat-square"></a>
</p>

Long road drives recorded with the inertial, magnetic, barometric and GNSS sensors of ordinary
smartphones, for research on navigation when satellite positioning is degraded or absent.

- **29 recordings** from 7 phone models (Google Pixel 6a, 9 Pro, 9 Pro XL; Samsung SM-S921U,
  SM-A146U; Apple iPhone 12 mini, 13 mini), 2023-08 to 2025-11, north-eastern United States,
  mostly at highway speed. Every sensor stream is kept at the rate the phone delivered it,
  typically ~100 Hz inertial and ~1 Hz GNSS.
- **27 processed trajectories** at 10 Hz, cut at inertial dropouts. GNSS fixes stay at their
  native rate and are never interpolated.
- **Map tiles** around each trajectory: relief, free-air gravity anomaly and magnetic anomaly.
- **Reference baselines** from an EKF, a UKF and a Rao-Blackwellized particle filter, run with
  [strapdown-rs](https://github.com/jbrodovsky/strapdown-rs) under full and degraded GNSS.

The data are on Zenodo (DOI pending). This repository holds the code that downloads them,
rebuilds the processed tier from the raw one and packages a release (`memsnav`), together with
a white paper that describes them ([`paper/mems-nav.md`](paper/mems-nav.md)). It holds no data itself, so it is small enough to clone, vendor or
depend on.

## Getting the data

```bash
uv tool install git+https://github.com/jbrodovsky/mems-nav-dataset   # or: pip install ...
memsnav fetch processed maps --dest data      # ~1 GB: trajectories + maps in data/processed
memsnav fetch raw --dest data                 # the raw recordings in data/raw/<recording>/
memsnav fetch raw --recording 2025-03-01_16-46-39 --dest data   # just one
memsnav fetch all --dest data                 # everything, as the paper's build expects
```

`fetch` checks every archive against the MD5 in the release manifest
(`src/memsnav/manifest.json`), refuses a mismatch, and skips archives it has already unpacked.
`--flat` unpacks straight into `--dest` instead of a per-kind sub-directory.

The raw recordings start and end a few kilometres into each drive: see [Privacy](#privacy).

## Rebuilding the processed data

```bash
memsnav preprocess -i data/raw -o data/processed -f 10 -b 1.5 --margin-km 10 \
    --getmaps --max-imu-gap-s 5 --min-segment-s 300 --prune
```

These are the parameters of the published release; with them the trajectories and
`segments.json` come out byte-identical to `processed.zip`. Per recording: GNSS from
`LocationGps.csv` (falling back to `Location.csv`), specific force from
`TotalAcceleration.csv` (or `Accelerometer.csv` + `Gravity.csv` on iOS), an iPhone's attitude
turned into the frame Android uses, an outer join on UTC time, rows before the first fix
dropped, 0.1 s bin means stamped at the end of the bin, each fix moved to the row nearest the time
it was taken, a split wherever the inertial columns are empty for more than 5 s, and segments
under 300 s dropped. `--getmaps` downloads the map tiles with
[PyGMT](https://www.pygmt.org) and needs the `maps` extra
(`pip install "memsnav[maps]"`) and the GMT library; nothing else does.

## Layout

| Zenodo file | Unpacks to | Contents |
|---|---|---|
| `raw_<recording>.zip` | `raw/<recording>/` | Sensor Logger CSV exports, one directory per recording, named by UTC start time |
| `processed.zip` | `processed/` | `<trajectory>.csv` (10 Hz), `<trajectory>_street_map.png`, `segments.json` |
| `maps.zip` | `processed/` | `<trajectory>_{relief,gravity,magnetic}.nc`, beside the trajectory they belong to |
| `benchmark.zip` | `benchmark/` | strapdown-rs scenario configs and per-trajectory error summaries |
| `MANIFEST.json` | -- | size and MD5 of every archive |

A trajectory cut from a recording that had to be split carries a suffix `_A`, `_B`, ... in time
order. `segments.json` records every segment, kept or not, and why. The processed directory is
laid out the way strapdown-rs reads it, with each trajectory's maps beside it, so the
simulator replays every trajectory as is (the specific force is ENU: pass `--enu`).

### Processed columns

`time` (UTC); GNSS: `latitude`, `longitude` (degrees), `altitude` (m), `speed` (m/s), `bearing`
(degrees), `horizontalAccuracy`, `verticalAccuracy`, `speedAccuracy`, `bearingAccuracy`;
attitude: `qw`, `qx`, `qy`, `qz` and `roll`, `pitch`, `yaw` (rad), see [below](#attitude);
specific force `acc_*` (m/s², including gravity); angular rate `gyro_*` (rad/s); magnetic field
`mag_*` (µT, OS-calibrated); OS gravity `grav_*` (m/s²); `pressure` (hPa) and `relativeAltitude`
(m). Body axes are the phone's. Rows without a GNSS fix carry NaN in the GNSS columns.

A row's `time` is the **end** of its 0.1 s bin. The GNSS columns hold a fix as it was received,
on the row nearest the time it was taken, so within 0.05 s of it (0.1 s for a recording's first
fix). Every other column is the mean over the 0.1 s before `time`. The raw files keep each
sample's own timestamp.

### Attitude

- **Frame and direction.** The quaternion is scalar first, has unit length and rotates a vector
  *from* the phone's axes *into* east-north-up: `v_enu = R(q) v_phone`. `q` and `-q` are the same
  attitude, and the sign can change from one row to the next.
- **Angles.** They describe the same rotation, `R = Rz(-yaw) Rx(-pitch) Ry(roll)`. So `yaw` is the
  heading of the phone's y axis (its top edge), clockwise from north, `pitch` is negative when that
  edge is raised, and `roll` is positive when the right edge is lowered. Near a pitch of ±90°, as in
  many of the recordings, roll and yaw are not separately defined: use the quaternion.
- **North.** Magnetic north on Android and true north on an iPhone, according to
  [Sensor Logger's documentation](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/CROSSPLATFORM.md).
  The iPhone trajectories are `2025-06-27_11-54-35`, `2025-07-08_14-12-53`, `2025-09-26_19-03-38`
  and `2025-09-27_18-10-16`.
- **Accuracy.** The heading is poor on both platforms: typically tens of degrees off, and drifting
  by more than 90° within some drives. Don't use it as a reference.
- **Raw files.** `Orientation.csv` keeps the phone's own frame, which is north-west-up on an iPhone.
  Its `yaw` is therefore the heading of the phone's x axis. In `2025-06-25_10-24-35`, the only iPhone
  recording made with the app's "Standardise Units & Frames" setting off, `yaw`, `pitch` and the
  accelerometer and gravity files also have the opposite sign.

## Privacy

The release is built by `memsnav package` (`src/memsnav/release.py`), which removes
volunteers' names and e-mail addresses from `StudyMetadata.json`, replaces the per-install
`device id` in `Metadata.csv` with a stable pseudonym (`device-01`, ...), and archives only
Sensor Logger streams.

Most drives start or end at someone's home, so the start and the end of every recording are cut off
first, by `memsnav trim` (`src/memsnav/trim.py`):

- No published position is within 3 km of where its recording started or ended. The cuts are a few
  kilometres further out than that, by amounts that are drawn from a private key, so that the cuts
  of several drives don't form a circle around a home.
- Every sensor is cut at the same two times, because inertial data would lead back to the start.
- What remains has its real coordinates and timestamps, unchanged, so it still fits on a street map.
- A recording that never gets far enough from both its ends is withheld.
- A recording's name still says when it was started, and so about how long the drive took to the
  first published position.

`memsnav package` accepts only trimmed recordings, and refuses trajectories and maps that were made
before the trim.

## Maps

The tiles are cropped from global models served by the GMT remote datasets: SRTM15+ relief
(Tozer et al., 2019), the Sandwell et al. free-air gravity anomaly, and the World Digital
Magnetic Anomaly Map. Cite those sources if you use the tiles.

## Licence and citation

Data and the paper: CC BY 4.0 (`LICENSE-DATA`). Code: MIT (`LICENSE`). Please cite the
Zenodo record; see `CITATION.cff`.

## Development

Bug reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). For a security problem, or private
information in the data, follow [SECURITY.md](SECURITY.md).

```bash
just ci   # what CI runs: uv sync, ruff (lint and format), pytest
```

[`just`](https://github.com/casey/just) is the task runner; run it with no arguments to list the
recipes.

Building a release from the original recordings, which are only read:

```bash
memsnav trim --raw <originals> --out data/raw --key <private key file>
memsnav preprocess -i data/raw -o data/processed ...   # as above, into an empty directory
memsnav package --raw data/raw --processed data/processed --benchmark <staged dir> \
    --out release/<version> --release-version <version>
memsnav verify release/<version>
```

The key is any file of random bytes, such as `head -c 32 /dev/urandom | base64` writes. Never publish
it, and use the same one for every release: two releases with different cuts show more together than
either alone.

strapdown-rs's `just dataset-benchmark` stages the benchmark directory.
