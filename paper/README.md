# MEMS-Nav white paper

It describes the dataset, how it was made and what it can't do. It is published only with the dataset, on Zenodo.

## Layout

- **`mems-nav.md`**: the paper. **Generated**, do not edit
- `template.md`: its words. `{{Name}}` stands for a number and `{{table:name}}` for a table
- `values.json`: **generated**, the numbers and tables that go into the template
- `figures/`: **generated**
- `scripts/build.py`: makes all of the above but the template, and `scripts/raw_inventory.csv` and `scripts/trajectory_stats.csv`
- `NOTES.md`: open items for the authors

## Rebuild

From the repository root:

```bash
# 0. the release, unpacked as raw/, processed/ and benchmark/ under data/
uv run memsnav fetch all --dest data

# 1. the paper with its tables, figures and numbers (about a minute; reads ~20 GB of raw CSV once)
uv run --with netcdf4 python paper/scripts/build.py

# after a change to template.md alone: no data needed
uv run --with netcdf4 python paper/scripts/build.py --render
```

`build.py` reads, and never writes, the release under `$MEMSNAV_DATA` (default `data/` at the
repository root):

- `raw/*/`: the Sensor Logger recordings
- `processed/`: the 10 Hz trajectories, `segments.json` and the map tiles
- `benchmark/dataset_summary.csv`, `benchmark/{ekf,ukf,rbpf}/{truth,degraded}/performance_summary.csv`
  and `benchmark/geo_stats_pooled.json`: strapdown-rs's outputs, staged into the release by
  its `just dataset-benchmark` recipe

Before the record is published, point `MEMSNAV_DATA` at a directory laid out the same way
(for instance symlinks to strapdown-rs's `data/raw` and `data/input_real`, and the staged
benchmark). The loaders and the matplotlib style are in `scripts/_shared.py`. The build is
deterministic: two runs give byte-identical tables and figures.

This paper lived in strapdown-rs as `papers/mems_nav_data/` until the dataset moved into
this repository.
