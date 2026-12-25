"""Tests for `memsnav trim`: that a trimmed recording doesn't lead back to where it began."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memsnav.trim import (
    CLEARANCE_KM,
    MAX_EXTRA_KM,
    MAX_SHIFT_KM,
    TRIM_RECORD,
    distance_km,
    group_places,
    make_zone,
    read_key,
    read_windows,
    trim,
)

KEY = b"a private key of a test"
START_NS = 1_700_000_000_000_000_000
KM_PER_DEGREE = 111.195
# In the middle of an ocean, nobody's home.
HOME = (10.0, -40.0)


def _drive(raw: Path, name: str, north_km: np.ndarray, east_km: np.ndarray | float = 0.0) -> Path:
    """A recording with a fix every second along a path given relative to HOME."""
    path = raw / name
    path.mkdir(parents=True)
    time = START_NS + np.arange(len(north_km)) * 1_000_000_000
    fixes = pd.DataFrame(
        {
            "time": time,
            "horizontalAccuracy": 5.0,
            "longitude": HOME[1] + east_km / KM_PER_DEGREE / np.cos(np.radians(HOME[0])),
            "latitude": HOME[0] + north_km / KM_PER_DEGREE,
        }
    )
    fixes.to_csv(path / "LocationGps.csv", index=False)
    pd.DataFrame({"time": time, "x": 0.1}).to_csv(path / "Gyroscope.csv", index=False)
    (path / "Annotation.csv").write_text("")
    (path / "Metadata.csv").write_text("version,device id\n3,uuid\n")
    return path


def _contents(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*.*")}


def _distances(recording: Path, place: tuple[float, float], file: str = "LocationGps.csv"):
    fixes = pd.read_csv(recording / file)
    return distance_km(fixes["latitude"], fixes["longitude"], *place)


@pytest.fixture
def raw(tmp_path):
    raw = tmp_path / "raw"
    # Ten minutes in the driveway, then 60 km north.
    _drive(raw, "a", np.concatenate((np.zeros(600), np.linspace(0, 60, 3000))))
    return raw


def test_both_ends_are_cut_from_every_sensor(raw, tmp_path):
    trim(raw, tmp_path / "out", KEY)
    trimmed = tmp_path / "out" / "a"
    far_end = (HOME[0] + 60 / KM_PER_DEGREE, HOME[1])
    widest = CLEARANCE_KM + 2 * MAX_SHIFT_KM + MAX_EXTRA_KM + 0.1
    for place in (HOME, far_end):
        assert CLEARANCE_KM <= _distances(trimmed, place).min() <= widest

    fixes = pd.read_csv(trimmed / "LocationGps.csv")["time"]
    gyroscope = pd.read_csv(trimmed / "Gyroscope.csv")["time"]
    assert (gyroscope.min(), gyroscope.max()) == (fixes.min(), fixes.max())


def test_what_is_kept_is_unchanged_and_the_originals_are_not_touched(raw, tmp_path):
    before = _contents(raw)
    trim(raw, tmp_path / "out", KEY)
    assert _contents(raw) == before
    for name in ("LocationGps.csv", "Gyroscope.csv"):
        kept = (tmp_path / "out" / "a" / name).read_bytes()
        header, rows = kept.split(b"\n", 1)
        assert before[f"a/{name}"].startswith(header) and rows in before[f"a/{name}"]


def test_the_same_key_gives_the_same_cuts_and_another_key_others(raw, tmp_path):
    first = trim(raw, tmp_path / "one", KEY)
    assert trim(raw, tmp_path / "two", KEY) == first
    assert trim(raw, tmp_path / "three", b"another private key") != first


def test_a_position_that_the_phone_had_stored_is_removed(raw, tmp_path):
    fixes = pd.read_csv(raw / "a" / "LocationGps.csv")
    stale = fixes.copy()
    stale.loc[2000, ["latitude", "longitude"]] = HOME
    stale.to_csv(raw / "a" / "LocationNetwork.csv", index=False)
    trim(raw, tmp_path / "out", KEY)
    assert _distances(tmp_path / "out" / "a", HOME, "LocationNetwork.csv").min() >= CLEARANCE_KM


def test_a_drive_past_someone_elses_home_has_no_hole(raw, tmp_path):
    _drive(raw, "b", np.full(3000, 0.5), np.linspace(-40, 40, 3000))
    trim(raw, tmp_path / "out", KEY)
    fixes = pd.read_csv(tmp_path / "out" / "b" / "LocationGps.csv")
    assert (np.diff(fixes["time"]) == 1_000_000_000).all()
    assert _distances(tmp_path / "out" / "b", HOME).min() < 1


def test_a_drive_that_never_gets_away_is_withheld(raw, tmp_path):
    _drive(raw, "b", np.linspace(0, 6, 600))
    windows = trim(raw, tmp_path / "out", KEY)
    assert windows["b"] is None
    assert not (tmp_path / "out" / "b").exists()
    assert json.loads((tmp_path / "out" / TRIM_RECORD).read_text())["withheld"] == ["b"]


def test_a_recording_with_sensors_but_no_position_is_withheld(raw, tmp_path):
    (_drive(raw, "b", np.linspace(0, 60, 600)) / "LocationGps.csv").unlink()
    assert trim(raw, tmp_path / "out", KEY)["b"] is None


def test_a_recording_without_any_data_is_copied(raw, tmp_path):
    empty = raw / "b"
    empty.mkdir()
    (empty / "Metadata.csv").write_text("version,device id\n3,uuid\n")
    trim(raw, tmp_path / "out", KEY)
    assert (tmp_path / "out" / "b" / "Metadata.csv").is_file()


def test_neighbouring_places_share_a_zone_that_clears_all_of_them():
    places = [(10.0, -40.0), (10.02, -40.0), (10.04, -40.0), (11.0, -40.0)]
    groups = group_places(places)
    assert groups[0] == groups[1] == groups[2] != groups[3]
    zone = make_zone(places[:3], "a 0", KEY)
    for place in places[:3]:
        assert distance_km(*zone.centre, *place) + CLEARANCE_KM <= zone.radius_km + 1e-9


def test_a_sensor_file_without_times_stops_the_run(raw, tmp_path):
    (raw / "a" / "Strange.csv").write_text("x,time\n1,2\n")
    with pytest.raises(ValueError, match="no time"):
        trim(raw, tmp_path / "out", KEY)


def test_the_copies_cannot_go_among_the_originals(raw):
    with pytest.raises(ValueError, match="inside"):
        trim(raw, raw / "trimmed", KEY)


def test_a_short_key_is_refused(tmp_path):
    (tmp_path / "key").write_text("home")
    with pytest.raises(ValueError, match="random bytes"):
        read_key(tmp_path / "key")


def test_untrimmed_recordings_have_no_windows(raw):
    with pytest.raises(ValueError, match="memsnav trim"):
        read_windows(raw)
