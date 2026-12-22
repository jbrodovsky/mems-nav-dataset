"""Tests for what a processed row's timestamp means."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memsnav.preprocess import resample_rows

START = pd.Timestamp("2025-01-01", tz="UTC")
GNSS = ["latitude", "bearing"]


def _merged(fix_times_s: list[float], seconds: float = 3.0) -> pd.DataFrame:
    """100 Hz IMU whose reading is its own sample time, outer-joined with GNSS fixes."""
    t = np.arange(0.005, seconds, 0.01)
    imu = pd.DataFrame({"gyro_x": t}, index=START + pd.to_timedelta(t, unit="s"))
    fixes = pd.DataFrame(
        {"latitude": fix_times_s, "bearing": 10.0 * np.arange(len(fix_times_s))},
        index=START + pd.to_timedelta(fix_times_s, unit="s"),
    )
    return fixes.join(imu, how="outer")


def _seconds(rows: pd.DataFrame) -> np.ndarray:
    return (rows.index - START).total_seconds().to_numpy()


@pytest.mark.parametrize("frequency", [1, 10])
def test_imu_columns_are_the_mean_over_the_interval_ending_at_the_row(frequency):
    rows = resample_rows(_merged([0.0]), GNSS, frequency)
    width = 1 / frequency
    np.testing.assert_allclose(rows["gyro_x"], _seconds(rows) - width / 2, atol=1e-9)
    assert _seconds(rows)[0] == pytest.approx(width)


@pytest.mark.parametrize("frequency", [1, 10])
def test_each_fix_lands_on_the_row_nearest_the_time_it_was_taken(frequency):
    taken = [1.18, 1.93]
    rows = resample_rows(_merged(taken), GNSS, frequency)
    placed = rows["latitude"].dropna()
    assert placed.to_list() == taken
    offsets = _seconds(rows.loc[placed.index]) - np.array(taken)
    assert np.abs(offsets).max() <= 0.5 / frequency


def test_two_fixes_nearest_one_row_keep_the_closer_and_are_not_averaged():
    # Bearings either side of north average to south, so a mean would invent a course.
    merged = _merged([1.6, 2.1])
    merged.loc[merged["latitude"] == 1.6, "bearing"] = 359.0
    merged.loc[merged["latitude"] == 2.1, "bearing"] = 1.0
    rows = resample_rows(merged, GNSS, 1)
    assert rows["bearing"].dropna().to_list() == [1.0]


def test_a_fix_is_kept_whole_and_absent_everywhere_else():
    rows = resample_rows(_merged([1.18]), GNSS, 10)
    assert rows[GNSS].notna().sum().to_list() == [1, 1]
    assert rows["gyro_x"].notna().all()
