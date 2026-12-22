"""Tests for the attitude columns: how a row averages them, and which frame they are in."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memsnav.preprocess import clean_phone_data, resample_rows

START = pd.Timestamp("2025-01-01", tz="UTC")
QUATERNION = ["qw", "qx", "qy", "qz"]


def _samples(**columns) -> pd.DataFrame:
    """One row's worth of 100 Hz attitude samples, with one fix so there is a GNSS column."""
    frame = pd.DataFrame(columns)
    frame.index = START + pd.to_timedelta(0.005 + 0.01 * np.arange(len(frame)), unit="s")
    frame["latitude"] = np.nan
    frame.iloc[0, frame.columns.get_loc("latitude")] = 1.0
    return frame


def _about_up(degrees: np.ndarray) -> np.ndarray:
    """Quaternions, scalar first, that turn by `degrees` about the vertical."""
    half = np.radians(degrees) / 2
    return np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], axis=1)


def _assert_same_rotation(actual, expected):
    """`q` and `-q` are one rotation, so compare up to sign, but insist on unit length."""
    actual = np.asarray(actual, dtype=float)
    assert np.linalg.norm(actual) == pytest.approx(1.0)
    assert abs(actual @ np.asarray(expected)) == pytest.approx(1.0)


def test_a_row_in_which_the_quaternion_changes_sign_keeps_its_attitude():
    # Turning steadily from 40 to 49 degrees, reported as -q from the sixth sample on.
    quaternions = _about_up(40.0 + np.arange(10))
    quaternions[5:] *= -1
    rows = resample_rows(
        _samples(**dict(zip(QUATERNION, quaternions.T, strict=True))), ["latitude"], 10
    )
    _assert_same_rotation(rows[QUATERNION].iloc[0], _about_up(np.array([44.5]))[0])


@pytest.mark.parametrize("angle", ["roll", "yaw"])
def test_an_angle_crossing_180_degrees_averages_to_180_and_not_to_zero(angle):
    # 176, 177, ... 185 degrees, reported between -180 and 180: the mean is 180.5.
    turned = np.radians(176.0 + np.arange(10))
    reported = np.arctan2(np.sin(turned), np.cos(turned))
    rows = resample_rows(_samples(**{angle: reported}), ["latitude"], 10)
    assert np.degrees(rows[angle].iloc[0]) == pytest.approx(-179.5)


def test_a_row_without_attitude_samples_stays_empty():
    quaternions = _about_up(np.full(30, 40.0))
    samples = _samples(**dict(zip(QUATERNION, quaternions.T, strict=True)), yaw=np.full(30, 1.0))
    samples.iloc[10:20] = np.nan
    rows = resample_rows(samples, ["latitude"], 10)
    assert rows[[*QUATERNION, "yaw"]].isna().all(axis=1).to_list() == [False, True, False]


# One attitude, as each phone reports it: lying face up, its top edge pointing east and raised by
# 30 degrees. All of these numbers are worked out by hand from that description.
HALF = np.sqrt(0.5)
C15, S15 = np.cos(np.radians(15.0)), np.sin(np.radians(15.0))
# East-north-up. The phone's y axis turns from north to east, -90 degrees about up.
EAST_NORTH_UP = [HALF * C15, HALF * S15, -HALF * S15, -HALF * C15]
# North-west-up. Its x axis points south, 180 degrees about up.
NORTH_WEST_UP = [0.0, 0.0, S15, C15]

ANDROID = {"platform": "android", "appVersion": "1.46.0", "standardisation": "true"}
IPHONE = {"platform": "ios", "appVersion": "1.46", "standardisation": "true"}


def _write_recording(folder: Path, metadata: dict, quaternion, roll=0.0, pitch=0.0, yaw=0.0):
    """A stationary 301 s recording at 1 Hz with every file `clean_phone_data` needs."""
    seconds = np.arange(0.5, 302.0)

    def write(name: str, **columns):
        stamps = START.value + (seconds * 1e9).astype("int64")
        frame = pd.DataFrame({"time": stamps, "seconds_elapsed": seconds})
        frame.assign(**columns).to_csv(folder / f"{name}.csv", index=False)

    for sensor in ("Gyroscope", "Magnetometer", "Gravity", "TotalAcceleration"):
        write(sensor, x=0.0, y=0.0, z=0.0)
    write("Barometer", pressure=1013.0, relativeAltitude=0.0)
    write("LocationGps", latitude=0.0, longitude=0.0, altitude=0.0, speed=0.0, bearing=0.0)
    parts = dict(zip(QUATERNION, quaternion, strict=True))
    write("Orientation", **parts, roll=roll, pitch=pitch, yaw=yaw)
    pd.DataFrame([metadata]).to_csv(folder / "Metadata.csv", index=False)


def _assert_east_top_raised(rows: pd.DataFrame):
    _assert_same_rotation(rows[QUATERNION].iloc[0], EAST_NORTH_UP)
    angles = np.degrees(rows[["roll", "pitch", "yaw"]].iloc[0].to_numpy(dtype=float))
    np.testing.assert_allclose(angles, [0.0, -30.0, 90.0], atol=1e-6)


def test_android_attitude_is_already_east_north_up(tmp_path):
    _write_recording(tmp_path, ANDROID, EAST_NORTH_UP, 0.0, np.radians(-30), np.radians(90))
    _assert_east_top_raised(clean_phone_data(tmp_path))


@pytest.mark.parametrize(
    ("standardisation", "pitch", "yaw"), [("true", -30.0, 180.0), ("false", 30.0, -180.0)]
)
def test_iphone_attitude_is_turned_into_east_north_up(tmp_path, standardisation, pitch, yaw):
    # The app's setting changes the sign of an iPhone's pitch and yaw, but not its quaternion.
    metadata = IPHONE | {"standardisation": standardisation}
    _write_recording(tmp_path, metadata, NORTH_WEST_UP, 0.0, np.radians(pitch), np.radians(yaw))
    _assert_east_top_raised(clean_phone_data(tmp_path))


def test_an_iphone_quaternion_the_app_may_have_changed_is_refused(tmp_path):
    # From 1.51 on the setting changes quaternions too, in a way the app does not document.
    _write_recording(tmp_path, IPHONE | {"appVersion": "1.51"}, NORTH_WEST_UP)
    with pytest.raises(ValueError, match=r"1\.51"):
        clean_phone_data(tmp_path)


def test_an_iphone_quaternion_from_a_later_app_is_used_with_the_setting_off(tmp_path):
    metadata = IPHONE | {"appVersion": "1.51.2", "standardisation": "false"}
    _write_recording(tmp_path, metadata, NORTH_WEST_UP)
    _assert_east_top_raised(clean_phone_data(tmp_path))


def test_a_platform_whose_frame_is_unknown_is_refused(tmp_path):
    _write_recording(tmp_path, ANDROID | {"platform": "web"}, EAST_NORTH_UP)
    with pytest.raises(ValueError, match="web"):
        clean_phone_data(tmp_path)
