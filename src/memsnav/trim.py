"""Cut the start and the end off every recording, so that a release doesn't show anyone's home.

Most drives start or end at a home. `memsnav trim` writes copies of the raw recordings without those
parts, and `memsnav preprocess` and `memsnav package` then work from the copies. The originals are
only read. What is left keeps its real coordinates and timestamps, byte for byte.

**What is hidden.** Every place where a recording starts or ends, without asking which of them are
homes. Places within :data:`SAME_PLACE_KM` of each other count as one, so that several homes in a
neighbourhood, or one home with several parking spots, get one zone around all of them.

**Why not a fixed time.** Ten minutes can be 10 km, or a jam at the end of the street. A recording is
cut where it leaves the zone of its start for good, and where it first reaches the zone of its end.

**Why the zones are off centre.** Tracks that all stop on one circle give away its centre, which is
the home. So a zone's centre is moved by up to :data:`MAX_SHIFT_KM` and every cut is moved on by up to
:data:`MAX_EXTRA_KM` along the road, both drawn from a private key. The same key gives the same cuts.
Use one key for all releases: two releases with different cuts show more together than either alone.

**Every sensor is cut, not only the GNSS.** The inertial data of the missing part would lead back to
the start by dead reckoning.

**A drive that only passes a zone of another recording is left whole.** It doesn't show that anything
is there, whereas a hole in it would.

What remains visible is the time at which a recording was started, in its name and `Metadata.csv`,
and so about how long the drive took to its first published fix.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

#: No fix this close to the start or end of its own recording is ever published.
CLEARANCE_KM = 3.0

#: Starts and ends within this distance of each other share a zone.
SAME_PLACE_KM = 3.0

#: How far a zone's centre may be moved from the middle of the places in it.
MAX_SHIFT_KM = 1.0

#: How much further along the road than the edge of the zone a cut may be.
MAX_EXTRA_KM = 2.0

#: Fixes with a worse advertised accuracy don't decide where a recording starts, ends or is cut.
MAX_ACCURACY_M = 100.0

MINIMUM_KEY_BYTES = 16

#: Files with positions, the one to trust most first. All of them are published.
LOCATION_FILES = ("LocationGps.csv", "Location.csv", "LocationNetwork.csv")

#: Files in a recording directory that are metadata rather than sensor streams.
METADATA_FILES = frozenset({"Metadata.csv", "Annotation.csv", "StudyMetadata.json"})

#: Those of them that have no samples to cut.
UNCUT_FILES = frozenset({"Metadata.csv", "StudyMetadata.json"})

#: Written beside the trimmed recordings. `memsnav package` refuses recordings without it.
TRIM_RECORD = "TRIM.json"

EARTH_RADIUS_KM = 6371.0

#: The files are large, and may be on a network drive.
BUFFER_BYTES = 8 << 20


@dataclass(frozen=True)
class Track:
    """The usable fixes of one recording, in time order. WGS84 degrees, UTC nanoseconds."""

    time_ns: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray

    def distance_km(self, place: tuple[float, float]) -> np.ndarray:
        """Distance of every fix from a place."""
        return distance_km(self.latitude, self.longitude, *place)

    def travelled_km(self) -> np.ndarray:
        """Distance along the track from its first fix to every fix."""
        steps = distance_km(
            self.latitude[:-1], self.longitude[:-1], self.latitude[1:], self.longitude[1:]
        )
        return np.concatenate(([0.0], np.cumsum(steps)))

    def end_point(self, index: int) -> tuple[float, float]:
        """The first fix (index 0) or the last one (index -1)."""
        return float(self.latitude[index]), float(self.longitude[index])


@dataclass(frozen=True)
class Zone:
    """A circle that hides the places where recordings start or end."""

    centre: tuple[float, float]
    radius_km: float
    places: list[tuple[float, float]]


@dataclass(frozen=True)
class Window:
    """The part of a recording that is published, both ends included. UTC nanoseconds."""

    first_ns: int
    last_ns: int


def distance_km(latitude_a, longitude_a, latitude_b, longitude_b):
    """Great-circle distance between points in degrees."""
    phi_a, phi_b = np.radians(latitude_a), np.radians(latitude_b)
    half_dphi = (phi_b - phi_a) / 2
    half_dlambda = np.radians(np.subtract(longitude_b, longitude_a)) / 2
    chord = np.sin(half_dphi) ** 2 + np.cos(phi_a) * np.cos(phi_b) * np.sin(half_dlambda) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(chord))


def has_rows(path: Path) -> bool:
    """True when a CSV exists and has a line after its header."""
    if not path.is_file():
        return False
    with open(path, "rb") as handle:
        handle.readline()
        return bool(handle.readline().strip())


def is_empty_recording(recording: Path) -> bool:
    """True when a recording directory holds no sensor stream with any rows."""
    return not any(
        path.stat().st_size > 0 and path.name not in METADATA_FILES
        for path in recording.glob("*.csv")
    )


def read_track(recording: Path) -> Track | None:
    """The fixes that decide a recording's cuts, or None if it has none."""
    for name in LOCATION_FILES:
        path = recording / name
        if not has_rows(path):
            continue
        fixes = pd.read_csv(path, usecols=["time", "latitude", "longitude", "horizontalAccuracy"])
        fixes = fixes[fixes["horizontalAccuracy"] < MAX_ACCURACY_M].dropna().sort_values("time")
        if len(fixes) >= 2:
            return Track(
                fixes["time"].to_numpy(dtype=np.int64),
                fixes["latitude"].to_numpy(),
                fixes["longitude"].to_numpy(),
            )
    return None


def draw(key: bytes, purpose: str) -> float:
    """A number from 0 up to 1 that depends only on the key and the purpose."""
    digest = hmac.new(key, purpose.encode(), hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def group_places(places: list[tuple[float, float]]) -> list[int]:
    """The group of every place: any two within `SAME_PLACE_KM`, directly or in steps, share one."""
    groups = list(range(len(places)))
    for i, place in enumerate(places):
        for j in range(i):
            if groups[i] != groups[j] and distance_km(*place, *places[j]) < SAME_PLACE_KM:
                old, new = groups[i], groups[j]
                groups = [new if group == old else group for group in groups]
    return groups


def make_zone(places: list[tuple[float, float]], name: str, key: bytes) -> Zone:
    """A zone that keeps `CLEARANCE_KM` around all the places, with its centre moved."""
    latitude, longitude = np.mean(places, axis=0)
    spread = max(float(distance_km(latitude, longitude, *place)) for place in places)
    shift = MAX_SHIFT_KM * np.sqrt(draw(key, f"{name} shift"))
    direction = 2 * np.pi * draw(key, f"{name} direction")
    north = np.degrees(shift * np.cos(direction) / EARTH_RADIUS_KM)
    east = np.degrees(shift * np.sin(direction) / EARTH_RADIUS_KM / np.cos(np.radians(latitude)))
    return Zone(
        (float(latitude + north), float(longitude + east)),
        CLEARANCE_KM + MAX_SHIFT_KM + spread,
        places,
    )


def make_zones(tracks: dict[str, Track], key: bytes) -> dict[str, tuple[Zone, Zone]]:
    """The zones of the start and of the end of every recording."""
    names = sorted(tracks)
    places = [tracks[name].end_point(index) for name in names for index in (0, -1)]
    groups = group_places(places)
    zones = {}
    for group in set(groups):
        members = [i for i, other in enumerate(groups) if other == group]
        # Named after its first member, so that the draw stays the same as recordings are added.
        first = f"{names[members[0] // 2]} {members[0] % 2}"
        zones[group] = make_zone([places[i] for i in members], first, key)
    return {name: (zones[groups[2 * i]], zones[groups[2 * i + 1]]) for i, name in enumerate(names)}


def find_window(name: str, track: Track, start: Zone, end: Zone, key: bytes) -> Window | None:
    """What to keep of a recording, or None if nothing of it is far enough from both its ends."""
    travelled = track.travelled_km()
    halfway = travelled <= travelled[-1] / 2
    in_start = track.distance_km(start.centre) < start.radius_km
    in_end = track.distance_km(end.centre) < end.radius_km
    leaves = np.flatnonzero(in_start & halfway)[-1]
    arrives = np.flatnonzero(in_end & ~halfway)[0]
    first_km = travelled[leaves] + MAX_EXTRA_KM * draw(key, f"{name} start")
    last_km = travelled[arrives] - MAX_EXTRA_KM * draw(key, f"{name} end")
    kept = np.flatnonzero((travelled > first_km) & (travelled < last_km) & ~in_start & ~in_end)
    if len(kept) < 2:
        return None
    return Window(int(track.time_ns[kept[0]]), int(track.time_ns[kept[-1]]))


def copy_rows(source: Path, target: Path, window: Window, zones: tuple[Zone, Zone]) -> None:
    """
    Copy the rows of a sensor file that lie in the window, unchanged.

    A phone can report a position that it stored earlier. So a file with positions also loses every
    row inside the recording's own zones, whatever its time.
    """
    with open(source, "rb", BUFFER_BYTES) as rows, open(target, "wb", BUFFER_BYTES) as kept:
        header = rows.readline()
        kept.write(header)
        if not header.strip():
            return
        columns = next(csv.reader([header.decode()]))
        if columns[0] != "time":
            raise ValueError(f"{source.name} has no time in its first column, so it can't be cut")
        has_position = "latitude" in columns
        for row in rows:
            if not row.strip():
                continue
            if not window.first_ns <= int(row.split(b",", 1)[0]) <= window.last_ns:
                continue
            if has_position:
                values = row.split(b",")
                latitude = float(values[columns.index("latitude")])
                longitude = float(values[columns.index("longitude")])
                if any(distance_km(latitude, longitude, *z.centre) < z.radius_km for z in zones):
                    continue
            kept.write(row)


def check_clearance(recording: Path, zones: tuple[Zone, Zone]) -> None:
    """
    Read a trimmed recording back and make sure that it stays clear of its start and end.

    Raises
    ------
    ValueError
        If any fix in any of its files is within `CLEARANCE_KM`.
    """
    for name in LOCATION_FILES:
        if not has_rows(recording / name):
            continue
        fixes = pd.read_csv(recording / name, usecols=["latitude", "longitude"])
        for zone in zones:
            for place in zone.places:
                nearest = distance_km(fixes["latitude"], fixes["longitude"], *place).min()
                if nearest < CLEARANCE_KM:
                    raise ValueError(f"{recording.name}/{name} still comes too close to an end")


def trim_recording(source: Path, target: Path, window: Window, zones: tuple[Zone, Zone]) -> None:
    """Write the trimmed copy of one recording. Files that aren't part of a recording are left out."""
    target.mkdir()
    for path in sorted(source.iterdir()):
        if path.name in UNCUT_FILES:
            shutil.copyfile(path, target / path.name)
        elif path.is_file() and path.suffix == ".csv":
            copy_rows(path, target / path.name, window, zones)
    check_clearance(target, zones)


def read_key(path: Path) -> bytes:
    """
    The private key that the cuts are drawn from.

    Raises
    ------
    ValueError
        If the file holds too little to be a key.
    """
    key = path.read_bytes().strip()
    if len(key) < MINIMUM_KEY_BYTES:
        raise ValueError(f"{path} must hold at least {MINIMUM_KEY_BYTES} random bytes")
    return key


def copy_empty_recording(source: Path, target: Path) -> None:
    """Copy a recording that has no sensor data, and so nothing to cut."""
    target.mkdir()
    for path in sorted(source.iterdir()):
        if path.name in METADATA_FILES or path.suffix == ".csv":
            shutil.copyfile(path, target / path.name)


def trim(raw: Path, out: Path, key: bytes) -> dict[str, Window | None]:
    """
    Write a trimmed copy of every recording under `raw` into `out`.

    Parameters
    ----------
    raw : Path
        Directory of raw recordings, one sub-directory each. Only read.
    out : Path
        Directory for the copies. Must be empty or absent, and outside `raw`.
    key : bytes
        The private key, from `read_key`. Never publish it.

    Returns
    -------
    dict[str, Window | None]
        What was kept of each recording with sensor data. None means that there is no copy,
        because nothing in the recording is known to be far enough from its ends.
    """
    if out.resolve().is_relative_to(raw.resolve()):
        raise ValueError(f"{out} is inside {raw}, which must stay as it is")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    recordings = sorted(path for path in raw.iterdir() if path.is_dir())
    tracks = {path.name: track for path in recordings if (track := read_track(path)) is not None}
    zones = make_zones(tracks, key)
    windows: dict[str, Window | None] = {}
    for recording in recordings:
        name = recording.name
        if is_empty_recording(recording):
            copy_empty_recording(recording, out / name)
            print(f"{name}: no sensor data, copied")
            continue
        window = None
        if name in tracks:
            window = find_window(name, tracks[name], *zones[name], key)
        windows[name] = window
        if window is None:
            print(f"{name}: withheld, nothing in it is known to be clear of its ends")
            continue
        trim_recording(recording, out / name, window, zones[name])
        print(f"{name}: kept {(window.last_ns - window.first_ns) / 60e9:.0f} min")
    write_record(out, windows)
    return windows


def write_record(out: Path, windows: dict[str, Window | None]) -> None:
    """Write `TRIM.json`: which part of each recording is in the copies, and which are withheld."""
    record = {
        "kept": {
            name: [window.first_ns, window.last_ns]
            for name, window in windows.items()
            if window is not None
        },
        "withheld": [name for name, window in windows.items() if window is None],
    }
    (out / TRIM_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def read_windows(trimmed: Path) -> dict[str, Window]:
    """
    What `memsnav trim` kept of each recording in a directory of copies.

    Raises
    ------
    ValueError
        If the directory isn't an output of `memsnav trim`.
    """
    path = trimmed / TRIM_RECORD
    if not path.is_file():
        raise ValueError(
            f"{trimmed} has no {TRIM_RECORD}, so its recordings may show where people live. "
            "Run `memsnav trim` and package its output."
        )
    kept = json.loads(path.read_text(encoding="utf-8"))["kept"]
    return {name: Window(*span) for name, span in kept.items()}
