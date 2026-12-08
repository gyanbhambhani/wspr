"""Session loading and schema validation.

This is the Python half of the contract defined in SPEC.md section 4 and written by
`mac/WsprCore/Sources/WsprCore/SessionWriter.swift`.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import SCHEMA_VERSION
from .align import mach_ticks_to_seconds

MOTION_COLUMNS = [
    "t", "sensor_location",
    "qw", "qx", "qy", "qz",
    "rot_x", "rot_y", "rot_z",
    "uacc_x", "uacc_y", "uacc_z",
    "grav_x", "grav_y", "grav_z",
]
META_REQUIRED = [
    "schema_version", "session_id", "user_id", "mode", "airpods_model", "macos_version",
    "audio_sample_rate", "audio_channels", "prompt_set", "app_version", "notes",
]
MODES = {"voiced", "whisper", "mouthed", "mixed"}
SENSOR_LOCATIONS = {"left", "right", "default"}
REQUIRED_FILES = ["meta.json", "audio.wav", "audio_timing.json", "motion.csv", "events.jsonl"]


@dataclass
class Session:
    path: Path
    meta: dict
    motion: pd.DataFrame
    events: pd.DataFrame          # every non-discard event, with a `discarded` column
    audio: np.ndarray             # float32 in [-1, 1], mono
    audio_rate: float
    audio_timing: dict
    audio_blocks: pd.DataFrame | None
    warnings: list[str] = field(default_factory=list)

    @property
    def session_id(self) -> str:
        return self.meta["session_id"]

    @property
    def mode(self) -> str:
        return self.meta["mode"]

    @property
    def trials(self) -> pd.DataFrame:
        """Prompted trials (including `rest`), discarded ones excluded."""
        ev = self.events
        if ev.empty:
            return ev
        return ev[(ev["kind"] == "trial") & ~ev["discarded"]].reset_index(drop=True)

    def calibration(self, label: str) -> pd.Series | None:
        ev = self.events
        if ev.empty:
            return None
        rows = ev[(ev["kind"] == "calibration") & (ev["label"] == label)]
        return None if rows.empty else rows.iloc[0]


class SessionError(Exception):
    pass


def read_wav_pcm16(path: Path) -> tuple[np.ndarray, int, list[str]]:
    """Reads a 16-bit PCM WAV, tolerating a stale header after a crash.

    The writer rewrites header sizes about once a second, so after a crash the header
    may undercount the data. We trust the file length instead and warn on mismatch.
    """
    warnings: list[str] = []
    raw = Path(path).read_bytes()
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise SessionError(f"{path}: not a RIFF/WAVE file")
    pos = 12
    fmt = None
    data_off = data_len = None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        clen = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", raw[body:body + 16])
        elif cid == b"data":
            data_off, data_len = body, clen
            break
        pos = body + clen + (clen & 1)
    if fmt is None or data_off is None:
        raise SessionError(f"{path}: missing fmt or data chunk")
    audio_format, channels, rate, _, _, bits = fmt
    if audio_format != 1 or bits != 16:
        raise SessionError(f"{path}: expected 16-bit PCM, got format={audio_format} bits={bits}")
    actual = len(raw) - data_off
    if actual != data_len:
        warnings.append(
            f"audio.wav header says {data_len} data bytes but file has {actual} "
            "(likely an unclean stop); using file length")
    n = actual // (2 * channels)
    x = np.frombuffer(raw, dtype="<i2", count=n * channels, offset=data_off)
    x = x.reshape(-1, channels)[:, 0].astype(np.float32) / 32767.0
    return x, rate, warnings


def _read_events(path: Path) -> pd.DataFrame:
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            # A crash can leave a partial final line; anything else is corruption.
            if i == len(path.read_text().splitlines()) - 1:
                continue
            raise SessionError(f"{path}:{i + 1}: bad JSON: {e}") from e
    cols = ["kind", "trial_idx", "label", "mode", "t_fixation", "t_cue", "t_start", "t_end", "t"]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    discards = set(df.loc[df["kind"] == "discard", "trial_idx"].dropna().astype(int))
    df = df[df["kind"] != "discard"].reset_index(drop=True)
    df["discarded"] = df["trial_idx"].apply(lambda v: pd.notna(v) and int(v) in discards).astype(bool)
    return df


def load_session(path: str | Path) -> Session:
    """Loads a session directory. Raises SessionError on contract violations."""
    path = Path(path)
    missing = [f for f in REQUIRED_FILES if not (path / f).exists()]
    if missing:
        raise SessionError(f"{path}: missing files {missing}")

    meta = json.loads((path / "meta.json").read_text())
    absent = [k for k in META_REQUIRED if k not in meta]
    if absent:
        raise SessionError(f"meta.json missing keys {absent}")
    if meta["schema_version"] != SCHEMA_VERSION:
        raise SessionError(
            f"schema_version {meta['schema_version']} != supported {SCHEMA_VERSION}")
    if meta["mode"] not in MODES:
        raise SessionError(f"meta.json mode {meta['mode']!r} not in {sorted(MODES)}")

    motion = pd.read_csv(path / "motion.csv", on_bad_lines="skip")
    if list(motion.columns) != MOTION_COLUMNS:
        raise SessionError(f"motion.csv columns {list(motion.columns)} != {MOTION_COLUMNS}")
    motion = motion.dropna().reset_index(drop=True)  # a crash can truncate the last row
    bad_loc = set(motion["sensor_location"]) - SENSOR_LOCATIONS
    if bad_loc:
        raise SessionError(f"motion.csv has unknown sensor_location values {bad_loc}")

    audio_timing = json.loads((path / "audio_timing.json").read_text())
    for k in ["first_sample_host_time", "timebase_numer", "timebase_denom", "first_sample_t"]:
        if k not in audio_timing:
            raise SessionError(f"audio_timing.json missing {k}")

    audio, rate, warnings = read_wav_pcm16(path / "audio.wav")
    if abs(rate - float(meta["audio_sample_rate"])) > 0.5:
        raise SessionError(f"audio.wav rate {rate} != meta audio_sample_rate {meta['audio_sample_rate']}")

    blocks = None
    if (path / "audio_blocks.csv").exists():
        blocks = pd.read_csv(path / "audio_blocks.csv").dropna().astype("int64")

    return Session(path=path, meta=meta, motion=motion, events=_read_events(path / "events.jsonl"),
                   audio=audio, audio_rate=float(rate), audio_timing=audio_timing,
                   audio_blocks=blocks, warnings=warnings)


def validate_session(path: str | Path) -> tuple[list[str], list[str]]:
    """Returns (errors, warnings). An empty error list means the session passes."""
    errors: list[str] = []
    try:
        s = load_session(path)
    except (SessionError, OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        return [str(e)], []
    warnings = list(s.warnings)

    t = s.motion["t"].to_numpy()
    if len(t) < 10:
        errors.append(f"motion.csv has only {len(t)} samples")
    elif np.any(np.diff(t) < 0):
        errors.append(f"motion timestamps go backwards {int(np.sum(np.diff(t) < 0))} times")

    at = s.audio_timing
    recomputed = mach_ticks_to_seconds(at["first_sample_host_time"], at["timebase_numer"], at["timebase_denom"])
    if abs(recomputed - at["first_sample_t"]) > 1e-6:
        errors.append(f"audio_timing first_sample_t {at['first_sample_t']} != recomputed {recomputed}")

    trials = s.trials
    if trials.empty:
        errors.append("no trials in events.jsonl")
    else:
        for col in ["t_cue", "t_start", "t_end"]:
            if trials[col].isna().any():
                errors.append(f"trials missing {col}")
        if (trials["t_end"] <= trials["t_start"]).any():
            errors.append("trial with t_end <= t_start")
        if len(t):
            outside = ((trials["t_start"] < t[0]) | (trials["t_end"] > t[-1])).sum()
            if outside:
                warnings.append(f"{outside} trials fall outside the motion recording")
        audio_end = at["first_sample_t"] + len(s.audio) / s.audio_rate
        if (trials["t_end"] > audio_end + 0.5).any():
            warnings.append("some trials extend past the end of audio.wav")
    if s.calibration("nod") is None:
        warnings.append("no nod calibration event; alignment check unavailable")
    return errors, warnings
