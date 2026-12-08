"""Clock conversion, resampling and windowing. Everything is seconds since boot."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

ROT = ["rot_x", "rot_y", "rot_z"]
UACC = ["uacc_x", "uacc_y", "uacc_z"]
GRAV = ["grav_x", "grav_y", "grav_z"]
QUAT = ["qw", "qx", "qy", "qz"]
# Channels used for analysis: rotation rate, user acceleration, gravity, plus magnitudes.
FEATURE_CHANNELS = ROT + UACC + GRAV + ["rot_mag", "uacc_mag"]


def mach_ticks_to_seconds(ticks: int, numer: int, denom: int) -> float:
    """Exact rational conversion of mach host ticks to seconds (mirrors MachTimebase)."""
    return float(Fraction(int(ticks) * int(numer), int(denom) * 1_000_000_000))


def audio_sample_times(n_samples: int, audio_timing: dict, blocks: pd.DataFrame | None = None,
                       sample_rate: float | None = None) -> np.ndarray:
    """Time (seconds since boot) of each audio sample.

    With `audio_blocks.csv`, each block is anchored to its own host time, so dropped
    audio or engine restarts don't accumulate drift. Without it, t0 + i / rate.
    """
    rate = float(sample_rate or audio_timing["sample_rate"])
    numer, denom = audio_timing["timebase_numer"], audio_timing["timebase_denom"]
    idx = np.arange(n_samples, dtype=np.float64)
    if blocks is None or blocks.empty:
        return audio_timing["first_sample_t"] + idx / rate
    b = blocks[blocks["host_time"] > 0]
    if b.empty:
        return audio_timing["first_sample_t"] + idx / rate
    starts = b["sample_index"].to_numpy()
    host_s = np.array([mach_ticks_to_seconds(h, numer, denom) for h in b["host_time"]])
    which = np.clip(np.searchsorted(starts, idx, side="right") - 1, 0, len(starts) - 1)
    return host_s[which] + (idx - starts[which]) / rate


def audio_drift_report(audio_timing: dict, blocks: pd.DataFrame | None, sample_rate: float) -> dict:
    """Compares block host times with the sample-count clock: dropped audio and drift."""
    if blocks is None or len(blocks) < 2:
        return {}
    numer, denom = audio_timing["timebase_numer"], audio_timing["timebase_denom"]
    host = np.array([mach_ticks_to_seconds(h, numer, denom) for h in blocks["host_time"]])
    by_count = host[0] + blocks["sample_index"].to_numpy() / sample_rate
    err = host - by_count
    st = blocks["engine_sample_time"].to_numpy()
    expected = np.diff(blocks["sample_index"].to_numpy())
    jumps = np.diff(st) != expected
    return {
        "blocks": int(len(blocks)),
        "final_drift_ms": float(err[-1] * 1000),
        "max_abs_drift_ms": float(np.max(np.abs(err)) * 1000),
        "engine_discontinuities": int(np.sum(jumps)),
    }


def add_magnitudes(motion: pd.DataFrame) -> pd.DataFrame:
    m = motion.copy()
    m["rot_mag"] = np.sqrt((m[ROT] ** 2).sum(axis=1))
    m["uacc_mag"] = np.sqrt((m[UACC] ** 2).sum(axis=1))
    return m


def rate_report(motion: pd.DataFrame, gap_factor: float = 3.0) -> dict:
    """Measured sample rate, jitter and gaps, overall and per bud."""
    def one(t: np.ndarray) -> dict:
        if len(t) < 3:
            return {"n": int(len(t))}
        dt = np.diff(t)
        med = float(np.median(dt[dt > 0])) if np.any(dt > 0) else float("nan")
        gaps = dt > gap_factor * med
        return {
            "n": int(len(t)),
            "duration_s": float(t[-1] - t[0]),
            "rate_hz_mean": float((len(t) - 1) / (t[-1] - t[0])),
            "rate_hz_median": 1.0 / med,
            "median_dt_ms": med * 1000,
            "jitter_std_ms": float(np.std(dt) * 1000),
            "p99_dt_ms": float(np.percentile(dt, 99) * 1000),
            "max_dt_ms": float(dt.max() * 1000),
            "n_gaps": int(gaps.sum()),
            "gap_total_s": float(dt[gaps].sum()),
            "n_duplicate_t": int(np.sum(dt == 0)),
            "n_backwards": int(np.sum(dt < 0)),
        }
    out = {"all": one(motion["t"].to_numpy())}
    for loc, g in motion.groupby("sensor_location"):
        out[str(loc)] = one(g["t"].to_numpy())
    # Count bud switches.
    loc = motion["sensor_location"].to_numpy()
    out["bud_switches"] = int(np.sum(loc[1:] != loc[:-1])) if len(loc) > 1 else 0
    return out


def primary_stream(motion: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """If samples come from more than one bud, keep the bud with the most samples.

    Mixing buds would splice two different sensors' frames; dropped samples become gaps.
    """
    # Most samples wins; ties go to the bud that appears first (mirrored in Swift).
    locs = motion["sensor_location"].tolist()
    order = {l: i for i, l in reversed(list(enumerate(locs)))}
    counts = motion["sensor_location"].value_counts().to_dict()
    loc = str(min(counts, key=lambda l: (-counts[l], order[l])))
    m = motion[motion["sensor_location"] == loc].sort_values("t", kind="stable")
    m = m.drop_duplicates(subset="t", keep="first").reset_index(drop=True)
    return m, loc


def fix_quaternion_hemisphere(q: np.ndarray) -> np.ndarray:
    """Flips signs so consecutive quaternions are in the same hemisphere (q ≡ -q)."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def resample(t: np.ndarray, x: np.ndarray, grid: np.ndarray, max_gap: float) -> np.ndarray:
    """Linear interpolation of x (n, c) onto grid. Grid points inside a gap longer than
    `max_gap`, or outside the data, become NaN."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    out = np.full((len(grid), x.shape[1]), np.nan)
    if len(t) < 2:
        return out
    for c in range(x.shape[1]):
        out[:, c] = np.interp(grid, t, x[:, c], left=np.nan, right=np.nan)
    n = len(t)
    j = np.searchsorted(t, grid, side="right")  # t[j-1] <= g < t[j]
    jl, jr = np.clip(j - 1, 0, n - 1), np.clip(j, 0, n - 1)
    on_sample = (j > 0) & np.isclose(grid, t[jl], rtol=0, atol=1e-9)
    in_range = (j > 0) & ((j < n) | on_sample)
    bad = ~in_range | ((j < n) & (t[jr] - t[jl] > max_gap) & ~on_sample)
    out[bad] = np.nan
    return out


def measured_rate(motion: pd.DataFrame) -> float:
    dt = np.diff(motion["t"].to_numpy())
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt))


def epoch(motion: pd.DataFrame, trials: pd.DataFrame, rate: float,
          pre: float = 0.5, post: float = 0.5, channels: list[str] | None = None,
          anchor: str = "t_cue", end: str = "t_end", gap_factor: float = 3.0,
          fixed_duration: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cuts fixed-length windows [anchor - pre, end + post] around each trial.

    All windows have the same length, set from the median trial duration unless
    `fixed_duration` is given. Returns (X (n, c, s), grid offsets (s,), valid mask (n,)).
    Windows containing any NaN (gap, out of range) are marked invalid.
    """
    channels = channels or FEATURE_CHANNELS
    m = add_magnitudes(motion) if any(c.endswith("_mag") for c in channels) else motion
    t = m["t"].to_numpy()
    x = m[channels].to_numpy(dtype=np.float64)
    dur = fixed_duration if fixed_duration is not None else float(np.median(trials[end] - trials[anchor]))
    n_s = int(round((pre + dur + post) * rate))
    offsets = -pre + np.arange(n_s) / rate
    max_gap = gap_factor / rate
    X = np.full((len(trials), len(channels), n_s), np.nan)
    for i, a in enumerate(trials[anchor].to_numpy()):
        X[i] = resample(t, x, a + offsets, max_gap).T
    valid = ~np.isnan(X).any(axis=(1, 2))
    return X, offsets, valid


def baseline_correct(X: np.ndarray, offsets: np.ndarray, until: float = 0.0) -> np.ndarray:
    """Subtracts each channel's mean over the pre-anchor period."""
    mask = offsets < until
    if not mask.any():
        return X
    return X - X[:, :, mask].mean(axis=2, keepdims=True)


def rms_envelope(audio: np.ndarray, times: np.ndarray, window_s: float, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Non-overlapping RMS envelope; returns (t_center, rms)."""
    w = max(1, int(round(window_s * rate)))
    n = len(audio) // w
    if n == 0:
        return np.array([]), np.array([])
    a = audio[: n * w].reshape(n, w).astype(np.float64)
    rms = np.sqrt((a ** 2).mean(axis=1))
    tc = times[: n * w].reshape(n, w).mean(axis=1)
    return tc, rms


def detect_onset(t: np.ndarray, signal: np.ndarray, t_from: float, t_to: float,
                 baseline: np.ndarray, k: float = 5.0) -> float | None:
    """First time in [t_from, t_to] where signal exceeds baseline mean + k·std."""
    if len(baseline) < 3:
        return None
    thr = float(np.mean(baseline) + k * max(np.std(baseline), 1e-9))
    sel = (t >= t_from) & (t <= t_to)
    idx = np.flatnonzero(sel & (signal > thr))
    return float(t[idx[0]]) if len(idx) else None
