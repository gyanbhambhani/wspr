"""Motion window datasets for silent-mode training, with the exact preprocessing the app
reproduces in Swift (see MotionPreprocessor.swift)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .align import FEATURE_CHANNELS, ROT, GRAV, add_magnitudes, primary_stream, resample


@dataclass
class WindowSpec:
    """How a motion window is built. Shared contract between Python and Swift."""
    rate: float                       # Hz, resampling grid
    pre: float = 0.5                  # seconds before the anchor (baseline period)
    duration: float = 2.5             # seconds after the anchor
    channels: list[str] = field(default_factory=lambda: list(FEATURE_CHANNELS))
    gap_factor: float = 3.0

    @property
    def n_samples(self) -> int:
        return int(round((self.pre + self.duration) * self.rate))

    @property
    def offsets(self) -> np.ndarray:
        return -self.pre + np.arange(self.n_samples) / self.rate

    def to_json(self) -> dict:
        d = asdict(self)
        d["n_samples"] = self.n_samples
        return d

    @staticmethod
    def from_json(d: dict) -> "WindowSpec":
        return WindowSpec(rate=d["rate"], pre=d["pre"], duration=d["duration"], channels=list(d["channels"]),
                          gap_factor=d.get("gap_factor", 3.0))


def make_window(motion: pd.DataFrame, anchor: float, spec: WindowSpec, primary: bool = True) -> np.ndarray | None:
    """One window (channels, samples), baseline-corrected on the pre period. None if the
    window has a gap or runs off the data. Swift: MotionPreprocessor.window(...)."""
    m = primary_stream(motion)[0] if primary else motion.sort_values("t")
    m = add_magnitudes(m)
    t = m["t"].to_numpy()
    x = m[spec.channels].to_numpy(dtype=np.float64)
    w = resample(t, x, anchor + spec.offsets, spec.gap_factor / spec.rate).T
    if np.isnan(w).any():
        return None
    base = w[:, spec.offsets < 0]
    if base.shape[1]:
        w = w - base.mean(axis=1, keepdims=True)
    return w


def windows_for_anchors(motion: pd.DataFrame, anchors: np.ndarray, spec: WindowSpec) -> tuple[np.ndarray, np.ndarray]:
    m = add_magnitudes(primary_stream(motion)[0])
    out, ok = [], []
    for a in anchors:
        w = make_window(m, float(a), spec, primary=False)
        ok.append(w is not None)
        if w is not None:
            out.append(w)
    X = np.stack(out) if out else np.empty((0, len(spec.channels), spec.n_samples))
    return X, np.array(ok, dtype=bool)


@dataclass
class LabeledWindows:
    X: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    weights: np.ndarray

    def __len__(self):
        return len(self.labels)

    @staticmethod
    def concat(parts: list["LabeledWindows"]) -> "LabeledWindows":
        parts = [p for p in parts if len(p)]
        return LabeledWindows(np.concatenate([p.X for p in parts]), np.concatenate([p.labels for p in parts]),
                              np.concatenate([p.groups for p in parts]), np.concatenate([p.weights for p in parts]))


def prompted_windows(sessions, spec: WindowSpec, vocab: list[str] | None = None) -> LabeledWindows:
    """Windows anchored at each trial's cue."""
    parts = []
    for s in sessions:
        tr = s.trials
        if vocab is not None:
            tr = tr[tr["label"].isin(vocab)]
        X, ok = windows_for_anchors(s.motion, tr["t_cue"].to_numpy(), spec)
        labels = tr["label"].to_numpy()[ok]
        parts.append(LabeledWindows(X, labels, np.full(len(labels), s.session_id), np.ones(len(labels))))
    return LabeledWindows.concat(parts) if parts else LabeledWindows(
        np.empty((0, len(spec.channels), spec.n_samples)), np.array([]), np.array([]), np.array([]))


def head_noise_channel_idx(spec: WindowSpec) -> list[int]:
    return [i for i, c in enumerate(spec.channels) if c in ROT + GRAV]


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
