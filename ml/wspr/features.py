"""Handcrafted per-channel motion features for the sklearn baselines."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

DEFAULT_BANDS = [(0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 50.0)]


def usable_bands(rate: float, bands=DEFAULT_BANDS) -> list[tuple[float, float]]:
    """Bands strictly below Nyquist; the top band is clipped to Nyquist."""
    nyq = rate / 2
    out = []
    for lo, hi in bands:
        if lo >= nyq * 0.95:
            continue
        out.append((lo, min(hi, nyq * 0.95)))
    return out


def window_features(X: np.ndarray, rate: float, bands=None) -> tuple[np.ndarray, list[str]]:
    """X: (n, c, s) → (n, f). Per channel: mean, std, range, RMS of first difference,
    and log band power in each band below Nyquist."""
    n, c, s = X.shape
    bands = usable_bands(rate) if bands is None else bands
    feats = [X.mean(axis=2), X.std(axis=2), X.max(axis=2) - X.min(axis=2),
             np.sqrt((np.diff(X, axis=2) ** 2).mean(axis=2))]
    names = ["mean", "std", "range", "diff_rms"]
    if bands:
        f, p = welch(X, fs=rate, nperseg=min(s, max(8, int(rate))), axis=2)
        for lo, hi in bands:
            sel = (f >= lo) & (f < hi)
            bp = p[:, :, sel].sum(axis=2) if sel.any() else np.zeros((n, c))
            feats.append(np.log10(bp + 1e-12))
            names.append(f"bp_{lo:g}_{hi:g}")
    F = np.stack(feats, axis=2).reshape(n, -1)
    return F, names
