"""Writes mac/WsprCore/Tests/WsprCoreTests/Fixtures/prep_parity.json: a quiet synthetic
utterance (int16) and the Python `prepare` output that Swift AudioPrep must match.

Usage: uv run python scripts/make_prep_fixture.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.asr import vad_trim
from wspr.whisperft.channel import prepare

OUT = Path(__file__).resolve().parents[2] / "mac/WsprCore/Tests/WsprCoreTests/Fixtures/prep_parity.json"


def main():
    r = 16000
    rng = np.random.default_rng(7)
    t = np.arange(int(0.6 * r)) / r
    burst = (0.02 * np.sin(2 * np.pi * 300 * t) * np.hanning(len(t)) + 0.004 * rng.standard_normal(len(t)))
    x = np.concatenate([0.0008 * rng.standard_normal(int(0.4 * r)), burst, 0.0008 * rng.standard_normal(int(0.5 * r))])
    xi = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
    xf = xi.astype(np.float32) / 32767
    trimmed = vad_trim(xf, r)
    y = prepare(xf, r)
    idx = np.linspace(0, len(y) - 1, 25).astype(int)
    OUT.write_text(json.dumps({
        "rate": r, "input_int16": xi.tolist(), "trimmed_len": len(trimmed), "out_len": len(y),
        "out_rms": float(np.sqrt(np.mean(y.astype(np.float64) ** 2))),
        "probe_idx": idx.tolist(), "probe_val": [float(y[i]) for i in idx],
    }))
    print(OUT, len(xi), "->", len(y))


if __name__ == "__main__":
    main()
