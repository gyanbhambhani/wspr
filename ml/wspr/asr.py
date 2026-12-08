"""Whisper-mode ASR harness.

Final numbers always come from the shipping engine: the Swift CLI `wspr-asr-eval`
(same WhisperKit code, same pinned weights as the app). This module cuts utterances out
of sessions, applies optional preprocessing, calls the CLI and scores WER.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np

from .align import audio_sample_times
from .io import Session

REPO = Path(__file__).resolve().parents[2]
CORE = REPO / "mac" / "WsprCore"
DEFAULT_MODELS = [
    "openai_whisper-tiny.en",
    "openai_whisper-base.en",
    "openai_whisper-small.en",
    "openai_whisper-large-v3-v20240930_turbo_632MB",
]

_PUNCT = re.compile(r"[^\w\s']")


def normalize_text(s: str) -> str:
    """Lowercase, drop punctuation (keep apostrophes), collapse whitespace."""
    s = s.lower().replace("’", "'")
    s = _PUNCT.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def wer(refs: list[str], hyps: list[str]) -> float:
    """Corpus WER over normalized text (total errors / total reference words)."""
    r = [normalize_text(x) for x in refs]
    h = [normalize_text(x) for x in hyps]
    pairs = [(a, b) for a, b in zip(r, h) if a]
    if not pairs:
        return float("nan")
    return float(jiwer.wer([a for a, _ in pairs], [b if b else "<empty>" for _, b in pairs]))


# ------------------------------------------------------------- preprocessing

def gain_normalize(x: np.ndarray, target_dbfs: float = -20.0, peak_limit: float = 0.98) -> np.ndarray:
    """Scales to a target RMS level, without letting peaks exceed `peak_limit`."""
    x = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0
    if rms < 1e-7:
        return x
    g = 10 ** (target_dbfs / 20) / rms
    peak = float(np.max(np.abs(x)))
    if peak * g > peak_limit:
        g = peak_limit / peak
    return (x * g).astype(np.float32)


def vad_trim(x: np.ndarray, rate: float, frame_s: float = 0.02, pad_s: float = 0.15,
             min_db_above_floor: float = 6.0) -> np.ndarray:
    """Energy VAD tuned for low-energy speech: threshold relative to the clip's own noise
    floor (10th percentile frame energy), not an absolute level. Trims leading/trailing
    non-speech only; never cuts inside the utterance."""
    n = max(1, int(round(frame_s * rate)))
    k = len(x) // n
    if k < 3:
        return x
    frames = x[: k * n].reshape(k, n).astype(np.float64)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    floor, top = np.percentile(db, 10), np.percentile(db, 95)
    thr = floor + max(min_db_above_floor, 0.3 * (top - floor))
    active = np.flatnonzero(db > thr)
    if len(active) == 0:
        return x
    pad = int(round(pad_s / frame_s))
    a, b = max(0, active[0] - pad), min(k, active[-1] + 1 + pad)
    return x[a * n: b * n]


PREPROCESS = {
    "none": lambda x, r: x,
    "gain": lambda x, r: gain_normalize(x),
    "vad": lambda x, r: vad_trim(x, r),
    "gain+vad": lambda x, r: gain_normalize(vad_trim(x, r)),
}


# ------------------------------------------------------------- utterances

@dataclass
class Utterance:
    id: str
    session_id: str
    mode: str
    reference: str
    audio: np.ndarray
    rate: float
    t0: float = 0.0   # seconds since boot of the first sample in `audio`


def utterances(s: Session, pre: float = 0.2, post: float = 0.6) -> list[Utterance]:
    """Cuts each non-rest trial's audio from [t_cue - pre, t_end + post]."""
    t = audio_sample_times(len(s.audio), s.audio_timing, s.audio_blocks, s.audio_rate)
    out = []
    for _, tr in s.trials.iterrows():
        if tr["label"] == "rest":
            continue
        sel = (t >= tr["t_cue"] - pre) & (t <= tr["t_end"] + post)
        idx = np.flatnonzero(sel)
        if len(idx) == 0:
            continue
        out.append(Utterance(id=f"{s.session_id}#{int(tr['trial_idx'])}", session_id=s.session_id,
                             mode=s.mode, reference=str(tr["label"]), audio=s.audio[sel], rate=s.audio_rate,
                             t0=float(t[idx[0]])))
    return out


def write_wav16(path: Path, x: np.ndarray, rate: float) -> None:
    import struct
    pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
    r = int(round(rate))
    hdr = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, r, r * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm))
    path.write_bytes(hdr + pcm)


# ------------------------------------------------------------- CLI

def cli_path(build: bool = True) -> Path:
    env = os.environ.get("WSPR_ASR_EVAL")
    if env:
        return Path(env)
    p = CORE / ".build" / "release" / "wspr-asr-eval"
    if not p.exists() and build:
        subprocess.run(["swift", "build", "-c", "release", "--product", "wspr-asr-eval"], cwd=CORE, check=True)
    return p


def ensure_model(model: str) -> None:
    cli = cli_path()
    listing = subprocess.run([str(cli), "list"], capture_output=True, text=True, check=True).stdout
    for line in listing.splitlines():
        parts = line.split("\t")
        if parts[0] == model:
            if parts[-1] != "installed":
                subprocess.run([str(cli), "download", "--model", model], check=True)
            return
    raise ValueError(f"model {model} is not in the pinned manifest")


def transcribe(utts: list[Utterance], model: str, preprocess: str = "none") -> dict:
    """Runs the shipping engine on utterances. Returns the CLI output with references."""
    ensure_model(model)
    fn = PREPROCESS[preprocess]
    with tempfile.TemporaryDirectory() as td:
        items = []
        for i, u in enumerate(utts):
            p = Path(td) / f"{i:05d}.wav"
            write_wav16(p, fn(u.audio, u.rate), u.rate)
            items.append({"id": u.id, "wav": str(p)})
        (Path(td) / "items.json").write_text(json.dumps({"items": items}))
        out = Path(td) / "out.json"
        subprocess.run([str(cli_path()), "transcribe", "--model", model, "--input", str(Path(td) / "items.json"),
                        "--output", str(out), "--no-prep"], check=True)
        res = json.loads(out.read_text())
    by_id = {u.id: u for u in utts}
    for it in res["items"]:
        u = by_id[it["id"]]
        it.update(reference=u.reference, mode=u.mode, session_id=u.session_id)
    res["preprocess"] = preprocess
    return res
