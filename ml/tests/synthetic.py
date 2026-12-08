"""Fake sessions with known signals, written in the exact on-disk format."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NUMER, DENOM = 125, 3  # Apple Silicon: 24 MHz ticks


def seconds_to_ticks(t: float) -> int:
    return int(round(t * 1e9 * DENOM / NUMER))


def ticks_to_seconds(k: int) -> float:
    return k * NUMER / DENOM / 1e9


@dataclass
class Truth:
    path: Path
    rate: float
    nod_peak_t: float
    nod_cue_t: float
    labels: list[str]
    audio_first_t: float
    burst_times: list[float]


def _bump(t, center, width):
    return np.exp(-0.5 * ((t - center) / width) ** 2)


MOTION_KEYS = ["rot_x", "rot_y", "rot_z", "uacc_x", "uacc_y", "uacc_z"]


def label_template(label: str) -> list[tuple[str, float, float, float]]:
    """Deterministic per-label pattern: 2–3 bumps (channel, offset after cue, width, sign)."""
    import zlib
    r = np.random.default_rng(zlib.crc32(label.encode()))
    return [(MOTION_KEYS[r.integers(len(MOTION_KEYS))], float(r.uniform(0.3, 1.4)),
             float(r.uniform(0.08, 0.2)), float(r.choice([-1, 1]))) for _ in range(int(r.integers(2, 4)))]


def write_wav(path: Path, x: np.ndarray, rate: int, header_bytes: int | None = None):
    pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
    n = len(pcm) if header_bytes is None else header_bytes
    hdr = b"RIFF" + struct.pack("<I", 36 + n) + b"WAVE" + b"fmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", n)
    path.write_bytes(hdr + pcm)


def make_session(root: Path, session_id: str = "20260101-000000_synth_mouthed", mode: str = "mouthed",
                 labels=("yes", "no", "rest"), reps: int = 10, rate: float = 25.0,
                 jitter_s: float = 0.002, signal: float = 1.0, noise: float = 0.01,
                 seed: int = 0, nod_latency: float = 0.4, audio_rate: int = 16000,
                 t0: float = 1000.0, discard: list[int] = (), gap: tuple[float, float] | None = None,
                 audio_lead: float = 0.2) -> Truth:
    rng = np.random.default_rng(seed)
    d = Path(root) / session_id
    d.mkdir(parents=True)

    # Protocol timeline (seconds since boot).
    events = []
    still0 = t0 + 1.0
    events.append({"kind": "calibration", "label": "still", "mode": mode,
                   "t_cue": still0, "t_start": still0, "t_end": still0 + 5.0})
    nod_cue = still0 + 5.0
    events.append({"kind": "calibration", "label": "nod", "mode": mode,
                   "t_cue": nod_cue, "t_start": nod_cue, "t_end": nod_cue + 3.0})
    t = nod_cue + 4.5
    order = []
    for _ in range(reps):
        order += list(rng.permutation(labels))
    trials = []
    for i, lab in enumerate(order):
        fix = t
        cue = fix + 1.0
        end = cue + 2.0
        ev = {"kind": "trial", "trial_idx": i, "label": str(lab), "mode": mode,
              "t_fixation": fix, "t_cue": cue, "t_start": cue, "t_end": end}
        events.append(ev)
        trials.append(ev)
        t = end + rng.uniform(0.8, 1.5)
    t_stop = t + 1.0
    for i in discard:
        events.append({"kind": "discard", "trial_idx": i, "label": "discard", "t": t_stop})

    # Motion with jittered timestamps.
    n = int((t_stop - t0) * rate)
    mt = t0 + np.arange(n) / rate + rng.normal(0, jitter_s, n)
    mt = np.sort(mt)
    if gap is not None:
        keep = (mt < gap[0]) | (mt > gap[1])
        mt = mt[keep]
    n = len(mt)
    ch = {k: rng.normal(0, noise, n) for k in
          ["rot_x", "rot_y", "rot_z", "uacc_x", "uacc_y", "uacc_z"]}
    nod_peak = nod_cue + nod_latency
    ch["rot_x"] += 1.0 * _bump(mt, nod_peak, 0.08)
    for ev in trials:
        lab = ev["label"]
        if lab not in ("yes", "no", "rest"):
            jitter = rng.normal(0, 0.05)
            for key, off, width, sign in label_template(lab):
                ch[key] += sign * signal * 0.05 * _bump(mt, ev["t_cue"] + off + jitter, width)
        if ev["label"] == "yes":
            ch["uacc_z"] += signal * 0.05 * _bump(mt, ev["t_cue"] + 0.6, 0.15)
        elif ev["label"] == "no":
            ch["uacc_y"] += signal * 0.05 * _bump(mt, ev["t_cue"] + 0.4, 0.1)
            ch["uacc_y"] += signal * 0.05 * _bump(mt, ev["t_cue"] + 1.0, 0.1)
    grav = np.tile([0.0, 0.0, -1.0], (n, 1)) + rng.normal(0, noise / 10, (n, 3))
    with open(d / "motion.csv", "w") as f:
        f.write("t,sensor_location,qw,qx,qy,qz,rot_x,rot_y,rot_z,uacc_x,uacc_y,uacc_z,grav_x,grav_y,grav_z\n")
        for i in range(n):
            f.write(f"{mt[i]:.6f},left,1,0,0,0,{ch['rot_x'][i]:.9g},{ch['rot_y'][i]:.9g},{ch['rot_z'][i]:.9g},"
                    f"{ch['uacc_x'][i]:.9g},{ch['uacc_y'][i]:.9g},{ch['uacc_z'][i]:.9g},"
                    f"{grav[i, 0]:.9g},{grav[i, 1]:.9g},{grav[i, 2]:.9g}\n")

    # Audio: quiet noise + 100 ms tone bursts 300 ms after each word cue.
    first_ticks = seconds_to_ticks(t0 + audio_lead)
    a0 = ticks_to_seconds(first_ticks)
    na = int((t_stop - a0) * audio_rate)
    at = a0 + np.arange(na) / audio_rate
    audio = rng.normal(0, 0.001, na)
    bursts = [ev["t_cue"] + 0.3 for ev in trials if ev["label"] != "rest"]
    for b in bursts:
        sel = (at >= b) & (at < b + 0.1)
        audio[sel] += 0.3 * np.sin(2 * np.pi * 440 * (at[sel] - b))
    write_wav(d / "audio.wav", audio, audio_rate)
    (d / "audio_timing.json").write_text(json.dumps({
        "first_sample_host_time": first_ticks, "timebase_numer": NUMER, "timebase_denom": DENOM,
        "first_sample_t": a0, "sample_rate": float(audio_rate)}))
    with open(d / "audio_blocks.csv", "w") as f:
        f.write("sample_index,frames,engine_sample_time,host_time\n")
        for s in range(0, na, 1024):
            f.write(f"{s},{min(1024, na - s)},{s},{first_ticks + seconds_to_ticks(s / audio_rate)}\n")

    with open(d / "events.jsonl", "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    (d / "meta.json").write_text(json.dumps({
        "schema_version": 1, "session_id": session_id, "user_id": "synth", "mode": mode,
        "airpods_model": "synthetic", "macos_version": "test", "audio_sample_rate": float(audio_rate),
        "audio_channels": 1, "audio_device_name": "synthetic", "prompt_set": "yesno",
        "prompt_labels": list(labels), "reps_per_label": reps, "app_version": "test", "notes": ""}))
    return Truth(path=d, rate=rate, nod_peak_t=nod_peak, nod_cue_t=nod_cue, labels=list(labels),
                 audio_first_t=a0, burst_times=bursts)
