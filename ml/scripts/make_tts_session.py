"""Builds `sentences` sessions from macOS text-to-speech, for smoke-testing the ASR
pipeline before real recordings exist. Voiced uses a normal voice; whisper uses the
macOS "Whisper" voice. These are a proxy only: real whispered speech through the
AirPods call-mode mic will be harder.

Usage: uv run python scripts/make_tts_session.py ../data/sessions [--n 50]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from synthetic import DENOM, NUMER, seconds_to_ticks, ticks_to_seconds, write_wav
from wspr.io import read_wav_pcm16

SENTENCES_SWIFT = Path(__file__).resolve().parents[2] / "mac/WsprCore/Sources/WsprCore/PromptSets.swift"


def sentences() -> list[str]:
    src = SENTENCES_SWIFT.read_text()
    block = src[src.index("static let sentences"):]
    block = block[: block.index("responseWindow:")]
    return [line.strip().strip(",").strip('"') for line in block.splitlines() if line.strip().startswith('"')]


def tts(text: str, voice: str, rate: int, tmp: Path) -> np.ndarray:
    p = tmp / "u.wav"
    subprocess.run(["say", "-v", voice, "-o", str(p), f"--data-format=LEI16@{rate}", text], check=True)
    x, r, _ = read_wav_pcm16(p)
    assert r == rate
    return x


def build(root: Path, mode: str, voice: str, texts: list[str], rate: int = 16000, seed: int = 0,
          whisper_gain: float = 0.25, noise_sd: float = 0.002, tag: str = "tts") -> Path:
    rng = np.random.default_rng(seed)
    sid = f"20260101-0{'1' if mode == 'voiced' else '2'}0000_{tag}_{mode}"
    d = root / sid
    d.mkdir(parents=True, exist_ok=False)
    t0 = 2000.0
    first_ticks = seconds_to_ticks(t0)
    a0 = ticks_to_seconds(first_ticks)
    chunks, events, t = [], [], a0
    noise = lambda n: rng.normal(0, noise_sd, n).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        lead = noise(int(1.0 * rate)); chunks.append(lead); t += len(lead) / rate
        for i, text in enumerate(texts):
            fix = t
            sil = noise(int(1.3 * rate)); chunks.append(sil); t += len(sil) / rate
            cue = t
            x = tts(text, voice, rate, Path(td))
            x = x * (whisper_gain if mode == "whisper" else 1.0) + noise(len(x))
            win = max(5.0, len(x) / rate + 0.3)
            tail = noise(int((win - len(x) / rate) * rate))
            chunks += [x.astype(np.float32), tail]
            t += win
            events.append({"kind": "trial", "trial_idx": i, "label": text, "mode": mode,
                           "t_fixation": fix, "t_cue": cue, "t_start": cue, "t_end": cue + win})
            blank = noise(int(1.0 * rate)); chunks.append(blank); t += len(blank) / rate
    audio = np.concatenate(chunks)
    write_wav(d / "audio.wav", audio, rate)
    (d / "audio_timing.json").write_text(json.dumps({
        "first_sample_host_time": first_ticks, "timebase_numer": NUMER, "timebase_denom": DENOM,
        "first_sample_t": a0, "sample_rate": float(rate)}))
    mt = np.arange(a0, t, 1 / 25.0)
    with open(d / "motion.csv", "w") as f:
        f.write("t,sensor_location,qw,qx,qy,qz,rot_x,rot_y,rot_z,uacc_x,uacc_y,uacc_z,grav_x,grav_y,grav_z\n")
        for tt in mt:
            f.write(f"{tt:.6f},left,1,0,0,0,0,0,0,0,0,0,0,0,-1\n")
    with open(d / "events.jsonl", "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    (d / "meta.json").write_text(json.dumps({
        "schema_version": 1, "session_id": sid, "user_id": "tts", "mode": mode, "airpods_model": "none (TTS)",
        "macos_version": "tts", "audio_sample_rate": float(rate), "audio_channels": 1, "prompt_set": "sentences",
        "prompt_labels": texts, "app_version": "tts", "notes": f"macOS say -v {voice}; synthetic proxy"}))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--whisper-gain", type=float, default=0.25,
                    help="scale applied to the whisper voice (0.03 ~ a quiet whisper on a headset mic)")
    ap.add_argument("--noise-sd", type=float, default=0.002, help="background noise std (full scale = 1)")
    ap.add_argument("--tag", default="tts", help="session-id tag, e.g. ttsquiet")
    ap.add_argument("--modes", nargs="+", default=["voiced", "whisper"])
    args = ap.parse_args(argv)
    texts = sentences()[: args.n]
    for mode, voice in [("voiced", "Samantha"), ("whisper", "Whisper")]:
        if mode in args.modes:
            print(build(args.root, mode, voice, texts, whisper_gain=args.whisper_gain,
                        noise_sd=args.noise_sd, tag=args.tag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
