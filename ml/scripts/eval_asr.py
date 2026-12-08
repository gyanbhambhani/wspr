"""Milestone 2: WER and latency of the shipping ASR engine, voiced vs whispered.

Usage:
  uv run python scripts/eval_asr.py ../data/sessions/*sentences* \
      [--models openai_whisper-tiny.en openai_whisper-base.en ...] [--preprocess none gain vad gain+vad]

Only sessions recorded with the `sentences` prompt set are used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.asr import DEFAULT_MODELS, PREPROCESS, normalize_text, transcribe, utterances, wer
from wspr.io import load_session, validate_session

REPO = Path(__file__).resolve().parents[2]


def pct(v):
    return "—" if v is None or np.isnan(v) else f"{v * 100:.1f}%"


def summarize(res: dict) -> dict:
    out = {"model": res["model"], "preprocess": res["preprocess"], "load_s": res["load_s"], "machine": res["machine"]}
    for mode in sorted({it["mode"] for it in res["items"]}):
        items = [it for it in res["items"] if it["mode"] == mode]
        lat = np.array([it["transcript"]["latency"] for it in items])
        dur = np.array([it["transcript"]["audioDuration"] for it in items])
        out[mode] = {
            "n": len(items),
            "wer": wer([it["reference"] for it in items], [it["transcript"]["text"] for it in items]),
            "latency_median_s": float(np.median(lat)),
            "latency_p90_s": float(np.percentile(lat, 90)),
            "rtf_median": float(np.median(lat / np.maximum(dur, 1e-6))),
        }
    return out


def run(session_dirs: list[Path], models: list[str], preprocess: list[str], out_dir: Path) -> list[dict]:
    sessions = []
    for d in session_dirs:
        errors, _ = validate_session(d)
        if errors:
            print(f"skip {d.name}: {errors[0]}", file=sys.stderr)
            continue
        s = load_session(d)
        if not (s.meta["prompt_set"] == "sentences" or s.meta["prompt_set"].startswith("harvard")):
            continue
        sessions.append(s)
    if not sessions:
        raise SystemExit("no valid `sentences` sessions given")
    utts = [u for s in sessions for u in utterances(s)]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, raw = [], []
    for model in models:
        for pp in preprocess:
            t0 = time.time()
            res = transcribe(utts, model, pp)
            raw.append(res)
            row = summarize(res)
            row["elapsed_s"] = time.time() - t0
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "machine"}, default=float), file=sys.stderr)
    (out_dir / "asr_raw.json").write_text(json.dumps(raw, indent=1, default=float))
    (out_dir / "asr.json").write_text(json.dumps(rows, indent=2, default=float))
    write_report(rows, raw, sessions, out_dir / "asr.md")
    return rows


def recommend(rows: list[dict], max_latency_s: float = 1.0) -> str:
    cands = [r for r in rows if r["preprocess"] == "none" and "whisper" in r]
    fast = [r for r in cands if r["whisper"]["latency_median_s"] <= max_latency_s]
    if not fast:
        return "No model meets the latency budget; collect more data or relax the budget."
    best = min(fast, key=lambda r: r["whisper"]["wer"])
    return (f"Default model: **{best['model']}**: lowest whisper WER ({pct(best['whisper']['wer'])}) among models "
            f"with median latency ≤ {max_latency_s:.1f} s.")


def write_report(rows, raw, sessions, path: Path):
    modes = sorted({m for r in rows for m in ("voiced", "whisper", "mouthed", "mixed") if m in r})
    md = ["# wspr Milestone 2: whisper-mode ASR", "",
          f"Engine: WhisperKit (Swift, Core ML) via `wspr-asr-eval`, the same code and pinned weights the app ships.",
          f"Machine: {rows[0]['machine']}.",
          f"Sessions: {', '.join(s.session_id for s in sessions)}.",
          f"Utterances: {sum(r.get(m, {}).get('n', 0) for m in modes for r in rows[:1])}. "
          "WER is corpus-level on lowercased, punctuation-stripped text. Latency is per utterance after one warm-up, "
          "excluding model load.", "",
          "## WER", "",
          "| model | preprocess | " + " | ".join(f"{m} WER" for m in modes) + " | whisper − voiced |",
          "|---|---|" + "---|" * len(modes) + "---|"]
    for r in rows:
        gap = (r["whisper"]["wer"] - r["voiced"]["wer"]) if "whisper" in r and "voiced" in r else float("nan")
        md.append(f"| {r['model']} | {r['preprocess']} | " + " | ".join(pct(r.get(m, {}).get("wer", float('nan'))) for m in modes)
                  + f" | {'—' if np.isnan(gap) else f'{gap * 100:+.1f} pts'} |")
    md += ["", "## Latency (no preprocessing)", "",
           "| model | load s | " + " | ".join(f"{m} median / p90 s | {m} RTF" for m in modes) + " |",
           "|---|---|" + "---|---|" * len(modes)]
    for r in rows:
        if r["preprocess"] != "none":
            continue
        cells = []
        for m in modes:
            x = r.get(m)
            cells += ["—", "—"] if not x else [f"{x['latency_median_s']:.2f} / {x['latency_p90_s']:.2f}", f"{x['rtf_median']:.3f}"]
        md.append(f"| {r['model']} | {r['load_s']:.1f} | " + " | ".join(cells) + " |")
    md += ["", "## Recommendation", "", recommend(rows), "",
           "Preprocessing should only ship if it lowers whisper WER on real recordings; compare the rows above.", "",
           "## Worst whisper utterances (first model, no preprocessing)", ""]
    first = next((x for x in raw if x["preprocess"] == "none"), raw[0])
    scored = []
    for it in first["items"]:
        if it["mode"] != "whisper":
            continue
        scored.append((wer([it["reference"]], [it["transcript"]["text"]]), it))
    for e, it in sorted(scored, key=lambda p: -p[0])[:8]:
        md.append(f"- {e * 100:.0f}%: ref “{it['reference']}” → hyp “{it['transcript']['text']}”")
    path.write_text("\n".join(md) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--preprocess", nargs="+", default=["none", "gain", "gain+vad"], choices=list(PREPROCESS))
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    args = ap.parse_args(argv)
    run([p for p in args.sessions if (p / "meta.json").exists()], args.models, args.preprocess, args.out)
    print((args.out / "asr.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
