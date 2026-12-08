"""Score WhisperKit models (the app's engine, via wspr-asr-eval) on the held-out whisper
test sets, clean and through the simulated AirPods channel. Same fixed per-item channel
seeds as finetune_whisper.py's PyTorch evaluation. The CLI applies the app's AudioPrep.

Usage: uv run python scripts/eval_whisper_coreml.py --models openai_whisper-large-v3-v20240930_turbo_632MB \
           local-whisper-ft-run1 [--name run1]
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
from wspr.asr import cli_path, wer
from wspr.whisperft.channel import airpods_channel
from wspr.whisperft.sources import read_manifest, write_wav16
from wspr.whisperft.train import MAX_SECONDS, load_clip

REPO = Path(__file__).resolve().parents[2]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=REPO / "data/corpora")
    ap.add_argument("--name", default="coreml")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)
    test = [r for r in read_manifest(args.data) if r.split == "test" and len(load_clip(r)) / 16000 <= MAX_SECONDS]
    res = {"n": {}, "wer": {}, "latency_median_s": {}}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        items = []
        for k, r in enumerate(test):
            x = load_clip(r)
            for cond, y in (("clean", x), ("airpods", airpods_channel(x, np.random.default_rng(args.seed + k)))):
                p = td / f"{cond}-{k:05d}.wav"
                write_wav16(p, y)
                items.append({"id": f"{cond}|{r.id}", "wav": str(p)})
        (td / "items.json").write_text(json.dumps({"items": items}))
        by_id = {r.id: r for r in test}
        for m in args.models:
            out = td / f"{m}.json"
            subprocess.run([str(cli_path()), "transcribe", "--model", m, "--input", str(td / "items.json"),
                            "--output", str(out)], check=True)
            hyp = {it["id"]: it["transcript"] for it in json.loads(out.read_text())["items"]}
            res["latency_median_s"][m] = float(np.median([t["latency"] for t in hyp.values()]))
            for cond in ("clean", "airpods"):
                for src in sorted({r.source for r in test}):
                    ids = [r.id for r in test if r.source == src]
                    key = f"{src}/{cond}"
                    res["n"][key] = len(ids)
                    res["wer"].setdefault(key, {})[m] = wer([by_id[i].text for i in ids],
                                                            [hyp[f"{cond}|{i}"]["text"] for i in ids])
    outdir = REPO / "reports/whisperft"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{args.name}_coreml.json").write_text(json.dumps(res, indent=1))
    lines = ["| test set | n | " + " | ".join(args.models) + " |", "|---|---|" + "---|" * len(args.models)]
    for k, v in res["wer"].items():
        lines.append(f"| {k} | {res['n'][k]} | " + " | ".join(f"{v[m] * 100:.1f}%" for m in args.models) + " |")
    lines.append("| median latency | | " + " | ".join(f"{res['latency_median_s'][m]:.2f}s" for m in args.models) + " |")
    md = "\n".join(lines) + "\n"
    (outdir / f"{args.name}_coreml.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
