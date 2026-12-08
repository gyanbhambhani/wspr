"""Fine-tune Whisper (encoder-only LoRA) on whispered speech, then compare base vs
fine-tuned on held-out test sets, clean and through the simulated AirPods channel.

Usage:
  uv run python scripts/fetch_whisper_data.py
  uv run python scripts/finetune_whisper.py [--epochs 4] [--name run1] [--max-steps N] [--eval-only DIR]

Outputs (local, gitignored): ml/checkpoints/whisperft/<name>/{adapter/, train.json}
and reports/whisperft/<name>.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.whisperft.sources import read_manifest
from wspr.whisperft.train import BASE_MODEL, BASE_REVISION, TrainConfig, evaluate, train

REPO = Path(__file__).resolve().parents[2]


def report(name: str, res: dict, info: dict | None) -> str:
    lines = [f"# Whisper fine-tune `{name}`", "",
             f"Base: `{BASE_MODEL}` @ `{BASE_REVISION[:12]}`, encoder-only LoRA. "
             "Test sets are held out from training (see wspr/whisperft/sources.py for splits). "
             "`airpods` = the same test audio through the simulated AirPods call-mode channel "
             "(fixed seed per item); `clean` = the source audio. All synthetic or public data; "
             "no recordings from the AirPods themselves yet.", ""]
    if info:
        lines += [f"Training: {info['train_items']} items, {info['steps']} steps, {info['seconds'] / 60:.0f} min.", ""]
    lines += ["| test set | n | base WER | fine-tuned WER |", "|---|---|---|---|"]
    for k, v in res["wer"].items():
        ft = v.get("finetuned")
        lines.append(f"| {k} | {res['n'][k]} | {v['base'] * 100:.1f}% | {'—' if ft is None else f'{ft * 100:.1f}%'} |")
    lines += ["", "EARS test speakers read the same passages as EARS training speakers (new voices, seen texts); "
              "tts and hebrish test sets are unseen texts.", "", "## Examples (airpods condition)", ""]
    for e in res["examples"]:
        lines.append(f"- **{e['model']}** `{e['id']}`  \n  ref: {e['ref']}  \n  hyp: {e['airpods']}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=REPO / "data/corpora")
    ap.add_argument("--name", default="run1")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--sources", nargs="+", default=["ears", "hebrish", "tts"])
    ap.add_argument("--eval-only", type=Path, help="adapter dir to evaluate; 'none' for base only")
    args = ap.parse_args(argv)
    rows = read_manifest(args.data)
    ckpt = REPO / "ml/checkpoints/whisperft" / args.name
    info = None
    if args.eval_only is None:
        info = train(rows, ckpt, TrainConfig(epochs=args.epochs, batch=args.batch, accum=args.accum, lr=args.lr,
                                             max_steps=args.max_steps, sources=args.sources))
        adapter = ckpt / "adapter"
    else:
        adapter = None if str(args.eval_only) == "none" else args.eval_only
    res = evaluate(rows, adapter)
    out = REPO / "reports/whisperft"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({"eval": res, "train": info}, indent=1, default=float))
    (out / f"{args.name}.md").write_text(report(args.name, res, info))
    print(out / f"{args.name}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
