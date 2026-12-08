"""Milestone 3: train the silent-mode motion model.

Usage:
  uv run python scripts/train_motion.py ../data/sessions/*_mouthed \
      [--selflabel ../data/sessions/*_whisper] [--name motion-v1]

LOSO evaluation on prompted mouthed sessions (top-1, top-3, confusion), optionally with
self-labeled windows from whisper sessions added to every training fold, then a final
model trained on everything and saved to ml/checkpoints/<name>/ for export_coreml.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.align import measured_rate, primary_stream
from wspr.datasets import LabeledWindows, WindowSpec, head_noise_channel_idx, prompted_windows
from wspr.io import load_session, validate_session
from wspr.models.motion_cnn import n_params, predict_logits, train_cnn
from wspr.selflabel import selflabel_windows
from wspr.vocab import VOCAB_V1

ML = Path(__file__).resolve().parents[1]
REPO = ML.parent


def load_valid(dirs):
    out = []
    for d in dirs:
        errors, _ = validate_session(d)
        if errors:
            print(f"skip {d.name}: {errors[0]}", file=sys.stderr)
            continue
        out.append(load_session(d))
    return out


def topk(logits: np.ndarray, y: np.ndarray, k: int) -> float:
    k = min(k, logits.shape[1])
    return float(np.mean([yi in row for yi, row in zip(y, np.argsort(-logits, axis=1)[:, :k])]))


def loso(data: LabeledWindows, extra: LabeledWindows | None, classes: list[str], spec: WindowSpec,
         epochs: int, seed: int) -> dict:
    y = np.array([classes.index(l) for l in data.labels])
    groups = data.groups
    all_logits = np.zeros((len(y), len(classes)))
    per_fold = {}
    hn = head_noise_channel_idx(spec)
    for g in np.unique(groups):
        te = groups == g
        Xtr, ytr, wtr = data.X[~te], y[~te], data.weights[~te]
        if extra is not None and len(extra):
            Xtr = np.concatenate([Xtr, extra.X])
            ytr = np.concatenate([ytr, [classes.index(l) for l in extra.labels]])
            wtr = np.concatenate([wtr, extra.weights])
        model, mu, sd = train_cnn(Xtr, ytr, len(classes), epochs=epochs, seed=seed, weights=wtr,
                                  head_noise_channels=hn)
        all_logits[te] = predict_logits(model, data.X[te], mu, sd)
        per_fold[str(g)] = float(np.mean(all_logits[te].argmax(1) == y[te]))
    pred = all_logits.argmax(1)
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    present = sorted(set(y))
    return {"n": int(len(y)), "top1": float(np.mean(pred == y)), "top3": topk(all_logits, y, 3),
            "chance": 1.0 / len(present), "per_fold_top1": per_fold, "confusion": cm.tolist(), "classes": classes}


def save_checkpoint(path: Path, model, mu, sd, classes, spec: WindowSpec, meta: dict):
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    cfg = {"classes": classes, "spec": spec.to_json(), "mu": mu.squeeze().tolist(), "sd": sd.squeeze().tolist(),
           "width": 32, "embed_dim": model.encoder.embed_dim, "n_params": n_params(model), **meta}
    (path / "config.json").write_text(json.dumps(cfg, indent=2))


def plot_cm(res: dict, path: Path, title: str):
    cm = np.array(res["confusion"])
    keep = cm.sum(1) > 0
    cm = cm[keep][:, keep]
    cls = [c for c, k in zip(res["classes"], keep) if k]
    fig, ax = plt.subplots(figsize=(max(4, len(cls) * 0.35 + 2),) * 2)
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cls)), cls, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cls)), cls, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run(mouthed_dirs, selflabel_dirs, name: str, out: Path, epochs: int = 60, seed: int = 0,
        asr_model: str = "openai_whisper-base.en", ckpt_root: Path = ML / "checkpoints",
        selflabel_asr_result: dict | None = None) -> dict:
    sessions = [s for s in load_valid(mouthed_dirs) if s.mode == "mouthed"]
    if len(sessions) < 2:
        raise SystemExit("need ≥2 mouthed sessions for LOSO")
    rate = float(np.median([measured_rate(primary_stream(s.motion)[0]) for s in sessions]))
    rw = float(np.median([(s.trials["t_end"] - s.trials["t_cue"]).median() for s in sessions]))
    spec = WindowSpec(rate=rate, pre=0.5, duration=rw + 0.5)
    data = prompted_windows(sessions, spec, vocab=VOCAB_V1)
    classes = [c for c in VOCAB_V1 if c in set(data.labels)]
    extra = None
    if selflabel_dirs:
        extra = selflabel_windows(load_valid(selflabel_dirs), spec, asr_model, asr_result=selflabel_asr_result)
        extra = LabeledWindows(extra.X, extra.labels, extra.groups, extra.weights)
        keep = np.isin(extra.labels, classes)
        extra = LabeledWindows(extra.X[keep], extra.labels[keep], extra.groups[keep], extra.weights[keep])

    t0 = time.time()
    base = loso(data, None, classes, spec, epochs, seed)
    with_sl = loso(data, extra, classes, spec, epochs, seed) if extra is not None and len(extra) else None

    y = np.array([classes.index(l) for l in data.labels])
    X, w = data.X, data.weights
    if extra is not None and len(extra):
        X = np.concatenate([X, extra.X]); w = np.concatenate([w, extra.weights])
        y = np.concatenate([y, [classes.index(l) for l in extra.labels]])
    model, mu, sd = train_cnn(X, y, len(classes), epochs=epochs, seed=seed, weights=w,
                              head_noise_channels=head_noise_channel_idx(spec))
    ckpt = ckpt_root / name
    save_checkpoint(ckpt, model, mu, sd, classes, spec, {
        "name": name, "trained_on": [s.session_id for s in sessions],
        "selflabel_windows": 0 if extra is None else int(len(extra)), "loso_top1": base["top1"]})

    out.mkdir(parents=True, exist_ok=True)
    plot_cm(base, out / f"motion_confusion_{name}.png", f"{name} LOSO top-1 {base['top1']:.0%}")
    pct = lambda v: f"{v * 100:.1f}%"
    md = [f"# wspr Milestone 3: motion model `{name}`", "",
          f"Sessions: {', '.join(s.session_id for s in sessions)}. Classes: {len(classes)}. Windows: {len(data)}.",
          f"Window: {spec.n_samples} samples at {spec.rate:.2f} Hz ({spec.pre} s before cue, {spec.duration:.2f} s after). "
          f"Channels: {', '.join(spec.channels)}. Parameters: {n_params(model):,} (~{n_params(model) * 4 / 1e6:.2f} MB fp32).",
          f"Augmentation: time shift, ±10% time stretch, per-channel gain jitter, simulated head motion. "
          f"Elapsed {time.time() - t0:.0f} s.", "",
          "| training data | LOSO top-1 | top-3 | chance | per-session top-1 |", "|---|---|---|---|---|",
          f"| prompted mouthed | **{pct(base['top1'])}** | {pct(base['top3'])} | {pct(base['chance'])} | "
          + " / ".join(pct(v) for v in base["per_fold_top1"].values()) + " |"]
    if with_sl:
        md.append(f"| + {len(extra)} self-labeled whisper windows | **{pct(with_sl['top1'])}** | {pct(with_sl['top3'])} | "
                  f"{pct(with_sl['chance'])} | " + " / ".join(pct(v) for v in with_sl["per_fold_top1"].values()) + " |")
        delta = with_sl["top1"] - base["top1"]
        md += ["", f"Self-labeling changes LOSO top-1 by **{delta * 100:+.1f} pts**."]
    elif selflabel_dirs:
        md += ["", "Self-labeling produced no usable windows (no vocabulary words recognized)."]
    md += ["", f"![confusion](motion_confusion_{name}.png)", "",
           f"Final model (trained on all sessions) saved to `{ckpt.relative_to(REPO) if ckpt.is_relative_to(REPO) else ckpt}`. "
           "Export with `scripts/export_coreml.py`."]
    (out / f"motion_{name}.md").write_text("\n".join(md) + "\n")
    result = {"base": base, "with_selflabel": with_sl, "checkpoint": str(ckpt), "spec": spec.to_json()}
    (out / f"motion_{name}.json").write_text(json.dumps(result, indent=2, default=float))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--selflabel", nargs="*", type=Path, default=[])
    ap.add_argument("--name", default="motion-v1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--asr-model", default="openai_whisper-base.en")
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    args = ap.parse_args(argv)
    run(args.sessions, args.selflabel, args.name, args.out, args.epochs, asr_model=args.asr_model)
    print((args.out / f"motion_{args.name}.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
