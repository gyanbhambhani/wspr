"""Milestone 3: prototype enrollment, the Python reference for the Swift implementation.

Usage:
  uv run python scripts/enroll.py --checkpoint checkpoints/motion-v1 \
      --enroll ../data/sessions/<user>_mouthed_enroll --test ../data/sessions/<user>_mouthed_heldout

The base checkpoint must not have seen the enroll/test sessions. α (blend weight) and τ
(temperature) are tuned on the enrollment data only (prototypes from half the trials,
scored on the other half), then applied to the held-out session.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.datasets import WindowSpec, prompted_windows
from wspr.enrollment import blend_probs, build_prototypes, prototypes_json
from wspr.export import load_checkpoint
from wspr.io import load_session
from wspr.models.motion_cnn import embed, predict_logits

REPO = Path(__file__).resolve().parents[2]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TAUS = [0.05, 0.1, 0.2]


def run(checkpoint: Path, enroll_dirs, test_dirs, out: Path, seed: int = 0) -> dict:
    model, cfg = load_checkpoint(checkpoint)
    classes, spec = cfg["classes"], WindowSpec.from_json(cfg["spec"])
    mu, sd = np.array(cfg["mu"])[None, :, None], np.array(cfg["sd"])[None, :, None]
    overlap = set(cfg.get("trained_on", [])) & {Path(d).name for d in list(enroll_dirs) + list(test_dirs)}
    if overlap:
        raise SystemExit(f"checkpoint was trained on {sorted(overlap)}; enrollment numbers would be inflated")
    enr = prompted_windows([load_session(d) for d in enroll_dirs], spec, vocab=classes)
    tst = prompted_windows([load_session(d) for d in test_dirs], spec, vocab=classes)
    ye = np.array([classes.index(l) for l in enr.labels])
    yt = np.array([classes.index(l) for l in tst.labels])
    Le, Ee = predict_logits(model, enr.X, mu, sd), embed(model, enr.X, mu, sd)
    Lt, Et = predict_logits(model, tst.X, mu, sd), embed(model, tst.X, mu, sd)

    # Tune α, τ on enrollment only: split trials per label into halves.
    rng = np.random.default_rng(seed)
    half = np.zeros(len(ye), dtype=bool)
    for c in np.unique(ye):
        idx = rng.permutation(np.flatnonzero(ye == c))
        half[idx[: len(idx) // 2]] = True
    protos_a = build_prototypes(Ee[half], enr.labels[half], classes)
    grid = []
    for a in ALPHAS:
        for t in TAUS:
            acc = float(np.mean(blend_probs(Le[~half], Ee[~half], classes, protos_a, a, t).argmax(1) == ye[~half]))
            grid.append((acc, -a, t))  # tie-break toward smaller α
    best_acc, neg_a, best_t = max(grid)
    best_a = -neg_a

    protos = build_prototypes(Ee, enr.labels, classes)
    before = float(np.mean(Lt.argmax(1) == yt))
    after = float(np.mean(blend_probs(Lt, Et, classes, protos, best_a, best_t).argmax(1) == yt))
    counts = {c: int(np.sum(enr.labels == c)) for c in classes if np.any(enr.labels == c)}
    out.mkdir(parents=True, exist_ok=True)
    pj = prototypes_json(cfg.get("name", checkpoint.name), classes, protos, counts, best_a, best_t)
    (out / "prototypes.json").write_text(json.dumps(pj))
    res = {"before": before, "after": after, "alpha": best_a, "tau": best_t, "tune_acc": best_acc,
           "n_enroll": int(len(ye)), "n_test": int(len(yt)), "classes": len(classes)}
    md = ["# wspr Milestone 3: enrollment", "",
          f"Base model: `{checkpoint.name}`. Enrollment windows: {len(ye)}; held-out windows: {len(yt)}.",
          f"Tuned on enrollment only: α = {best_a}, τ = {best_t} (split-half accuracy {best_acc:.1%}).", "",
          "| | held-out top-1 |", "|---|---|",
          f"| before enrollment (base head) | {before:.1%} |", f"| after enrollment (prototype blend) | **{after:.1%}** |", "",
          f"Prototypes: `{out / 'prototypes.json'}` ({(out / 'prototypes.json').stat().st_size / 1024:.1f} KB)."]
    (out / "enroll.md").write_text("\n".join(md) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--enroll", nargs="+", type=Path, required=True)
    ap.add_argument("--test", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "enroll")
    args = ap.parse_args(argv)
    print(json.dumps(run(args.checkpoint, args.enroll, args.test, args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
