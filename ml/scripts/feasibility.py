"""Milestone 1 feasibility analysis: can AirPods motion tell prompted words apart?

Usage: uv run python scripts/feasibility.py data/sessions/* [--permutations 1000]

Leave-one-session-out CV per mode, for 'words' (non-rest labels) and 'rest_vs_word'.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.analysis import build_dataset, evaluate_task, pre_cue_features, sklearn_models, loso_predict, summarize, task_arrays
from wspr.features import window_features
from wspr.io import load_session, validate_session

REPO = Path(__file__).resolve().parents[2]
TASKS = {"words": "accuracy", "rest_vs_word": "balanced_accuracy"}


def plot_mean_traces(ds, out: Path, title: str):
    labels = sorted(set(ds.labels))
    nc = len(ds.channels)
    cols = 4
    rows = int(np.ceil(nc / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows), sharex=True)
    for ci, ax in enumerate(axes.flat):
        if ci >= nc:
            ax.axis("off")
            continue
        for l in labels:
            x = ds.X[ds.labels == l, ci]
            mu, se = x.mean(0), x.std(0) / np.sqrt(max(1, len(x)))
            ax.plot(ds.offsets, mu, label=f"{l} (n={len(x)})", lw=1)
            ax.fill_between(ds.offsets, mu - se, mu + se, alpha=0.25)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(ds.channels[ci], fontsize=9)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{title}: mean ± s.e.m., baseline-corrected (0 = word appears)")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def plot_confusion(res: dict, out: Path, title: str):
    models = [k for k in ("logreg", "random_forest", "cnn") if k in res]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6))
    axes = np.atleast_1d(axes)
    for ax, mname in zip(axes, models):
        cm = np.array(res[mname]["confusion"])
        cls = res[mname]["classes"]
        ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(cls)), cls, rotation=45, fontsize=8)
        ax.set_yticks(range(len(cls)), cls, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{mname}: {res[mname]['accuracy']:.0%}", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def pct(v):
    return f"{v * 100:.1f}%"


def pfmt(p):
    return "—" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def run(session_dirs: list[Path], out: Path, n_perm: int, cnn: bool, cnn_epochs: int, seed: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sessions, skipped = [], []
    for d in session_dirs:
        errors, _ = validate_session(d)
        if errors:
            skipped.append((d.name, errors[0]))
            continue
        sessions.append(load_session(d))
    by_mode = defaultdict(list)
    for s in sessions:
        by_mode[s.mode].append(s)

    results = {"sessions": [s.session_id for s in sessions], "skipped": skipped, "modes": {}}
    md = ["# wspr Milestone 1 feasibility report", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Sessions: {len(sessions)} loaded, {len(skipped)} skipped.", "",
          "Method: motion epoched from 0.5 s before the word appears to 0.5 s after the response window, "
          "resampled to the measured median motion rate, baseline-corrected on the pre-cue 0.5 s. "
          "Leave-one-session-out CV (no session contributes to both train and test). "
          f"Permutation test: {n_perm} label permutations within sessions (sklearn models). "
          "CNN p-values are one-sided binomial tests against the majority-class rate.", ""]
    if skipped:
        md += ["Skipped sessions:", ""] + [f"- {n}: {e}" for n, e in skipped] + [""]

    for mode in ["voiced", "whisper", "mouthed", "mixed"]:
        ss = by_mode.get(mode, [])
        if not ss:
            continue
        md += [f"## Mode: {mode}", "", f"Sessions: {', '.join(s.session_id for s in ss)}", ""]
        if len(ss) < 2:
            md += ["Need ≥2 sessions for leave-one-session-out CV; skipped.", ""]
            continue
        ds = build_dataset(ss)
        md += [f"Common rate {ds.rate:.2f} Hz, window {len(ds.offsets)} samples ({len(ds.offsets) / ds.rate:.2f} s), "
               f"channels {', '.join(ds.channels)}. Trials dropped for motion gaps: {ds.dropped}.", ""]
        plot_mean_traces(ds, out / f"traces_{mode}.png", mode)
        md += [f"![mean traces {mode}](traces_{mode}.png)", ""]
        mode_res = {"rate": ds.rate, "dropped": ds.dropped}
        for task, scoring in TASKS.items():
            mask, y, X, groups = task_arrays(ds, task)
            if len(np.unique(y)) < 2:
                continue
            F, _ = window_features(X, ds.rate)
            t0 = time.time()
            res = evaluate_task(F, X, y, groups, n_permutations=n_perm, scoring=scoring,
                                cnn=cnn, cnn_epochs=cnn_epochs, seed=seed)
            # Confound control: pre-cue window only (should be at chance).
            Fpre = pre_cue_features(ds, mask)
            ctrl = summarize(y, loso_predict(sklearn_models(seed)["logreg"], Fpre, y, groups), groups,
                             sorted(np.unique(y).tolist()))
            res["control_pre_cue_logreg"] = ctrl
            mode_res[task] = res
            plot_confusion(res, out / f"confusion_{mode}_{task}.png", f"{mode} / {task}")
            classes = sorted(np.unique(y).tolist())
            counts = ", ".join(f"{c}: {int(np.sum(y == c))}" for c in classes)
            md += [f"### {mode} / {task}", "", f"n = {len(y)} ({counts}). Elapsed {time.time() - t0:.0f} s.", "",
                   "| model | LOSO accuracy | balanced acc | chance (majority) | per-session acc | perm p | binomial p |",
                   "|---|---|---|---|---|---|---|"]
            for mname in ("logreg", "random_forest", "cnn"):
                if mname not in res:
                    continue
                r = res[mname]
                folds = " / ".join(pct(v) for v in r["per_fold_accuracy"].values())
                md.append(f"| {mname} | **{pct(r['accuracy'])}** | {pct(r['balanced_accuracy'])} | {pct(r['chance_majority'])} | "
                          f"{folds} | {pfmt(r.get('perm_p'))} | {pfmt(r['binomial_p'])} |")
            md.append(f"| control: logreg on pre-cue window only | {pct(ctrl['accuracy'])} | {pct(ctrl['balanced_accuracy'])} | "
                      f"{pct(ctrl['chance_majority'])} | — | — | {pfmt(ctrl['binomial_p'])} |")
            md += ["", f"![confusion](confusion_{mode}_{task}.png)", ""]
        results["modes"][mode] = mode_res

    md += ["## Gate", "", gate_text(results), ""]
    (out / "feasibility.md").write_text("\n".join(md))
    (out / "feasibility.json").write_text(json.dumps(results, indent=2, default=float))
    return results


def best_acc(res: dict, task: str) -> tuple[float, float | None, str] | None:
    """Best sklearn model by accuracy, with its permutation p-value. The CNN is reported
    but not used for the gate: its binomial p assumes independent trials."""
    r = res.get(task)
    if not r:
        return None
    cands = [(r[m]["accuracy"], r[m].get("perm_p"), m) for m in ("logreg", "random_forest") if m in r]
    return max(cands, key=lambda c: (c[0], -(c[1] if c[1] is not None else 1.0))) if cands else None


def gate_text(results: dict) -> str:
    """Mechanical reading of the SPEC gate; the human makes the decision."""
    modes = results["modes"]
    def passes(mode, thr=0.8, p=0.01):
        b = best_acc(modes.get(mode, {}), "words")
        return b is not None and b[0] >= thr and b[1] is not None and b[1] < p, b
    m_ok, m_b = passes("mouthed")
    v_ok, _ = passes("voiced")
    w_ok, _ = passes("whisper")
    lines = []
    if m_b is None:
        lines.append("No mouthed result yet (need ≥2 mouthed sessions).")
    else:
        lines.append(f"Best mouthed words accuracy: {pct(m_b[0])} ({m_b[2]}, permutation p = {pfmt(m_b[1])}).")
        cnn = modes.get("mouthed", {}).get("words", {}).get("cnn")
        if cnn:
            lines.append(f"CNN: {pct(cnn['accuracy'])} (binomial p = {pfmt(cnn['binomial_p'])}, not used for the gate).")
    if m_ok:
        lines.append("Criterion met (≥80%, p < 0.01): recommend proceeding with silent mode.")
    elif v_ok or w_ok:
        lines.append("Mouthed below criterion but voiced/whisper pass: signal appears only with vocalization. "
                     "Recommend continuing whisper mode and keeping silent mode as research.")
    elif m_b is not None:
        lines.append("No mode reaches the criterion. If results are near chance, the motion stream is likely "
                     "too smoothed; recommend an external-IMU ceiling check.")
    lines.append("Note: best-of-three model selection slightly inflates the headline number; check that "
                 "per-session accuracies agree and that the pre-cue control is at chance.")
    return " ".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--cnn-epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    dirs = [p for p in args.sessions if p.is_dir() and (p / "meta.json").exists()]
    run(dirs, args.out, args.permutations, not args.no_cnn, args.cnn_epochs, args.seed)
    print((args.out / "feasibility.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
