"""Inspect one session: validate, measure motion rate/jitter/gaps, check alignment, plot.

Usage: uv run python scripts/inspect_session.py <session_dir> [--out reports/]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wspr.align import (ROT, UACC, GRAV, add_magnitudes, audio_drift_report, audio_sample_times,
                        rate_report, rms_envelope)
from wspr.analysis import audio_onsets, motion_onsets, nod_alignment
from wspr.io import load_session, validate_session

REPO = Path(__file__).resolve().parents[2]
LABEL_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]


def fmt(v, digits=1, unit=""):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}{unit}"


def plot_session(s, out: Path):
    m = add_magnitudes(s.motion.sort_values("t"))
    t0 = float(m["t"].iloc[0])
    at = audio_sample_times(len(s.audio), s.audio_timing, s.audio_blocks, s.audio_rate)
    tc, rms = rms_envelope(s.audio, at, 0.02, s.audio_rate)
    groups = [("rotation rate (rad/s)", ROT), ("user accel (g)", UACC), ("gravity (g)", GRAV)]
    fig, axes = plt.subplots(len(groups) + 1, 1, figsize=(18, 11), sharex=True)
    labels = sorted(set(s.trials["label"]))
    colors = {l: LABEL_COLORS[i % len(LABEL_COLORS)] for i, l in enumerate(labels)}
    for ax in axes:
        for _, tr in s.trials.iterrows():
            ax.axvspan(tr["t_start"] - t0, tr["t_end"] - t0, color=colors[tr["label"]], alpha=0.12, lw=0)
        nod = s.calibration("nod")
        if nod is not None:
            ax.axvline(nod["t_cue"] - t0, color="k", ls="--", lw=0.8)
    for ax, (title, cols) in zip(axes, groups):
        for c in cols:
            ax.plot(m["t"] - t0, m[c], lw=0.5, label=c)
        ax.set_ylabel(title)
        ax.legend(loc="upper right", fontsize=7, ncol=3)
    axes[-1].plot(tc - t0, 20 * np.log10(rms + 1e-6), lw=0.5, color="k")
    axes[-1].set_ylabel("audio RMS (dBFS)")
    axes[-1].set_xlabel("seconds from first motion sample")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[l], alpha=0.3) for l in labels]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels))
    fig.suptitle(f"{s.session_id} (dashed line = nod cue)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "session_overview.png", dpi=110)
    plt.close(fig)

    # Zoom on the nod.
    nod = s.calibration("nod")
    if nod is not None:
        sel = (m["t"] >= nod["t_cue"] - 1) & (m["t"] <= nod["t_end"] + 0.5)
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(m.loc[sel, "t"] - nod["t_cue"], m.loc[sel, "rot_mag"], ".-", lw=0.8, ms=3)
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.set_xlabel("seconds from 'Nod once now' cue")
        ax.set_ylabel("|rotation rate| (rad/s)")
        fig.tight_layout()
        fig.savefig(out / "nod_alignment.png", dpi=110)
        plt.close(fig)

    # Interval histogram.
    dt = np.diff(m["t"].to_numpy()) * 1000
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(dt[dt < np.percentile(dt, 99.5) * 1.5], bins=100)
    ax.set_xlabel("motion sample interval (ms)")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "motion_intervals.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "reports")
    args = ap.parse_args(argv)

    errors, warnings = validate_session(args.session_dir)
    if errors:
        print("VALIDATION FAILED")
        for e in errors:
            print("  error:", e)
        return 1
    s = load_session(args.session_dir)
    out = args.out / s.session_id
    out.mkdir(parents=True, exist_ok=True)

    rr = rate_report(s.motion)
    nod = nod_alignment(s)
    drift = audio_drift_report(s.audio_timing, s.audio_blocks, s.audio_rate)
    audio_dur = len(s.audio) / s.audio_rate
    lines = [f"# Session {s.session_id}", "",
             f"- mode: **{s.mode}**, prompt set: {s.meta['prompt_set']}, AirPods: {s.meta['airpods_model']}",
             f"- macOS: {s.meta['macos_version']}, app: {s.meta['app_version']}, end: {s.meta.get('end_reason', 'unknown (crash?)')}",
             f"- trials kept: {len(s.trials)} (discarded: {int(s.events['discarded'].sum())})",
             f"- audio: {s.audio_rate:.0f} Hz, {audio_dur:.1f} s, device {s.meta.get('audio_device_name', '?')}",
             "", "## Validation", "", "passed" + ("" if not warnings else " with warnings:")]
    lines += [f"- {w}" for w in warnings]
    lines += ["", "## Motion stream", "",
              "| stream | n | duration s | rate (median dt) Hz | rate (mean) Hz | median dt ms | jitter σ ms | p99 dt ms | max dt ms | gaps | gap total s | dup t |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in rr.items():
        if not isinstance(v, dict) or "duration_s" not in v:
            continue
        lines.append(f"| {k} | {v['n']} | {v['duration_s']:.1f} | {v['rate_hz_median']:.2f} | {v['rate_hz_mean']:.2f} | "
                     f"{v['median_dt_ms']:.2f} | {v['jitter_std_ms']:.2f} | {v['p99_dt_ms']:.1f} | {v['max_dt_ms']:.1f} | "
                     f"{v['n_gaps']} | {v['gap_total_s']:.2f} | {v['n_duplicate_t']} |")
    lines += [f"", f"Bud switches: {rr['bud_switches']}. Gap = interval > 3× median.", ""]

    lines += ["## Alignment", ""]
    if "error" in nod:
        lines.append(f"- nod: {nod['error']}")
    else:
        lines += [f"- nod onset latency (|rot| > baseline + 5σ): **{fmt(nod['onset_latency_s'] and nod['onset_latency_s'] * 1000, 0, ' ms')}**",
                  f"- nod peak latency: **{nod['peak_latency_s'] * 1000:.0f} ms**, peak SNR {fmt(nod['snr'], 1)}",
                  "- Expected: onset ≈ 250–500 ms (visual reaction time). A value far outside that, "
                  "or a negative one, means the clocks disagree."]
    if drift:
        lines.append(f"- audio clock vs host clock: drift {drift['final_drift_ms']:.2f} ms over the session "
                     f"(max {drift['max_abs_drift_ms']:.2f} ms), engine discontinuities {drift['engine_discontinuities']}")
    if s.mode in ("voiced", "whisper"):
        ao = audio_onsets(s)["latency_s"].dropna()
        mo = motion_onsets(s)["latency_s"].dropna()
        if len(ao) and len(mo):
            lines += [f"- speech audio onset after cue: median {ao.median() * 1000:.0f} ms (n={len(ao)})",
                      f"- motion (|uacc|) onset after cue: median {mo.median() * 1000:.0f} ms (n={len(mo)})",
                      f"- motion minus audio onset: **{(mo.median() - ao.median()) * 1000:+.0f} ms** "
                      "(cross-modal clock check; jaw motion should start near speech onset)"]
    lines += ["", "## Plots", "", "![overview](session_overview.png)", "", "![nod](nod_alignment.png)", "",
              "![intervals](motion_intervals.png)", ""]
    plot_session(s, out)
    (out / "inspect.md").write_text("\n".join(lines))
    (out / "inspect.json").write_text(json.dumps({"rate": rr, "nod": nod, "audio_drift": drift,
                                                  "warnings": warnings}, indent=2, default=float))
    print("\n".join(lines[:40]))
    print(f"\nReport: {out / 'inspect.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
