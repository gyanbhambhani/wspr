"""Generates the Swift parity fixtures in mac/WsprCore/Tests/WsprCoreTests/Fixtures/:
a small motion model exported to Core ML (trained on synthetic data, for tests only),
raw motion samples, and the Python-computed window, embedding, logits and blended
probabilities that Swift must reproduce.

Usage: uv run python scripts/make_swift_fixtures.py
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML)); sys.path.insert(0, str(ML / "tests"))
from synthetic import make_session
from wspr.datasets import WindowSpec, make_window
from wspr.enrollment import blend_probs, build_prototypes, prototypes_json
from wspr.export import EncoderExport, HeadExport, export, load_checkpoint
from wspr.io import load_session

OUT = ML.parent / "mac/WsprCore/Tests/WsprCoreTests/Fixtures"
LABELS = ("alpha", "bravo", "space", "rest")


def main():
    tmp = Path(tempfile.mkdtemp())
    dirs = [make_session(tmp / "d", session_id=f"2026030{i}-000000_fx_mouthed", labels=LABELS, reps=6, seed=i).path
            for i in range(2)]
    spec_ = importlib.util.spec_from_file_location("t", ML / "scripts/train_motion.py")
    tm = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(tm)
    res = tm.run(dirs, [], "fixture", tmp / "rep", epochs=8, ckpt_root=tmp / "ckpt")
    ckpt = Path(res["checkpoint"])
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    meta = export(ckpt, OUT)
    model, cfg = load_checkpoint(ckpt)
    spec = WindowSpec.from_json(cfg["spec"])

    s = load_session(dirs[0])
    anchor = float(s.trials["t_cue"].iloc[1])
    m = s.motion[(s.motion["t"] > anchor - spec.pre - 1) & (s.motion["t"] < anchor + spec.duration + 1)].copy()
    # Exercise primary-stream selection and duplicate timestamps.
    extra = m.iloc[:5].copy(); extra["sensor_location"] = "right"; extra["rot_x"] += 9.0
    dup = m.iloc[[10]].copy(); dup["rot_x"] += 5.0
    import pandas as pd
    m = pd.concat([m.iloc[:11], dup, m.iloc[11:], extra]).reset_index(drop=True)
    w = make_window(m, anchor, spec)
    enc, head = EncoderExport(model, cfg["mu"], cfg["sd"]).eval(), HeadExport(model).eval()
    with torch.no_grad():
        e = enc(torch.from_numpy(w[None].astype(np.float32))).numpy()
        logits = head(torch.from_numpy(e)).numpy()
    rng = np.random.default_rng(0)
    E = rng.normal(0, 1, (6, e.shape[1]))
    labs = np.array(["alpha", "alpha", "bravo", "bravo", "space", "space"])
    protos = build_prototypes(E, labs, cfg["classes"])
    probs = blend_probs(logits, e, cfg["classes"], protos, 0.5, 0.1)
    rows = [[float(r.t), r.sensor_location, *[float(getattr(r, c)) for c in
            ["qw", "qx", "qy", "qz", "rot_x", "rot_y", "rot_z", "uacc_x", "uacc_y", "uacc_z", "grav_x", "grav_y", "grav_z"]]]
            for r in m.itertuples()]
    (OUT / "parity.json").write_text(json.dumps({
        "anchor": anchor, "samples": rows, "window": w.tolist(), "embedding": e[0].tolist(),
        "logits": logits[0].tolist(), "enroll_embeddings": E.tolist(), "enroll_labels": labs.tolist(),
        "prototypes": prototypes_json("fixture", cfg["classes"], protos, {}, 0.5, 0.1),
        "blended": probs[0].tolist()}))
    print(f"wrote fixtures to {OUT} ({meta['classes']})")


if __name__ == "__main__":
    main()
