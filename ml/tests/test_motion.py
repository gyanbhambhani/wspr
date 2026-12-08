"""Milestone 3 pipeline on synthetic sessions with planted per-word patterns."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from synthetic import make_session
from wspr.datasets import WindowSpec, make_window
from wspr.enrollment import blend_probs, build_prototypes, l2n
from wspr.io import load_session
from wspr.models.motion_cnn import MotionCNN, n_params
from wspr.selflabel import words_to_anchors
from wspr.asr import utterances
from wspr.vocab import VOCAB_V1, letter, normalize_word

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LABELS = ("alpha", "bravo", "charlie", "delta", "space", "rest")


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sessions(root, n=3, mode="mouthed", reps=8, seed0=0):
    return [make_session(root, session_id=f"2026020{i}-{seed0:02d}0000_synth_{mode}", mode=mode, labels=LABELS,
                         reps=reps, seed=seed0 + i).path for i in range(n)]


def test_vocab():
    assert len(VOCAB_V1) == 32
    assert normalize_word("Alfa.") == "alpha" and normalize_word("X-ray") == "xray"
    assert normalize_word("hello") is None and normalize_word("rest") is None
    assert letter("xray") == "x" and letter("space") is None


def test_model_budget():
    m = MotionCNN(11, 32)
    assert n_params(m) < 1_000_000
    assert n_params(m) * 4 < 5 * 1024 * 1024


def test_make_window_baseline_and_shape(tmp_path):
    tr = make_session(tmp_path, labels=LABELS, reps=2)
    s = load_session(tr.path)
    spec = WindowSpec(rate=25.0)
    w = make_window(s.motion, float(s.trials["t_cue"].iloc[0]), spec)
    assert w.shape == (11, spec.n_samples)
    assert np.allclose(w[:, spec.offsets < 0].mean(axis=1), 0, atol=1e-12)
    assert make_window(s.motion, 1e9, spec) is None


def test_blend_probs():
    vocab = ["a", "b", "c"]
    protos = {"a": l2n(np.array([1.0, 0])), "b": l2n(np.array([0, 1.0]))}
    logits = np.array([[0.0, 0.0, 5.0]])
    emb = np.array([[1.0, 0.05]])
    assert blend_probs(logits, emb, vocab, protos, 0.0, 0.1).argmax() == 2
    p = blend_probs(logits, emb, vocab, protos, 1.0, 0.1)
    assert p.argmax() == 0 and p[0, 2] == 0 and np.isclose(p.sum(), 1)
    P = build_prototypes(np.array([[2.0, 0], [4.0, 0], [0, 1.0]]), np.array(["a", "a", "b"]), vocab)
    assert set(P) == {"a", "b"} and np.allclose(P["a"], [1, 0])


def test_selflabel_anchors(tmp_path):
    tr = make_session(tmp_path, mode="whisper", labels=("alpha", "bravo"), reps=1)
    s = load_session(tr.path)
    utts = utterances(s)
    fake = {"items": [{"id": u.id, "transcript": {"words": [
        {"word": u.reference.capitalize() + ",", "start": 0.7, "end": 1.0, "probability": 0.9},
        {"word": "um", "start": 1.2, "end": 1.3, "probability": 0.9}]}} for u in utts]}
    a = words_to_anchors(utts, fake, onset_offset=0.5, min_prob=0.5)[s.session_id]
    assert [x[1] for x in a] == [u.reference for u in utts]
    for (anchor, _, _), u in zip(a, utts):
        cue = s.trials.set_index("trial_idx").loc[int(u.id.split("#")[1]), "t_cue"]
        assert anchor == pytest.approx(cue, abs=1e-3)  # t0 = cue - 0.2; +0.7 word; −0.5 offset


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("m3")
    dirs = sessions(root / "data")
    res = load("train_motion").run(dirs, [], "synth", root / "rep", epochs=25, ckpt_root=root / "ckpt")
    return root, dirs, res


def test_train_motion_loso(trained):
    root, _, res = trained
    assert res["base"]["top1"] > 0.8
    assert res["base"]["top3"] >= res["base"]["top1"]
    cfg = json.loads((Path(res["checkpoint"]) / "config.json").read_text())
    assert cfg["classes"] == list(LABELS[:-1]) + ["rest"]
    assert (root / "rep" / "motion_synth.md").exists()


def test_selflabel_improves_or_runs(trained, tmp_path):
    root, dirs, _ = trained
    wdirs = sessions(tmp_path / "w", n=2, mode="whisper", seed0=10)
    from wspr.io import load_session as ls
    utts = [u for d in wdirs for u in utterances(ls(d))]
    fake = {"items": [{"id": u.id, "transcript": {"words": [
        {"word": u.reference, "start": 0.2 + 0.45, "end": 1.0, "probability": 0.95}]}} for u in utts if u.reference != "rest"]}
    res = load("train_motion").run(dirs, wdirs, "synth-sl", tmp_path / "rep", epochs=25,
                                   ckpt_root=tmp_path / "ckpt", selflabel_asr_result=fake)
    assert res["with_selflabel"] is not None
    assert res["with_selflabel"]["top1"] > 0.7


def test_enroll(trained, tmp_path):
    root, _, res = trained
    enroll = sessions(tmp_path / "e", n=1, seed0=20)
    test = sessions(tmp_path / "t", n=1, seed0=30)
    # Rename to avoid colliding with training session ids.
    out = load("enroll").run(Path(res["checkpoint"]), enroll, test, tmp_path / "rep")
    assert out["after"] >= out["before"] - 0.05
    pj = json.loads((tmp_path / "rep" / "prototypes.json").read_text())
    assert set(pj["prototypes"]) <= set(pj["labels"]) and pj["alpha"] in [0.0, 0.25, 0.5, 0.75, 1.0]


def test_enroll_refuses_training_sessions(trained, tmp_path):
    root, dirs, res = trained
    with pytest.raises(SystemExit):
        load("enroll").run(Path(res["checkpoint"]), dirs[:1], dirs[1:2], tmp_path / "rep")


def test_export_coreml_parity(trained, tmp_path):
    from wspr.export import export, parity
    _, _, res = trained
    meta = export(Path(res["checkpoint"]), tmp_path / "models")
    assert (tmp_path / "models" / "MotionEncoder.mlpackage").exists()
    assert (tmp_path / "models" / "MotionHead.mlpackage").exists()
    p = parity(Path(res["checkpoint"]), tmp_path / "models")
    assert p["max_abs_diff_embedding"] < 1e-3 and p["max_abs_diff_logits"] < 1e-3
    assert meta["classes"][-1] == "rest"
