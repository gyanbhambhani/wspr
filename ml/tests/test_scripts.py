"""End-to-end runs of the analysis scripts on synthetic sessions with known answers."""
import importlib.util
import json
from pathlib import Path

from synthetic import make_session

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inspect_session(tmp_path):
    tr = make_session(tmp_path / "data", mode="voiced", nod_latency=0.4)
    assert load("inspect_session").main([str(tr.path), "--out", str(tmp_path / "rep")]) == 0
    rep = json.loads((tmp_path / "rep" / tr.path.name / "inspect.json").read_text())
    assert abs(rep["nod"]["peak_latency_s"] - 0.4) <= 0.04
    assert abs(rep["rate"]["all"]["rate_hz_median"] - 25) < 1
    assert (tmp_path / "rep" / tr.path.name / "session_overview.png").exists()


def _sessions(root, signal, n=3, mode="mouthed"):
    return [make_session(root, session_id=f"2026010{i}-000000_synth_{mode}", mode=mode, reps=15,
                         signal=signal, seed=i).path for i in range(n)]


def test_feasibility_detects_strong_signal(tmp_path):
    dirs = _sessions(tmp_path / "data", signal=1.0)
    res = load("feasibility").run(dirs, tmp_path / "rep", n_perm=30, cnn=True, cnn_epochs=15, seed=0)
    words = res["modes"]["mouthed"]["words"]
    assert words["logreg"]["accuracy"] > 0.9
    assert words["logreg"]["perm_p"] < 0.05
    assert words["cnn"]["accuracy"] > 0.8
    assert res["modes"]["mouthed"]["rest_vs_word"]["random_forest"]["balanced_accuracy"] > 0.8
    assert words["control_pre_cue_logreg"]["accuracy"] < 0.75
    # With 30 permutations the minimum p is 1/31 > 0.01, so the gate must not claim a pass.
    md = (tmp_path / "rep" / "feasibility.md").read_text()
    assert "Best mouthed words accuracy" in md and "Criterion met" not in md


def test_feasibility_null_signal_is_chance(tmp_path):
    dirs = _sessions(tmp_path / "data", signal=0.0)
    res = load("feasibility").run(dirs, tmp_path / "rep", n_perm=30, cnn=False, cnn_epochs=0, seed=0)
    words = res["modes"]["mouthed"]["words"]
    assert words["logreg"]["accuracy"] < 0.75
    assert words["logreg"]["perm_p"] > 0.05
