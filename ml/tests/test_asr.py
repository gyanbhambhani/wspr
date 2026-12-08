import os
import shutil

import numpy as np
import pytest

from synthetic import make_session
from wspr.asr import gain_normalize, normalize_text, utterances, vad_trim, wer
from wspr.io import load_session


def test_normalize_text():
    assert normalize_text("Hello, World!  It's  me.") == "hello world it's me"
    assert normalize_text("Don’t") == "don't"


def test_wer():
    assert wer(["the cat sat"], ["the cat sat"]) == 0
    assert wer(["the cat sat"], ["the cat"]) == pytest.approx(1 / 3)
    assert wer(["a b", "c d"], ["a x", "c d"]) == pytest.approx(1 / 4)  # corpus-level
    assert wer(["hello there"], [""]) == pytest.approx(1.0)


def test_gain_normalize_hits_target_and_limits_peaks():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.001, 16000).astype(np.float32)
    y = gain_normalize(x, -20)
    assert 20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2))) == pytest.approx(-20, abs=0.1)
    spiky = np.zeros(1000, np.float32); spiky[0] = 0.5; spiky[1:] = 0.0001
    assert np.max(np.abs(gain_normalize(spiky, -3))) <= 0.98 + 1e-6
    assert np.all(gain_normalize(np.zeros(10, np.float32)) == 0)


def test_vad_trims_silence_only():
    rate = 16000
    rng = np.random.default_rng(1)
    sil = rng.normal(0, 0.001, rate).astype(np.float32)
    speech = (0.02 * np.sin(2 * np.pi * 200 * np.arange(rate // 2) / rate)).astype(np.float32)
    x = np.concatenate([sil, speech, sil])
    y = vad_trim(x, rate)
    assert 0.5 * rate <= len(y) <= 0.5 * rate + 2 * 0.17 * rate


def test_utterances_cut_at_trial_windows(tmp_path):
    tr = make_session(tmp_path, mode="voiced", reps=2)
    s = load_session(tr.path)
    utts = utterances(s, pre=0.0, post=0.0)
    assert len(utts) == 4  # yes/no × 2, rest excluded
    assert all(abs(len(u.audio) / u.rate - 2.0) < 0.01 for u in utts)
    assert {u.reference for u in utts} == {"yes", "no"}


@pytest.mark.skipif(not os.environ.get("WSPR_ASR_INTEGRATION") or not shutil.which("say"),
                    reason="set WSPR_ASR_INTEGRATION=1 to run the real engine (downloads a model)")
def test_shipping_engine_on_tts(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("m", Path(__file__).parents[1] / "scripts/make_tts_session.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    d = m.build(tmp_path, "voiced", "Samantha", m.sentences()[:3])
    from wspr.asr import transcribe
    res = transcribe(utterances(load_session(d)), "openai_whisper-base.en")
    assert wer([i["reference"] for i in res["items"]], [i["transcript"]["text"] for i in res["items"]]) < 0.2
