import json

import numpy as np
import pytest

from synthetic import make_session, write_wav
from wspr.io import SessionError, load_session, read_wav_pcm16, validate_session


def test_synthetic_session_validates(tmp_path):
    tr = make_session(tmp_path)
    errors, warnings = validate_session(tr.path)
    assert errors == []
    s = load_session(tr.path)
    assert s.mode == "mouthed"
    assert len(s.trials) == 30
    assert set(s.trials["label"]) == {"yes", "no", "rest"}
    assert s.calibration("nod")["t_cue"] == pytest.approx(tr.nod_cue_t)


def test_discards_applied(tmp_path):
    tr = make_session(tmp_path, discard=[0, 5])
    s = load_session(tr.path)
    assert len(s.trials) == 28
    assert 0 not in set(s.trials["trial_idx"]) and 5 not in set(s.trials["trial_idx"])


def test_truncated_wav_header_recovered(tmp_path):
    x = np.linspace(-0.5, 0.5, 1000)
    p = tmp_path / "a.wav"
    write_wav(p, x, 16000, header_bytes=200)  # stale header: says 100 samples
    y, rate, warnings = read_wav_pcm16(p)
    assert rate == 16000 and len(y) == 1000
    assert warnings and "header" in warnings[0]
    np.testing.assert_allclose(y, x, atol=1 / 32767)


def test_partial_last_lines_tolerated(tmp_path):
    tr = make_session(tmp_path)
    with open(tr.path / "motion.csv", "a") as f:
        f.write("1234.5,left,1,0")  # crash mid-row
    with open(tr.path / "events.jsonl", "a") as f:
        f.write('{"kind": "tri')    # crash mid-line
    errors, _ = validate_session(tr.path)
    assert errors == []


def test_schema_version_mismatch(tmp_path):
    tr = make_session(tmp_path)
    meta = json.loads((tr.path / "meta.json").read_text())
    meta["schema_version"] = 99
    (tr.path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SessionError, match="schema_version"):
        load_session(tr.path)
    errors, _ = validate_session(tr.path)
    assert errors


def test_missing_file(tmp_path):
    tr = make_session(tmp_path)
    (tr.path / "motion.csv").unlink()
    errors, _ = validate_session(tr.path)
    assert errors and "motion.csv" in errors[0]


def test_bad_first_sample_t_detected(tmp_path):
    tr = make_session(tmp_path)
    p = tr.path / "audio_timing.json"
    at = json.loads(p.read_text())
    at["first_sample_t"] += 0.01
    p.write_text(json.dumps(at))
    errors, _ = validate_session(tr.path)
    assert any("first_sample_t" in e for e in errors)
