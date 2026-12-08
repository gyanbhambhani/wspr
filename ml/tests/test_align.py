import numpy as np
import pandas as pd
import pytest

from synthetic import make_session
from wspr.align import (audio_drift_report, audio_sample_times, epoch, fix_quaternion_hemisphere,
                        mach_ticks_to_seconds, primary_stream, rate_report, resample, rms_envelope)
from wspr.analysis import audio_onsets, nod_alignment
from wspr.io import load_session


# Same known values as mac/WsprCore/Tests/WsprCoreTests/ClockTests.swift — keep in sync.
def test_mach_conversion_known_values():
    assert mach_ticks_to_seconds(24_000_000, 125, 3) == 1.0
    assert mach_ticks_to_seconds(0, 125, 3) == 0.0
    assert mach_ticks_to_seconds(1, 125, 3) == pytest.approx(125 / 3 / 1e9, rel=1e-12)
    assert mach_ticks_to_seconds(24_000_000_000_001, 125, 3) == pytest.approx(1_000_000 + 125 / 3 / 1e9, abs=1e-9)
    assert mach_ticks_to_seconds(1_500_000_000, 1, 1) == 1.5


def test_audio_times_with_and_without_blocks(tmp_path):
    tr = make_session(tmp_path)
    s = load_session(tr.path)
    t_plain = audio_sample_times(len(s.audio), s.audio_timing)
    t_blocks = audio_sample_times(len(s.audio), s.audio_timing, s.audio_blocks)
    assert t_plain[0] == pytest.approx(tr.audio_first_t, abs=1e-9)
    np.testing.assert_allclose(t_blocks, t_plain, atol=1e-6)
    rep = audio_drift_report(s.audio_timing, s.audio_blocks, s.audio_rate)
    assert rep["engine_discontinuities"] == 0 and abs(rep["max_abs_drift_ms"]) < 0.01


def test_audio_times_follow_block_host_times():
    timing = {"first_sample_t": 10.0, "timebase_numer": 1, "timebase_denom": 1, "sample_rate": 100.0}
    # Second block starts 0.5 s later than the sample count implies (dropped audio).
    blocks = pd.DataFrame({"sample_index": [0, 100], "frames": [100, 100],
                           "engine_sample_time": [0, 150], "host_time": [10_000_000_000, 11_500_000_000]})
    t = audio_sample_times(200, timing, blocks)
    assert t[0] == pytest.approx(10.0) and t[99] == pytest.approx(10.99)
    assert t[100] == pytest.approx(11.5) and t[199] == pytest.approx(12.49)
    assert audio_drift_report(timing, blocks, 100.0)["engine_discontinuities"] == 1


def test_audio_bursts_align_with_events(tmp_path):
    tr = make_session(tmp_path, mode="voiced")
    s = load_session(tr.path)
    on = audio_onsets(s)
    lat = on["latency_s"].dropna()
    assert len(lat) == len(tr.burst_times)
    assert lat.median() == pytest.approx(0.3, abs=0.011)  # planted 300 ms, 10 ms envelope


def test_rate_report_measures_rate_and_gaps(tmp_path):
    tr = make_session(tmp_path, rate=50.0, gap=(1020.0, 1021.0))
    s = load_session(tr.path)
    r = rate_report(s.motion)
    assert r["all"]["rate_hz_median"] == pytest.approx(50.0, rel=0.03)
    assert r["all"]["n_gaps"] == 1
    assert r["all"]["gap_total_s"] == pytest.approx(1.0, abs=0.06)
    assert r["left"]["n"] == r["all"]["n"]


def test_resample_marks_gaps_nan():
    t = np.array([0.0, 0.1, 0.2, 1.0, 1.1])
    x = np.arange(5.0)
    out = resample(t, x, np.array([0.05, 0.2, 0.5, 1.05, 1.1, 1.2, -0.1]), max_gap=0.15)[:, 0]
    assert out[0] == pytest.approx(0.5)
    assert out[1] == pytest.approx(2.0)
    assert np.isnan(out[2])          # inside the 0.8 s gap
    assert out[3] == pytest.approx(3.5)
    assert out[4] == pytest.approx(4.0)  # exactly the last sample
    assert np.isnan(out[5]) and np.isnan(out[6])


def test_quaternion_hemisphere():
    q = np.array([[1, 0, 0, 0], [-0.99, -0.1, 0, 0], [0.98, 0.2, 0, 0]], dtype=float)
    f = fix_quaternion_hemisphere(q)
    assert (f[:, 0] > 0).all()


def test_primary_stream_picks_dominant_bud():
    m = pd.DataFrame({"t": [0, 0.1, 0.1, 0.2, 0.3], "sensor_location": ["left", "left", "right", "left", "left"],
                      "x": [1, 2, 3, 4, 5]})
    p, loc = primary_stream(m)
    assert loc == "left" and list(p["x"]) == [1, 2, 4, 5]


def test_epoch_recovers_planted_signal(tmp_path):
    tr = make_session(tmp_path, noise=0.001)
    s = load_session(tr.path)
    X, off, valid = epoch(s.motion, s.trials, tr.rate, pre=0.5, post=0.5, channels=["uacc_z", "uacc_y"])
    assert valid.all()
    assert X.shape == (30, 2, int(round(3.0 * tr.rate)))
    labels = s.trials["label"].to_numpy()
    peak_i = int(np.argmin(np.abs(off - 0.6)))
    yes_z = X[labels == "yes", 0, peak_i].mean()
    no_z = X[labels == "no", 0, peak_i].mean()
    assert yes_z > 0.04 and abs(no_z) < 0.01


def test_epoch_invalidates_windows_in_gaps(tmp_path):
    tr = make_session(tmp_path)
    s = load_session(tr.path)
    first = s.trials.iloc[0]
    gap = (first["t_cue"] + 0.5, first["t_cue"] + 1.0)
    m = s.motion[(s.motion["t"] < gap[0]) | (s.motion["t"] > gap[1])]
    _, _, valid = epoch(m, s.trials, tr.rate)
    assert not valid[0] and valid[1:].all()


def test_nod_alignment_recovers_latency(tmp_path):
    tr = make_session(tmp_path, nod_latency=0.45, rate=25.0)
    s = load_session(tr.path)
    res = nod_alignment(s)
    assert res["peak_latency_s"] == pytest.approx(0.45, abs=1.0 / tr.rate)
    assert 0.2 < res["onset_latency_s"] < 0.45


def test_rms_envelope():
    rate = 1000
    t = np.arange(2000) / rate
    a = np.where(t >= 1.0, 0.5, 0.0)
    tc, rms = rms_envelope(a, t, 0.01, rate)
    assert len(tc) == 200
    assert rms[:100].max() == 0 and rms[100:].min() == pytest.approx(0.5)
