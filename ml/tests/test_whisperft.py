import numpy as np

from wspr.whisperft.channel import ChannelParams, airpods_channel, band_limit, colored_noise, prepare, rms_db
from wspr.whisperft.sources import hash_split, harvard_sentences, app_sentences, ears_split, to_mono16k

R = 16000


def tone_mix(n=R * 2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / R
    return (0.1 * np.sin(2 * np.pi * 500 * t) + 0.1 * np.sin(2 * np.pi * 6500 * t)
            + 0.01 * rng.standard_normal(n)).astype(np.float32)


def band_energy(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / R)
    s = np.abs(np.fft.rfft(x)) ** 2
    return s[(f >= lo) & (f < hi)].sum()


def test_channel_deterministic_and_finite():
    x = tone_mix()
    a = airpods_channel(x, np.random.default_rng(3))
    b = airpods_channel(x, np.random.default_rng(3))
    assert np.array_equal(a, b) and len(a) == len(x) and np.isfinite(a).all()
    assert np.abs(a).max() <= 1.0


def test_channel_level_and_snr():
    x = tone_mix()
    p = ChannelParams(speech_db=-40, snr_db=10, noise_exp=0, low_hz=100, high_hz=7600, gate=0, gate_floor_db=-20)
    y = airpods_channel(x, np.random.default_rng(0), p)
    # speech at -40 plus noise 10 dB down -> total about -39.6 dBFS
    assert abs(rms_db(y) - (-39.6)) < 1.0


def test_narrowband_removes_high_band():
    x = tone_mix()
    y = band_limit(x, 100, 3600)
    assert band_energy(y, 6000, 7000) < 1e-4 * band_energy(x, 6000, 7000)
    assert band_energy(y, 400, 600) > 0.5 * band_energy(x, 400, 600)


def test_colored_noise_unit_rms():
    for e in (0.0, 1.0, 2.0):
        assert abs(np.sqrt(np.mean(colored_noise(R, np.random.default_rng(1), e) ** 2)) - 1) < 1e-3


def test_prepare_normalizes_quiet_input():
    x = tone_mix() * 0.003
    y = prepare(np.concatenate([np.zeros(R, np.float32), x, np.zeros(R, np.float32)]))
    assert abs(rms_db(y) - (-20)) < 1.5
    assert len(y) < 4 * R  # leading/trailing silence trimmed


def test_splits_and_texts():
    assert hash_split("abc") == hash_split("abc")
    frac = np.mean([hash_split(str(i)) == "test" for i in range(4000)])
    assert 0.12 < frac < 0.18
    assert [ears_split(s) for s in (1, 99, 100, 101, 102, 107)] == ["train", "train", "val", "val", "test", "test"]
    h, a = harvard_sentences(), app_sentences()
    assert len(h) == 720 and len(a) == 50 and h[0].startswith("The birch canoe")
    assert not set(h[:600]) & set(h[600:])


def test_to_mono16k():
    x = np.stack([np.ones(48000), np.ones(48000)], axis=1)
    y = to_mono16k(x, 48000)
    assert len(y) == 16000 and y.dtype == np.float32
