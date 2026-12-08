"""Simulated AirPods call-mode channel, and the inference-time preprocessing.

On macOS the AirPods mic runs in Bluetooth call mode (24 kHz mono here; 8/16 kHz on
older links) with on-device noise suppression tuned for voice. A whisper arrives quiet,
band-limited, noisy, and partially gated away. `airpods_channel` approximates that so a
model trained on clean whispers sees the kind of audio wspr actually captures. It is an
approximation, not a measured model of the AirPods DSP.

`prepare` is what wspr applies to every utterance before Whisper (trim + gain), so
training applies it too.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt, stft, istft

from ..asr import gain_normalize, vad_trim

RATE = 16000


def rms_db(x: np.ndarray) -> float:
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-20)


def colored_noise(n: int, rng: np.random.Generator, exponent: float) -> np.ndarray:
    """1/f^exponent noise (0 white, 1 pink, 2 brown), unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    spec /= f ** (exponent / 2)
    x = np.fft.irfft(spec, n)
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype(np.float32)


def band_limit(x: np.ndarray, low_hz: float, high_hz: float, rate: int = RATE) -> np.ndarray:
    nyq = rate / 2
    high = min(high_hz, nyq * 0.98)
    sos = butter(6, [low_hz / nyq, high / nyq], btype="band", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def noise_gate(x: np.ndarray, strength: float, floor_db: float, rate: int = RATE) -> np.ndarray:
    """Crude single-channel noise suppressor (spectral subtraction with a gain floor):
    bins near the per-frequency noise floor are attenuated. Low-level whisper energy
    gets eaten the same way a voice-tuned suppressor eats it."""
    if strength <= 0 or len(x) < 512:
        return x
    _, _, X = stft(x, fs=rate, nperseg=512, noverlap=384)
    p = np.abs(X) ** 2
    noise = np.percentile(p, 20, axis=1, keepdims=True)
    gain = np.clip(1 - strength * noise / (p + 1e-20), 10 ** (floor_db / 20), 1.0)
    _, y = istft(X * gain, fs=rate, nperseg=512, noverlap=384)
    return y[: len(x)].astype(np.float32)


@dataclass
class ChannelParams:
    speech_db: float      # speech RMS level before noise, dBFS
    snr_db: float         # speech-to-noise ratio
    noise_exp: float      # noise colour
    low_hz: float
    high_hz: float        # 3.6 kHz = narrowband call link; 7.6 kHz = wideband
    gate: float           # suppressor strength (0 = off)
    gate_floor_db: float

    @staticmethod
    def sample(rng: np.random.Generator) -> "ChannelParams":
        return ChannelParams(
            speech_db=float(rng.uniform(-55, -30)),
            snr_db=float(rng.uniform(3, 30)),
            noise_exp=float(rng.choice([0.0, 1.0, 2.0])),
            low_hz=float(rng.uniform(60, 250)),
            high_hz=float(rng.choice([3600.0, 7000.0, 7600.0], p=[0.15, 0.35, 0.5])),
            gate=float(rng.choice([0.0, rng.uniform(0.5, 2.5)], p=[0.3, 0.7])),
            gate_floor_db=float(rng.uniform(-25, -8)),
        )


def airpods_channel(x: np.ndarray, rng: np.random.Generator, params: ChannelParams | None = None,
                    rate: int = RATE) -> np.ndarray:
    """Clean whisper at `rate` -> what the AirPods call-mode mic plausibly delivers."""
    p = params or ChannelParams.sample(rng)
    x = np.asarray(x, np.float32)
    x = band_limit(x, p.low_hz, p.high_hz, rate)
    x = x * (10 ** ((p.speech_db - rms_db(x)) / 20))
    noise = colored_noise(len(x), rng, p.noise_exp) * (10 ** ((p.speech_db - p.snr_db) / 20))
    y = x + band_limit(noise, 40, rate / 2 * 0.98, rate)
    y = noise_gate(y, p.gate, p.gate_floor_db, rate)
    return np.clip(y, -1, 1).astype(np.float32)


def prepare(x: np.ndarray, rate: int = RATE) -> np.ndarray:
    """Inference preprocessing shared with the app: trim leading/trailing silence, then
    normalise to -20 dBFS RMS."""
    return gain_normalize(vad_trim(np.asarray(x, np.float32), rate))
