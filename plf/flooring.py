"""Noise flooring: remove recording-condition cues from the noise floor.

TORGO's dysarthric recordings have a much lower noise floor than the controls'
(median 41 vs 30 dB below the speech peak, head mic): the floor alone separates the
groups (speaker-level AUROC 0.95). We add the same kind of stationary noise to every
utterance at a fixed level relative to its own speech (default 20 dB below the 95th
percentile 20 ms frame power), so the original floor is masked in both groups.
Noise: pink (1/f) noise, deterministic per utterance key.
"""
import zlib

import numpy as np


def pink_noise(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(X / np.sqrt(f), n)
    return x / (x.std() + 1e-12)


def floor_noise(x, key, snr_db=20.0, frame=320):
    n = len(x) // frame * frame
    pw = (x[:n].reshape(-1, frame) ** 2).mean(1) if n else np.array([np.mean(x ** 2)])
    ref = np.percentile(pw, 95)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    noise = pink_noise(len(x), rng) * np.sqrt(ref * 10 ** (-snr_db / 10))
    return (x + noise).astype(np.float32)
