"""24-d log-Mel front-end features (paper Sec. II-A): 32 ms window, 10 ms
shift, 80 Hz - 7.2 kHz, computed in numpy/torch (torchaudio is unavailable)."""
import numpy as np
import soundfile as sf
import torch

SR = 16000
WIN = 512   # 32 ms
HOP = 160   # 10 ms
N_MELS = 24
FMIN, FMAX = 80.0, 7200.0


def _hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel2hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_fft=WIN, sr=SR, n_mels=N_MELS, fmin=FMIN, fmax=FMAX):
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = _mel2hz(np.linspace(_hz2mel(fmin), _hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    return fb


_FB = torch.from_numpy(mel_filterbank())
_WINDOW = torch.hann_window(WIN)


def load_audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly
        x = resample_poly(x, SR, sr).astype(np.float32)
    return x


def logmel(x):
    """x: 1-D float waveform at 16 kHz -> (T, 24) float32, per-utterance CMVN.
    Frame t is centred at t*10ms + 16ms (no padding)."""
    x = torch.as_tensor(x, dtype=torch.float32)
    if len(x) < WIN:
        x = torch.nn.functional.pad(x, (0, WIN - len(x)))
    spec = torch.stft(x, WIN, HOP, WIN, _WINDOW, center=False, return_complex=True)
    pw = spec.abs() ** 2                       # (257, T)
    m = torch.log(_FB @ pw + 1e-6).T           # (T, 24)
    m = (m - m.mean(0)) / (m.std(0) + 1e-5)
    return m.numpy().astype(np.float32)


def frame_times(T):
    return np.arange(T) * HOP / SR + WIN / 2 / SR
