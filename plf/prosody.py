"""Prosodic stream (proposal Sec. 3): Praat via Parselmouth on the raw waveform,
10 ms hop. Returns P in R^{T x 4} on a given time grid:
  0  F0        semitones re 100 Hz (0 where unvoiced)
  1  dF0       frame-to-frame F0 change in semitones (0 unless both frames voiced)
  2  energy    intensity in dB relative to the utterance maximum (channel-gain invariant)
  3  periodicity  HNR (dB) clipped to [0, 40] / 40; 0 where aperiodic
"""
import numpy as np
import parselmouth

PROS_NAMES = ["f0_st", "delta_f0", "energy_rel_db", "periodicity"]
PITCH_FLOOR, PITCH_CEIL = 60.0, 500.0


def prosody(wav, grid, sr=16000):
    s = parselmouth.Sound(wav.astype(np.float64), sr)
    p = s.to_pitch_ac(time_step=0.01, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEIL)
    f0 = p.selected_array["frequency"]
    voiced = f0 > 0
    st = np.where(voiced, 12 * np.log2(np.maximum(f0, 1) / 100.0), 0.0)
    # sample on the grid (nearest frame for F0/voicing so voiced/unvoiced stays crisp)
    idx = np.clip(np.round((grid - p.xs()[0]) / 0.01).astype(int), 0, len(f0) - 1)
    st_g, v_g = st[idx], voiced[idx]
    d = np.zeros_like(st_g)
    both = v_g[1:] & v_g[:-1]
    d[1:][both] = np.diff(st_g)[both]

    it = s.to_intensity(minimum_pitch=PITCH_FLOOR, time_step=0.01)
    iv = it.values[0]
    en = np.interp(grid, it.xs(), iv - iv.max()) if len(iv) else np.zeros_like(grid)

    h = s.to_harmonicity_cc(time_step=0.01, minimum_pitch=PITCH_FLOOR)
    hv = np.clip(h.values[0], 0, 40) / 40.0
    per = np.interp(grid, h.xs(), hv)
    return np.stack([st_g, d, en, per], 1).astype(np.float32)
