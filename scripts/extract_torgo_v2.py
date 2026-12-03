"""v2 feature extraction on noise-floored TORGO audio (see plf/flooring.py).

Same utterances / microphones as the baseline (<baseline_dir>/utts.csv). Per utterance:
  * paper extractor (log-mel PLF CNN) on floored audio -> PLF logits + PER hypothesis
    (penalty 6), written as a baseline-format dir so eval_baseline.py runs unchanged;
  * wav2vec2 PLF head on floored audio -> PLF logits, PER hypotheses from p1 / p3
    (penalty 2 for both, tuned on LibriSpeech dev-clean: scripts/tune_decoder_w2v.py);
  * forced alignment of the CMUdict reference phones on p3 log-posteriors (optional
    silence between phones) -> per-utterance sufficient statistics for
      GOP (mean log-posterior of the canonical phone), LPP (canonical - best),
      segment phone accuracy, per-PLF mismatch vs. the canonical M row (|M| = 1 only),
      timing (phone frames, internal pause frames, log phone durations);
  * prosody on floored audio, statistics over speech frames (w2v speech logit > 0):
      F0 (semitones) mean/var over voiced frames, voiced fraction, |dF0|, energy var.
Statistics are stored as sums/counts so chunks aggregate exactly (stats.csv).
"""
import argparse
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.decode import to_phones, viterbi  # noqa: E402
from plf.features import load_audio, logmel  # noqa: E402
from plf.flooring import floor_noise  # noqa: E402
from plf.model import PLFModel  # noqa: E402
from plf.phonology import M_MATRIX, PHONE2ID, PHONES, PLFS  # noqa: E402
from plf.prosody import prosody  # noqa: E402
from plf.w2v import FrozenW2V, w2v_frame_times  # noqa: E402
from plf.w2v_plf import W2VPLFHead  # noqa: E402

ROOT, SNR = None, 15.0
M = np.asarray(M_MATRIX, dtype=np.float32)
SIL = PHONE2ID["SIL"]


def audio(key, mic):
    spk, sess, uid = key.split("/")
    return floor_noise(load_audio(os.path.join(ROOT, spk, sess, f"wav_{mic}Mic", uid + ".wav")), key, SNR)


def _pros(args):
    key, mic = args
    x = audio(key, mic)
    T = int(len(x) / 16000 / 0.01)
    return key, prosody(x, 0.005 + 0.01 * np.arange(T))


def force_align(lp, ref):
    """lp (T,P) log-posteriors, ref list of phone ids -> list of (phone, start, end) or None.
    States: SIL r1 SIL r2 ... rn SIL; SIL states optional."""
    T, n = len(lp), len(ref)
    if n == 0 or T < n:
        return None
    states = [SIL] + [x for r in ref for x in (r, SIL)]
    S = len(states)
    is_ph = np.array([i % 2 == 1 for i in range(S)])
    emit = lp[:, states]                                    # (T, S)
    NEG = -1e9
    delta = np.full(S, NEG); delta[0] = emit[0, 0]; delta[1] = emit[0, 1]
    back = np.zeros((T, S), dtype=np.int8)                  # 0 stay, 1 from j-1, 2 from j-2
    skip_ok = np.zeros(S, bool); skip_ok[3::2] = True       # phone j from phone j-2
    for t in range(1, T):
        c0 = delta
        c1 = np.concatenate([[NEG], delta[:-1]])
        c2 = np.where(skip_ok, np.concatenate([[NEG, NEG], delta[:-2]]), NEG)
        stack = np.stack([c0, c1, c2])
        back[t] = stack.argmax(0)
        delta = stack.max(0) + emit[t]
    end = S - 1 if delta[S - 1] >= delta[S - 2] else S - 2
    path = np.empty(T, dtype=np.int32); path[-1] = end
    for t in range(T - 1, 0, -1):
        path[t - 1] = path[t] - back[t, path[t]]
    segs, t = [], 0
    while t < T:
        s = path[t]; u = t
        while u < T and path[u] == s:
            u += 1
        if is_ph[s]:
            segs.append((states[s], t, u))
        t = u
    return segs


def align_stats(lp3, V, ref_ids):
    st = {}
    segs = force_align(lp3, ref_ids)
    if segs is None:
        return st
    sig = 1 / (1 + np.exp(-V))
    gop = lpp = cor = 0.0
    mis = np.zeros(len(PLFS)); app = np.zeros(len(PLFS))
    ld = []
    for ph, a, b in segs:
        seg = lp3[a:b]
        gop += seg[:, ph].mean(); lpp += (seg[:, ph] - seg.max(1)).mean()
        cor += float(seg.mean(0).argmax() == ph)
        row = M[ph]; on = np.abs(row) == 1
        pred = sig[a:b] > 0.5
        mis[on] += (pred[:, on] != (row[on] > 0)).mean(0); app[on] += 1
        ld.append(np.log((b - a) * 0.02))
    first, last = segs[0][1], segs[-1][2]
    ph_frames = sum(b - a for _, a, b in segs)
    st.update({"n_ph": len(segs), "gop": gop, "lpp": lpp, "ph_correct": cor,
               "ph_frames": ph_frames, "pause_frames": (last - first) - ph_frames, "span_frames": last - first,
               "logdur": float(np.sum(ld)), "logdur2": float(np.sum(np.square(ld)))})
    for f, name in enumerate(PLFS):
        st[f"mis_{name}"] = mis[f]; st[f"app_{name}"] = app[f]
    return st


def pros_stats(P, V10):
    sp = V10[:, PLFS.index("speech")] > 0
    f0, dF, en, = P[:, 0], P[:, 1], P[:, 2]
    vo = sp & (f0 != 0)
    both = vo & np.concatenate([[False], vo[:-1]])
    return {"n_sp": int(sp.sum()), "n_vo": int(vo.sum()), "f0": float(f0[vo].sum()), "f02": float((f0[vo] ** 2).sum()),
            "absdf0": float(np.abs(dF[both]).sum()), "n_df0": int(both.sum()),
            "en": float(en[sp].sum()), "en2": float((en[sp] ** 2).sum())}


def w2v_long(enc, x, piece=20 * 16000):
    """Encode long recordings in 20 s pieces (GPU memory; the node's GPU is shared)."""
    if len(x) <= piece:
        return enc(x)
    return np.concatenate([enc(x[s:s + piece]) for s in range(0, len(x), piece) if len(x[s:s + piece]) >= 400])


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--torgo", required=True)
    ap.add_argument("--baseline_dir", required=True)
    ap.add_argument("--mel_ckpt", default="runs/plf_full/best.pt")
    ap.add_argument("--w2v_ckpt", default="runs/w2v_plf/best.pt")
    ap.add_argument("--out_root", default="data")
    a = ap.parse_args()
    ROOT = a.torgo
    utts = pd.read_csv(os.path.join(a.baseline_dir, "utts.csv"), keep_default_na=False)
    dirs = {d: os.path.join(a.out_root, d) for d in ["torgo_v2", "torgo_floor_mel", "torgo_floor_w2v"]}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(a.baseline_dir, "fda.csv"), d)

    with Pool(8) as pool:
        PR = dict(pool.imap(_pros, zip(utts.key, utts.mic), chunksize=16))
    print("prosody done", flush=True)

    ck = torch.load(a.mel_ckpt, map_location="cpu"); ar = ck["args"]
    mel_model = PLFModel(E=ar["E"], use_learnable=not ar["no_learnable"], use_direct=not ar["no_direct"])
    mel_model.load_state_dict(ck["model"]); mel_model.eval().cuda()
    ck = torch.load(a.w2v_ckpt)
    head = W2VPLFHead().cuda().eval(); head.load_state_dict(ck["model"])
    enc = FrozenW2V(ck["layer"])

    mel_plf, w2v_plf, dual, hyp_mel, hyp1, hyp3, stats = {}, {}, {}, [], [], [], []
    for i, (key, mic, ref) in enumerate(zip(utts.key, utts.mic, utts.ref)):
        x = audio(key, mic); kk = key.replace("/", "|")
        with torch.no_grad():
            o = mel_model(torch.from_numpy(logmel(x))[None].cuda())
            mel_plf[kk] = o["plf"][0].float().cpu().numpy().astype(np.float16)
            hyp_mel.append(" ".join(to_phones(viterbi(torch.log_softmax(o["p1"][0], -1).cpu().numpy(), 6.0))))
            w = head(torch.from_numpy(w2v_long(enc, x)).cuda().float())
        V = w["plf"].cpu().numpy()
        lp1 = torch.log_softmax(w["p1"], -1).cpu().numpy(); lp3 = torch.log_softmax(w["p3"], -1).cpu().numpy()
        hyp1.append(" ".join(to_phones(viterbi(lp1, 2.0)))); hyp3.append(" ".join(to_phones(viterbi(lp3, 2.0))))
        w2v_plf[kk] = V.astype(np.float16)
        P = PR[key]; grid = 0.005 + 0.01 * np.arange(len(P)); tw = w2v_frame_times(len(V))
        V10 = np.stack([np.interp(grid, tw, V[:, f]) for f in range(V.shape[1])], 1)
        dual[kk + "|V"] = V10.astype(np.float16); dual[kk + "|P"] = P.astype(np.float16)
        st = {"key": key, **pros_stats(P, V10)}
        if ref:
            st.update(align_stats(lp3, V, [PHONE2ID[p] for p in ref.split()]))
        stats.append(st)
        if i % 1000 == 0:
            print(i, flush=True)

    u = utts.copy()
    u.assign(hyp=hyp_mel).to_csv(os.path.join(dirs["torgo_floor_mel"], "utts.csv"), index=False)
    np.savez(os.path.join(dirs["torgo_floor_mel"], "plf.npz"), **mel_plf)
    u.assign(hyp=hyp1).to_csv(os.path.join(dirs["torgo_floor_w2v"], "utts.csv"), index=False)
    np.savez(os.path.join(dirs["torgo_floor_w2v"], "plf.npz"), **w2v_plf)
    u.assign(hyp=hyp3, hyp_p1=hyp1, hyp_mel=hyp_mel).to_csv(os.path.join(dirs["torgo_v2"], "utts.csv"), index=False)
    np.savez(os.path.join(dirs["torgo_v2"], "dual.npz"), **dual)
    pd.DataFrame(stats).to_csv(os.path.join(dirs["torgo_v2"], "stats.csv"), index=False)
    print("done", len(u))


if __name__ == "__main__":
    main()
