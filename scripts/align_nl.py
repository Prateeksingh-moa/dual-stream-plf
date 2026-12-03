"""Frame-level phone alignments for the Dutch training data (no MFA in this environment).

  --mode ctc     bootstrap: CTC Viterbi forced alignment of the espeak IPA transcript on
                 the multilingual phoneme recogniser wav2vec2-xlsr-53-espeak-cv-ft. A phone
                 runs from its CTC spike to the next phone's spike; blank runs longer than
                 --max_gap frames after a phone become silence (as do lead / tail blanks).
  --mode refine  re-alignment with our own Dutch PLF head (direct phone path p3) on cached
                 XLS-R shards (scripts/prep_w2v_nl.py): states SIL r1 SIL r2 ... rn SIL with
                 optional SIL, i.e. force_align() of the TORGO v2 pipeline.

Output parquet has the MFA-alignment format used for LibriSpeech:
identifier, phones (list incl. "SIL"), start, end (seconds).
Run with PLF_LANG=nl.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_torgo_v2 import force_align  # noqa: E402
from plf.phonology import LANG, PHONE2ID, PHONES  # noqa: E402
from plf.phonology_nl import ipa_to_nl  # noqa: E402

HOP = 0.02
CTC_PATH = "data/models/wav2vec2-xlsr-53-espeak-cv-ft"


def split_vocab(tok, vocab):
    """Greedy longest-match split of an espeak phone into CTC vocabulary tokens."""
    out, i = [], 0
    while i < len(tok):
        for j in range(len(tok), i, -1):
            if tok[i:j] in vocab:
                out.append(vocab[tok[i:j]]); i = j
                break
        else:
            i += 1          # diacritic not in vocab: skip
    return out


def ctc_viterbi(lp, ids, blank):
    """lp (T,V) log-probs, ids token sequence -> per-frame index into ids (-1 = blank)."""
    T, n = len(lp), len(ids)
    S = 2 * n + 1
    lab = np.full(S, blank); lab[1::2] = ids
    emit = lp[:, lab]
    skip = np.zeros(S, bool)
    skip[3::2] = lab[3::2] != lab[1:-2:2]
    NEG = -1e30
    d = np.full(S, NEG); d[0] = emit[0, 0]; d[1] = emit[0, 1]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        c1 = np.concatenate([[NEG], d[:-1]])
        c2 = np.where(skip, np.concatenate([[NEG, NEG], d[:-2]]), NEG)
        st = np.stack([d, c1, c2]); back[t] = st.argmax(0); d = st.max(0) + emit[t]
    s = S - 1 if d[S - 1] >= d[S - 2] else S - 2
    path = np.empty(T, np.int64); path[-1] = s
    for t in range(T - 1, 0, -1):
        path[t - 1] = path[t] - back[t, path[t]]
    return np.where(path % 2 == 1, path // 2, -1)


def segments_from_ctc(fr, owner, n_tok, max_gap):
    """fr per-frame CTC-token index; owner[ctc_token] = espeak-token index ->
    list of (espeak token index, start frame, end frame)."""
    T = len(fr)
    first = np.full(n_tok, -1); last = np.full(n_tok, -1)
    for t, c in enumerate(fr):
        if c >= 0:
            k = owner[c]
            if first[k] < 0:
                first[k] = t
            last[k] = t
    if (first < 0).any():
        return None
    segs = []
    for k in range(n_tok):
        nxt = first[k + 1] if k + 1 < n_tok else T
        end = nxt if nxt - last[k] - 1 <= max_gap else last[k] + 1 + max_gap // 2
        segs.append((k, first[k], max(end, first[k] + 1)))
    return segs


def to_parquet_row(uid, phone_segs, T):
    """phone_segs: [(phone, s, e)] in frames -> MFA-style row with SIL fill."""
    ph, st, en, t = [], [], [], 0
    for p, s, e in phone_segs:
        if s > t:
            ph.append("SIL"); st.append(t * HOP); en.append(s * HOP)
        ph.append(p); st.append(s * HOP); en.append(e * HOP); t = e
    if t < T:
        ph.append("SIL"); st.append(t * HOP); en.append(T * HOP)
    return {"identifier": uid, "phones": ph, "start": np.array(st), "end": np.array(en)}


def run_ctc(man, a):
    from transformers import Wav2Vec2ForCTC
    vocab = json.load(open(os.path.join(CTC_PATH, "vocab.json")))
    blank = vocab["<pad>"]
    model = Wav2Vec2ForCTC.from_pretrained(CTC_PATH).eval().cuda().half()
    rows, fail = [], 0
    for i, r in enumerate(man.itertuples()):
        x, _ = sf.read(r.path, dtype="float32")
        x = (x - x.mean()) / (x.std() + 1e-7)
        with torch.no_grad():
            lp = torch.log_softmax(model(torch.from_numpy(x)[None].cuda().half()).logits[0].float(), -1).cpu().numpy()
        toks = r.ipa.split()
        ids, owner = [], []
        for k, t in enumerate(toks):
            v = split_vocab(t, vocab)
            ids += v; owner += [k] * len(v)
        segs = segments_from_ctc(ctc_viterbi(lp, np.array(ids), blank), owner, len(toks), a.max_gap) \
            if ids and 2 * len(ids) + 1 <= 2 * len(lp) else None
        if segs is None:
            fail += 1
            continue
        ps = []
        for k, s, e in segs:
            m = ipa_to_nl(toks[k])
            if not m:
                continue
            b = np.linspace(s, e, len(m) + 1).round().astype(int)
            ps += [(p, b[j], max(b[j + 1], b[j] + 1)) for j, p in enumerate(m)]
        rows.append(to_parquet_row(r.identifier, ps, len(lp)))
        if i % 2000 == 0:
            print(i, "fail", fail, flush=True)
    print("aligned", len(rows), "failed", fail)
    return rows


def run_refine(man, a):
    from plf.w2v_plf import W2VPLFHead
    ck = torch.load(a.ckpt)
    head = W2VPLFHead(d_in=ck.get("d_in", 768)).cuda().eval(); head.load_state_dict(ck["model"])
    ref = dict(zip(man.identifier, man.phones))
    rows, fail = [], 0
    for f in sorted(glob.glob(os.path.join(a.shards, "*.npz"))):
        z = np.load(f)
        for u, s, e in zip(z["utts"], z["offsets"][:-1], z["offsets"][1:]):
            with torch.no_grad():
                lp = torch.log_softmax(head(torch.from_numpy(z["feat"][s:e]).cuda().float())["p3"], -1).cpu().numpy()
            segs = force_align(lp, [PHONE2ID[p] for p in ref[u].split()])
            if segs is None:
                fail += 1
                continue
            rows.append(to_parquet_row(u, [(PHONES[p], s0, e0) for p, s0, e0 in segs], e - s))
        print(f, len(rows), flush=True)
    print("aligned", len(rows), "failed", fail)
    return rows


def main():
    assert LANG == "nl", "run with PLF_LANG=nl"
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["ctc", "refine"], default="ctc")
    ap.add_argument("--max_gap", type=int, default=8)
    ap.add_argument("--ckpt")
    ap.add_argument("--shards")
    a = ap.parse_args()
    man = pd.read_parquet(a.manifest)
    rows = run_ctc(man, a) if a.mode == "ctc" else run_refine(man, a)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out, index=False)
    sil = np.mean([np.sum((r.end - r.start)[np.array(r.phones) == "SIL"]) / r.end[-1] for r in df.itertuples()])
    dur = np.concatenate([(r.end - r.start)[np.array(r.phones) != "SIL"] for r in df.itertuples()])
    print(f"silence fraction {sil:.3f}; phone duration mean {dur.mean()*1000:.0f} ms, median {np.median(dur)*1000:.0f} ms")


if __name__ == "__main__":
    main()
