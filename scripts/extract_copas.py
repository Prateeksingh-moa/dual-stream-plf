"""Run a trained Dutch PLF model on COPAS 'Text Marloes' (TM) readings of the paper's
122-speaker subset (Trainsets_Testsets/subset_122.txt, ID<TAB>DIA) and cache outputs in
the same format as extract_torgo.py, so eval_copas.py can reuse the paper protocol.

Each TM sentence (TextGrid tier 1, non-'nsp' intervals) is one utterance:
  plf : (T, 21) PLF logits (float16)
  hyp : phone sequence Viterbi-decoded from path-1 posteriors
  ref : espeak-ng (nl) phones of the sentence text, mapped to the Dutch phone set
--kind mel : the paper's log-Mel PLF model (train_plf.py checkpoint), 10 ms frames
--kind w2v : our XLS-R layer-L PLF head (train_w2v_plf.py checkpoint), 20 ms frames
Runs on CPU if no GPU is available. Run with PLF_LANG=nl.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plf.decode import to_phones, viterbi  # noqa: E402
from plf.features import load_audio, logmel  # noqa: E402
from plf.phonology import LANG  # noqa: E402
from prep_mls_nl import espeak, phonemise  # noqa: E402

COPAS = "data/copas_raw/Data/Data"


def read_textgrid(path):
    """First interval tier -> [(t0, t1, text)]."""
    L = [l.strip() for l in open(path, encoding="utf-8", errors="ignore")]
    i = L.index('"IntervalTier"') + 4
    n = int(L[i]); out = []
    for k in range(n):
        t0, t1, txt = float(L[i + 1 + 3 * k]), float(L[i + 2 + 3 * k]), L[i + 3 + 3 * k].strip('"')
        out.append((t0, t1, txt))
    return out


def main():
    assert LANG == "nl", "run with PLF_LANG=nl"
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["mel", "w2v"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--penalty", type=float, default=6.0, help="Viterbi phone-switch penalty (from tune_decoder*)")
    ap.add_argument("--w2v", default="data/models/wav2vec2-xls-r-300m")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    os.makedirs(a.out, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu")
    if a.kind == "mel":
        from plf.model import PLFModel
        ar = ck["args"]
        model = PLFModel(E=ar["E"], use_learnable=not ar["no_learnable"], use_direct=not ar["no_direct"])
        model.load_state_dict(ck["model"]); model.eval().to(dev)
        run = lambda x: model(torch.from_numpy(logmel(x))[None].to(dev))  # noqa: E731
    else:
        from plf.w2v import FrozenW2V
        from plf.w2v_plf import W2VPLFHead
        enc = FrozenW2V(ck["layer"], device=dev, path=a.w2v)
        head = W2VPLFHead(d_in=ck.get("d_in", 1024)).eval().to(dev); head.load_state_dict(ck["model"])
        run = lambda x: {k: v[None] for k, v in head(torch.from_numpy(enc(x)).float().to(dev)).items()}  # noqa: E731

    sub = pd.read_csv(os.path.join(COPAS, "Trainsets_Testsets", "subset_122.txt"), sep="\t", header=None,
                      names=["speaker", "dia"], dtype={"speaker": str})
    g2p = espeak()
    meta, plfs = [], {}
    for spk, dia in zip(sub.speaker, sub.dia):
        wav = os.path.join(COPAS, "TM", f"{spk}_TM.wav")
        x = load_audio(wav)
        segs = [s for s in read_textgrid(wav[:-4] + ".TextGrid") if s[2] and s[2] not in ("nsp", "sp", "sil")]
        _, refs = phonemise([s[2] for s in segs], g2p)
        for j, ((t0, t1, txt), ref) in enumerate(zip(segs, refs)):
            seg = x[int(t0 * 16000): int(t1 * 16000)]
            if len(seg) < 0.3 * 16000:
                continue
            with torch.no_grad():
                o = run(seg)
            key = f"{spk}/TM/{j:02d}"
            plfs[key] = o["plf"][0].float().cpu().numpy().astype(np.float16)
            hyp = to_phones(viterbi(torch.log_softmax(o["p1"][0].float(), -1).cpu().numpy(), a.penalty))
            meta.append({"key": key, "speaker": spk, "session": "TM", "utt": j, "group": re.sub(r"\d", "", spk),
                         "dysarthric": int(not spk.startswith("N")), "dia": float(dia),
                         "dur": len(seg) / 16000, "t0": t0, "t1": t1, "prompt": txt, "ref": ref or "", "hyp": " ".join(hyp)})
        print(spk, len(meta), flush=True)
    pd.DataFrame(meta).to_csv(os.path.join(a.out, "utts.csv"), index=False)
    np.savez(os.path.join(a.out, "plf.npz"), **{k.replace("/", "|"): v for k, v in plfs.items()})
    print("done")


if __name__ == "__main__":
    main()
