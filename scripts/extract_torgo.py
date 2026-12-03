"""Run the trained PLF model on TORGO and cache frame-level outputs.

For every utterance (one microphone per utterance, head mic preferred):
  plf  : (T, 21) PLF logits (float16), 10 ms frames
  dec  : phone sequence Viterbi-decoded from path-1 posteriors (fixed M)
  ref  : reference phone sequence from the prompt via CMUdict (first pronunciation;
         empty if the prompt is not plain text or contains an out-of-vocabulary word)
Writes <out>/utts.csv (metadata) and <out>/plf.npz.
Also parses the FDA sheets in <spk>/Notes/<spk>.csv -> <out>/fda.csv.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.features import load_audio, logmel  # noqa: E402
from plf.decode import to_phones, viterbi  # noqa: E402
from plf.model import PLFModel  # noqa: E402
from plf.phonology import PHONES, PHONE2ID, map_phone  # noqa: E402

FDA_MAP = {"a": 8, "a/b": 7, "b": 6, "b/c": 5, "c": 4, "c/d": 3, "d": 2, "d/e": 1, "e": 0}


def parse_fda(path):
    """Return {(section, subtest): score 0-8 (8 = normal function)}."""
    rows, section = {}, None
    with open(path, encoding="utf-8", errors="ignore") as f:
        for r in csv.reader(f):
            r = [c.strip() for c in r] + ["", "", ""]
            if r[0].lower().startswith("summary"):
                break
            if r[0] and r[0].lower() not in ("assessment", "date"):
                section = r[0].rstrip(".")
            g = r[2].lower().replace(" ", "")
            if section and r[1] and g in FDA_MAP:
                rows[(section, r[1])] = FDA_MAP[g]
    return rows


def prompt_to_ref(text, cmu):
    t = text.strip()
    if not t or ".jpg" in t.lower() or t.startswith("[") or t.lower() == "xxx":
        return None
    words = re.sub(r"[^A-Za-z' ]", " ", t).lower().split()
    if not words or any(w not in cmu for w in words):
        return None
    ph = [map_phone(p) for w in words for p in cmu[w][0]]
    ph = [PHONES[i] for i in ph if i is not None and PHONES[i] != "SIL"]
    return " ".join(ph) if ph else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torgo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mic", default="prefer_head", choices=["prefer_head", "head", "array"])
    ap.add_argument("--penalty", type=float, default=6.0, help="Viterbi phone-switch penalty (tuned on dev-clean)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import cmudict
    cmu = cmudict.dict()
    ck = torch.load(a.ckpt, map_location="cpu")
    ar = ck["args"]
    model = PLFModel(E=ar["E"], use_learnable=not ar["no_learnable"], use_direct=not ar["no_direct"])
    model.load_state_dict(ck["model"]); model.eval().cuda()

    fda_rows = []
    for notes in sorted(glob.glob(os.path.join(a.torgo, "*", "Notes", "*.csv"))):
        spk = os.path.basename(os.path.dirname(os.path.dirname(notes)))
        for (sec, sub), s in parse_fda(notes).items():
            fda_rows.append({"speaker": spk, "section": sec, "subtest": sub, "score": s})
    pd.DataFrame(fda_rows).to_csv(os.path.join(a.out, "fda.csv"), index=False)
    print("FDA speakers:", sorted({r["speaker"] for r in fda_rows}))

    meta, plfs = [], {}
    for sess in sorted(glob.glob(os.path.join(a.torgo, "*", "Session*"))):
        spk = os.path.basename(os.path.dirname(sess))
        heads = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(sess, "wav_headMic", "*.wav"))}
        arrays = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(sess, "wav_arrayMic", "*.wav"))}
        ids = sorted(set(heads) | set(arrays))
        for uid in ids:
            if a.mic == "head" or (a.mic == "prefer_head" and uid in heads):
                wav, mic = heads.get(uid), "head"
            else:
                wav, mic = arrays.get(uid), "array"
            if wav is None:
                continue
            pf = os.path.join(sess, "prompts", uid + ".txt")
            prompt = open(pf, errors="ignore").read().strip() if os.path.exists(pf) else ""
            try:
                x = load_audio(wav)
            except Exception as e:  # noqa: BLE001
                print("bad wav", wav, e); continue
            if len(x) < 0.3 * 16000:
                continue
            mel = torch.from_numpy(logmel(x))[None].cuda()
            with torch.no_grad():
                o = model(mel)
            v = o["plf"][0].float().cpu().numpy()
            key = f"{spk}/{os.path.basename(sess)}/{uid}"
            plfs[key] = v.astype(np.float16)
            ref = prompt_to_ref(prompt, cmu)
            meta.append({"key": key, "speaker": spk, "session": os.path.basename(sess), "utt": uid,
                         "mic": mic, "dysarthric": int(spk[1] != "C"), "gender": spk[0],
                         "dur": len(x) / 16000, "prompt": prompt.replace("\n", " "),
                         "ref": ref or "", "hyp": " ".join(to_phones(viterbi(torch.log_softmax(o["p1"][0], -1).cpu().numpy(), a.penalty)))})
        print(sess, len(meta), flush=True)
    pd.DataFrame(meta).to_csv(os.path.join(a.out, "utts.csv"), index=False)
    np.savez(os.path.join(a.out, "plf.npz"), **{k.replace("/", "|"): v for k, v in plfs.items()})


if __name__ == "__main__":
    main()
