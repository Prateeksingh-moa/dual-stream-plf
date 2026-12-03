"""Dutch training data for the PLF models: a speaker-balanced subset of Multilingual
LibriSpeech (MLS) Dutch, transcripts phonemised with espeak-ng (nl) and mapped onto the
Dutch phone set (plf/phonology_nl.py). Utterances with an unmappable espeak phone are
dropped. Writes <out>/<split>.parquet: identifier, speaker, path, dur, ipa (espeak
phones, one per word-separated token), phones (our phones, space-separated).

PLF_LANG is irrelevant here (phonology_nl is imported directly).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.phonology_nl import ipa_to_nl  # noqa: E402


def espeak():
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    from phonemizer.backend import EspeakBackend
    from phonemizer.separator import Separator
    b = EspeakBackend("nl", with_stress=False, language_switch="remove-flags")
    sep = Separator(phone=" ", word="|")
    return lambda texts: b.phonemize(texts, separator=sep, njobs=1)


def phonemise(texts, g2p):
    ipa_out, ph_out = [], []
    for line in g2p(list(texts)):
        toks = line.replace("|", " ").split()
        ph = []
        for t in toks:
            m = ipa_to_nl(t)
            if m is None:
                ph = None
                break
            ph += m
        ipa_out.append(" ".join(toks)); ph_out.append(None if not ph else " ".join(ph))
    return ipa_out, ph_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mls", default="data/mls_dutch/mls_dutch_opus")
    ap.add_argument("--out", default="data/nl")
    ap.add_argument("--train_hours", type=float, default=100)
    ap.add_argument("--dev_utts", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g2p = espeak()
    rng = np.random.default_rng(0)
    for split in ["train", "dev"]:
        tr = pd.read_csv(os.path.join(a.mls, split, "transcripts.txt"), sep="\t", header=None,
                         names=["identifier", "text"], quoting=3, dtype=str)
        seg = pd.read_csv(os.path.join(a.mls, split, "segments.txt"), sep="\t", header=None,
                          names=["identifier", "url", "t0", "t1"], quoting=3)
        tr = tr.merge(seg[["identifier", "t0", "t1"]], on="identifier")
        tr["dur"] = tr.t1 - tr.t0
        tr["speaker"] = tr.identifier.str.split("_").str[0]
        tr = tr.sample(frac=1.0, random_state=0)
        if split == "train":   # water-filling: per-speaker cap c with sum_s min(h_s, c) = train_hours
            tot = tr.groupby("speaker").dur.sum().sort_values().values
            lo, hi = 0.0, tot.max()
            for _ in range(60):
                c = (lo + hi) / 2
                lo, hi = (c, hi) if np.minimum(tot, c).sum() < a.train_hours * 3600 else (lo, c)
            tr = tr[tr.groupby("speaker").dur.cumsum() <= hi]
            print("per-speaker cap (h)", round(hi / 3600, 2), flush=True)
        else:
            tr = tr.head(a.dev_utts)
        tr["ipa"], tr["phones"] = phonemise(tr.text, g2p)
        drop = tr.phones.isna()
        print(split, "utts", len(tr), "dropped (unmapped espeak phone)", int(drop.sum()), flush=True)
        tr = tr[~drop]
        tr["path"] = [os.path.join(a.mls, split, "audio", *i.split("_")[:2], f"{i}.opus") for i in tr.identifier]
        assert os.path.exists(tr.path.iloc[0]) and sf.info(tr.path.iloc[0]).samplerate == 16000
        tr = tr[["identifier", "speaker", "path", "dur", "text", "ipa", "phones"]].sort_values("identifier")
        tr.to_parquet(os.path.join(a.out, f"{split}.parquet"), index=False)
        print(split, "speakers", tr.speaker.nunique(), "hours", round(tr.dur.sum() / 3600, 1), flush=True)


if __name__ == "__main__":
    main()
