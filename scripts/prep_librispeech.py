"""Compute 24-d log-Mel features and 10 ms frame-level phone labels for
LibriSpeech (HF parquet: openslr/librispeech_asr) using the MFA phone
alignments from HF (anyspeech/librispeech_MFA_alignments).

Output: <out>.npz with mel (N,24) float16, lab (N,) int16 (-100 = ignore),
offsets (U+1,), utts (U,)
"""
import argparse
import glob
import io
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.features import SR, logmel, frame_times  # noqa: E402
from plf.phonology import map_phone  # noqa: E402

ALIGN = {}


def process(args):
    utt, audio_bytes = args
    try:
        x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        assert sr == SR
        mel = logmel(x)
        phones, starts, ends = ALIGN[utt]
        ids = np.array([-100 if (i := map_phone(p)) is None else i for p in phones])
        ts = frame_times(len(mel))
        k = np.searchsorted(starts, ts, side="right") - 1
        lab = np.full(len(mel), -100, dtype=np.int16)
        ok = (k >= 0) & (k < len(ids))
        ok[ok] &= ts[ok] < ends[k[ok]]
        lab[ok] = ids[k[ok]]
        return utt, mel.astype(np.float16), lab
    except Exception as e:  # noqa: BLE001
        print("fail", utt, e, flush=True)
        return None


def jobs(parquets):
    for f in parquets:
        t = pq.read_table(f, columns=["id", "audio"]).to_pydict()
        for uid, au in zip(t["id"], t["audio"]):
            if uid in ALIGN:
                yield uid, au["bytes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_glob", required=True)
    ap.add_argument("--align_parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    al = pd.read_parquet(a.align_parquet)
    for r in al.itertuples():
        ALIGN[r.identifier] = (list(r.phones), np.asarray(r.start), np.asarray(r.end))
    files = sorted(glob.glob(a.audio_glob))
    print(f"{len(ALIGN)} alignments, {len(files)} parquet files", flush=True)
    mels, labs, utts = [], [], []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(process, jobs(files), chunksize=32)):
            if r is None:
                continue
            utts.append(r[0]); mels.append(r[1]); labs.append(r[2])
            if i % 5000 == 0:
                print(i, flush=True)
    offsets = np.cumsum([0] + [len(m) for m in mels])
    lab = np.concatenate(labs)
    np.savez(a.out, mel=np.concatenate(mels), lab=lab, offsets=offsets, utts=np.array(utts))
    print("utts", len(utts), "frames", len(lab), "ignored frac", float((lab < 0).mean()))


if __name__ == "__main__":
    main()
