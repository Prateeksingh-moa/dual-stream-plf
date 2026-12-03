"""Paper Table IV on TORGO: Pearson correlation of (a) the mean PLF posterior and
(b) the best of its 7 histogram bins with FDA intelligibility (0-100).

Computed on >=30 s chunks. Two target sets:
  dys      : FDA-assessed dysarthric speakers only (8 speakers)
  dys+ctrl : controls assumed 100 (not FDA-assessed in TORGO)
Also reports the speaker-level correlation (one point per speaker), which is the
honest unit of analysis given that the target is constant within a speaker.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_baseline import BIN_NAMES, build_samples  # noqa: E402
from plf.phonology import PLFS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    utts = pd.read_csv(os.path.join(a.feat_dir, "utts.csv"), keep_default_na=False)
    plf = dict(np.load(os.path.join(a.feat_dir, "plf.npz")))
    fda = pd.read_csv(os.path.join(a.feat_dir, "fda.csv"))
    intel = fda[fda.section.str.startswith("Intel")].groupby("speaker").score.mean() / 8 * 100

    meta, H, _ = build_samples(utts, plf, "chunk")
    # mean PLF posterior per chunk (recomputed from the same chunking)
    means = []
    for gran_keys in _chunk_keys(utts):
        V = np.concatenate([plf[k.replace("/", "|")] for k in gran_keys]).astype(np.float32)
        means.append((1 / (1 + np.exp(-V))).mean(0))
    means = np.stack(means)
    assert len(means) == len(meta)

    rows = []
    for setting in ["dys", "dys+ctrl"]:
        tgt = meta.speaker.map(intel).values.astype(float)
        if setting == "dys+ctrl":
            tgt = np.where(np.isnan(tgt) & (meta.dysarthric.values == 0), 100.0, tgt)
        ok = ~np.isnan(tgt)
        spk = meta.speaker.values[ok]
        for f, name in enumerate(PLFS):
            r_mean = pearsonr(means[ok, f], tgt[ok])[0]
            Hb = H[ok, f * 7:(f + 1) * 7]
            rs = [pearsonr(Hb[:, b], tgt[ok])[0] if Hb[:, b].std() > 0 else 0 for b in range(7)]
            b = int(np.nanargmax(np.abs(rs)))
            # speaker level: average the chunk features per speaker
            df = pd.DataFrame({"s": spk, "m": means[ok, f], "h": Hb[:, b], "y": tgt[ok]}).groupby("s").mean()
            rm_s, pm_s = pearsonr(df.m, df.y)
            rh_s, ph_s = pearsonr(df.h, df.y)
            rows.append({"setting": setting, "PLF": name, "r_mean": r_mean, "r_bin": rs[b], "bin": BIN_NAMES[b],
                         "spk_r_mean": rm_s, "spk_p_mean": pm_s, "spk_r_bin": rh_s, "spk_p_bin": ph_s})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    for setting, g in out.groupby("setting", sort=False):
        print(f"\n=== {setting} (chunks: n={int((~np.isnan(meta.speaker.map(intel).values.astype(float))).sum()) if setting == 'dys' else len(meta)}) ===")
        g = g.reindex(g.r_bin.abs().sort_values(ascending=False).index)
        print(g.drop(columns="setting").round(2).to_string(index=False))


def _chunk_keys(utts, min_chunk=30.0):
    """Same chunking as eval_baseline.build_samples(gran='chunk')."""
    groups = []
    for _, g in utts.groupby(["speaker", "session"], sort=False):
        cur, dur = [], 0.0
        for k, d in zip(g.key, g.dur):
            cur.append(k); dur += d
            if dur >= min_chunk:
                groups.append(cur); cur, dur = [], 0.0
        if cur and dur >= min_chunk / 2:
            groups.append(cur)
    return groups


if __name__ == "__main__":
    main()
