"""Paper protocol on COPAS (Thienpondt et al.): one sample per speaker (the whole
'Text Marloes' reading), PLF histogram / PLF PER features, model type chosen by an inner
grid search (eval_baseline.py grids), 5-fold speaker cross-validation (stratified by
pathology group), repeated over --seeds shuffles.
Tasks
  reg : DIA intelligibility score (%) of the 122 subset speakers
  cls : 6-way pathology category (N healthy, D dysarthria, H hearing, L laryngectomy,
        V voice, G glossectomy) -- the paper's Table II task (majority baseline 48/122 = 0.39)
Also reports the paper's 'Training mean/mode' baseline. Paper inner validation is one 20%
split; here a speaker-grouped 3-fold inner CV (eval_baseline.select_and_fit).
Reads the output dir of extract_copas.py; writes a JSON with metrics per feature set.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_baseline import per_features, plf_histogram, select_and_fit  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402


def speaker_samples(utts, plf):
    recs, H, PR = [], [], []
    for spk, g in utts.groupby("speaker", sort=False):
        V = np.concatenate([plf[k.replace("/", "|")] for k in g.key])
        H.append(plf_histogram(V))
        PR.append(per_features([(r, h) for r, h in zip(g.ref, g.hyp) if isinstance(r, str) and r]))
        recs.append(g.iloc[0][["speaker", "group", "dysarthric", "dia"]].to_dict())
    return pd.DataFrame(recs), np.stack(H), np.stack(PR)


def _fold(X, y, spk, tr, te, task):
    if X is None:   # paper's 'Training mean/mode' baseline
        m = (DummyClassifier(strategy="most_frequent") if task == "cls" else DummyRegressor()).fit(np.zeros((len(tr), 1)), y[tr])
        return te, m.predict(np.zeros((len(te), 1))), "mean/mode"
    m, est = select_and_fit(X[tr], y[tr], spk[tr], task)
    return te, m.predict(X[te]), type(est).__name__


def kfold(X, y, spk, strat, task, seed, k=5):
    cv = StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), strat)
    preds = np.zeros(len(y), dtype=int if task == "cls" else float)
    res = Parallel(n_jobs=5)(delayed(_fold)(X, y, spk, tr, te, task) for tr, te in cv)
    for te, p, _ in res:
        preds[te] = p
    return preds, [r[2] for r in res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--frames", default="all", choices=["all", "speech", "nonspeech"],
                    help="histogram/PER input frames, selected by the extractor's own 'speech' PLF logit > 0 "
                         "(nonspeech = recording-channel confound check)")
    a = ap.parse_args()
    utts = pd.read_csv(os.path.join(a.feat_dir, "utts.csv"), keep_default_na=False, dtype={"speaker": str})
    plf = dict(np.load(os.path.join(a.feat_dir, "plf.npz")))
    if a.frames != "all":
        from plf.phonology import PLFS
        sp = PLFS.index("speech")
        plf = {k: v[(v[:, sp] > 0) == (a.frames == "speech")] for k, v in plf.items()}
        plf = {k: (v if len(v) else np.zeros((1, 21), np.float16)) for k, v in plf.items()}
    meta, H, PR = speaker_samples(utts, plf)
    print("speakers", len(meta), meta.group.value_counts().to_dict(), flush=True)
    spk, strat = meta.speaker.values, meta.group.replace({"G": "V"}).values   # G has 1 speaker
    feats = {"mean/mode": None, "PLF PER": PR, "PLF histogram": H, "PER+histogram": np.hstack([PR, H])}
    results = {"n_speakers": len(meta), "PER_by_group": meta.assign(per=PR[:, 0]).groupby("group").per.mean().to_dict()}
    pred_rows = []
    for name, X in feats.items():
        r = {"reg": [], "cls": []}
        for s in range(a.seeds):
            p, ch = kfold(X, meta.dia.values.astype(float), spk, strat, "reg", s)
            y = meta.dia.values.astype(float)
            r["reg"].append({"rmse": float(np.sqrt(np.mean((p - y) ** 2))), "mae": float(np.mean(np.abs(p - y))),
                             "pearson": float(pearsonr(y, p)[0]), "spearman": float(spearmanr(y, p).correlation),
                             "models": pd.Series(ch).value_counts().to_dict()})
            cls_names = sorted(meta.group.unique())
            yc = meta.group.map({g: i for i, g in enumerate(cls_names)}).values.astype(int)
            pc, ch = kfold(X, yc, spk, strat, "cls", s)
            pred_rows += [{"system": name, "split": s, "speaker": k, "y_cls": cls_names[a_], "p_cls": cls_names[b_],
                           "y_dia": c_, "p_dia": d_} for k, a_, b_, c_, d_ in zip(spk, yc, pc, y, p)]
            r["cls"].append({"acc": float(accuracy_score(yc, pc)), "macro_f1": float(f1_score(yc, pc, average="macro")),
                             "binary_acc": float(np.mean((yc == cls_names.index("N")) == (pc == cls_names.index("N")))),
                             "models": pd.Series(ch).value_counts().to_dict()})
        avg = lambda L, k: (float(np.mean([d[k] for d in L])), float(np.std([d[k] for d in L])))  # noqa: E731
        r["summary"] = {f"reg_{k}": avg(r["reg"], k) for k in ["rmse", "mae", "pearson", "spearman"]}
        r["summary"].update({f"cls_{k}": avg(r["cls"], k) for k in ["acc", "macro_f1", "binary_acc"]})
        results[name] = r
        s = r["summary"]
        print(f"{name:14s} DIA: RMSE={s['reg_rmse'][0]:.2f}±{s['reg_rmse'][1]:.2f} r={s['reg_pearson'][0]:.3f} "
              f"rho={s['reg_spearman'][0]:.3f} | 6-way ACC={s['cls_acc'][0]:.3f}±{s['cls_acc'][1]:.3f} F1={s['cls_macro_f1'][0]:.3f}",
              flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1, default=float)
    pd.DataFrame(pred_rows).to_csv(a.out.replace(".json", "_preds.csv"), index=False)


if __name__ == "__main__":
    main()
