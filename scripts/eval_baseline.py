"""Paper baseline on TORGO: PLF histogram & PLF PER features (paper Sec. II-B)
with the paper's downstream protocol (model type treated as a hyper-parameter,
grid search on a validation split, refit, test) -- but with speaker-independent
leave-one-speaker-out (LOSO) outer folds and speaker-grouped inner folds.

Tasks
  cls : dysarthric vs control (all speakers)
  reg : FDA intelligibility (mean of Intel. Words/Sentences/Conversation, 0-8)
        rescaled to 0-100 like the paper's intelligibility score
        - 'dys'      : assessed dysarthric speakers only
        - 'dys-M02'  : same without M02 (its FDA sheet duplicates M01's ratings)
        - 'dys+ctrl' : controls assumed normal (100) -- an assumption, controls
                       are not FDA-assessed in TORGO
Granularity
  utt   : one sample per utterance
  chunk : consecutive utterances of a speaker/session pooled to >= 30 s
          (closer to the paper's single long read passage per speaker)
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from joblib import Parallel, delayed
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plf.phonology import PLFS  # noqa: E402

warnings.filterwarnings("ignore")
BIN_NAMES = ["L0", "L1", "L2", "M", "H2", "H1", "H0"]


# ---------------------------------------------------------------- features
def plf_histogram(V, bins=20):
    """V: (T, 21) logits -> 21 x 7 histogram feature (paper Sec. II-B2).
    Histograms are over PLF posteriors sigmoid(v) in [0, 1]."""
    p = 1 / (1 + np.exp(-V.astype(np.float32)))
    feats = []
    for f in range(p.shape[1]):
        h, _ = np.histogram(p[:, f], bins=bins, range=(0, 1))
        h = h / max(1, h.sum())
        lo, hi = h[:3], h[-3:][::-1]           # L0 L1 L2 ; H0 H1 H2
        mid = 1 - lo.sum() - hi.sum()
        feats += [lo[0], lo[1], lo[2], mid, hi[2], hi[1], hi[0]]
    return np.array(feats, dtype=np.float32)


def edit_ops(ref, hyp):
    """Levenshtein alignment -> (sub, del, ins)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1); d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, de, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]; i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            de += 1; i -= 1
        else:
            ins += 1; j -= 1
    return s, de, ins


def per_features(rows):
    S = D = I = N = 0
    for ref, hyp in rows:
        r, h = ref.split(), hyp.split() if isinstance(hyp, str) else []
        s, d, i = edit_ops(r, h)
        S += s; D += d; I += i; N += len(r)
    if N == 0:
        return None
    return np.array([(S + D + I) / N, S / N, D / N, I / N], dtype=np.float32)


def build_samples(utts, plf, gran, min_chunk=30.0):
    groups = []
    if gran == "utt":
        groups = [[k] for k in utts.key]
    else:
        for _, g in utts.groupby(["speaker", "session"], sort=False):
            cur, dur = [], 0.0
            for k, d in zip(g.key, g.dur):
                cur.append(k); dur += d
                if dur >= min_chunk:
                    groups.append(cur); cur, dur = [], 0.0
            if cur and dur >= min_chunk / 2:
                groups.append(cur)
    u = utts.set_index("key")
    recs, H, PR = [], [], []
    for g in groups:
        V = np.concatenate([plf[k.replace("/", "|")] for k in g])
        H.append(plf_histogram(V))
        rr = [(u.at[k, "ref"], u.at[k, "hyp"]) for k in g if isinstance(u.at[k, "ref"], str) and u.at[k, "ref"]]
        PR.append(per_features(rr) if rr else None)
        recs.append({"speaker": u.at[g[0], "speaker"], "dysarthric": u.at[g[0], "dysarthric"], "n_utts": len(g)})
    return pd.DataFrame(recs), np.stack(H), PR


# ---------------------------------------------------------------- models
def cls_grid():
    g = []
    for C in [0.01, 0.1, 1, 10]:
        g.append(LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    for C in [0.1, 1, 10]:
        for k in ["linear", "rbf"]:
            g.append(SVC(C=C, kernel=k, class_weight="balanced"))
    for dpt in [2, 4, 8]:
        g.append(DecisionTreeClassifier(max_depth=dpt, class_weight="balanced", random_state=0))
    for h in [(64,), (128, 64)]:
        for al in [1e-3, 1e-1]:
            g.append(MLPClassifier(hidden_layer_sizes=h, alpha=al, max_iter=500, early_stopping=True, random_state=0))
    return g


def reg_grid():
    g = [Ridge(alpha=a) for a in [0.1, 1, 10, 100]]   # linear regression (L2)
    for C in [1, 10, 100]:
        for k in ["linear", "rbf"]:
            g.append(SVR(C=C, kernel=k))
    for dpt in [2, 4, 8]:
        g.append(DecisionTreeRegressor(max_depth=dpt, random_state=0))
    for h in [(64,), (128, 64)]:
        for al in [1e-3, 1e-1]:
            g.append(MLPRegressor(hidden_layer_sizes=h, alpha=al, max_iter=1000, early_stopping=True, random_state=0))
    return g


def select_and_fit(X, y, groups, task):
    grid = cls_grid() if task == "cls" else reg_grid()
    n_g = len(np.unique(groups))
    k = min(3, n_g)
    if task == "cls":
        cv = list(StratifiedGroupKFold(k, shuffle=True, random_state=0).split(X, y, groups))
    else:
        cv = list(GroupKFold(k).split(X, y, groups))
    best, best_s = None, -np.inf
    for est in grid:
        scores = []
        for tr, va in cv:
            m = make_pipeline(StandardScaler(), clone(est)).fit(X[tr], y[tr])
            p = m.predict(X[va])
            scores.append(accuracy_score(y[va], p) if task == "cls" else -np.sqrt(np.mean((p - y[va]) ** 2)))
        s = np.mean(scores)
        if s > best_s:
            best, best_s = est, s
    return make_pipeline(StandardScaler(), clone(best)).fit(X, y), best


def _score(m, X):
    """P(dysarthric); SVMs use sigmoid(decision function) (same 0.5 threshold)."""
    if hasattr(m, "predict_proba"):
        try:
            return m.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return 1 / (1 + np.exp(-m.decision_function(X)))


def _fold(X, y, spk, s, task, dummy):
    te, tr = spk == s, spk != s
    if dummy:
        m = (DummyClassifier(strategy="most_frequent") if task == "cls" else DummyRegressor()).fit(X[tr], y[tr])
        name = "mean/mode"
    else:
        m, est = select_and_fit(X[tr], y[tr], spk[tr], task)
        name = type(est).__name__
    return te, (_score(m, X[te]) if task == "cls" else m.predict(X[te])), name


def loso(X, y, spk, task, dummy=False):
    preds = np.zeros(len(y), dtype=float)
    res = Parallel(n_jobs=8)(delayed(_fold)(X, y, spk, s, task, dummy) for s in np.unique(spk))
    for te, p, _ in res:
        preds[te] = p
    return preds, [r[2] for r in res]


def cls_metrics(y, prob, spk):
    pred = (prob >= 0.5).astype(int)
    sp = pd.DataFrame({"s": spk, "y": y, "p": prob}).groupby("s").mean()
    out = {"acc": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
           "spk_acc": accuracy_score(sp.y, (sp.p >= 0.5).astype(int))}
    out["auroc"] = roc_auc_score(y, prob) if len(np.unique(prob)) > 1 else 0.5
    out["spk_auroc"] = roc_auc_score(sp.y, sp.p) if len(np.unique(sp.p)) > 1 else 0.5
    return out


def reg_metrics(y, p, spk):
    sp = pd.DataFrame({"s": spk, "y": y, "p": p}).groupby("s").mean()
    rho = spearmanr(sp.y, sp.p).correlation if sp.p.std() > 0 else float("nan")
    return {"rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae": float(np.mean(np.abs(y - p))),
            "spk_rmse": float(np.sqrt(np.mean((sp.y - sp.p) ** 2))), "spk_spearman": float(rho),
            "per_speaker": {k: [round(a, 1), round(b, 1)] for k, a, b in zip(sp.index, sp.y, sp.p)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grans", default="chunk,utt", help="comma-separated: chunk, utt")
    ap.add_argument("--feats", default="mean/mode,PLF PER,PLF histogram", help="comma-separated feature sets")
    ap.add_argument("--frames", default="all", choices=["all", "speech", "nonspeech"],
                    help="histogram frames, selected by the extractor's own 'speech' PLF logit > 0")
    a = ap.parse_args()
    utts = pd.read_csv(os.path.join(a.feat_dir, "utts.csv"), keep_default_na=False)
    plf = dict(np.load(os.path.join(a.feat_dir, "plf.npz")))
    if a.frames != "all":
        sp = PLFS.index("speech")
        plf = {k: v[(v[:, sp] > 0) == (a.frames == "speech")] for k, v in plf.items()}
    fda = pd.read_csv(os.path.join(a.feat_dir, "fda.csv"))
    intel = fda[fda.section.str.startswith("Intel")].groupby("speaker").score.mean() / 8 * 100
    total = fda.groupby("speaker").score.mean() / 8 * 100
    print("FDA intelligibility (0-100):", intel.round(1).to_dict())
    results = {"fda_intel": intel.to_dict(), "fda_total": total.to_dict()}

    for gran in a.grans.split(","):
        meta, H, PR = build_samples(utts, plf, gran)
        print(f"[{gran}] samples={len(meta)}  per-speaker:", meta.speaker.value_counts().to_dict(), flush=True)
        has_per = np.array([p is not None for p in PR])
        Pm = np.stack([p if p is not None else np.zeros(4, np.float32) for p in PR])
        feats = {"mean/mode": (H, np.ones(len(H), bool), True),
                 "PLF PER": (Pm, has_per, False),
                 "PLF histogram": (H, np.ones(len(H), bool), False)}
        for name, (X, mask, dummy) in feats.items():
            if name not in a.feats.split(","):
                continue
            r = {}
            spk = meta.speaker.values[mask]; Xm = X[mask]
            y = meta.dysarthric.values[mask]
            prob, ch = loso(Xm, y, spk, "cls", dummy)
            r["cls"] = {**cls_metrics(y, prob, spk), "models": pd.Series(ch).value_counts().to_dict()}
            for setting in ["dys", "dys-M02", "dys+ctrl"]:
                tgt = meta.speaker.map(intel).values[mask].astype(float)
                if setting == "dys+ctrl":
                    tgt = np.where(np.isnan(tgt) & (y == 0), 100.0, tgt)
                ok = ~np.isnan(tgt)
                if setting == "dys-M02":
                    ok &= spk != "M02"
                p, ch = loso(Xm[ok], tgt[ok].astype(float), spk[ok], "reg", dummy)
                r[f"reg_intel_{setting}"] = {**reg_metrics(tgt[ok].astype(float), p, spk[ok]),
                                             "models": pd.Series(ch).value_counts().to_dict()}
            results[f"{gran}/{name}"] = r
            c = r["cls"]
            reg = " ".join(f"{k[10:]}: RMSE={v['rmse']:.2f} rho={v['spk_spearman']:.2f}"
                           for k, v in r.items() if k.startswith("reg_"))
            print(f"[{gran}] {name:14s} ACC={c['acc']:.3f} F1={c['macro_f1']:.3f} AUROC={c['auroc']:.3f} "
                  f"spkACC={c['spk_acc']:.3f} | {reg}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
