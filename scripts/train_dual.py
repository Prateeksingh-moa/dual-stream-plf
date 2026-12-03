"""Leave-one-speaker-out training/evaluation of the dual-stream model on TORGO.

Same 15 LOSO folds, utterances, chunks (>=30 s) and metrics as the paper baseline
(scripts/eval_baseline.py). No hyper-parameters are tuned on test speakers: the
training schedule is fixed a priori and normalisation stats come from the
training fold only.

FDA target: s = 1 - r/8, r = mean FDA intelligibility rating (Words, Sentences,
Conversation; 0-8). Reported back on the paper's 0-100 scale as (1 - s_hat)*100.
Controls have no FDA rating -> no regression / InfoNCE-anchor role (only negatives).

--frames all|speech|nonspeech : timing / confound controls. 'speech' drops frames
whose PLF 'speech' posterior < 0.5 (removes pauses and leading/trailing silence);
'nonspeech' keeps ONLY those frames (sanity check for recording-channel confounds).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_baseline import cls_metrics, reg_metrics  # noqa: E402
from plf.dual import DualStream, fda_infonce  # noqa: E402
from plf.phonology import PLFS  # noqa: E402
from plf_correlations import _chunk_keys  # noqa: E402

SPEECH = PLFS.index("speech")


def load(feat_dir, frames):
    utts = pd.read_csv(os.path.join(feat_dir, "utts.csv"), keep_default_na=False)
    z = np.load(os.path.join(feat_dir, "dual.npz"))
    V, P, keep = [], [], []
    for k in utts.key:
        kk = k.replace("/", "|")
        v, p = z[kk + "|V"].astype(np.float32), z[kk + "|P"].astype(np.float32)
        T = min(len(v), len(p)); v, p = v[:T], p[:T]
        if frames != "all":
            sp = v[:, SPEECH] > 0
            m = sp if frames == "speech" else ~sp
            v, p = v[m], p[m]
        keep.append(len(v) >= 10)
        V.append(v); P.append(p)
    keep = np.array(keep)
    print(f"utterances kept: {keep.sum()}/{len(keep)} (frames={frames})", flush=True)
    utts = utts[keep].reset_index(drop=True)
    V = [x for x, k in zip(V, keep) if k]; P = [x for x, k in zip(P, keep) if k]
    fda = pd.read_csv(os.path.join(feat_dir, "fda.csv"))
    r = fda[fda.section.str.startswith("Intel")].groupby("speaker").score.mean()
    return utts, V, P, r


def batchify(V, P, idx, crop=None):
    vs, ps = [], []
    for i in idx:
        v, p = V[i], P[i]
        if crop and len(v) > crop:
            s = np.random.randint(0, len(v) - crop + 1)
            v, p = v[s:s + crop], p[s:s + crop]
        vs.append(torch.from_numpy(v)); ps.append(torch.from_numpy(p))
    L = max(len(v) for v in vs)
    mask = torch.zeros(len(vs), L, dtype=torch.bool)
    for j, v in enumerate(vs):
        mask[j, :len(v)] = True
    pad = lambda xs: torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)  # noqa: E731
    return pad(vs), pad(ps), mask


def run_fold(test_spk, utts, V, P, s_target, args, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda"
    spk = utts.speaker.values
    tr = np.where(spk != test_spk)[0]; te = np.where(spk == test_spk)[0]
    # training-fold normalisation
    vcat = np.concatenate([V[i] for i in tr]); pcat = np.concatenate([P[i] for i in tr])
    vm, vs = vcat.mean(0), vcat.std(0) + 1e-5; pm, ps = pcat.mean(0), pcat.std(0) + 1e-5
    Vn = [(v - vm) / vs for v in V]; Pn = [(p - pm) / ps for p in P]
    # speaker-balanced sampling
    counts = pd.Series(spk[tr]).value_counts()
    w = 1.0 / counts[spk[tr]].values; w = w / w.sum()
    y = torch.tensor(utts.dysarthric.values, dtype=torch.float32)
    s = torch.tensor(s_target, dtype=torch.float32)
    spk_id = torch.tensor(pd.factorize(spk)[0])

    model = DualStream(fusion=args.fusion).to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.1)
    model.train()
    for step in range(args.steps):
        idx = np.random.choice(tr, args.bs, p=w)
        v, p, m = batchify(Vn, Pn, idx, crop=args.crop)
        o = model(v.to(dev), p.to(dev), m.to(dev))
        yb, sb, kb = y[idx].to(dev), s[idx].to(dev), spk_id[idx].to(dev)
        loss = Fn.binary_cross_entropy_with_logits(o["logit"], yb)
        has = ~torch.isnan(sb)
        if args.lam_fda > 0 and has.any():
            loss = loss + args.lam_fda * Fn.mse_loss(o["s_hat"][has], sb[has])
        if args.lam_nce > 0:
            loss = loss + args.lam_nce * fda_infonce(o["z"], sb, kb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()

    model.eval()
    prob, shat, gate = np.zeros(len(te)), np.zeros(len(te)), np.full(len(te), np.nan)
    order = te[np.argsort([len(V[i]) for i in te])]
    pos = {u: j for j, u in enumerate(te)}
    with torch.no_grad():
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            v, p, m = batchify(Vn, Pn, idx)
            o = model(v.to(dev), p.to(dev), m.to(dev))
            for j, u in enumerate(idx):
                prob[pos[u]] = torch.sigmoid(o["logit"][j]).item()
                shat[pos[u]] = o["s_hat"][j].item()
                if o["gate"] is not None:
                    gate[pos[u]] = o["gate"][j][m[j]].mean().item()
    return te, prob, shat, gate


def evaluate(utts, prob, shat, r_intel, exclude_reg=()):
    out = {}
    spk = utts.speaker.values; y = utts.dysarthric.values
    intel_true = utts.speaker.map(r_intel).values.astype(float) / 8 * 100
    intel_pred = (1 - shat) * 100
    out["utt_cls"] = cls_metrics(y, prob, spk)
    # chunk aggregation: identical chunks to the baseline
    key2i = {k: i for i, k in enumerate(utts.key)}
    cp, cs, cy, cspk, ct = [], [], [], [], []
    for g in _chunk_keys(utts):
        ii = [key2i[k] for k in g]
        cp.append(prob[ii].mean()); cs.append(intel_pred[ii].mean())
        cy.append(y[ii[0]]); cspk.append(spk[ii[0]]); ct.append(intel_true[ii[0]])
    cp, cs, cy, cspk, ct = map(np.array, (cp, cs, cy, cspk, ct))
    out["chunk_cls"] = cls_metrics(cy, cp, cspk)
    for name, (tt, pp, ss) in {"utt": (intel_true, intel_pred, spk), "chunk": (ct, cs, cspk)}.items():
        ok = ~np.isnan(tt) & ~np.isin(ss, list(exclude_reg))
        out[f"{name}_reg_dys"] = reg_metrics(tt[ok], pp[ok], ss[ok])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fusion", default="gate", choices=["gate", "concat", "plf", "pros"])
    ap.add_argument("--frames", default="all", choices=["all", "speech", "nonspeech"])
    ap.add_argument("--lam_fda", type=float, default=1.0)
    ap.add_argument("--lam_nce", type=float, default=0.1)
    ap.add_argument("--drop_fda", default="", help="speaker whose FDA target is withheld (e.g. M02)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    utts, V, P, r_intel = load(a.feat_dir, a.frames)
    r_used = r_intel.drop(a.drop_fda) if a.drop_fda else r_intel
    s_target = 1 - utts.speaker.map(r_used).values.astype(float) / 8
    exclude = [a.drop_fda] if a.drop_fda else []
    res = {"args": vars(a), "seeds": {}}
    probs, shats = [], []
    for seed in map(int, a.seeds.split(",")):
        t0 = time.time()
        prob, shat, gate = np.zeros(len(utts)), np.zeros(len(utts)), np.zeros(len(utts))
        for sp in sorted(utts.speaker.unique()):
            te, p_, s_, g_ = run_fold(sp, utts, V, P, s_target, a, seed)
            prob[te], shat[te], gate[te] = p_, s_, g_
        ev = evaluate(utts, prob, shat, r_intel, exclude)
        res["seeds"][seed] = ev
        probs.append(prob); shats.append(shat)
        c, r = ev["chunk_cls"], ev["chunk_reg_dys"]
        print(f"seed {seed} ({time.time() - t0:.0f}s) chunk ACC={c['acc']:.3f} F1={c['macro_f1']:.3f} "
              f"AUROC={c['auroc']:.3f} spkACC={c['spk_acc']:.3f} | utt ACC={ev['utt_cls']['acc']:.3f} "
              f"AUROC={ev['utt_cls']['auroc']:.3f} | chunk intel RMSE={r['rmse']:.2f} spk rho={r['spk_spearman']:.2f}",
              flush=True)
    ens = evaluate(utts, np.mean(probs, 0), np.mean(shats, 0), r_intel, exclude)
    res["seed_mean_prediction"] = ens
    pd.DataFrame({"key": utts.key, "speaker": utts.speaker, "prob": np.mean(probs, 0),
                  "intel_pred": (1 - np.mean(shats, 0)) * 100, "gate_mean": gate}).to_csv(
        a.out.replace(".json", "_preds.csv"), index=False)
    c, r = ens["chunk_cls"], ens["chunk_reg_dys"]
    print(f"SEED-AVG chunk ACC={c['acc']:.3f} F1={c['macro_f1']:.3f} AUROC={c['auroc']:.3f} "
          f"spkACC={c['spk_acc']:.3f} | chunk intel RMSE={r['rmse']:.2f} spk rho={r['spk_spearman']:.2f}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
