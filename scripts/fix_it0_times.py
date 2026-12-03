"""Add sentence times (t0, t1) to the iteration-0 COPAS extraction (made before extract_copas.py
stored them) by re-reading the TextGrids with the same sentence filter and indexing."""
import sys
import pandas as pd
sys.path.insert(0, "scripts")
import extract_copas as E  # noqa: E402
d = "data/copas_feats/w2v_it0/utts.csv"
u = pd.read_csv(d, keep_default_na=False, dtype={"speaker": str})
tt = {}
for s in u.speaker.unique():
    segs = [x for x in E.read_textgrid(f"{E.COPAS}/TM/{s}_TM.TextGrid") if x[2] and x[2] not in ("nsp", "sp", "sil")]
    for j, x in enumerate(segs):
        tt[f"{s}/TM/{j:02d}"] = x[:2]
u["t0"] = [tt[k][0] for k in u.key]; u["t1"] = [tt[k][1] for k in u.key]
u.to_csv(d, index=False); print("it0 times added", len(u))
