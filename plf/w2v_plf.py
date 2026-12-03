"""Segmental stream PLF head (proposal Fig. 1): frozen wav2vec2 layer-9 frames ->
256-d projection + GELU -> 21 PLF logits, trained with the same three paths as
the paper's model (fixed M, learnable M.S + scale/offset, direct phone CE)."""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .model import E_DEFAULT, PLFToPhone
from .phonology import M_MATRIX, F, P


class W2VPLFHead(nn.Module):
    def __init__(self, d_in=768, d=256, E=E_DEFAULT, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, d), nn.GELU())
        self.plf = nn.Linear(d, F)
        self.path1 = PLFToPhone(M_MATRIX, learnable=False, E=E)
        self.path2 = PLFToPhone(M_MATRIX, learnable=True, E=E)
        self.path3 = nn.Linear(d, P)

    def forward(self, h):
        e = self.proj(self.norm(h))
        v = self.plf(e)
        return {"plf": v, "p1": self.path1(v), "p2": self.path2(v), "p3": self.path3(e)}

    @staticmethod
    def loss(out, y):
        parts = {k: Fn.cross_entropy(out[k], y, ignore_index=-100) for k in ("p1", "p2", "p3")}
        return sum(parts.values()), parts
