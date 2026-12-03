"""Dual-stream prosodic-phonological model (proposal Sec. 3).

  g_t = sigmoid(W_g [v_t || p_t] + b_g)                       (Eq. 1)
  z_t = g_t * W_v v_t + (1 - g_t) * W_p p_t                    (Eq. 2)
  z_{1:T} -> temporal encoder (conv + BiGRU, keeps order/duration)
          -> attentive statistics pooling -> utterance embedding e
  heads : dysarthria logit, FDA impairment s_hat in [0,1], InfoNCE projection
  L = L_cls + lambda_FDA * MSE(s, s_hat) + lambda_NCE * L_InfoNCE^FDA   (Eq. 3)

fusion modes (ablations): 'gate' (proposed), 'concat' (no gate),
'plf' (segmental only), 'pros' (prosodic only).
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn


class AttnStatsPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h, mask):  # h (B,T,d), mask (B,T) bool
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, 1).unsqueeze(-1)
        mu = (w * h).sum(1)
        sd = ((w * (h - mu.unsqueeze(1)) ** 2).sum(1)).clamp_min(1e-6).sqrt()
        return torch.cat([mu, sd], -1)


class DualStream(nn.Module):
    def __init__(self, d_v=21, d_p=4, d=64, fusion="gate", dropout=0.2):
        super().__init__()
        self.fusion = fusion
        self.Wv = nn.Linear(d_v, d)
        self.Wp = nn.Linear(d_p, d)
        if fusion == "gate":
            self.Wg = nn.Linear(d_v + d_p, d)
        if fusion == "concat":
            self.Wc = nn.Linear(d_v + d_p, d)
        self.conv = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d, d, batch_first=True, bidirectional=True)
        self.pool = AttnStatsPool(2 * d)
        self.emb = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * d, 128), nn.GELU())
        self.cls = nn.Linear(128, 1)
        self.reg = nn.Linear(128, 1)
        self.proj = nn.Linear(128, 64)

    def fuse(self, v, p):
        if self.fusion == "gate":
            g = torch.sigmoid(self.Wg(torch.cat([v, p], -1)))
            return g * self.Wv(v) + (1 - g) * self.Wp(p), g
        if self.fusion == "concat":
            return self.Wc(torch.cat([v, p], -1)), None
        if self.fusion == "plf":
            return self.Wv(v), None
        return self.Wp(p), None

    def forward(self, v, p, mask):
        z, g = self.fuse(v, p)
        h = self.conv(z.transpose(1, 2)).transpose(1, 2) + z
        lengths = mask.sum(1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=mask.shape[1])
        e = self.emb(self.pool(h, mask))
        return {"logit": self.cls(e).squeeze(-1), "s_hat": torch.sigmoid(self.reg(e)).squeeze(-1),
                "z": Fn.normalize(self.proj(e), dim=-1), "gate": g}


def fda_infonce(z, s, spk, tau=0.1, sigma=0.15):
    """FDA-aware soft InfoNCE. Anchors: samples with an FDA target (s not NaN).
    Positive weight w_ij = exp(-|s_i - s_j| / sigma) over FDA samples of *other*
    speakers (same-speaker pairs would be trivially positive -> speaker identity).
    Denominator: all other samples in the batch (controls act as negatives)."""
    has = ~torch.isnan(s)
    if has.sum() < 2:
        return z.new_zeros(())
    sim = z @ z.T / tau
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    logp = torch.log_softmax(sim.masked_fill(eye, -1e4), 1)
    s0 = torch.nan_to_num(s, 0.0)
    w = torch.exp(-(s0[:, None] - s0[None, :]).abs() / sigma)
    same = spk[:, None] == spk[None, :]
    valid = has[:, None] & has[None, :] & ~same
    w = w * valid
    rows = w.sum(1) > 0
    if rows.sum() == 0:
        return z.new_zeros(())
    q = w[rows] / w[rows].sum(1, keepdim=True)
    return -(q * logp[rows]).sum(1).mean()
