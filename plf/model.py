"""PLF model of Thienpondt et al. (ICASSP 2025), Fig. 1 / Eqs. (1)-(3).

front-end: 24-d log-Mel -> SpecAugment -> 2D-conv stack (64,80,96,128,256,256)
           -> flatten (3 x 256 = 768) -> Linear 768->512 + BN + ReLU
back-end : Linear 512->21 PLF logits v, three training paths
  path 1: PLF->phone with fixed matrix M              -> N(L)L loss
  path 2: PLF->phone with learnable M.S (S>0) + scale/offset -> N(L)L loss
  path 3: direct phone classifier from the acoustic embedding -> CE loss

Phone score (Eq. 2), with psi(x) = (exp(x/E)-1)*E (Eq. 3):
  score_p = sum_{f not grouped} |W_pf| psi(log P(f|p))  +  sum_{G in {horiz, vert}} psi(log P(G|p))
  P(f|p) = sigmoid(v_f) if M_pf >= 0 else sigmoid(-v_f)                    (Eq. 1)
  P(G|p) = sum_{f in G} w_pf P(f|p),  w_pf = |W_pf| / sum_{f in G} |W_pf|   (grouped vowel position)
Implementation note: Eq. (2) multiplies by M_pf; since M_pf < 0 marks an
*expected-inactive* feature already handled by Eq. (1), we weight by |M_pf|.
Scores are normalised over phones with a softmax (negative log-likelihood).
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .phonology import M_MATRIX, PLFS, HORIZ, VERT, VOWELS, PHONES, P, F

E_DEFAULT = 4.0


def psi(x, E):
    return (torch.exp(x / E) - 1.0) * E


class SpecAugment(nn.Module):
    def __init__(self, n_freq_masks=2, F_=4, n_time_masks=2, T_=20):
        super().__init__()
        self.nf, self.F, self.nt, self.T = n_freq_masks, F_, n_time_masks, T_

    def forward(self, x):  # (B, T, 24)
        if not self.training:
            return x
        x = x.clone()
        B, T, D = x.shape
        for b in range(B):
            for _ in range(self.nf):
                w = int(torch.randint(0, self.F + 1, ()))
                s = int(torch.randint(0, max(1, D - w), ()))
                x[b, :, s:s + w] = 0
            for _ in range(self.nt):
                w = int(torch.randint(0, min(self.T, T // 5) + 1, ()))
                s = int(torch.randint(0, max(1, T - w), ()))
                x[b, s:s + w, :] = 0
        return x


class FrontEnd(nn.Module):
    """2D convs over (freq, time); 'same' padding in time so T is preserved.
    Frequency 24 -> 12 -> 6 -> 3 via stride-2 convs; 3 x 256 = 768."""
    def __init__(self):
        super().__init__()
        spec = [  # (out_ch, kernel(freq,time), freq_stride)
            (64, (5, 3), 1), (80, (5, 3), 2), (96, (5, 3), 1),
            (128, (5, 3), 2), (256, (5, 3), 2), (256, (3, 3), 1)]
        layers, c_in = [], 1
        for c, k, s in spec:
            layers += [nn.Conv2d(c_in, c, k, stride=(s, 1), padding=(k[0] // 2, k[1] // 2)),
                       nn.BatchNorm2d(c), nn.ReLU()]
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(768, 512), nn.BatchNorm1d(512), nn.ReLU())

    def forward(self, x):  # (B, T, 24)
        h = self.conv(x.transpose(1, 2).unsqueeze(1))      # (B, 256, 3, T)
        B, C, Fq, T = h.shape
        h = h.reshape(B, C * Fq, T)                        # (B, 768, T)
        h = self.proj[0](h.transpose(1, 2)).transpose(1, 2)
        h = self.proj[2](self.proj[1](h))                  # BN over channels
        return h.transpose(1, 2)                           # (B, T, 512)


class PLFToPhone(nn.Module):
    def __init__(self, M, learnable=False, E=E_DEFAULT):
        super().__init__()
        M = torch.as_tensor(M)
        self.E = E
        self.register_buffer("M", M)
        self.register_buffer("pos", (M >= 0).float())
        gmask = torch.zeros(F)
        self.groups = []
        is_vowel = torch.tensor([p in VOWELS for p in PHONES]).float()
        self.register_buffer("is_vowel", is_vowel)
        for g in (HORIZ, VERT):
            idx = torch.tensor([PLFS.index(f) for f in g])
            gmask[idx] = 1
            self.groups.append(idx)
        self.register_buffer("gmask", gmask)
        self.learnable = learnable
        if learnable:
            # S = softplus(s) > 0, initialised to 1; trainable scale & phone offset
            self.s = nn.Parameter(torch.full_like(M, 0.5413))
            self.a = nn.Parameter(torch.tensor(0.5413))
            self.b = nn.Parameter(torch.zeros(M.shape[0]))

    def weights(self):
        W = self.M.abs()
        if self.learnable:
            W = W * Fn.softplus(self.s)
        return W

    def forward(self, v):  # v: (..., F) logits -> (..., P) phone log-scores
        E = self.E
        W = self.weights()
        lp, ln = Fn.logsigmoid(v), Fn.logsigmoid(-v)
        ng = (1 - self.gmask)
        Wp = W * self.pos * ng
        Wn = W * (1 - self.pos) * ng
        score = psi(lp, E) @ Wp.T + psi(ln, E) @ Wn.T
        sp, sn = torch.sigmoid(v), torch.sigmoid(-v)
        for idx in self.groups:
            Wg = W[:, idx]
            Wg = Wg / Wg.sum(1, keepdim=True).clamp_min(1e-8)
            pg = sp[..., idx] @ (Wg * self.pos[:, idx]).T + sn[..., idx] @ (Wg * (1 - self.pos[:, idx])).T
            score = score + psi(torch.log(pg.clamp_min(1e-8)), E) * self.is_vowel
        if self.learnable:
            score = Fn.softplus(self.a) * score + self.b
        return score


class PLFModel(nn.Module):
    def __init__(self, E=E_DEFAULT, use_learnable=True, use_direct=True):
        super().__init__()
        self.specaug = SpecAugment()
        self.front = FrontEnd()
        self.plf = nn.Linear(512, F)
        self.path1 = PLFToPhone(M_MATRIX, learnable=False, E=E)
        self.path2 = PLFToPhone(M_MATRIX, learnable=True, E=E)
        self.path3 = nn.Linear(512, P)
        self.use_learnable, self.use_direct = use_learnable, use_direct

    def forward(self, mel):
        e = self.front(self.specaug(mel))
        v = self.plf(e)
        return {"plf": v, "p1": self.path1(v), "p2": self.path2(v), "p3": self.path3(e)}

    def loss(self, out, y, ignore=-100):
        l1 = Fn.cross_entropy(out["p1"].flatten(0, 1), y.flatten(), ignore_index=ignore)
        losses = {"p1": l1}
        if self.use_learnable:
            losses["p2"] = Fn.cross_entropy(out["p2"].flatten(0, 1), y.flatten(), ignore_index=ignore)
        if self.use_direct:
            losses["p3"] = Fn.cross_entropy(out["p3"].flatten(0, 1), y.flatten(), ignore_index=ignore)
        return sum(losses.values()), losses
