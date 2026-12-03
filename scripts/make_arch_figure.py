"""Paper-style architecture figure of the proposed dual-stream model.
Writes figures/arch_dual_stream.{pdf,svg,png} (IEEE double-column width, 7.16 in).
Coordinates: 100 units = 7.16 in (1 unit = 5.16 pt)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 7,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
INK, MUT, LINE = "#111111", "#555555", "#333333"
BLUE, BLUE_T = "#2A78D6", "#E3EEFB"
ORNG, ORNG_T = "#EB6834", "#FCE8DE"
GREY_T, GREEN_T, GREEN = "#F1F1EF", "#E1F4EC", "#1B8F65"
U = 5.16                                   # pt per unit

fig = plt.figure(figsize=(7.16, 3.3))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 46.1); ax.axis("off"); ax.set_aspect("equal")


def rbox(x, y, w, h, fc, ec, lw=0.7, ls="-", r=0.8, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def block(x, y, w, h, title, sub=None, fc=GREY_T, ec=LINE, stack=0, lw=0.7, ls="-", tsize=7.0, ssize=6.0, dy=0.0):
    for k in range(stack, 0, -1):
        rbox(x + 0.5 * k, y + 0.5 * k, w, h, fc, ec, lw=lw * 0.8, z=1)
    rbox(x, y, w, h, fc, ec, lw=lw, ls=ls)
    th = 1.2 * tsize / U * len(title.split("\n"))
    sh = 0 if not sub else 1.2 * ssize / U * len(sub.split("\n")) + 0.35
    top = y + h / 2 + (th + sh) / 2 + dy
    ax.text(x + w / 2, top - th / 2, title, ha="center", va="center", fontsize=tsize, weight="bold", color=INK,
            zorder=4, linespacing=1.05)
    if sub:
        ax.text(x + w / 2, top - th - 0.35 - (sh - 0.35) / 2, sub, ha="center", va="center", fontsize=ssize, color=MUT,
                zorder=4, linespacing=1.15)


def slab(x, y, w, h, ec, label, d=1.0, where="below"):
    for poly in ([(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                 [(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)],
                 [(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)]):
        ax.add_patch(Polygon(poly, fc="white", ec=ec, lw=0.6, zorder=2))
    ly = {"below": y - 1.25, "above": y + h + d + 1.15}[where]
    ax.text(x + (w + d) / 2, ly, label, ha="center", va="center", fontsize=6.3, color=INK)


def node(x, y, sym, r=1.1, size=8):
    ax.add_patch(Circle((x, y), r, fc="white", ec=LINE, lw=0.7, zorder=4))
    ax.text(x, y - 0.05, sym, ha="center", va="center", fontsize=size, color=INK, zorder=5)


def arr(p, q, ls="-", c=LINE, lw=0.7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=lw, color=c, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=3))


def path(pts, lw=0.7, c=LINE, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=c, lw=lw, ls=ls, zorder=3, solid_capstyle="butt")
    arr(pts[-2], pts[-1], c=c, lw=lw, ls=ls)


def lbl(x, y, s, size=6.3, c=INK, ha="center"):
    return ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=c, zorder=5)


def snowflake(x, y, r=0.75, c=BLUE):
    for a in (0, 60, 120):
        t = np.deg2rad(a)
        ax.plot([x - r * np.cos(t), x + r * np.cos(t)], [y - r * np.sin(t), y + r * np.sin(t)], color=c, lw=0.6)


YT, YB, YM = 36.0, 12.6, 24.3          # phonological stream, prosodic stream, fusion mid-line
# ---------------------------------------------------------------- input
t = np.linspace(0, 1, 300)
w = np.sin(2 * np.pi * 9 * t) * np.exp(-((t - 0.45) / 0.28) ** 2) * (0.6 + 0.4 * np.sin(40 * t))
ax.plot(0.6 + 5.8 * t, YM + 3.6 * w, color=INK, lw=0.6)
lbl(3.5, YM - 5.0, r"$\mathbf{x}\in\mathbb{R}^{16000\,T}$")
lbl(3.5, YM - 6.9, "one sentence", 6.0, MUT)
path([(6.6, YM + 0.8), (7.7, YM + 0.8), (7.7, YT), (8.9, YT)])
path([(6.6, YM - 0.8), (7.7, YM - 0.8), (7.7, YB), (8.9, YB)])

# ---------------------------------------------------------------- phonological stream
block(8.9, 31.0, 10.6, 10.0, "XLS-R-300M", "CNN encoder +\n24 Transformer\nlayers; layer 17", BLUE_T, BLUE, stack=2)
snowflake(12.9, 43.0); lbl(15.6, 43.0, "frozen", 6.0, BLUE)
arr((20.5, YT), (21.4, YT))
slab(21.4, 32.8, 1.8, 6.4, BLUE, r"$N\!\times\!1024$")
arr((24.2, YT), (25.0, YT))
rbox(25.0, 31.0, 11.2, 10.0, BLUE_T, BLUE)
lbl(30.6, 42.2, "PLF head (per frame)", 6.8)
for k, nm in enumerate(["LN", "FC\n256", "FC\n21"]):
    xx = 25.6 + k * 3.6
    rbox(xx, 32.4, 2.8, 7.2, "white", BLUE, lw=0.6, r=0.5, z=3)
    lbl(xx + 1.4, YT, nm, 6.2)
    if k < 2:
        arr((xx + 2.8, YT), (xx + 3.6, YT), lw=0.6)
lbl(32.4, 31.7, "GELU", 5.6, MUT)
arr((36.2, YT), (37.2, YT))
slab(37.2, 32.8, 3.0, 6.4, BLUE, r"$N\!\times\!21$")
pg = (np.random.default_rng(3).random((11, 7)) > 0.6) * 0.85 + 0.1
ax.imshow(pg, extent=(37.4, 40.0, 33.0, 39.0), cmap="Blues", vmin=0, vmax=1, aspect="auto", zorder=3,
          interpolation="nearest")
arr((41.2, YT), (41.9, YT))
block(41.9, 33.2, 5.4, 5.6, "Interp.", "20→10 ms", BLUE_T, BLUE, tsize=6.4, ssize=5.6)
arr((47.3, YT), (48.4, YT))

# PLF-head pre-training inset
rbox(20.6, 17.4, 25.8, 11.8, "white", MUT, lw=0.6, ls=(0, (3, 2)), z=1)
lbl(33.5, 27.5, "PLF-head pre-training (MLS Dutch, phone labels only)", 5.9, MUT)
for k, (nm, sub) in enumerate([("Path 1", r"$\mathbf{v}M$, fixed"), ("Path 2", r"$\mathbf{v}MS$, learnable"),
                               ("Path 3", "hidden → phone")]):
    block(21.4 + k * 8.4, 20.3, 7.8, 5.6, nm, sub, "white", MUT, tsize=6.3, ssize=5.7, lw=0.5)
lbl(33.5, 18.7, r"each path $\rightarrow$ phone, $\mathcal{L}_{\mathrm{CE}}$;   $M$: phone $\times$ PLF matrix", 5.7, MUT)
arr((30.6, 29.2), (30.6, 31.0), ls=(0, (2, 1.5)), c=MUT)

# ---------------------------------------------------------------- prosodic stream
block(8.9, 7.8, 10.6, 9.6, "Praat", "F0 (st), ΔF0,\nenergy (dB),\nperiodicity; 10 ms", ORNG_T, ORNG)
arr((19.5, YB), (21.4, YB))
slab(21.4, 9.4, 2.4, 6.4, ORNG, r"$T\!\times\!4$")
tt = np.linspace(0, 1, 40)
ax.plot(21.55 + 2.1 * tt, YB + 2.0 * np.sin(5 * tt) * (1 - tt) + 0.3, color=ORNG, lw=0.6, zorder=4)
arr((24.8, YB), (48.4, YB))

# ---------------------------------------------------------------- gated fusion
fx = 48.4
rbox(fx, 7.6, 13.6, 33.4, "#FAFAF9", MUT, lw=0.6, ls=(0, (3, 2)), z=0)
lbl(fx + 6.8, 42.3, "Gated fusion (per frame)", 6.6)
# simplified view: project both streams to 64-d, a gate decides how much of each to keep
block(fx + 0.9, YT - 2.3, 5.4, 4.6, "PLF", "FC 21→64", "white", BLUE, tsize=6.4, ssize=5.4)
block(fx + 0.9, YB - 2.1, 5.4, 4.4, "Prosody", "FC 4→64", "white", ORNG, tsize=6.2, ssize=5.4)
block(fx + 0.9, YM - 2.9, 5.4, 5.8, "Gate", "FC + σ", "white", LINE, tsize=6.6, ssize=5.6)
lbl(fx + 3.6, 39.3, r"$\mathbf{v}_t\!\in\!\mathbb{R}^{21}$", 6.0)
lbl(fx + 3.6, 15.9, r"$\mathbf{p}_t\!\in\!\mathbb{R}^{4}$", 6.0)
arr((fx, YT), (fx + 0.9, YT)); arr((fx, YB), (fx + 0.9, YB))
path([(fx + 0.4, YT), (fx + 0.4, YM + 1.2), (fx + 0.9, YM + 1.2)], lw=0.5)   # both streams feed the gate
path([(fx + 0.4, YB), (fx + 0.4, YM - 1.2), (fx + 0.9, YM - 1.2)], lw=0.5)
block(fx + 7.6, YB - 2.3, 5.4, YT - YB + 4.6, "Mix",
      "g × PLF\n+\n(1 − g) ×\nprosody", GREY_T, LINE, tsize=6.8, ssize=6.0)
arr((fx + 6.3, YT), (fx + 7.6, YT)); arr((fx + 6.3, YB), (fx + 7.6, YB)); arr((fx + 6.3, YM), (fx + 7.6, YM))
lbl(fx + 6.95, YM + 1.0, r"$\mathbf{g}$", 6.2)
lbl(fx + 6.8, 8.9, "g ≈ 1: trust PLF\ng ≈ 0: trust prosody", 5.2, MUT).set_linespacing(1.0)
arr((fx + 13.0, YM), (63.0, YM))
slab(63.0, 21.1, 1.5, 6.4, LINE, r"$T\!\times\!64$", where="below")
lbl(64.3, 29.7, r"$\mathbf{z}_t$", 6.2)

# ---------------------------------------------------------------- temporal encoder
arr((65.5, YM), (66.4, YM))
block(66.4, 20.6, 7.2, 7.4, "Conv1D", "k = 5, GELU,\nresidual", GREY_T, tsize=6.6, ssize=5.8)
path([(70.0, 20.6), (70.0, 19.3)])
rbox(66.4, 6.9, 7.2, 12.4, GREY_T, LINE)
lbl(70.0, 17.6, "BiGRU", 6.6).set_weight("bold")
for yy, sgn in [(14.3, 1), (11.1, -1)]:
    for k in range(3):
        ax.add_patch(Rectangle((67.7 + k * 1.75, yy - 0.75), 1.1, 1.5, fc="white", ec=LINE, lw=0.5, zorder=3))
    for k in range(2):
        a, b = 67.7 + k * 1.75 + 1.1, 67.7 + (k + 1) * 1.75
        arr((a, yy), (b, yy), lw=0.5) if sgn > 0 else arr((b, yy), (a, yy), lw=0.5)
lbl(70.0, 8.3, "64 + 64", 5.8, MUT)
arr((73.6, 12.7), (74.4, 12.7))
slab(74.4, 9.5, 1.5, 6.4, LINE, r"$T\!\times\!128$", where="below")

# ---------------------------------------------------------------- pooling + embedding
arr((76.9, 12.7), (77.6, 12.7))
rbox(77.6, 6.9, 7.0, 12.4, GREY_T, LINE)
ax.bar(79.2 + np.arange(7) * 0.63, [0.5, 1.1, 2.4, 0.7, 1.8, 0.6, 0.35], width=0.45, bottom=14.9, color=LINE, zorder=3)
lbl(81.1, 18.3, r"$\alpha_t$", 6.0, MUT)
lbl(81.1, 12.3, "Attentive\nstats pooling", 6.2).set_weight("bold")
lbl(81.1, 8.6, r"$[\boldsymbol{\mu}\Vert\boldsymbol{\sigma}]\!\in\!\mathbb{R}^{256}$", 5.8)
arr((84.6, 12.7), (85.3, 12.7))
block(85.3, 8.9, 3.8, 7.6, "FC\n128", "GELU", GREY_T, tsize=6.4, ssize=5.8)
lbl(87.2, 18.2, r"$\mathbf{e}\!\in\!\mathbb{R}^{128}$", 6.2)

# ---------------------------------------------------------------- heads
heads = [(31.0, "Pathology", "FC 6, softmax", r"$\mathcal{L}_{\mathrm{CE}}$", GREEN_T, GREEN, "-"),
         (21.6, "DIA", "FC 1, sigmoid", r"$\mathcal{L}_{\mathrm{MSE}}$", GREEN_T, GREEN, "-"),
         (12.2, "Projection", r"FC 64, $\ell_2$-norm", r"$\mathcal{L}_{\mathrm{InfoNCE}}$", "white", MUT, (0, (3, 2)))]
ax.plot([89.1, 89.9], [12.7, 12.7], color=LINE, lw=0.6)
ax.plot([89.9, 89.9], [12.7, 31.0 + 3.3], color=LINE, lw=0.6)
for yy, nm, sub, loss, fc, ec, ls in heads:
    block(90.8, yy, 8.9, 6.6, nm, sub + "\n" + loss, fc, ec, tsize=6.5, ssize=5.8, ls=ls)
    arr((89.9, yy + 3.3), (90.8, yy + 3.3), lw=0.6)
lbl(95.25, 10.9, "training only", 5.6, MUT)
lbl(95.25, 39.7, "per speaker: mean\nover its sentences", 5.8, MUT)

# ---------------------------------------------------------------- footer
lbl(50.0, 2.6, r"$\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+\lambda_{\mathrm{DIA}}\mathcal{L}_{\mathrm{MSE}}+"
               r"\lambda_{\mathrm{NCE}}\mathcal{L}_{\mathrm{InfoNCE}}$  ($\lambda_{\mathrm{DIA}}\!=\!1$, "
               r"$\lambda_{\mathrm{NCE}}\!=\!0.1$)      $T$: 10 ms frames,  $N\!\approx\!T/2$: 20 ms frames", 6.3)

for ext in ("pdf", "svg"):
    fig.savefig(f"figures/arch_dual_stream.{ext}")
fig.savefig("figures/arch_dual_stream.png", dpi=600)
print("saved figures/arch_dual_stream.{pdf,svg,png}")
