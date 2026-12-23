"""Teaser figure, poster version: green real-time / red slower-than-video regions on the right panel.

Run: python make_teaser_poster.py  ->  fig/teaser_poster.svg, fig/teaser_poster.png
"""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42})

FORESIGHT = "#2E9E4F"
LBL = 8.0          # method label size (pt)
OURS_LBL = 9.5
QUAD = 9.5

# name: (x, y, marker, color, label, (dx, dy) offset pts, ha, va)
METHODS = {
    "Foresight (ours)": (0.80, 0.80, "*", FORESIGHT, "Foresight", (0, 6), "center", "bottom"),  # y +0.02
    "MiniCPM-o 4.5": (0.30, 0.73, "o", "#E69F00", "MiniCPM-o 4.5", (0, 4), "center", "bottom"),  # x +0.07
    "StreamMind":    (-0.10, 0.47, (4, 1, 0), "#D55E00", "StreamMind", (-6, 0), "right", "center"),
    "Flash-VStream": (0.38, -0.32, (6, 1, 0), "#4477AA", "Flash-VStream", (0, 5), "center", "bottom"),
    "StreamBridge":  (0.60, 0.525, "$\u2726$", "#009988", "StreamBridge", (-6, 0), "right", "center"),
    "LLaVA-OV":      (-0.55, -0.56, "$\u2663$", "#CC3311", "LLaVA-OV", (-6, 0), "right", "center"),
    "MMDuet2":       (-0.26, 0.62, "h", "#332288", "MMDuet2", (0, 4), "center", "bottom"),
    "LiveStar":      (-0.52, 0.58, "D", "#117733", "LiveStar", (-6, 0), "right", "center"),
    "Dispider":      (0.10, 0.40, "^", "#B8A200", "Dispider", (6, 0), "left", "center"),  # x -0.08
    "StreamAgent":   (0.92, 0.58, "p", "#AA4499", "StreamAgent", (5, 5), "right", "bottom"),
    "QueryStream":   (1.00, 0.24, "X", "#882255", "QueryStream", (4, 4), "right", "bottom"),
    "StreamReady":   (0.47, 0.22, "P", "#0072B2", "StreamReady", (0, -5), "center", "top"),  # x -0.08
    "VideoLLM-online": (-0.30, 0.24, "s", "#56B4E9", "VLLM-online", (0, 4), "center", "bottom"),
    "StreamForest":  (-0.74, 0.30, "v", "#44AA99", "StreamForest", (0, -4), "center", "top"),
    "Gemini":        (-0.42, -0.20, ">", "#8C564B", "Gemini", (0, 4), "center", "bottom"),
    "GPT":           (-0.13, -0.20, "d", "#1F1F1F", "GPT", (0, 4), "center", "bottom"),
    "Gemma":         (-0.78, -0.16, "<", "#EE6677", "Gemma", (0, 4), "center", "bottom"),
    "Qwen3-Omni":    (-0.30, -0.42, "8", "#6E6E6E", "Qwen3-Omni", (0, 5), "center", "bottom"),
    "SimpleStream":  (-0.92, -0.72, "H", "#999933", "SimpleStream", (-3, -4), "left", "top"),
}

# ---- right panel data: OmniPro Online joint F1 vs. compute per video second. ----
# Baseline timing coordinates are retained from the original figure.
# name: (real-time factor, joint F1, backbone params in B)
ZOOM = {
    # Joint F1 = OmniPro Online Mean F1 (tab:omnipro_online); RTF from timing json.
    "Foresight (ours)": (0.67, 27.14, 8),
    "MiniCPM-o 4.5":    (1.59, 13.5, 9),
    "MMDuet2":          (1.90, 11.3, 3),
    "QueryStream":      (0.0843, 6.7, 8),
    "StreamAgent":      (2.70, 5.0, 12),
    "Dispider":         (0.066, 2.8, 7),
    "LiveStar":         (0.438, 3.6, 8),
}
# right-panel label placement: (dx, dy, ha, va)
ZLBL = {
    "Foresight (ours)": (0, 7, "center", "bottom"),
    "MiniCPM-o 4.5":    (0, 7, "center", "bottom"),
    "MMDuet2":          (6, -6, "left", "top"),
    "QueryStream":      (7, 0, "left", "center"),
    "StreamAgent":      (6, -9, "right", "top"),
    "Dispider":         (-2, -7, "left", "top"),
    "LiveStar":         (7, 0, "left", "center"),
}

MS, STAR = 40, 150


def draw_marker(ax, x, y, m, c, size):
    ax.scatter(x, y, s=size * 3.5, color=c, alpha=0.15, lw=0, zorder=3)
    ax.scatter(x, y, s=size, marker=m, color=c, edgecolor="white", lw=0.5, zorder=4)


W, H = 6.6, 3.1
fig = plt.figure(figsize=(W, H))
axL = fig.add_axes([0.0, 0.0, H / W, 1.0])          # square, ~45% width
axR = fig.add_axes([0.585, 0.15, 0.40, 0.83])

# ---------------------------- LEFT ----------------------------
L = 1.12
axL.set_xlim(-L, L); axL.set_ylim(-L, L); axL.set_aspect("equal"); axL.axis("off")
axL.add_patch(Rectangle((-L + 0.02, 0.0), 2 * L - 0.04, L - 0.06,
                        fc="#D8DCF5", ec="none", alpha=0.45, zorder=0))
for v in (-0.5, 0.5):
    axL.plot([v, v], [-1, 1], color="#DDDDDD", lw=0.5, ls=":", zorder=1)
    axL.plot([-1, 1], [v, v], color="#DDDDDD", lw=0.5, ls=":", zorder=1)
R = 0.80
axL.add_patch(Ellipse((0, 0), 2 * R, 2 * R, fc="#BDBDBD", alpha=0.18,
                      ec="#9E9E9E", lw=0.8, zorder=1))
# "Training required" along the lower-right arc, spaced by true glyph widths
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
_txt, _r, _fs, _a0 = "Training required", R - 0.075, 8, 274.0
_fp = FontProperties(family="DejaVu Sans", style="italic", size=_fs)
_unit_in = axL.get_position().width * W / (2 * L)          # inches per data unit
_wd = [(TextPath((0, 0), c if c != " " else "n", prop=_fp).get_extents().width
        if c != " " else 0.55 * _fs * 0.6) / 72 / _unit_in for c in _txt]
_tot = sum(np.rad2deg((w + 0.012) / _r) for w in _wd) - np.rad2deg(0.012 / _r)
_ang = 270.0 - _tot / 2          # centre the arc on the vertical axis
for _ch, _w in zip(_txt, _wd):
    _mid = _ang + np.rad2deg((_w / 2 + 0.006) / _r)
    _t = np.deg2rad(_mid)
    axL.text(_r * np.cos(_t), _r * np.sin(_t), _ch, rotation=_mid + 90,
             ha="center", va="center", rotation_mode="anchor", fontproperties=_fp,
             color="#555555", zorder=1.5)
    _ang += np.rad2deg((_w + 0.012) / _r)
axL.plot([-0.84, 0.78], [0, 0], color="#333333", lw=1.0, zorder=2)
axL.plot([0, 0], [-1, 1], color="#333333", lw=1.0, zorder=3)   # drawn over the arc text
bold = dict(fontsize=QUAD, fontweight="bold", color="#222222")
axL.text(0, 1.03, "Proactive", ha="center", va="bottom", **bold)
axL.text(0, -1.03, "Non-Proactive", ha="center", va="top", **bold)
axL.text(-1.11, 0, "Sync", ha="left", va="center", **bold)
axL.text(1.11, 0, "Async", ha="right", va="center", **bold)

for name, (x, y, m, c, lab, (dx, dy), ha, va) in METHODS.items():
    ours = name.startswith("Foresight")
    draw_marker(axL, x, y, m, c, STAR if ours else MS)
    axL.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points",
                 ha=ha, va=va, fontsize=OURS_LBL if ours else LBL,
                 fontweight="bold" if ours else "normal", color=FORESIGHT if ours else "#333333", zorder=5)

# ---------------------------- RIGHT ----------------------------
axR.set_xlim(-0.05, 2.85)
axR.set_ylim(0, 32); axR.set_xticks([0, 1, 2]); axR.set_yticks([5, 10, 15, 20, 25, 30])
axR.grid(True, color="#E6E6E6", lw=0.5); axR.set_axisbelow(True)
for s in ("top", "right"):
    axR.spines[s].set_visible(False)
axR.tick_params(labelsize=8, length=2, pad=1.5)
axR.set_xlabel("Compute s / video s ↓", fontsize=8.5, fontweight="bold", labelpad=1.5)
axR.set_ylabel("Joint F1 (%) ↑", fontsize=9.5, fontweight="bold", labelpad=1.5)
axR.axvline(1.0, color="#555555", lw=0.8, ls="--", zorder=2.5)
# Poster variant: green = real-time side (desirable), red = slower than real time.
axR.axvspan(-0.05, 1.0, color="#2E9E4F", alpha=0.12, lw=0, zorder=0)
axR.axvspan(1.0, 2.85, color="#E53935", alpha=0.10, lw=0, zorder=0)
axR.text(1.92, 20.5, "Slower than video", ha="center", va="center", fontsize=10.5, zorder=2,
         color="#C62828", fontweight="bold")


def halo_area(pb):
    return 40 + 22 * pb


for name, (x, y, p) in ZOOM.items():
    m, c, lab = METHODS[name][2], METHODS[name][3], METHODS[name][4]
    ours = name.startswith("Foresight")
    axR.scatter(x, y, s=halo_area(p), color=c, alpha=0.18, lw=0, zorder=3)
    axR.scatter(x, y, s=STAR if ours else MS, marker=m, color=c,
                edgecolor="white", lw=0.5, zorder=4)
    dx, dy, ha, va = ZLBL[name]
    axR.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points",
                 ha=ha, va=va, fontsize=OURS_LBL if ours else LBL,
                 fontweight="bold" if ours else "normal", color=FORESIGHT if ours else "#333333", zorder=5)

# compact size key, bottom-right free corner
key = axR.inset_axes([0.64, 0.73, 0.36, 0.27])
key.set_xlim(0, 1); key.set_ylim(0, 1); key.axis("off")
key.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
              boxstyle="round,pad=0,rounding_size=0.06",
              fc="white", ec="#AAAAAA", lw=0.5, ls="--"))
key.text(0.5, 0.93, "Backbone", ha="center", va="top", fontsize=7, color="#555555")
for i, pb in enumerate((3, 8, 12)):
    key.scatter(0.2 + 0.3 * i, 0.45, s=halo_area(pb) * 0.25, color="#888888",
                alpha=0.3, lw=0)
    key.text(0.2 + 0.3 * i, 0.07, f"{pb}B", ha="center", va="bottom",
             fontsize=7, color="#555555")

# ---------------------------- zoom connectors ----------------------------
inv = fig.transFigure.inverted()
fx = lambda ax, t, p: inv.transform(t.transform(p))
p_top = fx(axL, axL.transData, (L - 0.02, L - 0.06))
p_bot = fx(axL, axL.transData, (L - 0.02, 0.0))
r_top = fx(axR, axR.transAxes, (0, 1.0))
r_bot = fx(axR, axR.transAxes, (0, 0.0))
for a, b in ((p_top, r_top), (p_bot, r_bot)):
    fig.add_artist(Line2D([a[0], b[0]], [a[1], b[1]], transform=fig.transFigure,
                          color="#333333", lw=1.0, ls=(0, (1.5, 2)), zorder=0))

out = Path(__file__).resolve().parent / "fig"
fig.savefig(out / "teaser_poster.svg", bbox_inches="tight", pad_inches=0.02)
fig.savefig(out / "teaser_poster.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("ok")
