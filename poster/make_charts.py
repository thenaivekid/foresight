"""Vector (SVG) charts for the Foresight A0 poster. Numbers from the revised paper."""
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np, glob, os

HERE = os.path.dirname(os.path.abspath(__file__))
for f in glob.glob(os.path.join(HERE, "fonts", "*.ttf")):
    fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Inter", "svg.fonttype": "none",  # keep text as text -> rendered with Inter in the page
    "font.size": 20, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444", "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "axes.titleweight": "bold",
})
GREEN, DARK, GREY = "#1f9d55", "#1d1d1f", "#9aa3ad"
OUT = os.path.join(HERE, "fig")
# One colour per method across the poster, taken from the teaser figure (make_teaser_E.py).
COLORS = {"Foresight": GREEN, "MiniCPM-o 4.5": "#E69F00", "MMDuet2": "#332288", "QueryStream": "#882255",
          "StreamAgent": "#AA4499", "Dispider": "#B8A200", "StreamBridge": "#009988", "StreamForest": "#44AA99",
          "Qwen3-VL-8B (backbone)": "#6E6E6E", "TimeChat-Online": "#CC6677", "LiveStar": "#117733"}
col = lambda n: COLORS[n.split(" (")[0] if n.split(" (")[0] in COLORS else n]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close(fig)


# ---------------- OmniPro Online per task ----------------
tasks = ["Event\nAlert", "Target\nGround", "State\nMonitor", "Snapshot\nCount", "Conditional\nAlert",
         "Cumulative\nCount", "Event\nNarration", "Deduplicated\nCount", "Step\nInstruction", "Mean"]
omni = {
    "StreamAgent (8B)": [6.8, 1.4, 4.0, 1.9, 11.3, 0.9, 3.7, 8.1, 7.1, 5.0],
    "QueryStream (8B)": [8.2, 1.4, 3.1, 1.0, 17.6, 6.6, 7.2, 7.1, 8.3, 6.7],
    "MMDuet2 (3B)": [12.5, 5.3, 14.9, 11.2, 21.4, 5.3, 3.7, 12.7, 14.7, 11.3],
    "MiniCPM-o 4.5 (9B)": [50.1, 12.6, 9.8, 8.0, 23.8, 9.0, 3.0, 3.8, 1.4, 13.5],
    "Foresight (8B, ours)": [48.73, 21.53, 20.53, 24.10, 37.92, 20.88, 14.42, 32.94, 23.21, 27.14],
}
cols = [col(k.split(" (")[0]) for k in omni]
fig, ax = plt.subplots(figsize=(11.5, 4.0))
x = np.arange(len(tasks)); w = 0.16
for i, (k, v) in enumerate(omni.items()):
    b = ax.bar(x + (i - 2) * w, v, w, label=k, color=cols[i], edgecolor="white", linewidth=0.6)
ax.bar_label(ax.containers[-1], labels=["48.73","21.53","20.53","24.10","37.92","20.88","14.42","32.94","23.21","27.14"],
             fontsize=16, rotation=90, fontweight="bold", color=GREEN, padding=3)
ax.axvspan(len(tasks) - 1.5, len(tasks) - 0.5, color="#eaf7ef", zorder=-1)
ax.set_xticks(x, [t.replace("\n", " ") for t in tasks], fontsize=14, rotation=28, ha="right", rotation_mode="anchor")
ax.set_ylabel("Joint F1 (%)")
ax.set_ylim(0, 66)
ax.grid(axis="y", color="#e5e7eb"); ax.set_axisbelow(True)
ax.legend(ncol=3, frameon=False, fontsize=19, loc="upper center", bbox_to_anchor=(0.5, 1.27),
          handlelength=1.2, columnspacing=1.4)
save(fig, "chart_omnipro")


# ---------------- overall accuracy, one bar per method, with gain over the backbone ----------------
OVERALL_H = float(os.environ.get("OVERALL_H", "11.054"))


def overall(name, rows, gain, xlabel):
    rows = sorted(rows, key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(6.8, OVERALL_H))
    ys = np.arange(len(rows))
    for y, (n, v) in zip(ys, rows):
        f = n == "Foresight"; bk = "backbone" in n
        ax.barh(y, v, color=COLORS[n], height=0.72)
        ax.text(v + 0.8, y, f"{v:.2f}", va="center", fontsize=24,
                fontweight="bold" if (f or bk) else "normal", color=GREEN if f else "#333")
    ax.set_yticks(ys, [n for n, _ in rows])
    for t in ax.get_yticklabels():
        if t.get_text() == "Foresight": t.set_fontweight("bold"); t.set_color(GREEN)
        if "backbone" in t.get_text(): t.set_fontweight("bold")
    yb = [y for y, (n, _) in zip(ys, rows) if "backbone" in n][0]
    yf = [y for y, (n, _) in zip(ys, rows) if n == "Foresight"][0]
    ax.annotate("", xy=(90, yf), xytext=(90, yb), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=3, mutation_scale=28))
    ax.plot([86, 90], [yb, yb], color=GREEN, lw=3); ax.plot([86, 90], [yf, yf], color=GREEN, lw=3)
    ax.text(92, (yb + yf) / 2, gain, color=GREEN, fontsize=30, fontweight="bold", va="center", ha="left", rotation=90)
    ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xticks([0, 20, 40, 60, 80]); ax.set_xlabel(xlabel, fontsize=23)
    ax.tick_params(axis="y", length=0, labelsize=24); ax.tick_params(axis="x", labelsize=21)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb"); ax.set_axisbelow(True)
    save(fig, name)


# Backbone rows use the paper's matched run on identical samples (+6.36 / +16.43 claims).
overall("chart_sb", [("Foresight", 64.77), ("MiniCPM-o 4.5", 62.70), ("StreamForest", 60.80),
        ("Qwen3-VL-8B (backbone)", 58.41), ("TimeChat-Online", 58.11), ("StreamAgent", 57.02),
        ("StreamBridge", 55.39), ("Dispider", 53.12)], "+6.36", "Overall accuracy (%)")
overall("chart_ovo", [("StreamBridge", 62.57), ("Foresight", 62.29), ("MiniCPM-o 4.5", 59.70),
        ("StreamForest", 55.57), ("StreamAgent", 49.40), ("QueryStream", 47.51),
        ("Qwen3-VL-8B (backbone)", 45.86), ("TimeChat-Online", 45.60), ("Dispider", 41.78)],
        "+16.43", "Overall accuracy (%)")


# ---------------- compute & accuracy: fixed schedule vs Foresight ----------------
fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"wspace": 0.55})
lab = ["Fixed\nschedule", "Foresight"]
ax = axs[0]
b = ax.bar(lab, [1.70, 0.67], color=[GREY, GREEN], width=0.6, zorder=2)
ax.bar_label(b, labels=["1.70 s", ""], fontsize=20, fontweight="bold", padding=3)
ax.text(1, 0.62, "0.67 s", ha="center", va="top", fontsize=20, fontweight="bold", color="white", zorder=3)
ax.axhspan(0, 1, color=GREEN, alpha=0.13, lw=0, zorder=0)
ax.axhspan(1, 2.2, color="#E53935", alpha=0.10, lw=0, zorder=0)
ax.axhline(1, ls="--", color=DARK, lw=1.6)
ax.text(1.46, 2.12, "Slower than video", fontsize=15, fontweight="bold", color="#C62828", va="top", ha="right")
ax.set_ylim(0, 2.2); ax.set_yticks([0, 0.5, 1, 1.5, 2]); ax.set_ylabel("Compute s / video s")
ax = axs[1]
b = ax.bar(lab, [24.63, 27.14], color=[GREY, GREEN], width=0.6)
ax.bar_label(b, labels=["24.63", "27.14"], fontsize=20, fontweight="bold", padding=3)
ax.set_ylim(0, 32); ax.set_ylabel("Joint F1 (%)")
for a in axs: a.tick_params(axis="x", labelsize=18, length=0)
save(fig, "chart_compute")


# ---------------- next-check interval vs time to event ----------------
groups = ["0–1 s", "1–3 s", "3–10 s", "10–30 s", "> 30 s", "none"]
data = {"1 s": [79, 64, 29, 9, 6, 2], "2 s": [13, 26, 36, 16, 9, 7],
        "4 s": [7, 8, 25, 34, 27, 27], "8 s": [1, 2, 10, 41, 58, 64]}
cc = ["#14532d", GREEN, "#86efac", "#e5e7eb"]
fig, ax = plt.subplots(figsize=(9.2, 4.6))
bottom = np.zeros(len(groups))
for (k, v), c in zip(data.items(), cc):
    ax.bar(groups, v, bottom=bottom, color=c, label=f"wake in {k}", width=0.72, edgecolor="white", linewidth=0.8)
    bottom += v
ax.set_ylabel("Share of checks (%)"); ax.set_ylim(0, 100)
ax.set_xlabel("Time until the next event (unseen by the planner)")
ax.legend(ncol=4, frameon=False, fontsize=16, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1.1)
ax.tick_params(axis="x", labelsize=17, length=0)
save(fig, "chart_nextcheck")


# ---------------- ablations (with calibration) ----------------
abl = [("Full Foresight", 23.0), ("− Next Check", 18.9), ("− Next Question", 19.4),
       ("− Check & Question", 18.6), ("− FPS", 23.0), ("− Keep classes", 22.7),
       ("− Ignore classes", 22.9), ("− Compact now", 23.4), ("Single frames", 19.3),
       ("Plan ignored", 0.7)]
abl = abl[::-1]
fig, ax = plt.subplots(figsize=(7.2, 7.6))
c = [GREEN if n == "Full Foresight" else ("#ef4444" if v < 20 else GREY) for n, v in abl]
bb = ax.barh([n for n, _ in abl], [v for _, v in abl], color=c, height=0.7)
ax.bar_label(bb, labels=[f"{v:.1f}" for _, v in abl], fontsize=21, padding=4)
ax.axvline(23.0, ls=":", color=GREEN, lw=1.6)
ax.set_xlim(0, 28.5); ax.set_xlabel("Joint F1 (%), OmniPro Online", fontsize=21)
ax.tick_params(axis="y", length=0, labelsize=21); ax.tick_params(axis="x", labelsize=19)
save(fig, "chart_ablation")
print("ok")


# ================= variants for the 2-column layouts =================
# OmniPro, horizontal (tasks down the page) for a tall narrow column
def omni_horizontal(name, figsize):
    tl = [t.replace("\n", " ") for t in tasks]
    fig, ax = plt.subplots(figsize=figsize)
    n = len(omni); h = 0.16; y = np.arange(len(tl))
    for i, (k, v) in enumerate(omni.items()):
        bars = ax.barh(y + (i - (n - 1) / 2) * h, v, h, color=col(k.split(" (")[0]), label=k,
                       edgecolor="white", linewidth=0.5)
    fv = omni["Foresight (8B, ours)"]
    for yy, v in zip(y, fv):
        ax.text(v + 0.6, yy + 2 * h, f"{v:.2f}", va="center", fontsize=19, fontweight="bold", color=GREEN)
    ax.axhspan(len(tl) - 1.5, len(tl) - 0.5, color="#eaf7ef", zorder=-1)
    ax.set_yticks(y, tl, fontsize=21); ax.invert_yaxis()
    ax.set_xlim(0, 60); ax.set_xlabel("Joint F1 (%)", fontsize=21); ax.tick_params(axis="x", labelsize=19)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5e7eb"); ax.set_axisbelow(True)
    ax.legend(ncol=2, frameon=False, fontsize=19, loc="lower center", bbox_to_anchor=(0.42, 1.0),
              handlelength=1.1, columnspacing=1.0)
    save(fig, name)


omni_horizontal("chart_omnipro_h", (7.6, 12.5))
for nm, h in (("tall", 9.72), ("mid", 7.6)):
    OVERALL_H = h
    overall(f"chart_sb_{nm}", [("Foresight", 64.77), ("MiniCPM-o 4.5", 62.70), ("StreamForest", 60.80),
            ("Qwen3-VL-8B (backbone)", 58.41), ("TimeChat-Online", 58.11), ("StreamAgent", 57.02),
            ("StreamBridge", 55.39), ("Dispider", 53.12)], "+6.36", "Overall accuracy (%)")
    overall(f"chart_ovo_{nm}", [("StreamBridge", 62.57), ("Foresight", 62.29), ("MiniCPM-o 4.5", 59.70),
            ("StreamForest", 55.57), ("StreamAgent", 49.40), ("QueryStream", 47.51),
            ("Qwen3-VL-8B (backbone)", 45.86), ("TimeChat-Online", 45.60), ("Dispider", 41.78)],
            "+16.43", "Overall accuracy (%)")

# Ablation split into two standalone charts
def abl_compute(name, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    lab = ["Fixed\nschedule", "Foresight"]
    b = ax.bar(lab, [1.70, 0.67], color=[GREY, GREEN], width=0.6, zorder=2)
    ax.axhspan(0, 1, color=GREEN, alpha=0.13, lw=0, zorder=0)
    ax.axhspan(1, 2.2, color="#E53935", alpha=0.10, lw=0, zorder=0)
    ax.axhline(1, ls="--", color=DARK, lw=1.6)
    ax.text(1.46, 2.12, "Slower than video", fontsize=17, fontweight="bold", color="#C62828", va="top", ha="right")
    ax.bar_label(b, labels=["1.70 s", ""], fontsize=22, fontweight="bold", padding=3)
    ax.text(1, 0.62, "0.67 s", ha="center", va="top", fontsize=22, fontweight="bold", color="white", zorder=3)
    ax.set_ylim(0, 2.2); ax.set_yticks([0, 0.5, 1, 1.5, 2]); ax.set_ylabel("Compute s / video s", fontsize=21)
    ax.tick_params(axis="x", labelsize=20, length=0); ax.tick_params(axis="y", labelsize=19)
    save(fig, name)


def abl_f1(name, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    lab = ["Fixed\nschedule", "Foresight"]
    b = ax.bar(lab, [24.63, 27.14], color=[GREY, GREEN], width=0.6)
    ax.bar_label(b, labels=["24.63", "27.14"], fontsize=22, fontweight="bold", padding=3)
    ax.set_ylim(0, 32); ax.set_ylabel("Joint F1 (%)", fontsize=21)
    ax.tick_params(axis="x", labelsize=20, length=0); ax.tick_params(axis="y", labelsize=19)
    save(fig, name)


abl_compute("chart_abl_compute", (4.6, 5.6))
abl_f1("chart_abl_f1", (4.6, 5.6))
print("variants ok")
omni_horizontal("chart_omnipro_h2", (7.6, 10.2))
for nm, h in (("short", 6.0),):
    OVERALL_H = h
    overall(f"chart_sb_{nm}", [("Foresight", 64.77), ("MiniCPM-o 4.5", 62.70), ("StreamForest", 60.80),
            ("Qwen3-VL-8B (backbone)", 58.41), ("TimeChat-Online", 58.11), ("StreamAgent", 57.02),
            ("StreamBridge", 55.39), ("Dispider", 53.12)], "+6.36", "Overall accuracy (%)")
    overall(f"chart_ovo_{nm}", [("StreamBridge", 62.57), ("Foresight", 62.29), ("MiniCPM-o 4.5", 59.70),
            ("StreamForest", 55.57), ("StreamAgent", 49.40), ("QueryStream", 47.51),
            ("Qwen3-VL-8B (backbone)", 45.86), ("TimeChat-Online", 45.60), ("Dispider", 41.78)],
            "+16.43", "Overall accuracy (%)")
print("variants2 ok")


# ================= zoomed charts (axis starts above 0, with a break mark) =================
def axis_break(ax, at_x=None, at_y=None):
    """Draw a // break marker on the axis where it does not start at zero."""
    kw = dict(transform=ax.transAxes, color="#1d1d1f", clip_on=False, lw=1.8)
    d = 0.012
    if at_x is not None:   # break on the x axis near its left end
        for dx in (0.0, 0.016):
            ax.plot([0.018 + dx - d, 0.018 + dx + d], [-0.03, 0.03], **kw)
    if at_y is not None:   # break on the y axis near its bottom
        for dy in (0.0, 0.022):
            ax.plot([-0.03, 0.03], [0.03 + dy - d, 0.03 + dy + d], **kw)


def overall_zoom(name, rows, gain, figsize, x0=40, x1=74, step=10):
    rows = sorted(rows, key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=figsize)
    ys = np.arange(len(rows))
    for y, (n, v) in zip(ys, rows):
        f = n == "Foresight"; bk = "backbone" in n
        ax.barh(y, v - x0, left=x0, color=COLORS[n], height=0.74)
        ax.text(v + 0.35, y, f"{v:.2f}", va="center", fontsize=19,
                fontweight="bold" if (f or bk) else "normal", color=GREEN if f else "#333")
    ax.set_yticks(ys, [n for n, _ in rows])
    for t in ax.get_yticklabels():
        if t.get_text() == "Foresight": t.set_fontweight("bold"); t.set_color(GREEN)
        if "backbone" in t.get_text(): t.set_fontweight("bold")
    yb = [y for y, (n, _) in zip(ys, rows) if "backbone" in n][0]
    yf = [y for y, (n, _) in zip(ys, rows) if n == "Foresight"][0]
    xa = x1 - 3.2
    ax.annotate("", xy=(xa, yf), xytext=(xa, yb), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.6, mutation_scale=24))
    ax.plot([xa - 1.0, xa], [yb, yb], color=GREEN, lw=2.6); ax.plot([xa - 1.0, xa], [yf, yf], color=GREEN, lw=2.6)
    ax.text(xa + 0.6, (yb + yf) / 2, gain, color=GREEN, fontsize=24, fontweight="bold", va="center", ha="left", rotation=90)
    ax.invert_yaxis()
    ax.set_xlim(x0, x1); ax.set_xticks(list(range(x0, x1 - 3, step)))
    ax.set_xlabel(f"Overall accuracy (%), axis starts at {x0}", fontsize=17)
    ax.tick_params(axis="y", length=0, labelsize=18); ax.tick_params(axis="x", labelsize=17)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb"); ax.set_axisbelow(True)
    axis_break(ax, at_x=True)
    save(fig, name)


SB_ROWS = [("Foresight", 64.77), ("MiniCPM-o 4.5", 62.70), ("StreamForest", 60.80),
           ("Qwen3-VL-8B (backbone)", 58.41), ("TimeChat-Online", 58.11), ("StreamAgent", 57.02),
           ("StreamBridge", 55.39), ("Dispider", 53.12)]
OVO_ROWS = [("StreamBridge", 62.57), ("Foresight", 62.29), ("MiniCPM-o 4.5", 59.70),
            ("StreamForest", 55.57), ("StreamAgent", 49.40), ("QueryStream", 47.51),
            ("Qwen3-VL-8B (backbone)", 45.86), ("TimeChat-Online", 45.60), ("Dispider", 41.78)]
overall_zoom("chart_sb_zoom", SB_ROWS, "+6.36", (11.2, 4.05), x0=50, x1=72, step=5)
overall_zoom("chart_ovo_zoom", OVO_ROWS, "+16.43", (11.2, 4.45))


def abl_f1_zoom(name, figsize, y0=20):
    fig, ax = plt.subplots(figsize=figsize)
    lab = ["Fixed\nschedule", "Foresight"]
    b = ax.bar(lab, [24.63 - y0, 27.14 - y0], bottom=y0, color=[GREY, GREEN], width=0.6)
    ax.bar_label(b, labels=["24.63", "27.14"], fontsize=22, fontweight="bold", padding=3)
    ax.set_ylim(y0, 28.6); ax.set_ylabel(f"Joint F1 (%), axis starts at {y0}", fontsize=17)
    ax.tick_params(axis="x", labelsize=20, length=0); ax.tick_params(axis="y", labelsize=18)
    axis_break(ax, at_y=True)
    save(fig, name)


abl_compute("chart_abl_compute_w", (5.4, 4.0))
abl_f1_zoom("chart_abl_f1_zoom", (5.4, 4.0))
print("zoom ok")
