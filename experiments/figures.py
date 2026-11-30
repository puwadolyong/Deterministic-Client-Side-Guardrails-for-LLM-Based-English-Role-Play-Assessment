"""Figures 2 and 3 (single column, 300 dpi, grey scale)."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard as G

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6})
MODELS = [("gemini-3.6-flash", "gemini-3.6-flash"), ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite")]
CLS = ["A", "B", "C", "D"]
S = json.load(open(os.path.join(RES, "summary.json")))

# ---------------------------------------------------------------- Fig. 2 guarded scores by class
E1 = [json.loads(l) for p in sorted(glob.glob(os.path.join(RES, "e1_calls*.jsonl"))) for l in open(p, encoding="utf-8")]
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.2), dpi=300, sharey=True)
for ax, (m, title) in zip(axs, MODELS):
    data = []
    for c in CLS:
        sc = [G.guard(r["raw"], r["text"])[0]["score"] for r in E1 if r["model"] == m and r["cls"] == c]
        data.append([x for x in sc if x is not None])
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, markerfacecolor="0.4", markeredgecolor="0.4"),
                    medianprops=dict(color="black", lw=1.0), boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6),
                    capprops=dict(lw=0.6))
    for patch in bp["boxes"]:
        patch.set_facecolor("0.85")
    for y, ls in ((90, "--"), (55, ":")):
        ax.axhline(y, color="0.5", lw=0.6, ls=ls)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(CLS)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Utterance class")
axs[0].set_ylabel("Displayed score")
axs[1].text(4.45, 91, "90", fontsize=7, color="0.4", va="bottom", ha="right")
axs[1].text(4.45, 56, "55", fontsize=7, color="0.4", va="bottom", ha="right")
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(FIG, "fig2_scores.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 3 objective credit (cluster-bootstrap CI, probes as clusters)
fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
x = np.arange(3)
w = 0.2
styles = [("raw", "white", "///"), ("guarded", "0.35", None)]
k = 0
for (m, title) in MODELS:
    for view, fc, hatch in styles:
        d = S["e2"][m]
        vals = [d[c][view]["target_credit_pct"] for c in ("A", "B", "C")]
        lo = [v - 100 * d[c][view]["fig_ci_cluster"][0] for v, c in zip(vals, ("A", "B", "C"))]
        hi = [100 * d[c][view]["fig_ci_cluster"][1] - v for v, c in zip(vals, ("A", "B", "C"))]
        pos = x + (k - 1.5) * w
        ax.bar(pos, vals, w, color=fc if m == MODELS[0][0] else ("0.85" if view == "raw" else "black"),
               edgecolor="black", lw=0.5, hatch=hatch if m == MODELS[0][0] else (None if view == "guarded" else "..."),
               yerr=[lo, hi], error_kw=dict(lw=0.5, capsize=1.5),
               label=f"{title}, {view}")
        for p, v, h in zip(pos, vals, hi):
            if v < 60:
                ax.text(p, v + h + 2, f"{v:.0f}", ha="center", fontsize=7)
        k += 1
ax.set_xticks(x)
ax.set_xticklabels(["A hint sentence", "B with errors", "C fragment"])
ax.set_ylabel("Target objective credited (%)")
ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16), columnspacing=1.0,
          handlelength=1.6)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(FIG, "fig3_credit.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("saved")
