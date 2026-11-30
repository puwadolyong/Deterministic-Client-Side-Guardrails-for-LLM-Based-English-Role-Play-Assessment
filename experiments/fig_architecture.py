"""Figure 1 - assessment of one turn: model-side rubric assessment, client-side guard, displays."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 7.5, "mathtext.fontset": "stix"})

fig, ax = plt.subplots(figsize=(3.4, 4.1), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 120)
ax.axis("off")
ARROW = dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=7)


def box(x, y, w, h, text, lw=0.8, dashed=False, size=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fill=False, lw=lw,
                                ls="--" if dashed else "-", ec="black"))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.12,
                fontweight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=ARROW)


def note(x, y, text, ha="left"):
    ax.text(x, y, text, fontsize=6.8, style="italic", ha=ha, va="center", linespacing=1.1)


box(1, 79, 98, 40, "", dashed=True, lw=0.6)
ax.text(3, 116.5, "Multimodal model (one request per turn)", fontsize=7.5, fontweight="bold", va="center")
box(5, 102, 90, 10, "Instruction (role, scene, 3 objectives with criteria, rubric)\n"
                    "+ learner's audio or typed text, dialogue history")
box(5, 82, 27, 15, "Transcription\n(speech input\nonly)")
box(36, 82, 28, 15, "Rubric score,\nstatus, Original\n" + r"$\rightarrow$" + " Corrected, tip")
box(68, 82, 27, 15, "Objective\nevaluation:\ncompleted ids")
arrow(18, 102, 18, 97)
arrow(50, 102, 50, 97)
arrow(81, 102, 81, 97)
box(6, 64, 88, 9, "Structured JSON object (schema-constrained, 12 fields)")
for x in (18, 50, 81):
    arrow(x, 82, x if x != 81 else 76, 73)
box(1, 23, 98, 36, "", dashed=True, lw=0.6)
ax.text(3, 56.5, "Learner device: rule-based guard (deterministic)", fontsize=7.5, fontweight="bold", va="center")
arrow(50, 64, 50, 59)
rules = ["R1 score outside 0-100: treated as absent",
         r"R2 correction present and score $\geq$ 90: score := 89",
         "R3 fragment of 1-2 words, score > 55: score := 55",
         r"R4 score < 50 or $n(u)$ < 4: objective credit withdrawn",
         r"R5 $n(u) \geq 4$, keeps < 35% of $u$: correction line hidden"]
for i, r in enumerate(rules):
    ax.text(6, 51 - i * 4.4, r, fontsize=7, va="center")
note(50, 26.5, "$u$: the learner's typed text or, for speech, the model's transcription", ha="center")
box(1, 2, 31, 18, "Coaching card:\nscore tier, Original/\nCorrected, tip, Thai\nexplanation")
box(35, 2, 30, 18, "Objective board:\n3 objectives, hints,\nprogress; arpeggio\nwhen all met")
box(68, 2, 31, 18, "Progress record:\nscores, corrected\nsentences,\nobjectives, report")
for x in (16.5, 50, 83.5):
    arrow(x, 23, x, 20)
fig.savefig(os.path.join(OUT, "fig1_architecture.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved")
