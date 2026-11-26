"""Figures from results/evaluation/analysis.json -> figures/*.png"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
A = json.loads((ROOT / "results/evaluation/analysis.json").read_text())
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
C = {"combined": "#2a78d6", "confidence": "#eb6834", "oracle": "#1baf7a", "random": "#eda100"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
out = ROOT / "figures"; out.mkdir(exist_ok=True)

# 1. EM by retrieval budget
bb = A["allocation"]["by_budget"]
xs = [0.0] + [float(b) for b in bb]
retain = A["arms"]["retain"]["em"]
series = {
    "Combined (sufficiency → confidence)": ("combined", [retain] + [bb[b]["combined_em"] for b in bb]),
    "Confidence only (log-prob)": ("confidence", [retain] + [bb[b]["confidence_em"] for b in bb]),
    "Hindsight oracle": ("oracle", [retain] + [bb[b]["oracle_em"] for b in bb]),
    "Random (expected)": ("random", [retain] + [bb[b]["random_expected_em"] for b in bb]),
}
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for label, (k, ys) in series.items():
    ax.plot([x * 100 for x in xs], [y * 100 for y in ys], color=C[k], lw=2, marker="o", ms=5,
            ls="--" if k in ("oracle", "random") else "-", label=label,
            markeredgecolor="white", markeredgewidth=1)
ax.axvline(50, color=MUTED, lw=0.8, ls=":")
ax.text(51, 52, "primary budget", color=MUTED, fontsize=8)
ax.set_xlabel("Share of questions given retrieval (%)"); ax.set_ylabel("Exact match (%)")
ax.set_xticks([0, 25, 50, 75, 100]); ax.set_title("Held-out EM by retrieval budget (n = 200)", color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(out / "budget_curve.png", dpi=200); plt.close(fig)

# 2. EM by sufficiency group
h2 = A["h2"]; groups = ["0-1", "2-3", "4"]
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
w = 0.26
arms = [("retain_em", "Retain", "#eda100"), ("reconsider_em", "Reconsider", "#eb6834"), ("retrieve_em", "Retrieve", "#2a78d6")]
for j, (key, lab, col) in enumerate(arms):
    vals = [h2[g][key] * 100 for g in groups]
    bars = ax.bar([i + (j - 1) * (w + 0.02) for i in range(3)], vals, w, color=col, label=lab)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(3), [f"score {g}\n(n = {h2[g]['n']})" for g in groups])
ax.set_ylabel("Exact match (%)"); ax.set_ylim(0, 85)
ax.set_title("Held-out EM by model-rated evidence sufficiency", color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(out / "sufficiency_groups.png", dpi=200); plt.close(fig)
print("ok")
