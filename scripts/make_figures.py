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

# 3. Accuracy vs estimated inference cost (post hoc; results/evaluation/cost_comparison.json)
CC = json.loads((ROOT / "results/evaluation/cost_comparison.json").read_text())["policies"]
tok = lambda k: CC[k]["mean_prompt_tokens"] + CC[k]["mean_gen_tokens"]
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
lines = {
    "Confidence only (log-prob)": ("confidence", ["retain", "confidence-only @25%", "confidence-only @50%", "confidence-only @75%", "always retrieve"], ["0%", "25%", "50%", "75%", "100%"]),
    "Combined (sufficiency → confidence)": ("combined", ["combined @25%", "combined @50%", "combined @75%", "combined @100%"], ["25%", "50%", "75%", "100%"]),
}
for label, (k, keys, budgets) in lines.items():
    xs, ys = [tok(q) for q in keys], [CC[q]["em"] * 100 for q in keys]
    ax.plot(xs, ys, color=C[k], lw=2, marker="o", ms=6, label=label, markeredgecolor="white", markeredgewidth=1)
    for x, y, bl in zip(xs, ys, budgets):
        ax.annotate(bl, (x, y), textcoords="offset points", xytext=(12, -10) if k == "confidence" else (0, 8),
                    ha="center", fontsize=7.5, color=MUTED)
for key, text, dx, dy in (("retain", "retain all", 8, 6), ("always retrieve", "retrieve all", -6, 12), ("combined @50%", "primary budget", 10, -16)):
    ax.annotate(text, (tok(key), CC[key]["em"] * 100), textcoords="offset points", xytext=(dx, dy),
                fontsize=8, color=INK, ha="left" if dx > 0 else "right")
ax.set_xlabel("Estimated tokens per question (prompt + generated)")
ax.set_ylabel("Exact match (%)")
ax.set_title("Held-out accuracy against estimated inference cost (n = 200)", color=INK, loc="left")
ax.set_xlim(300, 2100); ax.set_ylim(42, 60)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(out / "accuracy_cost.png", dpi=200); plt.close(fig)
