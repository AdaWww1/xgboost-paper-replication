
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary"
FIGURES = ROOT / "results" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    SUMMARY / "final_depth_summary.csv"
)

models = [
    "XGBoost",
    "sklearn_GBDT",
    "sklearn_HistGB",
]

depths = [4, 6, 8, 10]

# Figure 1: Test AUC
fig, ax = plt.subplots(figsize=(10, 5.8))

for model in models:
    data = (
        df[df["method"] == model]
        .sort_values("max_depth")
    )

    assert data["max_depth"].tolist() == depths

    ax.errorbar(
        data["max_depth"],
        data["mean_test_auc"],
        yerr=data["std_test_auc"],
        marker="o",
        linewidth=2,
        capsize=4,
        label=model,
    )

ax.set_title("Effect of Maximum Tree Depth on Test AUC")
ax.set_xlabel("Maximum Tree Depth")
ax.set_ylabel("Mean Test AUC")
ax.set_xticks(depths)

# Truncated axis, retained for visual comparison
ax.set_ylim(0.812, 0.835)

ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper left")

fig.text(
    0.5, 0.01,
    "Error bars represent sample standard deviation (n=3). "
    "Y-axis is truncated.",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

auc_path = FIGURES / "final_depth_auc_comparison.png"
fig.savefig(auc_path, dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 2: Recorded training time
fig, ax = plt.subplots(figsize=(10, 5.8))

for model in models:
    data = (
        df[df["method"] == model]
        .sort_values("max_depth")
    )

    ax.errorbar(
        data["max_depth"],
        data["mean_time_per_tree_sec"],
        yerr=data["std_time_per_tree_sec"],
        marker="o",
        linewidth=2,
        capsize=4,
        label=model,
    )

ax.set_title(
    "Effect of Maximum Tree Depth on Recorded Training Time"
)
ax.set_xlabel("Maximum Tree Depth")
ax.set_ylabel("Recorded Time per Tree (seconds, log scale)")
ax.set_xticks(depths)
ax.set_yscale("log")

ax.grid(axis="y", alpha=0.3)
ax.legend(loc="lower right")

fig.text(
    0.5, 0.01,
    "Error bars represent sample standard deviation (n=3). "
    "Timing scopes differ across implementations.",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

time_path = FIGURES / "final_depth_time_comparison.png"
fig.savefig(time_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("Visualization completed successfully.")
print("Saved:", auc_path)
print("Saved:", time_path)
