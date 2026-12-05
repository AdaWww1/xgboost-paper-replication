
import csv
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


# ==========================================
# 1. Project paths and experiment settings
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

XGB_FILE = (
    PROJECT_ROOT
    / "results"
    / "xgboost"
    / "higgs_xgb_seeds_summary.csv"
)

HISTGB_FILE = (
    PROJECT_ROOT
    / "results"
    / "sklearn_histgb"
    / "higgs_sklearn_histgb_seeds_summary.csv"
)

SUMMARY_DIR = PROJECT_ROOT / "results" / "summary"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"

EXPECTED_SEEDS = [42, 123, 2026]
EXPECTED_ROUNDS = 500

PAPER_XGB_AUC = 0.8304
PAPER_SKLEARN_AUC = 0.8302

PAPER_XGB_TIME = 0.6841
PAPER_SKLEARN_TIME = 28.51


# ==========================================
# 2. Load and validate experiment records
# ==========================================

def load_results(file_path, expected_method):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing input file: {file_path}"
        )

    required = [
        "method",
        "time_per_tree_sec",
        "test_auc",
        "seed",
        "num_rounds"
    ]

    results = []

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("CSV header is missing.")

        missing = [
            col for col in required
            if col not in reader.fieldnames
        ]

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        for row in reader:

            method = row["method"].strip()
            seed = int(row["seed"])
            rounds = int(row["num_rounds"])

            auc = float(row["test_auc"])
            time_per_tree = float(
                row["time_per_tree_sec"]
            )

            if method != expected_method:
                raise ValueError(
                    f"Unexpected model: {method}"
                )

            if rounds != EXPECTED_ROUNDS:
                raise ValueError(
                    f"Unexpected rounds for seed {seed}"
                )

            if not math.isfinite(auc) or not 0 <= auc <= 1:
                raise ValueError(
                    f"Invalid AUC for seed {seed}"
                )

            if (
                not math.isfinite(time_per_tree)
                or time_per_tree <= 0
            ):
                raise ValueError(
                    f"Invalid training time for seed {seed}"
                )

            results.append({
                "method": method,
                "seed": seed,
                "auc": auc,
                "time_per_tree": time_per_tree
            })

    seeds = [item["seed"] for item in results]

    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate random seeds found.")

    if sorted(seeds) != EXPECTED_SEEDS:
        raise ValueError(
            f"Expected seeds {EXPECTED_SEEDS}, got {sorted(seeds)}"
        )

    return sorted(
        results,
        key=lambda item: item["seed"]
    )


# ==========================================
# 3. Calculate mean and sample standard deviation
# ==========================================

def calculate_summary(results):

    auc_values = [
        item["auc"] for item in results
    ]

    time_values = [
        item["time_per_tree"] for item in results
    ]

    return {
        "model": results[0]["method"],
        "runs": len(results),
        "seeds": ";".join(
            str(item["seed"]) for item in results
        ),
        "mean_test_auc": statistics.mean(auc_values),
        "std_test_auc": statistics.stdev(auc_values),
        "mean_time_per_tree_sec": statistics.mean(time_values),
        "std_time_per_tree_sec": statistics.stdev(time_values)
    }


# ==========================================
# 4. Save statistical comparison
# ==========================================

def save_csv(file_path, fieldnames, rows):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        file_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {file_path}")


def save_summary(xgb_summary, histgb_summary):

    rows = [xgb_summary, histgb_summary]

    columns = [
        "model",
        "runs",
        "seeds",
        "mean_test_auc",
        "std_test_auc",
        "mean_time_per_tree_sec",
        "std_time_per_tree_sec"
    ]

    save_csv(
        SUMMARY_DIR / "model_comparison_summary.csv",
        columns,
        rows
    )


# ==========================================
# 5. Compare individual random seeds
# ==========================================

def compare_seeds(xgb_results, histgb_results):

    rows = []

    for xgb_row, histgb_row in zip(
        xgb_results,
        histgb_results
    ):

        if xgb_row["seed"] != histgb_row["seed"]:
            raise ValueError("Seed mismatch.")

        rows.append({
            "seed": xgb_row["seed"],
            "xgb_test_auc": xgb_row["auc"],
            "histgb_test_auc": histgb_row["auc"],
            "histgb_minus_xgb_auc": (
                histgb_row["auc"] - xgb_row["auc"]
            ),
            "xgb_time_per_tree_sec": (
                xgb_row["time_per_tree"]
            ),
            "histgb_time_per_tree_sec": (
                histgb_row["time_per_tree"]
            )
        })

    columns = [
        "seed",
        "xgb_test_auc",
        "histgb_test_auc",
        "histgb_minus_xgb_auc",
        "xgb_time_per_tree_sec",
        "histgb_time_per_tree_sec"
    ]

    save_csv(
        SUMMARY_DIR / "seed_level_model_comparison.csv",
        columns,
        rows
    )


# ==========================================
# 6. Paper vs. Ours comparison
# ==========================================

def paper_comparison(xgb_summary, histgb_summary):

    rows = []

    references = [
        (
            "XGBoost",
            "Test AUC",
            PAPER_XGB_AUC,
            xgb_summary["mean_test_auc"],
            "Numerical reference; dataset and setup differ."
        ),
        (
            "sklearn HistGB",
            "Test AUC",
            PAPER_SKLEARN_AUC,
            histgb_summary["mean_test_auc"],
            "Not the same algorithm as the paper's sklearn baseline."
        )
    ]

    for model, metric, paper, ours, note in references:

        difference = ours - paper

        rows.append({
            "model": model,
            "metric": metric,
            "paper_value": paper,
            "our_mean": ours,
            "absolute_difference": abs(difference),
            "relative_difference_percent": (
                difference / paper * 100
            ),
            "interpretation": note
        })

    # Training-time references are recorded,
    # but differences are intentionally not calculated.
    rows.extend([
        {
            "model": "XGBoost",
            "metric": "Time per Tree (s)",
            "paper_value": PAPER_XGB_TIME,
            "our_mean": xgb_summary["mean_time_per_tree_sec"],
            "absolute_difference": "",
            "relative_difference_percent": "",
            "interpretation": (
                "Not directly comparable: hardware and timing scope differ."
            )
        },
        {
            "model": "sklearn HistGB",
            "metric": "Time per Tree (s)",
            "paper_value": PAPER_SKLEARN_TIME,
            "our_mean": histgb_summary["mean_time_per_tree_sec"],
            "absolute_difference": "",
            "relative_difference_percent": "",
            "interpretation": (
                "Not directly comparable: different baseline algorithm, "
                "hardware and timing scope."
            )
        }
    ])

    columns = [
        "model",
        "metric",
        "paper_value",
        "our_mean",
        "absolute_difference",
        "relative_difference_percent",
        "interpretation"
    ]

    save_csv(
        SUMMARY_DIR / "paper_reference_comparison.csv",
        columns,
        rows
    )


# ==========================================
# 7. Visualize model performance
# ==========================================


def plot_auc(xgb_summary, histgb_summary):

    models = ["XGBoost", "sklearn HistGB"]

    means = [
        xgb_summary["mean_test_auc"],
        histgb_summary["mean_test_auc"]
    ]

    stds = [
        xgb_summary["std_test_auc"],
        histgb_summary["std_test_auc"]
    ]

    x_positions = range(len(models))

    fig, ax = plt.subplots(figsize=(8, 5))

    # Point plot with sample standard deviation error bars
    ax.errorbar(
        x_positions,
        means,
        yerr=stds,
        fmt="o",
        markersize=8,
        capsize=7,
        elinewidth=1.5,
        markeredgewidth=1.2,
        linestyle="none"
    )

    # Add numerical labels above error bars
    for x, mean, std in zip(x_positions, means, stds):
        ax.annotate(
            f"{mean:.6f}",
            xy=(x, mean + std),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(models)

    ax.set_ylabel("Mean Test AUC")
    ax.set_title(
        "Test AUC Comparison Across Three Random Seeds"
    )

    # Automatically determine a suitable zoomed y-axis
    lower = min(m - s for m, s in zip(means, stds))
    upper = max(m + s for m, s in zip(means, stds))

    padding = max((upper - lower) * 0.35, 0.0003)

    ax.set_ylim(lower - padding, upper + padding)

    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax.text(
        0.5,
        -0.16,
        "Error bars represent sample standard deviation (n=3). "
        "Y-axis is zoomed.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8
    )

    fig.subplots_adjust(bottom=0.22)
    fig.tight_layout()

    output = FIGURE_DIR / "model_auc_comparison.png"

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output}")


# ==========================================
# 8. Visualize training time
# ==========================================


def plot_training_time(xgb_summary, histgb_summary):

    models = ["XGBoost", "sklearn HistGB"]

    means = [
        xgb_summary["mean_time_per_tree_sec"],
        histgb_summary["mean_time_per_tree_sec"]
    ]

    stds = [
        xgb_summary["std_time_per_tree_sec"],
        histgb_summary["std_time_per_tree_sec"]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        models,
        means,
        yerr=stds,
        capsize=7,
        width=0.5
    )

    # Add numerical labels above error bars
    for bar, mean, std in zip(bars, means, stds):

        ax.annotate(
            f"{mean:.6f} s",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                mean + std
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax.set_ylabel("Time per Tree (seconds)")

    ax.set_title(
        "Recorded Training Time per Tree\n"
        "(Different Timing Protocols)"
    )

    # Leave enough space for error bars and labels
    ax.set_ylim(
        0,
        max(m + s for m, s in zip(means, stds)) * 1.18
    )

    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax.text(
        0.5,
        -0.17,
        "XGBoost includes per-round train/validation evaluation;\n"
        "HistGB measures fit() only. Not a fair speed comparison.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8
    )

    fig.subplots_adjust(bottom=0.25)
    fig.tight_layout()

    output = FIGURE_DIR / "model_time_comparison.png"

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output}")


# ==========================================
# 9. Main program
# ==========================================

def main():

    print("=" * 55)
    print("XGBoost vs. sklearn HistGB Analysis")
    print("=" * 55)

    xgb_results = load_results(
        XGB_FILE,
        "XGBoost"
    )

    histgb_results = load_results(
        HISTGB_FILE,
        "sklearn_HistGB"
    )

    print("\nInput validation passed.")
    print("Both models contain three valid experiment records.")

    xgb_summary = calculate_summary(xgb_results)
    histgb_summary = calculate_summary(histgb_results)

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    save_summary(xgb_summary, histgb_summary)

    compare_seeds(xgb_results, histgb_results)

    paper_comparison(xgb_summary, histgb_summary)

    plot_auc(xgb_summary, histgb_summary)

    plot_training_time(xgb_summary, histgb_summary)

    print("\nStatistical Summary")
    print("-" * 55)

    for summary in [xgb_summary, histgb_summary]:

        print(f"\nModel: {summary['model']}")

        print(
            f"Test AUC: "
            f"{summary['mean_test_auc']:.6f} "
            f"+/- {summary['std_test_auc']:.6f}"
        )

        print(
            f"Time per Tree: "
            f"{summary['mean_time_per_tree_sec']:.6f} "
            f"+/- {summary['std_time_per_tree_sec']:.6f} s"
        )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
