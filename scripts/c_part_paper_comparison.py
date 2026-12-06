import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUMMARY_DIR = RESULTS / "summary"
FIGURES_DIR = RESULTS / "figures"

MODELS = [
    {
        "name": "XGBoost",
        "file": "xgboost/higgs_xgb_seeds_summary.csv",
        "paper_auc": 0.8304,
        "paper_time": 0.6841,
        "auc_note": "Numerical reference only; experimental settings differ.",
        "time_note": "Not directly comparable; timing scope and hardware differ."
    },
    {
        "name": "sklearn_GBDT",
        "file": "sklearn_gbdt/higgs_sklearn_gbdt_seeds_summary.csv",
        "paper_auc": 0.8302,
        "paper_time": 28.51,
        "auc_note": "Historical sklearn implementation equivalence is unverified.",
        "time_note": "Not directly comparable; timing scope and implementation differ."
    },
    {
        "name": "sklearn_HistGB",
        "file": "sklearn_histgb/higgs_sklearn_histgb_seeds_summary.csv",
        "paper_auc": None,
        "paper_time": None,
        "auc_note": "Supplementary modern histogram-based baseline; no direct paper counterpart.",
        "time_note": "Supplementary baseline; no direct paper counterpart."
    }
]


def read_and_summarize(config):

    path = RESULTS / config["file"]

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 3, f"Expected 3 records: {path}"

    seeds = {int(row["seed"]) for row in rows}
    assert seeds == {42, 123, 2026}, f"Seed mismatch: {path}"

    assert all(row["method"] == config["name"] for row in rows)
    assert all(int(row["num_rounds"]) == 500 for row in rows)

    auc = [float(row["test_auc"]) for row in rows]
    timing = [float(row["time_per_tree_sec"]) for row in rows]

    return {
        "name": config["name"],
        "auc_mean": statistics.mean(auc),
        "auc_sd": statistics.stdev(auc),
        "time_mean": statistics.mean(timing),
        "time_sd": statistics.stdev(timing),
        "source": config["file"]
    }


def save_paper_comparison(summaries):

    output = SUMMARY_DIR / "c_paper_reference_comparison.csv"

    columns = [
        "model",
        "metric",
        "paper_reference",
        "our_mean",
        "our_sample_sd",
        "signed_difference",
        "absolute_difference",
        "relative_difference_percent",
        "comparability_note"
    ]

    with output.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

        for config, result in zip(MODELS, summaries):

            metrics = [
                (
                    "Test AUC",
                    "auc_mean",
                    "auc_sd",
                    config["paper_auc"],
                    config["auc_note"]
                ),
                (
                    "Time per tree (s)",
                    "time_mean",
                    "time_sd",
                    config["paper_time"],
                    config["time_note"]
                )
            ]

            for metric, mean_key, sd_key, paper, note in metrics:

                mean = result[mean_key]
                sd = result[sd_key]

                if paper is None:
                    signed = ""
                    absolute = ""
                    relative = ""
                    paper_value = ""
                else:
                    signed = mean - paper
                    absolute = abs(signed)
                    relative = signed / paper * 100
                    paper_value = paper

                writer.writerow({
                    "model": result["name"],
                    "metric": metric,
                    "paper_reference": paper_value,
                    "our_mean": round(mean, 6),
                    "our_sample_sd": round(sd, 6),
                    "signed_difference": (
                        round(signed, 6) if signed != "" else ""
                    ),
                    "absolute_difference": (
                        round(absolute, 6) if absolute != "" else ""
                    ),
                    "relative_difference_percent": (
                        round(relative, 4) if relative != "" else ""
                    ),
                    "comparability_note": note
                })

    print("Saved:", output)


def plot_auc(summaries):

    names = [x["name"].replace("sklearn_", "sklearn ") for x in summaries]
    means = [x["auc_mean"] for x in summaries]
    errors = [x["auc_sd"] for x in summaries]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.errorbar(
        names,
        means,
        yerr=errors,
        fmt="o",
        capsize=6,
        markersize=8,
        linewidth=2
    )

    ax.set_title("Three-Model Test AUC Comparison (max_depth=8)")
    ax.set_ylabel("Mean Test AUC")
    ax.set_ylim(0.825, 0.835)
    ax.grid(axis="y", alpha=0.3)

    fig.text(
        0.5, 0.01,
        "Error bars represent sample standard deviation (n=3). "
        "The vertical axis is truncated.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    path = FIGURES_DIR / "c_three_model_auc_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)


def plot_training_time(summaries):

    names = [x["name"].replace("sklearn_", "sklearn ") for x in summaries]
    means = [x["time_mean"] for x in summaries]
    errors = [x["time_sd"] for x in summaries]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.errorbar(
        names,
        means,
        yerr=errors,
        fmt="o",
        capsize=6,
        markersize=8,
        linewidth=2
    )

    ax.set_title("Three-Model Recorded Training Time Comparison")
    ax.set_ylabel("Mean Time per Tree (seconds, log scale)")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)

    fig.text(
        0.5, 0.01,
        "Error bars represent sample standard deviation (n=3). "
        "Timing scopes differ across implementations.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

    path = FIGURES_DIR / "c_three_model_time_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)


def main():

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summaries = [
        read_and_summarize(config)
        for config in MODELS
    ]

    print("Three-model statistical comparison")
    print("=" * 65)

    for result in summaries:
        print(
            f"{result['name']}: "
            f"AUC={result['auc_mean']:.6f} "
            f"+/- {result['auc_sd']:.6f}; "
            f"Time/tree={result['time_mean']:.6f} "
            f"+/- {result['time_sd']:.6f}"
        )

    save_paper_comparison(summaries)
    plot_auc(summaries)
    plot_training_time(summaries)

    print("\nAnalysis completed.")
    print("No model retraining was performed.")


if __name__ == "__main__":
    main()
