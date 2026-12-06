
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "results" / "summary" / "final_seed_level_results.csv"
OUTPUT = ROOT / "results" / "summary"

SEEDS = [42, 123, 2026]

MODELS = [
    "XGBoost",
    "sklearn_GBDT",
    "sklearn_HistGB",
]

COMPARISONS = [
    ("XGBoost", "sklearn_GBDT"),
    ("XGBoost", "sklearn_HistGB"),
    ("sklearn_HistGB", "sklearn_GBDT"),
]


def main():
    df = pd.read_csv(INPUT)

    required = {
        "method",
        "max_depth",
        "seed",
        "test_auc",
    }

    assert required.issubset(df.columns), (
        "Missing required columns"
    )

    # Keep the main experiment: max_depth = 8
    df = df[df["max_depth"] == 8].copy()

    assert len(df) == 9, "Expected 9 main experiment records"

    assert set(df["method"]) == set(MODELS)
    assert set(df["seed"]) == set(SEEDS)

    assert not df.duplicated(
        ["method", "seed"]
    ).any()

    # Convert records into a seed-by-model table
    auc_table = df.pivot(
        index="seed",
        columns="method",
        values="test_auc",
    ).reindex(SEEDS)

    assert not auc_table.isna().any().any()

    detail_rows = []
    summary_rows = []

    print("PAIRED-SEED AUC COMPARISON")
    print("=" * 65)

    for model_a, model_b in COMPARISONS:

        differences = (
            auc_table[model_a] - auc_table[model_b]
        )

        print(f"\n{model_a} vs. {model_b}")

        for seed in SEEDS:
            delta = differences.loc[seed]

            print(
                f"Seed {seed}: "
                f"{delta:+.9f}"
            )

            detail_rows.append({
                "seed": seed,
                "model_a": model_a,
                "model_b": model_b,
                "auc_model_a": auc_table.loc[seed, model_a],
                "auc_model_b": auc_table.loc[seed, model_b],
                "delta_auc": delta,
            })

        summary_rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "n_seeds": len(SEEDS),
            "mean_delta_auc": differences.mean(),
            "std_delta_auc": differences.std(ddof=1),
            "model_a_wins": int((differences > 0).sum()),
            "model_b_wins": int((differences < 0).sum()),
            "ties": int((differences == 0).sum()),
        })

        print(f"Mean difference: {differences.mean():+.9f}")
        print(f"Sample SD: {differences.std(ddof=1):.9f}")

    # Save detailed paired comparisons
    detail = pd.DataFrame(detail_rows)

    detail.to_csv(
        OUTPUT / "paired_seed_auc_differences.csv",
        index=False,
    )

    # Save aggregated comparison statistics
    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT / "paired_seed_auc_summary.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("SUMMARY")
    print(summary.round(6).to_string(index=False))

    print("\nAnalysis completed successfully.")
    print("No model retraining was performed.")


if __name__ == "__main__":
    main()
