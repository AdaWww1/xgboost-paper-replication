
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUMMARY_DIR = RESULTS / "summary"

SEEDS = {42, 123, 2026}
DEPTHS = {4, 6, 8, 10}

MODELS = [
    {
        "method": "XGBoost",
        "folder": "xgboost",
        "prefix": "higgs_xgb",
    },
    {
        "method": "sklearn_GBDT",
        "folder": "sklearn_gbdt",
        "prefix": "higgs_sklearn_gbdt",
    },
    {
        "method": "sklearn_HistGB",
        "folder": "sklearn_histgb",
        "prefix": "higgs_sklearn_histgb",
    },
]

all_results = []
matched = 0

def check_close(a, b):
    return math.isclose(
        float(a), float(b),
        rel_tol=1e-7,
        abs_tol=1e-9
    )

for model in MODELS:
    folder = RESULTS / model["folder"]
    prefix = model["prefix"]
    method = model["method"]

    main_path = folder / f"{prefix}_seeds_summary.csv"
    ext_path = folder / f"{prefix}_extended_summary.csv"

    main = pd.read_csv(main_path)
    main["max_depth"] = 8

    extension = pd.read_csv(ext_path)

    data = pd.concat(
        [main, extension],
        ignore_index=True
    )

    assert len(data) == 12
    assert set(data["method"]) == {method}
    assert set(data["max_depth"].astype(int)) == DEPTHS
    assert set(data["seed"].astype(int)) == SEEDS
    assert (data["num_rounds"] == 500).all()

    assert not data.duplicated(
        ["method", "max_depth", "seed"]
    ).any()

    for _, row in data.iterrows():
        depth = int(row["max_depth"])
        seed = int(row["seed"])

        if depth == 8:
            path = folder / f"{prefix}_seed{seed}.csv"
        else:
            path = (
                folder
                / f"max_depth_{depth}"
                / f"{prefix}_depth{depth}_seed{seed}.csv"
            )

        assert path.exists(), f"Missing file: {path}"

        raw = pd.read_csv(path)

        assert len(raw) == 1, path

        raw_row = raw.iloc[0]

        assert raw_row["method"] == method, path
        assert int(raw_row["seed"]) == seed, path
        assert int(raw_row["num_rounds"]) == 500, path

        if "max_depth" in raw_row.index:
            assert int(raw_row["max_depth"]) == depth, path

        assert check_close(
            raw_row["test_auc"], row["test_auc"]
        ), path

        assert check_close(
            raw_row["time_per_tree_sec"],
            row["time_per_tree_sec"]
        ), path

        assert math.isfinite(float(row["test_auc"]))
        assert 0 <= float(row["test_auc"]) <= 1
        assert math.isfinite(float(row["time_per_tree_sec"]))
        assert float(row["time_per_tree_sec"]) > 0

        matched += 1

    all_results.append(data)

assert matched == 36

all_results = pd.concat(
    all_results,
    ignore_index=True
)

assert len(all_results) == 36

# Save per-seed results
seed_output = all_results[
    [
        "method",
        "max_depth",
        "seed",
        "test_auc",
        "time_per_tree_sec",
        "num_rounds",
    ]
].sort_values(
    ["method", "max_depth", "seed"]
)

# Calculate mean and sample standard deviation
summary = (
    seed_output
    .groupby(["method", "max_depth"])
    .agg(
        runs=("seed", "count"),
        mean_test_auc=("test_auc", "mean"),
        std_test_auc=("test_auc", "std"),
        mean_time_per_tree_sec=("time_per_tree_sec", "mean"),
        std_time_per_tree_sec=("time_per_tree_sec", "std"),
    )
    .reset_index()
)

main_summary = summary[
    summary["max_depth"] == 8
].copy()

SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

seed_output.to_csv(
    SUMMARY_DIR / "final_seed_level_results.csv",
    index=False
)

main_summary.to_csv(
    SUMMARY_DIR / "final_model_comparison.csv",
    index=False
)

summary.to_csv(
    SUMMARY_DIR / "final_depth_summary.csv",
    index=False
)

print("Input validation: 36/36 records matched")
print("Main comparison:", len(main_summary), "model groups")
print("Depth analysis:", len(summary), "model-depth groups")

print("\n=== Main Model Comparison ===")
print(main_summary.round(6).to_string(index=False))

print("\n=== Maximum-Depth Analysis ===")
print(summary.round(6).to_string(index=False))

print("\nAnalysis completed successfully.")
print("No model retraining was performed.")
