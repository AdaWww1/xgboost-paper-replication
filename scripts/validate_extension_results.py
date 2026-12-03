
import csv
import re
import math
from pathlib import Path

models = {
    "xgboost": ("higgs_xgb", "XGBoost", "xgb"),
    "sklearn_gbdt": ("higgs_sklearn_gbdt", "sklearn_GBDT", "sklearn_gbdt"),
    "sklearn_histgb": ("higgs_sklearn_histgb", "sklearn_HistGB", "sklearn_histgb")
}

depths = [4, 6, 10]
seeds = [42, 123, 2026]

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def require(condition, message):
    if not condition:
        raise ValueError(message)

passed = 0
failed = []

for folder, (prefix, method, roc_name) in models.items():

    summary = read_csv(
        Path("results") / folder /
        f"{prefix}_extended_summary.csv"
    )

    expected = {(d, s) for d in depths for s in seeds}
    actual = {
        (int(r["max_depth"]), int(r["seed"]))
        for r in summary
    }

    summary_ok = len(summary) == 9 and actual == expected

    for depth in depths:
        for seed in seeds:

            label = f"{folder} | depth={depth} | seed={seed}"

            try:
                require(summary_ok, "Invalid summary coverage")

                result_dir = Path("results") / folder / f"max_depth_{depth}"
                log_dir = Path("logs") / folder / f"max_depth_{depth}"

                stem = f"{prefix}_depth{depth}_seed{seed}"

                rows = read_csv(result_dir / f"{stem}.csv")
                require(len(rows) == 1, "Expected one result row")

                row = rows[0]
                auc = float(row["test_auc"])
                timing = float(row["time_per_tree_sec"])

                require(row["method"] == method, "Method mismatch")
                require(int(row["seed"]) == seed, "Seed mismatch")
                require(int(row["max_depth"]) == depth, "Depth mismatch")
                require(int(row["num_rounds"]) == 500, "Round count mismatch")
                require(math.isfinite(auc) and 0 <= auc <= 1, "Invalid AUC")
                require(math.isfinite(timing) and timing > 0, "Invalid timing")

                log = (log_dir / f"{stem}.log").read_text(encoding="utf-8")

                log_auc = float(
                    re.findall(r"Test AUC:\s*([\d.]+)", log)[-1]
                )

                log_time = float(
                    re.findall(r"Average time per tree:\s*([\d.]+)s", log)[-1]
                )

                require(abs(auc - log_auc) <= 0.00005001, "Log AUC mismatch")
                require(abs(timing - log_time) <= 0.00005001, "Log timing mismatch")

                matched = [
                    r for r in summary
                    if int(r["max_depth"]) == depth
                    and int(r["seed"]) == seed
                ]

                require(len(matched) == 1, "Summary row mismatch")

                sr = matched[0]

                require(sr["method"] == method, "Summary method mismatch")
                require(int(sr["num_rounds"]) == 500, "Summary round mismatch")
                require(
                    math.isclose(float(sr["test_auc"]), auc,
                                 rel_tol=1e-12, abs_tol=1e-12),
                    "Summary AUC mismatch"
                )
                require(
                    math.isclose(float(sr["time_per_tree_sec"]), timing,
                                 rel_tol=1e-12, abs_tol=1e-12),
                    "Summary timing mismatch"
                )

                roc = result_dir / f"roc_curve_{roc_name}_depth{depth}_seed{seed}.png"

                require(
                    roc.is_file() and roc.stat().st_size > 0,
                    "Missing or empty ROC image"
                )

                if folder != "sklearn_histgb":

                    curve_prefix = (
                        "higgs_xgb" if folder == "xgboost"
                        else "higgs_sklearn"
                    )

                    curve = read_csv(
                        result_dir /
                        f"{curve_prefix}_depth{depth}_seed{seed}_curve.csv"
                    )

                    require(len(curve) == 500, "Curve length mismatch")

                    records = re.findall(
                        r"\[(\d+)\]\s+train-auc:([\d.]+)\s+valid-auc:([\d.]+)",
                        log
                    )

                    require(len(records) == 500, "Log curve length mismatch")

                    for i, (cr, lr) in enumerate(zip(curve, records)):

                        require(int(cr["iteration"]) == i + 1, "Curve iteration mismatch")
                        require(int(lr[0]) == i, "Log iteration mismatch")

                        for key, value in [
                            ("train_auc", lr[1]),
                            ("valid_auc", lr[2])
                        ]:
                            val = float(cr[key])

                            require(
                                math.isfinite(val) and 0 <= val <= 1,
                                "Invalid curve AUC"
                            )

                            require(
                                abs(val - float(value)) <= 0.000000501,
                                "Curve/log AUC mismatch"
                            )

                passed += 1
                print(f"PASS | {label}")

            except Exception as e:
                failed.append((label, str(e)))
                print(f"FAIL | {label} | {e}")

print("\n" + "=" * 60)
print(f"Validation result: {passed}/27 PASS")
print(f"Failed: {len(failed)}")

for label, reason in failed:
    print(f"{label}: {reason}")

print("=" * 60)