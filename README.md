# XGBoost Paper Replication

Replication study of "XGBoost: A Scalable Tree Boosting System" for the MIAE01 course project.

## 1. Project Overview

This project aims to reproduce selected experiments from the original XGBoost paper.

The main focus is the classification experiment in the original paper. We plan to compare XGBoost with a scikit-learn baseline and analyze their classification performance and training efficiency.

## 2. Original Paper

**Title:** XGBoost: A Scalable Tree Boosting System

**Authors:** Tianqi Chen and Carlos Guestrin

**Conference:** KDD 2016

**Paper:** https://arxiv.org/abs/1603.02754

## 3. Starting Code

The project uses existing machine learning libraries through their Python APIs and develops its own scripts for dataset preparation, model training, result validation and statistical analysis.

| Software | Installed Version | Upstream Release | Corresponding Source Commit |
|---|---|---|---|
| XGBoost | 2.0.3 | [v2.0.3](https://github.com/dmlc/xgboost/tree/v2.0.3) | [82d846b](https://github.com/dmlc/xgboost/commit/82d846bbeb83c652a0b1dff0e3519e67569c4a3d) |
| scikit-learn | 1.9.1 | [1.9.1](https://github.com/scikit-learn/scikit-learn/tree/1.9.1) | [866c0f5](https://github.com/scikit-learn/scikit-learn/commit/866c0f51e7560ef0303cbcc5f159df5382ea9e3f) |

### Third-Party Licenses

- XGBoost: [Apache-2.0 License](licenses/XGBoost-LICENSE.txt)
- scikit-learn: [BSD-3-Clause License](licenses/scikit-learn-LICENSE.txt)

The source commits above identify the upstream releases corresponding to the verified installed package versions. They do not imply that the team directly checked out or modified those upstream source revisions.

The project-specific script inventory and implementation provenance are documented in [Code Provenance](docs/code_provenance.md).

The installed package versions were independently verified in an isolated Google Colab environment on December 5, 2026.

## 4. Reproduction Scope

The project focuses on the classification
experiment in Section 6.3 and Table 3 of
the original XGBoost paper.

### Main Reproduction

- Dataset: Higgs-1M
- Task: Binary classification
- Models: XGBoost and scikit-learn
- Number of trees: 500
- Maximum tree depth: 8
- Learning rate: 0.1
- Main metric: Test AUC
- Efficiency metric: Time per Tree

We aim to investigate whether XGBoost can
achieve comparable classification accuracy
while offering higher training efficiency.

### Statistical Evaluation

We plan to use three random seeds:
42, 123 and 2026.

Results will be reported using the mean
and standard deviation across repeated runs.

### Extension

An additional experiment will investigate
the effect of maximum tree depth on
classification performance and training time.

For the detailed experimental protocol, see
[Replication Plan](docs/replication_plan.md).

## 5. Repository Structure

```text
xgboost-paper-replication/
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   ├── paper_notes.md
│   ├── replication_plan.md
│   ├── results_analysis_plan.md
│   └── preliminary_results_analysis.md
├── logs/
│   ├── xgboost/
│   │   ├── higgs_xgb_seed42.log
│   │   ├── higgs_xgb_seed123.log
│   │   └── higgs_xgb_seed2026.log
│   ├── sklearn_histgb/
│   │   ├── higgs_sklearn_histgb_seed42.log
│   │   ├── higgs_sklearn_histgb_seed123.log
│   │   └── higgs_sklearn_histgb_seed2026.log
│   └── sklearn_gbdt/
│       ├── higgs_sklearn_gbdt_seed42.log
│       ├── higgs_sklearn_gbdt_seed123.log
│       └── higgs_sklearn_gbdt_seed2026.log
├── results/
│   ├── xgboost/
│   │   ├── higgs_xgb_seed*.csv
│   │   ├── higgs_xgb_seed*_curve.csv
│   │   ├── higgs_xgb_seeds_summary.csv
│   │   └── roc_curve_xgb_seed*.png
│   ├── sklearn_histgb/
│   │   ├── higgs_sklearn_histgb_seed*.csv
│   │   ├── higgs_sklearn_histgb_seeds_summary.csv
│   │   └── roc_curve_sklearn_histgb_seed*.png
│   ├── sklearn_gbdt/
│   │   ├── higgs_sklearn_gbdt_seed*.csv
│   │   ├── higgs_sklearn_seed*_curve.csv
│   │   ├── higgs_sklearn_gbdt_seeds_summary.csv
│   │   └── roc_curve_sklearn_gbdt_seed*.png
│   ├── raw/
│   │   ├── experiment_results_template.csv
│   │   └── xgb_preliminary_seed_results.csv
│   ├── summary/
│   │   └── model_summary.csv
│   └── figures/
│       ├── test_auc_by_seed.png
│       └── training_time_per_tree_by_seed.png
└── scripts/
    ├── download_higgs.py
    ├── train_higgs.py
    ├── train_sklearn.py
    ├── train_sklearn_histgb.py
    ├── validate_results.py
    ├── sync_analysis_data.py
    ├── analyze_results.py
    └── plot_results.py
```

### Directory Description

- `docs/`: Original paper analysis, experimental design and results analysis.
- `scripts/`: Dataset preparation, model training, result validation and statistical analysis.
- `logs/`: Training logs organized by model.
- `results/xgboost/`: XGBoost experiment results, AUC curves and ROC visualizations.
- `results/sklearn_histgb/`: HistGradientBoosting experiment results and visualizations.
- `results/sklearn_gbdt/`: GradientBoosting experiment results, AUC curves and visualizations.
- `results/raw/`: Raw analysis input records.
- `results/summary/`: Aggregated statistical results.
- `results/figures/`: Statistical analysis figures.

The `data/` directory is generated locally and excluded from GitHub.

Experimental results and training logs are committed for reproducibility and analysis.

## 6. Environment and Reproducibility

The project uses Python and existing
machine learning libraries.

Main dependencies include:

- XGBoost
- scikit-learn
- pandas
- NumPy
- matplotlib

### Dataset Preparation

The dataset is obtained from the
UCI HIGGS dataset repository.

The existing download script can be invoked
from the project root directory:

```bash
python scripts/download_higgs.py
```

The script is designed to extract
1,000,000 samples and save them to:

`data/HIGGS_1M.csv`

The current extraction method selects the
first 1,000,000 rows of the original HIGGS dataset.
Exact equivalence to the 1M subset used in the
original paper cannot be confirmed.
See the replication plan for this limitation.

The downloaded dataset should not be
committed to GitHub because of its size.

### Training Environment

The XGBoost training implementation uses
all 28 input features and supports a
multi-seed experiment loop.

The current XGBoost configuration includes:

- Training/validation/test split: 70/15/15
- Number of boosting rounds: 500
- Maximum tree depth: 8
- Learning rate: 0.1
- Random seeds: 42, 123, 2026
- Evaluation metric: AUC
- CPU threads: Not explicitly configured
- Tree method: Not explicitly configured

Two scikit-learn baseline implementations are included:

- `scripts/train_sklearn_histgb.py` uses HistGradientBoostingClassifier with 500 iterations, maximum depth 8, learning rate 0.1, max_leaf_nodes 255 and early_stopping disabled.
- `scripts/train_sklearn.py` uses GradientBoostingClassifier with 500 estimators, maximum depth 8 and learning rate 0.1.

Both implementations use the three random seeds (42, 123 and 2026) and a 70/15/15 train/validation/test split.

Three-seed result CSV files and training logs for both baselines have been committed.

Basic file checks across XGBoost, HistGB and GBDT reported 9/9 PASS. These checks do not establish independent experimental reruns or controlled timing equivalence.

HistGradientBoostingClassifier is a modern histogram-based implementation and is not an exact reproduction of the original paper's scikit-learn benchmark.

The GradientBoostingClassifier baseline is a separate conventional scikit-learn implementation. Its equivalence to the original paper's benchmark has not yet been established.

The XGBoost tree method and CPU thread configuration are not explicitly pinned in the current training script.

### Local Development and Experimental Environment

The original experiments were developed and executed in the following local environment:

| Component | Configuration |
|---|---|
| Operating System | Windows |
| CPU | AMD Ryzen 7 6800HS Creator Edition |
| Memory | 16 GB RAM |
| GPU | No discrete GPU; CPU-based execution |
| Python | 3.14.7 |
| XGBoost | 2.0.3 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.6 |
| NumPy | 2.5.3 |
| Matplotlib | 3.11.2 |

### Clean Environment Verification

The pinned dependencies in `requirements.txt` were successfully installed in an isolated Google Colab virtual environment on December 5, 2026.

| Component | Verified version / configuration |
|---|---|
| Python | 3.13.18 |
| XGBoost | 2.0.3 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.6 |
| NumPy | 2.5.3 |
| Matplotlib | 3.11.2 |
| Operating system | Linux x86_64 |
| CPU | Intel Xeon @ 2.20 GHz, 2 logical CPUs |
| Memory | 12 GiB |

Install and check the dependencies in an isolated Python environment:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

For non-interactive plotting in Colab or other headless environments, set `MPLBACKEND=Agg`.

All five required libraries were imported successfully. The dependency consistency check reported no broken requirements.

Both validation scripts executed successfully in the isolated environment, with 3/3 PASS for the XGBoost main experiments and 27/27 PASS for the maximum-depth extension.

Evidence: [Clean environment validation log](logs/clean_environment_validation_2026-12-05.log).

The recorded hardware and software configuration describes the independent validation environment, not necessarily the original training environment. Independent model retraining and controlled timing comparisons remain pending.

### Running the Main Experiments

From the repository root, install the pinned dependencies, prepare the dataset, and run the three main model implementations:

```bash
python -m pip install -r requirements.txt
python scripts/download_higgs.py
python scripts/train_higgs.py
python scripts/train_sklearn_histgb.py
python scripts/train_sklearn.py
```

Each training script runs three random seeds (42, 123 and 2026) with 500 boosting rounds or iterations and a maximum tree depth of 8.

Expected outputs:

- XGBoost: `results/xgboost/` and `logs/xgboost/`
- sklearn HistGB: `results/sklearn_histgb/` and `logs/sklearn_histgb/`
- sklearn GBDT: `results/sklearn_gbdt/` and `logs/sklearn_gbdt/`

Based on the recorded mean time per tree, the approximate timed training duration per seed is:

| Model | Recorded mean training duration per seed |
|---|---:|
| XGBoost | 90.5 seconds |
| sklearn HistGB | 29.8 seconds |
| sklearn GBDT | 114.1 minutes |

These durations are derived from the recorded mean time per tree multiplied by 500 rounds. They exclude additional processing outside the respective timed intervals and are not guaranteed runtimes in a new environment.

The timing scopes differ across implementations. Independent clean-environment model retraining has not yet been verified.

Running the training scripts will overwrite the corresponding existing experiment outputs. Use a separate checkout when performing independent reproducibility tests.

### Result Validation

The committed XGBoost experimental outputs can be checked using:

```bash
python scripts/validate_results.py
```

The validation script checks:

- Required per-seed result CSV files, training logs, AUC curves and ROC figures.
- Model names, random seed consistency and the expected 500 boosting rounds.
- Validity of AUC and training-time values.
- Completeness and sequential ordering of the 500-round training and validation AUC curves.
- Consistency between training logs and AUC curve records.
- Consistency between final test AUC and time-per-tree values in CSV files and training logs.

A subsequent validation run in Google Colab reported:

| Seed | Test AUC | Time per Tree (s) | Status |
|---|---:|---:|---|
| 42 | 0.832240 | 0.167069 | PASS |
| 123 | 0.830218 | 0.194028 | PASS |
| 2026 | 0.831036 | 0.181775 | PASS |

**Validation result: 3/3 PASS.**

All expected XGBoost result files passed the implemented consistency checks.

These checks establish consistency among the committed result files, training logs and AUC curves. They do not replace independent experimental reruns or establish full experimental reproducibility.

Independent clean-environment reruns and hardware-controlled efficiency comparisons remain pending.

### Maximum-Depth Extension Validation

The maximum-depth extension includes XGBoost, sklearn GBDT and sklearn HistGB at depths 4, 6 and 10, using random seeds 42, 123 and 2026.

The existing depth-8 main experiments provide the reference condition.

Run the following command from the repository root:

~~~bash
python scripts/validate_extension_results.py
~~~

The extension file-consistency validation performed on December 1, 2026 reported 27/27 PASS, with zero failed records.

Validation evidence is available in [extension_validation_2026-12-01.log](logs/extension_validation_2026-12-01.log).

The checks cover per-seed CSV records, training logs, summary CSV files, available learning curves and ROC file existence.

These checks do not establish independent model retraining, identical computational environments or controlled timing equivalence. Statistical analysis and interpretation of the extension results have been completed and are documented in the Final Three-Model Statistical Analysis section below.

### Statistical Analysis

The preliminary XGBoost statistical analysis pipeline processes committed experimental result CSV files.

Following the successful XGBoost file-consistency validation (3/3 PASS), the analysis input records were synchronized with the latest per-seed results.

The statistical summary is based on three random seeds (42, 123 and 2026).

The updated preliminary results are:

| Metric | Mean | Sample Standard Deviation |
|---|---:|---:|
| Test AUC | 0.831164 | 0.001017 |
| Time per Tree (s) | 0.180957 | 0.013498 |

The total training times in the analysis input are derived by multiplying time per tree by 500 boosting rounds. They are not independently measured total training times.

Run the following commands from the repository root:

```bash
python scripts/validate_results.py
python scripts/sync_analysis_data.py
python scripts/analyze_results.py results/raw/xgb_preliminary_seed_results.csv
python scripts/plot_results.py
```

The generated outputs include:

- `results/raw/xgb_preliminary_seed_results.csv`
- `results/summary/model_summary.csv`
- `results/figures/test_auc_by_seed.png`
- `results/figures/training_time_per_tree_by_seed.png`

The statistical analysis framework was originally developed by ZHANG YU.

The latest data synchronization, validation, statistical enhancements and result updates were completed by Xinyi Zhang.

These commands process existing experiment outputs and do not retrain the models.

The statistical results remain preliminary and do not establish independent experimental reproducibility or controlled efficiency comparisons.

### Final Three-Model Statistical Analysis

The final analysis integrates 36 existing experiment
records across three models, four maximum-depth
settings and three random seeds.

All 36 summary records matched their corresponding
per-run CSV files.

Run from the repository root:

```bash
python scripts/analyze_final_results.py
python scripts/plot_final_results.py
```

Generated outputs:

- `results/summary/final_seed_level_results.csv`
- `results/summary/final_model_comparison.csv`
- `results/summary/final_depth_summary.csv`
- `results/figures/final_depth_auc_comparison.png`
- `results/figures/final_depth_time_comparison.png`

Detailed results, figures, claim assessments and
limitations are documented in
[Final Statistical Analysis](docs/final_results_analysis.md).

These scripts analyze existing records without
retraining the models.

### Paired-Seed AUC Statistical Audit

A supplementary paired-seed analysis compares the Test AUC of XGBoost, sklearn GBDT and sklearn HistGB using three matching random seeds (42, 123 and 2026) in the main experiment (maximum depth = 8).

The analysis uses existing experimental records and does not perform additional model training.

Run from the repository root:

```bash
python scripts/paired_seed_auc_analysis.py
```

Generated outputs:

- `results/summary/paired_seed_auc_differences.csv`
- `results/summary/paired_seed_auc_summary.csv`

Detailed methodology, results, interpretation and limitations are documented in [Paired-Seed Statistical Audit](docs/paired_seed_statistical_audit.md).

The results are descriptive comparisons based on three random seeds. They do not establish statistical significance. Differences in implementation and preprocessing should also be considered when interpreting the results.

**Contribution:** ZHANG YU (2260032265) conducted the supplementary paired-seed analysis and prepared the statistical audit.

## 7. Experimental Results

### Updated XGBoost Results

The updated XGBoost results are obtained from three random seeds (42, 123 and 2026).

| Seed | Test AUC | Time per Tree (s) |
|---|---:|---:|
| 42 | 0.832240 | 0.167069 |
| 123 | 0.830218 | 0.194028 |
| 2026 | 0.831036 | 0.181775 |
| Mean | 0.831164 | 0.180957 |
| Sample Standard Deviation | 0.001017 | 0.013498 |

The dedicated XGBoost file-consistency validation reported 3/3 PASS in Google Colab.

The validation checks the consistency of the committed result CSVs, training logs, 500-round AUC curves and ROC files.

These checks do not replace independent experimental reruns.

The reported time per tree is calculated by dividing the model-fitting time by 500 boosting rounds.

### Preliminary scikit-learn Baseline Results

Two scikit-learn baseline implementations are included.

Their preliminary three-seed statistics are:

| Model | Mean Test AUC | Sample SD (AUC) | Mean Time per Tree (s) | Sample SD (Time per Tree, s) |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 0.831379 | 0.000691 | 0.059546 | 0.001169 |
| GradientBoosting | 0.828321 | 0.000728 | 13.693213 | 0.336326 |

Three-seed result CSV files and training logs for both baseline implementations have been committed.

HistGradientBoostingClassifier is a modern histogram-based implementation and is not an exact reproduction of the original paper's scikit-learn benchmark.

GradientBoostingClassifier is a separate conventional scikit-learn baseline. Its equivalence to the original paper's benchmark has not been established.

These results are preliminary. Differences in implementation and computational settings mean that the reported training times should not be interpreted as a controlled efficiency ranking.

### Comparison with the Original Paper

| Metric | Paper (XGBoost) | Ours (XGBoost) |
|---|---:|---:|
| Test AUC | 0.8304 | 0.831164 ± 0.001017 |
| Time per Tree (s) | 0.6841 | 0.180957 ± 0.013498 |

Reference: Table 3 of the original paper.

The reproduced mean Test AUC is numerically close to the reference value.

However, differences in dataset preparation, data splitting, tree construction, software versions, hardware and timing protocols prevent a direct equivalence claim.

The reported training-time values are provided for reference and should not be interpreted as a controlled efficiency comparison with the original paper.

### ROC Visualization

The following figure shows the XGBoost ROC curve for seed 42.

![ROC Curve for XGBoost Seed 42](results/xgboost/roc_curve_xgb_seed42.png)

Additional XGBoost ROC curves for seeds 123 and 2026 are available in the `results/xgboost/` directory.

The corresponding ROC visualizations for the scikit-learn baselines are available in their respective result directories.

XGBoost and GBDT training and validation AUC curves across 500 boosting rounds are also included in the results directory.

### Reproducibility Limitations

- Independent clean-environment reruns remain pending.
- The XGBoost tree construction method is not explicitly configured.
- CPU thread settings and complete hardware information have not been verified.
- Dependency installation and validation script execution have passed in an isolated environment; the original training environment and independent model retraining remain unverified.
- The scikit-learn baselines are not exact reproductions of the original paper's benchmark.
- Controlled timing comparisons across different implementations remain incomplete.
- Maximum-depth extension records have passed file-consistency validation, and statistical analysis and interpretation have been completed.

The results remain preliminary until independent reruns, environment verification and controlled model comparisons are completed.

## 8. Project Status

### Completed Work

- Reviewed the original XGBoost paper.
- Selected Table 3 as the reproduction target.
- Established the experimental protocol.
- Implemented dataset preparation.
- Implemented initial XGBoost training.
- Corrected feature selection to include all 28 numerical features.
- Updated the data splitting strategy.
- Added a multi-seed XGBoost training loop for seeds 42, 123 and 2026.
- Recorded preliminary XGBoost results for three seeds.
- Generated training and validation AUC curves.
- Generated ROC visualizations.
- Added an experimental result validation script.
- Reconciled XGBoost CSV and log timing records; all three seeds passed file-consistency validation (3/3 PASS).
- Integrated the preliminary statistical analysis and updated visualizations.
- Implemented two preliminary scikit-learn baselines: HistGradientBoosting and GradientBoosting.
- Committed three-seed CSV results and training logs for both scikit-learn baselines.
- Generated ROC visualizations for both baselines.
- Completed basic file checks across XGBoost, HistGB and GBDT (9/9 PASS).
- Committed maximum-depth extension scripts, training logs and experimental results for XGBoost, GBDT and HistGB.
- Implemented an independent extension result validation script.
- Completed extension file-consistency validation (27/27 PASS) and preserved the validation evidence.
- Corrected the pinned dependency file and completed independent clean-environment installation, dependency consistency checks, library imports and validation script execution.
- Preserved the clean-environment validation log with actual hardware, software versions and source commit information.

- Completed three-model statistical analysis and maximum-depth extension analysis, including 36/36 record consistency checks, statistical summaries and two comparison figures.

### Work in Progress

- Finalizing the reproduction report and validation documentation.
- Reviewing the evidence, limitations and individual contributions.
- Preparing the final presentation.

### Remaining Reproducibility Limitations

- Independent clean-environment model retraining has not been completed.
- The original training environment has been reported, but actual runtime configurations have not been independently verified.
- Tree construction methods, CPU thread settings and timing protocols are not fully aligned.
- Exact equivalence to the original paper's experimental setup has not been established.

The main and extension experimental records, file-consistency validation, three-model statistical analysis and visualizations have been completed.

The current evidence partially supports reproduction of the original classification performance. Controlled training-efficiency comparisons remain inconclusive.

## 9. References

Chen, T., & Guestrin, C. (2016).
XGBoost: A Scalable Tree Boosting System.
Proceedings of KDD 2016.

https://arxiv.org/abs/1603.02754
