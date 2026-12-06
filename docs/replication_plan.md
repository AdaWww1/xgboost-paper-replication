# Replication Plan

## 1. Objective

This project aims to reproduce the classification
experiment presented in Table 3 of the paper
"XGBoost: A Scalable Tree Boosting System"
(Chen and Guestrin, KDD 2016).

We focus on comparing XGBoost and scikit-learn
in terms of classification accuracy and
training efficiency on the Higgs-1M dataset.

The reproduction focuses on the experimental
evidence for XGBoost's efficiency rather than
reimplementing the algorithm from scratch.

## 2. Claims to Be Tested

**Claim 1: Predictive Performance**

XGBoost can achieve classification performance
comparable to scikit-learn's gradient boosting.

**Claim 2: Training Efficiency**

XGBoost can train substantially faster than
scikit-learn under comparable conditions.

**Original Reference:** Table 3, Section 6.3.

The original paper reports:

| Method | Test AUC | Time per Tree (sec) |
|---|---|---|
| XGBoost | 0.8304 | 0.6841 |
| scikit-learn | 0.8302 | 28.51 |

These values are reference results from the
original paper, not our experimental results.

Our main reproduction will focus on these
two methods. The R.gbm and column-subsampling
variants are outside the initial scope.

## 3. Experimental Setup

### Dataset

| Item | Planned Setting |
|---|---|
| Dataset | Higgs-1M |
| Source | UCI HIGGS |
| Task | Binary classification |
| Samples | 1,000,000 |
| Input features | 28 numerical features |
| Target | Binary label (0 or 1) |
| Data format | CSV |

The current download script extracts the first
1,000,000 rows from the original dataset.

Exact equivalence to the 1M subset used in
the original paper cannot be confirmed.
This is recorded as a reproduction limitation.

### Data Splitting

The updated XGBoost training implementation uses:

- Training set: 70%
- Validation set: 15%
- Test set: 15%

For a dataset of 1,000,000 samples,
this corresponds to approximately:

- 700,000 training samples
- 150,000 validation samples
- 150,000 test samples

The validation set is used to monitor AUC
during the boosting process.

The held-out test set is used for final
performance evaluation.

The planned random seeds are 42, 123 and 2026.

For a fair comparison, XGBoost and the
scikit-learn baseline should use identical
data splits for each random seed.

### Model Configuration

| Parameter | Planned Setting | Current XGBoost Implementation |
|---|---|---|
| Dataset | Higgs-1M | Higgs-1M |
| Input features | 28 | 28 |
| Number of trees | 500 | 500 |
| Maximum tree depth | 8 | 8 |
| Learning rate | 0.1 | 0.1 |
| Objective | Binary classification | binary:logistic |
| Evaluation metric | AUC | AUC |
| Tree method | Exact greedy | Library default |
| Column sampling | 1.0 | Not explicitly configured |
| CPU threads | To be aligned | Not explicitly configured |
| Random seeds | 42, 123, 2026 | Multi-seed loop: 42, 123, 2026 |

The current implementation uses
the XGBoost Python training API.

The tree method is not explicitly specified
in the current training script.

The current implementation uses the XGBoost Python training API.
The tree method and CPU thread count are not explicitly
configured in the current training script.

Two scikit-learn baseline implementations are currently included:

- HistGradientBoostingClassifier uses 500 iterations,
  maximum depth 8, learning rate 0.1, max_leaf_nodes 255,
  l2_regularization 1.0 and early_stopping=False.

- GradientBoostingClassifier uses 500 estimators,
  maximum depth 8 and learning rate 0.1.
  Median imputation is applied before model training.

Both baseline implementations use the same 70/15/15
data split and random seeds (42, 123 and 2026).

HistGradientBoostingClassifier is a modern histogram-based
supplementary baseline, while GradientBoostingClassifier
provides a conventional gradient boosting comparison.

Neither implementation has been verified as an exact
reproduction of the original paper's scikit-learn benchmark.

## 4. Environment and Reproducibility

Programming language: Python

Main library: XGBoost

Baseline library: scikit-learn

Supporting libraries:
NumPy, pandas, matplotlib

Environment information to record:

- Python version
- Exact package versions
- CPU model and available memory
- Operating system
- Random seeds
- Model hyperparameters

The project will use pinned package versions
to support reproducibility.

Hardware and software versions will be
recorded after environment validation.

## 5. Random Seeds

We plan to conduct the main experiment
using three random seeds:

- 42
- 123
- 2026

These are proposed reproduction seeds,
not seeds specified in the original paper.

For each model, we will report:

- Mean Test AUC
- Standard deviation of Test AUC
- Mean training time per tree
- Standard deviation of training time

All comparisons will use consistent
experimental settings.

### Current Implementation Status

The updated XGBoost training script supports a multi-seed
experiment using random seeds 42, 123 and 2026.

The repository contains per-seed XGBoost result CSV files,
training logs, AUC curves and ROC visualizations.

The committed XGBoost outputs were validated using
scripts/validate_results.py.

The validation results were:

- Seed 42: PASS
- Seed 123: PASS
- Seed 2026: PASS

The validation outcome was 3/3 PASS.

The validation script checks the consistency of result CSV
files, training logs, AUC curves and ROC visualizations,
including the final Test AUC and time-per-tree values.

Two scikit-learn baseline implementations have also been
added: HistGradientBoostingClassifier and
GradientBoostingClassifier.

Three-seed result CSV files and training logs for both
baselines have been committed.

Basic file checks across XGBoost, HistGB and GBDT
were reported as 9/9 PASS.

These checks do not establish independent experimental
reruns, full reproducibility or controlled timing equivalence.

Independent clean-environment reruns, complete environment
verification and fair timing comparisons remain necessary
before drawing final conclusions about training efficiency.

## 6. Evaluation Method

### Classification Performance

Test AUC will be used to evaluate binary
classification performance.

Predicted probabilities will be used to
calculate the ROC-AUC score.

### Training Efficiency

Training efficiency is measured using the
elapsed wall-clock training time.

Time per Tree is calculated as:

Time per Tree = Total Training Time / Number of Trees

The current XGBoost implementation measures
the execution time of xgb.train().

This includes the per-round evaluation of
training and validation AUC.

Dataset loading, data splitting, test-set
prediction and ROC plotting are excluded.

In contrast, the current scikit-learn scripts measure only
the execution time of model.fit(). Therefore, the timing
scopes are not fully aligned with the current XGBoost
implementation.

This timing definition must be considered
when comparing our results with the paper.

For a fair comparison with scikit-learn,
the timing protocol and computational
resources should be aligned or any
remaining differences clearly documented.

### Comparison with the Paper

A Paper vs. Ours table will be created after
the main experiments are completed.

Differences in hardware and software versions
must be considered when interpreting
training efficiency results.

Each reported result must be traceable to
the corresponding experiment log.

## 7. Experimental Procedure

The reproduction will follow these steps:

1. Prepare the Higgs-1M dataset.
2. Validate the Python environment.
3. Verify dataset loading and preprocessing.
4. Train the XGBoost model.
5. Train the scikit-learn baseline.
6. Calculate Test AUC and training time.
7. Repeat the experiments with three seeds.
8. Calculate mean and standard deviation.
9. Compare the results with Table 3.
10. Analyze differences from the paper.

A reduced-scale test will be conducted before
the full experiment to validate the pipeline.

Reduced-scale tests will not be presented as
full Higgs-1M reproduction results.

## 8. Deviations from the Original Paper

| Item | Original Setting | Current Implementation | Reason or Status |
|---|---|---|---|
| Dataset subset | Higgs-1M subset | First 1M HIGGS rows | Exact subset equivalence cannot be confirmed |
| Data split | Exact procedure to be verified | 70/15/15 train/validation/test | Validation monitoring |
| Input features | 28 | 28 | Feature selection corrected |
| Tree method | Exact greedy | Library default | Explicit configuration pending |
| CPU threads | To be verified | Not explicitly configured | Thread configuration requires verification |
| Software | 2016 implementations | Modern libraries | Software availability |
| Hardware | Original benchmark machine | To be documented | Hardware availability |
| Random seeds | Not specified for Table 3 | 42, 123, 2026 | Repeated evaluation |
| Training-time measurement | Paper benchmark protocol | XGBoost: elapsed time for xgb.train(), including per-round training and validation AUC evaluation; scikit-learn: elapsed time for model.fit() only | Timing scopes differ; controlled comparison remains pending |
| scikit-learn baseline | Original paper benchmark | HistGradientBoostingClassifier and GradientBoostingClassifier | Supplementary implementations; equivalence to the original benchmark has not been established |
| Result consistency | Matched experiment records | XGBoost file-consistency validation: 3/3 PASS; basic CSV/log checks across XGBoost, HistGB and GBDT: 9/9 PASS | Checks establish file consistency, not independent reruns or full reproducibility |

The current results are preliminary
reproduction results.

The differences in data preparation,
tree construction methods, hardware,
software and timing protocols must be
considered when interpreting the results.

All remaining deviations will be reviewed
before the final model comparison.

## 9. Extension Experiment

We plan to investigate the effect of
maximum tree depth on classification
performance and training efficiency.

Proposed max_depth values:

4, 6, 8, 10

The following settings will remain fixed:

- Dataset
- Data splitting strategy
- Number of trees
- Learning rate
- Random seeds
- Evaluation metrics

Only maximum tree depth will be changed.

The extension experiment records are available
for XGBoost, sklearn GBDT and sklearn HistGB
at depths 4, 6 and 10.

The existing depth-8 main experiments serve
as the reference condition.

All 27 extension records passed file-consistency
validation. The final statistical analysis
covers 36 records across all four depths.

See [Final Statistical Analysis](final_results_analysis.md)
for statistical results, figures and limitations.

Independent model retraining and controlled
timing comparisons remain outstanding.

## 10. Starting Code and References

Official XGBoost repository:
https://github.com/dmlc/xgboost

Original paper:
https://arxiv.org/abs/1603.02754

Our project uses existing machine learning
libraries and develops its own scripts
for dataset preparation, training and
result analysis.

The exact installed library versions,
upstream source revisions where applicable,
licenses and modified files will be
documented as the implementation is finalized.
