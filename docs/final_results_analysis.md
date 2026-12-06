# Final Statistical Analysis of Three-Model Experiments

## 1. Objective

This analysis investigates the classification performance
and recorded training time of XGBoost, sklearn GBDT and
sklearn HistGB on the HIGGS-1M dataset.

The reproduction target is Section 6.3 and Table 3 of
Chen and Guestrin (2016).

The main experiment uses maximum depth 8. The extension
examines depths 4, 6, 8 and 10.

## 2. Experimental Setup and Validation

- Dataset: first 1,000,000 HIGGS records
- Input features: 28
- Training/validation/test split: 70/15/15
- Random seeds: 42, 123 and 2026
- Boosting rounds or iterations: 500
- Learning rate: 0.1
- Models: XGBoost, sklearn GBDT and sklearn HistGB

The analysis covers 36 existing experiment records,
including 9 main experiment records and 27 extension
experiment records.

Depth 8 uses the existing main experiment records.

The analysis script cross-checks each summary record
against its corresponding per-run CSV.

Validation result: **36/36 records matched.**

Source repository commit: `efc953ba1f3506206cc8a3f26e56c9cb136f6131`.

No additional model training was performed.

## 3. Main Model Comparison

The following results report the mean and sample
standard deviation across three random seeds.

| Model | Mean Test AUC | SD Test AUC | Mean Time/Tree (s) | SD Time/Tree (s) |
|---|---|---|---|---|
| XGBoost | 0.831164 | 0.001017 | 0.180957 | 0.013498 |
| sklearn_GBDT | 0.828321 | 0.000728 | 13.693213 | 0.336326 |
| sklearn_HistGB | 0.831379 | 0.000691 | 0.059546 | 0.001169 |

### Classification Performance

All three models achieve similar mean Test AUC values.

HistGB and XGBoost achieve particularly close mean
AUC values, while conventional GBDT records a slightly
lower mean AUC.

These descriptive statistics do not establish
statistically significant differences between models.

### Recorded Training Time

XGBoost training time includes the execution of
xgb.train(), including per-round training and
validation AUC evaluation.

The scikit-learn implementations measure model.fit()
only. GBDT staged prediction and AUC calculations are
performed outside the timed interval.

Consequently, the recorded timing results do not
establish a controlled cross-model efficiency ranking.

## 4. Paper vs. Ours

The original reference values are taken from
Table 3 of Chen and Guestrin (2016).

| Model | Paper AUC | Our Mean AUC | AUC Difference | Paper Time/Tree (s) | Our Mean Time/Tree (s) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.8304 | 0.831164 | +0.000764 | 0.6841 | 0.180957 |
| sklearn_GBDT | 0.8302 | 0.828321 | -0.001879 | 28.51 | 13.693213 |

The AUC differences are numerical reference
differences rather than controlled, implementation-
matched comparisons.

The current GradientBoostingClassifier has not been
established as equivalent to the historical
scikit-learn implementation.

HistGB is a supplementary modern baseline and has
no direct counterpart in the original reference table.

Differences in data selection, tree construction,
hardware, software and timing protocols prevent
a direct timing-equivalence claim.

### Claim Assessment

**Claim 1 — Comparable predictive performance:
Partially supported.**

The recorded XGBoost AUC is numerically close to
the original reference, and the current models
achieve similar classification performance.
However, exact experimental equivalence has not
been established.

**Claim 2 — Higher training efficiency under
comparable conditions: Inconclusive.**

The recorded XGBoost time per tree is lower than
the conventional GBDT result, but timing scopes
and computational settings are not fully aligned.

## 5. Maximum-Depth Extension

| Model | Depth | Mean Test AUC | SD Test AUC | Mean Time/Tree (s) | SD Time/Tree (s) |
|---|---|---|---|---|---|
| XGBoost | 4 | 0.816345 | 0.001075 | 0.140343 | 0.001294 |
| XGBoost | 6 | 0.826925 | 0.000909 | 0.156688 | 0.012831 |
| XGBoost | 8 | 0.831164 | 0.001017 | 0.180957 | 0.013498 |
| XGBoost | 10 | 0.832031 | 0.000864 | 0.173789 | 0.007987 |
| sklearn_GBDT | 4 | 0.815172 | 0.001101 | 6.663094 | 0.075792 |
| sklearn_GBDT | 6 | 0.824279 | 0.000949 | 10.082652 | 0.089739 |
| sklearn_GBDT | 8 | 0.828321 | 0.000728 | 13.693213 | 0.336326 |
| sklearn_GBDT | 10 | 0.829487 | 0.000884 | 16.536146 | 0.063429 |
| sklearn_HistGB | 4 | 0.816089 | 0.001267 | 0.021458 | 0.000149 |
| sklearn_HistGB | 6 | 0.826987 | 0.000820 | 0.033817 | 0.000334 |
| sklearn_HistGB | 8 | 0.831379 | 0.000691 | 0.059546 | 0.001169 |
| sklearn_HistGB | 10 | 0.831736 | 0.001402 | 0.057948 | 0.001412 |

### AUC Changes

- XGBoost: depth 4 to 10 AUC change +0.015685; depth 8 to 10 change +0.000866.
- sklearn_GBDT: depth 4 to 10 AUC change +0.014315; depth 8 to 10 change +0.001165.
- sklearn_HistGB: depth 4 to 10 AUC change +0.015648; depth 8 to 10 change +0.000357.

All three models show increasing mean Test AUC
across the tested maximum-depth settings.

The improvement becomes smaller between depths
8 and 10, suggesting diminishing performance
gains within the tested range.

### Training-Time Trends

GBDT shows increasing recorded time per tree
across all four depth settings.

XGBoost and HistGB show slightly lower recorded
times at depth 10 than at depth 8.

The results therefore do not support a universal
claim that increasing maximum depth always
increases recorded training time.

### HistGB Configuration

HistGradientBoostingClassifier keeps
max_leaf_nodes=255, l2_regularization=1.0 and
early_stopping=False fixed across the experiment.

The leaf-node cap imposes an additional capacity
constraint and may limit the effect of increasing
maximum depth. Whether individual fitted trees
reached the cap has not been established.

## 6. Figures

### Figure 1. Maximum Depth and Test AUC

![Maximum-depth AUC comparison](../results/figures/final_depth_auc_comparison.png)

Error bars represent sample standard deviation
across three seeds. The vertical axis is truncated.

### Figure 2. Maximum Depth and Recorded Training Time

![Maximum-depth timing comparison](../results/figures/final_depth_time_comparison.png)

The vertical axis uses a logarithmic scale.
Error bars represent sample standard deviation
across three seeds.

Cross-model timing comparisons are limited by
different timing scopes.

## 7. Limitations

1. Each model-depth condition contains only
   three random seeds.

2. The local extraction uses the first 1,000,000
   HIGGS rows. Exact equivalence to the original
   paper's 1M subset cannot be confirmed.

3. The XGBoost tree method and thread count
   are not explicitly configured in the scripts.

4. The current scikit-learn implementations
   are not established as exact equivalents of
   the historical benchmark.

5. Timing scopes differ across implementations.

6. The HistGB leaf-node cap may influence the
   maximum-depth results.

7. The original training environment and the
   independently tested Colab environment must
   be distinguished.

8. File-consistency checks and dependency
   installation tests do not establish
   independent full model retraining.

## 8. Conclusion

The recorded XGBoost classification performance
is numerically close to the original paper.

The extension results suggest that increasing
maximum tree depth improves mean Test AUC
within the tested range, with smaller gains
between depths 8 and 10.

The observed training-time trends differ by
implementation. Controlled efficiency
comparisons remain inconclusive.

The analysis provides a statistical assessment
of the committed experimental records rather
than a complete independent reproduction of
the original paper.

## 9. Reproducibility

Run from the repository root:

```bash
python scripts/analyze_final_results.py
python scripts/plot_final_results.py
```

Analysis outputs:

- results/summary/final_seed_level_results.csv
- results/summary/final_model_comparison.csv
- results/summary/final_depth_summary.csv
- results/figures/final_depth_auc_comparison.png
- results/figures/final_depth_time_comparison.png

The underlying experiment records are organized
under results/xgboost/, results/sklearn_gbdt/
and results/sklearn_histgb/.

Environment validation evidence:

[Clean environment validation log](../logs/clean_environment_validation_2026-12-05.log)

Original paper:

Chen, T. and Guestrin, C. (2016).
XGBoost: A Scalable Tree Boosting System.
Proceedings of KDD 2016, Section 6.3, Table 3.

https://doi.org/10.1145/2939672.2939785

## 10. Contributions and AI Assistance

Qiongwen Zhang (2260032491): dataset preparation,
model implementation, training and underlying
main and extension experiment outputs.

ZHANG YU (2260032265): original preliminary
statistical analysis framework, analysis
materials and model comparison work.

Xinyi Zhang (2260031561): project planning,
experimental design, validation, coordination,
three-model statistical integration, extension
summaries, updated visualizations and final
analysis integration.

ChatGPT assisted with analysis code generation,
debugging, document drafting and interpretation.
The integration work used the existing experimental
records and did not generate new training results.
