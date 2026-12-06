# Paired-Seed Statistical Comparison of Three Models

## 1. Objective

This supplementary analysis investigates the consistency of classification performance differences among XGBoost, sklearn Gradient Boosting (GBDT), and sklearn HistGradientBoosting (HistGB).

Unlike the conventional comparison based only on mean Test AUC, this analysis compares model performance under the same random seeds.

The analysis focuses on the main experiment with maximum tree depth set to 8.

Only existing experimental records are used. No additional model training is performed.

## 2. Experimental Comparability

All three training scripts use the same dataset file:

`data/HIGGS_1M.csv`

The following data splitting procedure is implemented in all three scripts:

```python
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=seed
)

X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=seed
)
```

The random seeds are:

- 42
- 123
- 2026

Therefore, the three models use matching train, validation, and test partitions for each corresponding seed.

This allows a paired comparison of Test AUC differences across the three experimental runs.

The analysis uses the following existing files:

- `scripts/train_higgs.py`
- `scripts/train_sklearn.py`
- `scripts/train_sklearn_histgb.py`
- `results/summary/final_seed_level_results.csv`

## 3. Per-Seed Test AUC Comparison

The following table presents the original Test AUC values for each model and random seed.

| Random Seed | XGBoost | sklearn GBDT | sklearn HistGB |
|---|---:|---:|---:|
| 42 | 0.832240 | 0.829065 | 0.832177 |
| 123 | 0.830218 | 0.827609 | 0.831003 |
| 2026 | 0.831036 | 0.828291 | 0.830958 |

The results show that XGBoost and HistGB achieve similar classification performance across the three seeds.

Conventional sklearn GBDT records lower Test AUC values in all three runs.

## 4. Paired AUC Difference Analysis

To examine the consistency of the performance differences, paired AUC differences are calculated using the same random seed.

The difference is defined as:

\[
\Delta AUC = AUC_{\text{Model A}}-AUC_{\text{Model B}}
\]

A positive value indicates that Model A achieves a higher Test AUC.

### 4.1 XGBoost vs. sklearn GBDT

| Seed | AUC Difference |
|---|---:|
| 42 | +0.003175 |
| 123 | +0.002609 |
| 2026 | +0.002745 |
| Mean Difference | +0.002843 |
| Sample SD | 0.000295 |

XGBoost achieves higher Test AUC than conventional GBDT in all three paired comparisons.

The mean paired difference is approximately 0.002843.

This indicates a consistent predictive performance advantage for XGBoost under the tested experimental settings.

### 4.2 XGBoost vs. sklearn HistGB

| Seed | AUC Difference |
|---|---:|
| 42 | +0.000063 |
| 123 | -0.000785 |
| 2026 | +0.000077 |
| Mean Difference | -0.000215 |
| Sample SD | 0.000494 |

The differences between XGBoost and HistGB are considerably smaller.

HistGB achieves a slightly higher mean Test AUC, although the direction of the paired differences is not consistent across all three seeds.

The observed results do not establish a clear predictive performance advantage for either model.

### 4.3 sklearn HistGB vs. sklearn GBDT

| Seed | AUC Difference |
|---|---:|
| 42 | +0.003112 |
| 123 | +0.003394 |
| 2026 | +0.002668 |
| Mean Difference | +0.003058 |
| Sample SD | 0.000366 |

HistGB achieves higher Test AUC than conventional GBDT in all three paired comparisons.

The mean paired difference is approximately 0.003058.

This suggests that the modern histogram-based implementation provides better predictive performance than the conventional GBDT baseline under the tested settings.

## 5. Overall Interpretation

The paired-seed analysis provides several additional observations.

First, XGBoost consistently outperforms conventional sklearn GBDT across all three random seeds in terms of Test AUC.

Second, HistGB and XGBoost demonstrate very similar classification performance. Their small mean AUC difference and inconsistent paired differences suggest that neither model has a clear advantage in predictive performance within the current experiment.

Third, HistGB consistently outperforms conventional GBDT across all three seeds.

These findings support the descriptive conclusion that the two more competitive implementations, XGBoost and HistGB, achieve similar predictive performance, while conventional GBDT records slightly lower AUC values.

## 6. Statistical Limitations

Several limitations should be considered when interpreting these results.

1. Only three random seeds are available for each model. The small sample size limits the reliability of statistical inference.

2. The paired differences are descriptive results and should not be interpreted as proof of statistically significant differences.

3. Although the dataset partitions are aligned, the implementations are not identical in all preprocessing details. For example, the conventional GBDT implementation applies median imputation, whereas the other two implementations use their respective native data handling procedures.

4. The analysis focuses on Test AUC. Training-time comparisons are not included in the paired AUC analysis because the timing scopes differ across implementations.

5. HistGB is a modern supplementary baseline rather than an exact reproduction of the historical scikit-learn implementation used in the original paper.

Future experiments with more random seeds and fully controlled preprocessing and computational settings would provide stronger evidence.

## 7. Conclusion

The paired-seed comparison provides a more detailed assessment of the three models than a comparison based solely on aggregate mean values.

XGBoost and HistGB exhibit closely matched predictive performance, while both achieve higher Test AUC than conventional sklearn GBDT across the three tested seeds.

The findings strengthen the descriptive comparison of the three implementations, but the limited number of random seeds does not support strong statistical significance claims.

This supplementary analysis uses existing validated experimental records and does not introduce new model training results.

## 8. Contribution

**ZHANG YU (2260032265)**

- Conducted paired-seed Test AUC comparisons across three models.
- Calculated seed-level AUC differences and their mean and sample standard deviation.
- Evaluated the consistency of model performance differences.
- Identified limitations in paired comparisons and experimental comparability.
- Prepared the supplementary statistical analysis documentation.

ChatGPT assisted with statistical calculations, code inspection, and document drafting. All reported numerical results are derived from the committed experimental records.
