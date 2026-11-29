# Preliminary Experimental Results Analysis

## 1. Objective

This report presents a preliminary statistical
analysis of XGBoost experiments conducted on
the HIGGS-1M dataset, together with a comparative
evaluation of sklearn HistGradientBoostingClassifier.

The purpose is to evaluate classification
performance, experimental variation and
recorded training-time measurements across
three random seeds, and to compare the results
with the original paper.

## 2. Experimental Configuration

The current preliminary experiments use the following configuration:

| Parameter | Value |
|---|---|
| Model | XGBoost |
| Dataset | HIGGS-1M |
| Task | Binary Classification |
| Number of Boosting Rounds | 500 |
| Maximum Tree Depth | 8 |
| Learning Rate | 0.1 |
| Random Seeds | 42, 123, 2026 |
| Evaluation Metric | Test AUC |

The configuration above describes the primary
XGBoost experiment.

The sklearn HistGradientBoostingClassifier
(HistGB) baseline uses the following configuration:

| Parameter | Value |
|---|---|
| Maximum Iterations | 500 |
| Maximum Tree Depth | 8 |
| Maximum Leaf Nodes | 255 |
| Learning Rate | 0.1 |
| L2 Regularization | 1.0 |
| Early Stopping | False |

Both models use the same 70/15/15
training, validation and test split
for each corresponding random seed.

## 3. Updated Preliminary Experimental Results

The following results were obtained from the
latest XGBoost experiment records for three
random seeds: 42, 123, and 2026.

The original per-seed CSV files were produced
by the model training workstream.

The analysis input was synchronized using
scripts/sync_analysis_data.py.

| Seed | Test AUC | Time per Tree (s) |
|---|---:|---:|
| 42 | 0.832240 | 0.167069 |
| 123 | 0.830218 | 0.194028 |
| 2026 | 0.831036 | 0.181775 |

### 3.1 Statistical Summary

The mean and sample standard deviation were
calculated across the three experiment records. All summary statistics were calculated using
full-precision values from the original CSV files.
Per-seed values are displayed rounded to six
decimal places.

| Metric | Mean | Sample Std |
|---|---:|---:|
| Test AUC | 0.831164 | 0.001017 |
| Time per Tree (s) | 0.180957 | 0.013498 |
| Derived Total Training Time (s) | 90.4786 | 6.7490 |

Total training time was estimated by multiplying
the mean time per tree by 500 boosting rounds.

The estimated standard deviation was calculated
using the standard deviation of time per tree
multiplied by 500.

These values are derived estimates rather than
independently measured total training times.

The statistical results were generated using
scripts/analyze_results.py.

The updated model comparison was generated using
scripts/analyze_model_comparison.py.

### 3.2 Experimental Visualizations

#### Figure 1. Test AUC Across Random Seeds

![Test AUC Across Random Seeds](../results/figures/test_auc_by_seed.png)

The figure shows relatively small variation in
Test AUC across the three recorded seeds.

The vertical axis is truncated to make small
differences easier to visualize.

#### Figure 2. Training Time per Tree

![Training Time per Tree Across Random Seeds](../results/figures/training_time_per_tree_by_seed.png)

The training time per tree varies across runs.

Seed 123 has the highest recorded time per tree,
while seed 42 has the lowest.

These differences require further investigation
before their causes can be determined.

## 4. Model Comparison and Comparison with the Original Paper

### 4.1 XGBoost vs. sklearn HistGB

To evaluate the performance of different
gradient boosting implementations, we compared
XGBoost with sklearn HistGradientBoostingClassifier
(HistGB) across three random seeds.

The following table summarizes the mean Test AUC
and sample standard deviation of both models.

| Model | Mean Test AUC | Sample Std |
|---|---:|---:|
| XGBoost | 0.831164 | 0.001017 |
| sklearn HistGB | 0.831379 | 0.000691 |

The results show that both models achieve
similar classification performance.

HistGB obtains a slightly higher mean Test AUC
than XGBoost, with an absolute difference of
approximately 0.000215.

However, the performance difference is small,
and the results vary across individual random
seeds. Therefore, the current experiments do
not provide sufficient evidence to establish
a statistically significant performance
advantage for either model.

HistGB also shows a smaller sample standard
deviation across the three recorded seeds,
indicating lower observed variation in this
particular experiment.

#### Figure 3. Test AUC Comparison Across Models

![Test AUC Comparison Across Models](../results/figures/model_auc_comparison.png)

The error bars represent the sample standard
deviation across three random seeds.

### 4.2 Training Time Comparison

The recorded mean time per tree is:

| Model | Mean Time per Tree (s) | Sample Std (s) |
|---|---:|---:|
| XGBoost | 0.180957 | 0.013498 |
| sklearn HistGB | 0.059546 | 0.001169 |

The recorded time per tree is lower for HistGB
than for XGBoost.

However, the timing protocols differ between
the two implementations.

For XGBoost, the recorded time includes
per-round training and training/validation
evaluation. For HistGB, the recorded time
measures the model fitting process only.

Therefore, these measurements are not
directly comparable as a fair benchmark
of computational efficiency.

#### Figure 4. Recorded Training Time per Tree

![Training Time Comparison Across Models](../results/figures/model_time_comparison.png)

The figure presents the recorded time per tree
for both implementations. The different timing
protocols should be considered when interpreting
the results.

### 4.3 Comparison with the Original Paper

The original paper reports a Test AUC of
0.8304 for XGBoost and 0.8302 for its
scikit-learn baseline in Table 3.

Our experimental results are summarized below.

| Model | Paper Test AUC | Our Mean Test AUC | Absolute Difference | Relative Difference |
|---|---:|---:|---:|---:|
| XGBoost | 0.8304 | 0.831164 | +0.000764 | +0.0921% |
| sklearn HistGB | 0.8302 | 0.831379 | +0.001179 | +0.1421% |

The absolute difference is calculated as:

Our Mean Test AUC - Paper Test AUC

The relative difference is calculated as:

(Absolute Difference / Paper Test AUC) × 100%

The XGBoost result is numerically close to
the value reported in the original paper.

The HistGB result is also numerically close
to the reported scikit-learn reference value.

However, our HistGradientBoostingClassifier
implementation is not necessarily identical
to the scikit-learn baseline used in the paper.
Therefore, this comparison should be treated
as a numerical reference rather than an exact
algorithm-level reproduction.

### 4.4 Interpretation of Experimental Differences

Although the reproduced XGBoost Test AUC is
slightly higher than the value reported in
the original paper, the difference is small.

Several experimental factors may contribute
to the observed differences:

1. Dataset selection: Our experiments use
   the first 1,000,000 rows of the HIGGS
   dataset rather than the randomly selected
   subset described in the paper.

2. Data splitting: Our implementation uses
   a 70/15/15 training, validation and test
   split.

3. Model configuration: Differences in
   tree construction methods and other
   implementation details may affect results.

4. Software and hardware: Library versions,
   CPU configurations and execution
   environments may influence performance
   and training time.

5. Evaluation protocols: Differences in
   training and evaluation procedures may
   affect both reported metrics and timing.

Overall, the current XGBoost results provide
preliminary evidence that the reproduced model
can achieve a Test AUC close to the original
paper's reported value.

However, the differences in experimental
conditions prevent us from claiming an exact
reproduction.

Further controlled experiments are required
to evaluate the reproducibility of the
original results.

## 5. Reproducibility Assessment

The updated model comparison analysis pipeline
successfully read and validated the summary
inputs for XGBoost and sklearn HistGB.

Both models contain three experiment records
corresponding to random seeds 42, 123 and 2026.

These checks confirm that the analysis inputs
have the expected structure and coverage.

However, they do not verify the consistency
between individual experiment CSV files,
original training logs and learning curves.

They also do not independently confirm that
the historical experiments were executed
using the corresponding recorded random seeds.

Independent file-level validation and
controlled reruns are still required to
establish reproducibility.

The latest training implementation uses
all 28 input features.

The earlier 27-feature problem has been
corrected.

Remaining limitations include:

1. The configurability of random seeds
   in the final training implementation
   needs to be confirmed.

2. The XGBoost tree construction method
   should be explicitly documented.

3. Hardware and software information
   should be fully documented.

4. The sklearn HistGB implementation
   is not necessarily identical to the
   baseline used in the original paper.

5. The timing protocols differ between
   the two model implementations.

6. Independent controlled reruns are
   still required.

7. The maximum tree depth extension
   experiments have not yet been completed.

Therefore, the current results should be
treated as preliminary experimental evidence
rather than final proof of successful
paper reproduction.

## 6. Next Steps

The remaining work focuses on completing
the main experimental analysis and evaluating
the effects of different maximum tree depths.

The following tasks remain:

1. Complete the verification of the three-seed
   XGBoost and sklearn HistGB experiment records.

2. Confirm that the analysis inputs correspond
   to the latest verified training outputs.

3. Complete the final statistical comparison
   between XGBoost and sklearn HistGB.

4. Conduct the maximum tree depth extension
   experiments using depths 4, 6, 8 and 10.

5. Calculate the mean and sample standard
   deviation of Test AUC and training time
   for each depth configuration.

6. Generate comparative visualizations
   to evaluate the effect of tree depth
   on classification performance and
   computational cost.

7. Update the Paper vs. Ours comparison
   using the final verified experimental
   results.

8. Prepare the final Results, Analysis
   of Discrepancies and Extension sections
   for the project report.

The analysis workstream will use the verified
experimental outputs provided by the model
implementation workstream.

No unverified experimental values will be
included in the final statistical analysis.

## 7. Conclusion

The updated preliminary experiments evaluated
XGBoost and sklearn HistGradientBoostingClassifier
across three random seeds.

XGBoost achieved a mean Test AUC of 0.831164
with a sample standard deviation of 0.001017.

The sklearn HistGB implementation achieved
a mean Test AUC of 0.831379 with a sample
standard deviation of 0.000691.

Both implementations demonstrated similar
classification performance in the current
experimental setting.

The recorded mean time per tree was
0.180957 seconds for XGBoost and
0.059546 seconds for HistGB.

However, the different timing protocols
prevent a direct comparison of computational
efficiency.

The reproduced XGBoost Test AUC is numerically
close to the value reported in the original
paper, with an absolute difference of 0.000764.

Nevertheless, differences in dataset selection,
data splitting, implementation details and
experimental environments remain.

The current results therefore provide
preliminary evidence of successful model
implementation, but further controlled
experiments are necessary to establish
the reproducibility of the original paper.

Future work will focus on the maximum tree
depth extension experiments and the final
evaluation of experimental discrepancies.


## 8. Contribution and Integration Notes

The original statistical analysis framework,
visualization scripts and preliminary report
were developed by ZHANG YU (2260032265).

The updated data synchronization and analysis
integration were carried out by Xinyi Zhang
(2260031561).

The integration work includes:

- Developing an automated data synchronization
  script for the latest XGBoost results.
- Extending statistical analysis to include
  training-time standard deviations.
- Improving input data validation.
- Regenerating statistical summaries and figures.
- Updating the preliminary analysis and
  reproducibility limitations.

The additional model comparison analysis in
this update was carried out by ZHANG YU
(2260032265).

This work includes:

- Developing an automated model comparison
  analysis pipeline for XGBoost and sklearn HistGB.
- Generating three-seed statistical summaries
  for both model implementations.
- Calculating absolute and relative differences
  between experimental results and the original
  paper's reported values.
- Generating comparative Test AUC and
  recorded training time visualizations.
- Updating the experimental interpretation
  and comparison with the original paper.

The contribution history is preserved through
Git commits and the analysis branch.

The training results used in this analysis
originate from the model implementation
workstream and are not claimed as newly
generated training runs.

