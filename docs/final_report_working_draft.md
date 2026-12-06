# Final Report Working Draft — XGBoost Paper Replication

**Course:** MIAE01 – Machine Learning Programming and Tools  
**Paper:** Tianqi Chen and Carlos Guestrin, *XGBoost: A Scalable Tree Boosting System* (KDD 2016)  
**Reproduction target:** Section 6.3, Table 3, HIGGS-1M classification  
**Draft owner / integration:** Xinyi Zhang (2260031561)  
**Updated:** December 6, 2026

This working draft incorporates the final statistical analysis merged in PR #9. It remains subject to group review and final PDF preparation.

## 1. Introduction and Claims

### 1.1 Background

Gradient tree boosting is a widely used method for supervised learning. Chen and Guestrin (2016) introduced XGBoost as a scalable tree boosting system with algorithmic and systems-level optimizations designed to improve predictive performance and computational efficiency.

This project reproduces a selected classification experiment rather than attempting to reproduce every component of the original paper. The reproduction focuses on the HIGGS-1M benchmark reported in Section 6.3, Table 3, using Test AUC and average training time per tree as evaluation metrics.

### 1.2 Tested Claims

**Claim 1 — Predictive performance:** Under comparable experimental conditions, XGBoost achieves Test AUC similar to the scikit-learn tree boosting baseline.

**Claim 2 — Training efficiency:** Under comparable experimental conditions, XGBoost offers lower training time per tree than the original paper's scikit-learn baseline.

Both claims are linked to Table 3 of Chen and Guestrin (2016).

**Table 1. Original reference results**

| Model | Test AUC | Time per Tree (s) |
|---|---:|---:|
| XGBoost | 0.8304 | 0.6841 |
| scikit-learn | 0.8302 | 28.51 |

The reference results in Table 1 are taken from the original paper. The reproduction examines XGBoost and two modern scikit-learn implementations. The R.gbm and column-subsampling variants are outside the scope of this project.

## 2. Reproduction Setup

### 2.1 Code and Data Provenance

- Original paper: https://arxiv.org/abs/1603.02754
- Official XGBoost repository: https://github.com/dmlc/xgboost
- Official scikit-learn repository: https://github.com/scikit-learn/scikit-learn
- Team repository: https://github.com/AdaWww1/xgboost-paper-replication

The project uses existing Python library APIs rather than reimplementing the underlying boosting algorithms.

The independently verified installed versions are XGBoost 2.0.3 and scikit-learn 1.9.1. Their respective license types are Apache-2.0 and BSD-3-Clause.

No specific upstream source commit is claimed because the project has not independently established an upstream source checkout.

The project-specific scripts, upstream references and remaining provenance limitations are documented in [Code Provenance](code_provenance.md).

The input dataset is obtained from the UCI HIGGS dataset repository using `scripts/download_higgs.py`. The script extracts the first 1,000,000 records and saves them to `data/HIGGS_1M.csv`.

Exact equivalence to the original paper's HIGGS-1M subset has not been established.

### 2.2 Experimental Configuration

The task is binary classification using 28 numerical input features. All three models use the same seed-specific data splitting procedure.

**Table 2. Main experimental configuration**

| Parameter | Configuration |
|---|---|
| Dataset | First 1,000,000 HIGGS records |
| Training set | 70% |
| Validation set | 15% |
| Test set | 15% |
| Random seeds | 42, 123, 2026 |
| Boosting rounds or iterations | 500 |
| Maximum tree depth | 8 |
| Learning rate | 0.1 |
| Classification metric | Test AUC |
| Efficiency metric | Recorded time per tree |

The three model implementations are:

- **XGBoost:** `xgb.train()` with the binary logistic objective and AUC evaluation.
- **sklearn GBDT:** `GradientBoostingClassifier`, with median imputation performed before model fitting.
- **sklearn HistGB:** `HistGradientBoostingClassifier`, with max_leaf_nodes=255, l2_regularization=1.0 and early_stopping=False.

The timing scopes differ. XGBoost measures the execution of `xgb.train()`, including per-round training and validation AUC evaluation. Both scikit-learn implementations measure `model.fit()` only. GBDT staged prediction and subsequent AUC curve calculations are outside the timed interval.

Consequently, the recorded training times are not directly comparable as a controlled efficiency benchmark.

### 2.3 Hardware and Software Environment

The original training environment was reported by the model implementation workstream. Dependency installation and validation script execution were independently verified in a separate Google Colab environment.

**Table 3. Reported training environment and verified validation environment**

| Component | Reported original training environment | Independently verified environment |
|---|---|---|
| Operating system | Windows | Linux x86_64 |
| CPU | AMD Ryzen 7 6800HS Creator Edition | Intel Xeon @ 2.20 GHz |
| Available logical CPUs | Not independently established | 2 |
| Memory | 16 GB | 12 GiB |
| Python | 3.14.7 | 3.13.18 |
| XGBoost | 2.0.3 | 2.0.3 |
| scikit-learn | 1.9.1 | 1.9.1 |
| pandas | 3.0.6 | 3.0.6 |
| NumPy | 2.5.3 | 2.5.3 |
| Matplotlib | 3.11.2 | 3.11.2 |

On December 5, 2026, the pinned dependencies were installed successfully in an isolated Google Colab environment. All five required libraries imported successfully, and pip check reported no broken requirements.

The XGBoost and extension validation scripts also executed successfully.

Evidence: [Clean environment validation log](../logs/clean_environment_validation_2026-12-05.log), source commit `87f17cab4dde7e54a61af6845be6223b5ca575b8`.

This verification establishes dependency installation and validation script execution, not independent model retraining or verification of the original training hardware.

### 2.4 Deviations from the Original Paper

**Table 4. Reproduction deviations and their implications**

| Item | Original setup or reference | Current setup | Reason or implication |
|---|---|---|---|
| HIGGS subset | Original HIGGS-1M subset | First 1,000,000 HIGGS rows | Exact subset equivalence cannot be established |
| Data splitting | Exact Table 3 split not established | 70/15/15 | Supports validation monitoring but limits direct comparability |
| Input features | 28 | 28 | Consistent feature count |
| Boosting budget | 500 trees | 500 rounds or iterations | Matches the intended budget |
| Maximum depth | 8 | 8 in the main experiments | Matches the intended setting |
| Learning rate | 0.1 | 0.1 | Matches the intended setting |
| XGBoost tree construction | Exact greedy benchmark | Not explicitly configured | Algorithmic equivalence not established |
| Column subsampling | None for the main reference | Not explicitly configured | Actual runtime setting not independently verified |
| sklearn implementation | Historical benchmark | GBDT and HistGB | Modern implementations are not established as equivalent |
| Software | Historical implementations | Versions in Table 3 | Implementation differences may affect results |
| Hardware | Original benchmark server | Reported AMD Ryzen training environment | Hardware equivalence not established |
| CPU resources | Original benchmark configuration | Actual thread usage not independently established | Limits efficiency comparisons |
| Timing protocol | Time per tree reported in Table 3 | Different XGBoost and sklearn timing scopes | Controlled efficiency comparison not established |
| Random seeds | Not explicitly reported for Table 3 | 42, 123, 2026 | Enables repeated-run statistics |

Matching selected hyperparameters does not establish full equivalence to the original experimental configuration.

## 3. Results

### 3.1 Experimental Record Validation

An initial XGBoost file-consistency audit on November 26, 2026 identified mismatches between recorded training times in the CSV files and corresponding logs.

Following updated experimental outputs, subsequent validation established consistency among the committed records.

**Table 5. Validation evidence**

| Validation | Outcome |
|---|---|
| XGBoost main record consistency | 3/3 PASS |
| Three-model basic main record checks | 9/9 PASS, previously reported |
| Maximum-depth extension record checks | 27/27 PASS |
| Final summary-to-per-run CSV consistency | 36/36 records matched |
| Clean-environment dependency verification | PASS |

The final analysis covers nine main experiment records and 27 extension experiment records.

The final analysis was generated from source commit `efc953ba1f3506206cc8a3f26e56c9cb136f6131` and integrated into main through PR #9, merge commit `427f3d5`.

These checks establish the consistency of existing experimental records within the scope of the implemented checks. No additional model training was performed during the final statistical analysis.

### 3.2 Main Model Comparison

All three models use maximum depth 8, learning rate 0.1 and 500 boosting rounds or iterations.

The statistics in Table 6 report the mean and sample standard deviation across three random seeds.

**Table 6. Main experiment results**

| Model | Test AUC (Mean ± SD) | Recorded Time per Tree (s, Mean ± SD) |
|---|---:|---:|
| XGBoost | 0.831164 ± 0.001017 | 0.180957 ± 0.013498 |
| sklearn GBDT | 0.828321 ± 0.000728 | 13.693213 ± 0.336326 |
| sklearn HistGB | 0.831379 ± 0.000691 | 0.059546 ± 0.001169 |

The three models achieve similar mean Test AUC values. HistGB records a slightly higher mean AUC than XGBoost, while conventional GBDT records a slightly lower value.

The observed differences are descriptive. Three runs per model do not establish statistical significance or formal performance equivalence.

HistGB is a supplementary modern histogram-based baseline. GBDT provides a conventional gradient boosting comparison, but its equivalence to the historical scikit-learn benchmark has not been established.

### 3.3 Paper vs. Ours

**Table 7. Comparison with the original paper**

| Metric | Paper | Ours (Mean ± SD) |
|---|---:|---:|
| XGBoost Test AUC | 0.8304 | 0.831164 ± 0.001017 |
| XGBoost time/tree (s) | 0.6841 | 0.180957 ± 0.013498 |
| sklearn reference vs. current GBDT Test AUC | 0.8302 | 0.828321 ± 0.000728 |
| sklearn reference vs. current GBDT time/tree (s) | 28.51 | 13.693213 ± 0.336326 |

Table 7 compares the same reported metrics but does not establish identical experimental settings.

**Table 8. Numerical differences from the paper**

| Metric | Signed difference | Absolute difference | Relative difference |
|---|---:|---:|---:|
| XGBoost Test AUC | +0.000764 | 0.000764 | +0.092% |
| XGBoost time/tree (s) | -0.503143 | 0.503143 | -73.548% |
| sklearn GBDT Test AUC | -0.001879 | 0.001879 | -0.226% |
| sklearn GBDT time/tree (s) | -14.816787 | 14.816787 | -51.970% |

Signed difference = Ours − Paper.

Absolute difference = magnitude of the signed difference.

Relative difference (%) = 100 × (Ours − Paper) / Paper.

The differences were calculated using the full-precision means from the final statistical CSV.

The training-time differences are numerical reference gaps only. They must not be interpreted as controlled speed improvements because the implementations, hardware and timing protocols are not fully matched.

HistGB has no direct counterpart in the original reference table and is therefore excluded from the direct Paper vs. Ours comparison.

### 3.4 Result Traceability

The final tables and figures are derived from existing experimental records.

**Table 9. Result sources**

| Reported result | Source |
|---|---|
| Original reference values | Chen and Guestrin (2016), Table 3 |
| Main model comparison | `results/summary/final_model_comparison.csv` |
| Per-seed results | `results/summary/final_seed_level_results.csv` |
| Maximum-depth statistics | `results/summary/final_depth_summary.csv` |
| Original experiment logs | `logs/xgboost/`, `logs/sklearn_gbdt/`, `logs/sklearn_histgb/` |
| Statistical calculations | `scripts/analyze_final_results.py` |
| Final figures | `scripts/plot_final_results.py` |

For example, the XGBoost seed-42 main result can be traced to:

- `results/xgboost/higgs_xgb_seed42.csv`
- `logs/xgboost/higgs_xgb_seed42.log`

The other seed records follow the corresponding model-specific naming conventions. Extension records are organized by maximum-depth subdirectories.

Additional validation evidence is preserved in:

- [XGBoost validation log](../logs/xgboost_validation_2026-12-02.log)
- [Extension validation log](../logs/extension_validation_2026-12-01.log)
- [Clean environment validation log](../logs/clean_environment_validation_2026-12-05.log)

## 4. Analysis of Discrepancies

### 4.1 Claim Verdicts

**Table 10. Assessment of the tested claims**

| Claim | Verdict | Evidence and qualification |
|---|---|---|
| Comparable predictive performance | Partially Supported | The recorded XGBoost mean AUC is close to the paper reference, and all three current implementations achieve similar AUC values |
| Higher training efficiency under comparable conditions | Inconclusive | XGBoost records lower time per tree than conventional GBDT, but timing scopes and computational configurations are not fully matched |

The predictive performance result provides partial support for the original classification claim. It does not establish exact equivalence of datasets, implementations or statistical performance.

The efficiency claim remains inconclusive. A controlled timing comparison is required to establish an implementation-level efficiency advantage.

### 4.2 Evidence-Based Discrepancy Analysis

The numerical discrepancies are quantified in Table 8.

The repository provides evidence for several differences between the current experiment and the historical benchmark:

1. **Dataset preparation:** The download script extracts the first one million HIGGS records. Exact equivalence to the original subset is not established.
2. **Model implementation:** Inspection of the current training scripts confirms that XGBoost's tree method and thread count are not explicitly configured. The modern scikit-learn implementations also differ from the historical benchmark.
3. **Timing protocol:** Source-code inspection confirms that XGBoost includes per-round AUC evaluation inside the timed interval, whereas the scikit-learn implementations measure model fitting only.
4. **Computational environment:** The original training environment reported in the README and the independently verified Colab environment differ. Neither establishes hardware equivalence to the original paper.
5. **Artifact consistency:** The initial XGBoost timing mismatch was resolved in the updated committed records, as supported by subsequent file-consistency checks.

These checks establish the presence of methodological differences, but they do not isolate or quantify the individual causal effect of each difference.

Independent controlled reruns would be needed to determine how much each factor contributes to the observed numerical gaps.

## 5. Extension Experiment — Maximum Tree Depth

### 5.1 Research Question and Design

How does maximum tree depth affect predictive performance and recorded training time?

The extension investigates whether increasing model capacity improves classification performance and whether additional depth produces diminishing gains.

The experiment varies maximum tree depth across 4, 6, 8 and 10 while retaining the dataset, seed-specific splitting procedure, learning rate and boosting budget within each implementation.

The existing depth-8 main experiment records serve as the reference condition. Depths 4, 6 and 10 use the extension records.

Each model-depth condition contains three seeds and 500 boosting rounds or iterations.

### 5.2 Extension Results

**Table 11. Maximum-depth extension statistics**

| Model | Depth | Test AUC (Mean ± SD) | Time/Tree (s, Mean ± SD) |
|---|---:|---:|---:|
| XGBoost | 4 | 0.816345 ± 0.001075 | 0.140343 ± 0.001294 |
| XGBoost | 6 | 0.826925 ± 0.000909 | 0.156688 ± 0.012831 |
| XGBoost | 8 | 0.831164 ± 0.001017 | 0.180957 ± 0.013498 |
| XGBoost | 10 | 0.832031 ± 0.000864 | 0.173789 ± 0.007987 |
| sklearn GBDT | 4 | 0.815172 ± 0.001101 | 6.663094 ± 0.075792 |
| sklearn GBDT | 6 | 0.824279 ± 0.000949 | 10.082652 ± 0.089739 |
| sklearn GBDT | 8 | 0.828321 ± 0.000728 | 13.693213 ± 0.336326 |
| sklearn GBDT | 10 | 0.829487 ± 0.000884 | 16.536146 ± 0.063429 |
| sklearn HistGB | 4 | 0.816089 ± 0.001267 | 0.021458 ± 0.000149 |
| sklearn HistGB | 6 | 0.826987 ± 0.000820 | 0.033817 ± 0.000334 |
| sklearn HistGB | 8 | 0.831379 ± 0.000691 | 0.059546 ± 0.001169 |
| sklearn HistGB | 10 | 0.831736 ± 0.001402 | 0.057948 ± 0.001412 |

![Effect of maximum tree depth on Test AUC](../results/figures/final_depth_auc_comparison.png)

**Figure 1. Effect of maximum tree depth on Test AUC.** Error bars represent sample standard deviation across three seeds. The vertical axis is truncated.

Figure 1 shows increasing mean Test AUC across the tested maximum-depth settings for all three models.

The mean AUC improvement between depths 8 and 10 is approximately 0.000866 for XGBoost, 0.001165 for GBDT and 0.000357 for HistGB.

These gains are smaller than the improvements observed between shallower depth settings, suggesting diminishing performance returns within the tested range.

![Effect of maximum tree depth on recorded training time](../results/figures/final_depth_time_comparison.png)

**Figure 2. Effect of maximum tree depth on recorded training time.** The vertical axis uses a logarithmic scale. Error bars represent sample standard deviation across three seeds.

As shown in Figure 2, GBDT records increasing training time across all four depth settings. XGBoost and HistGB record slightly lower mean training times at depth 10 than at depth 8.

The current results therefore do not support a universal claim that increasing maximum depth always increases measured training time.

### 5.3 Interpretation and Limitations

The extension indicates that increasing maximum tree depth can improve predictive performance within the tested configurations, while the additional AUC gain becomes smaller at greater depths.

However, identical boosting-round budgets do not necessarily imply identical computational costs.

HistGB retains a fixed max_leaf_nodes=255 constraint across all depth settings. This additional capacity constraint may influence the depth-10 results. Whether individual fitted trees reached this limit has not been established.

Actual runtime resource equivalence across depth conditions has not been independently verified.

The extension provides descriptive evidence about model capacity and recorded computational behavior, rather than a controlled efficiency benchmark.

## 6. Conclusion

**Overall verdict: Partially reproduced.**

The current HIGGS-1M experiments produce XGBoost classification performance numerically close to the reference result reported by Chen and Guestrin (2016).

The main and extension experiments provide three-seed statistical results, traceable experimental records and reproducible analysis scripts.

The maximum-depth extension suggests diminishing AUC gains at greater tested depths, while recorded timing trends vary across implementations.

The original training-efficiency claim remains inconclusive because the dataset selection, historical implementations, tree construction settings, hardware resources and timing protocols are not fully aligned.

Successful dependency installation and file-consistency validation do not replace independent full model retraining.

Therefore, the project establishes partial reproduction of the original predictive-performance result rather than complete experimental equivalence.

## 7. References

1. Chen, T., and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. https://doi.org/10.1145/2939672.2939785
2. XGBoost official repository. https://github.com/dmlc/xgboost
3. scikit-learn official repository. https://github.com/scikit-learn/scikit-learn
4. UCI Machine Learning Repository. HIGGS dataset.
5. MIAE01. Research Paper Replication Instruction, Academic Year 2026–2027.

The exact dataset citation and access information should be confirmed before final PDF submission.

## 8. Contribution Statement

- **Xinyi Zhang (2260031561):** Overall project planning, experimental design, reproduction protocol, record validation, independent environment verification, repository integration, three-model statistical integration, extension summaries, final visualizations, documentation and report coordination.
- **Qiongwen Zhang (2260032491):** Dataset preparation, XGBoost and scikit-learn implementations, main and extension experimental training, original result records and logs, dependency corrections and original training environment documentation.
- **ZHANG YU (2260032265):** Original preliminary statistical analysis framework, preliminary analysis materials, visualizations and model comparison work.

The contribution statement reflects the currently documented work and should be confirmed by all members before final submission.

## 9. AI Usage Statement

ChatGPT assisted the project integration workstream with experimental planning, code generation, debugging, statistical analysis implementation, validation workflows, documentation drafting and interpretation.

The final statistical analysis used committed experimental records. AI-generated suggestions were not treated as new experimental measurements.

The project members remain responsible for code execution, verification of numerical results, scientific interpretation and the accuracy of the submitted report.

Additional AI usage by individual members must be confirmed before final PDF submission.

---

**Before final PDF submission:** Confirm the group number and required filename, complete the dataset citation, confirm individual contributions and AI disclosures, review applicable upstream license notices, and reconcile the final report with the submitted repository version.
