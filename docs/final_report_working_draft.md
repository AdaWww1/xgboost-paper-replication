# Final Report Working Draft — XGBoost Paper Replication

**Course:** MIAE01 – Machine Learning Programming and Tools  
**Paper:** Tianqi Chen and Carlos Guestrin, *XGBoost: A Scalable Tree Boosting System* (KDD 2016)  
**Reproduction target:** Section 6.3, Table 3, HIGGS-1M classification  
**Draft owner / integration:** Xinyi Zhang (2260031561)  
**Status:** Working draft created November 29, 2026. **Not final; experiment results and verdicts are awaiting validation.**

> This Markdown file is a report assembly workspace. It is not the submitted English PDF. Replace each `[TO VERIFY]` or `[PENDING]` field using actual repository logs before final submission. Preserve the distinction between the paper's 2016 setup and the team's modern implementations.

## 1. Introduction and Claims

### 1.1 Background

Gradient tree boosting is a widely used method for supervised learning. Chen and Guestrin (2016) introduced XGBoost as a scalable tree boosting system with algorithmic and systems-level optimizations. Their paper evaluates both predictive quality and computational efficiency.

This project investigates a selected classification experiment rather than attempting to reproduce every component or dataset in the paper. The study focuses on the HIGGS-1M comparison reported in Section 6.3, Table 3, with particular attention to test area under the ROC curve (Test AUC) and average training time per tree.

### 1.2 Tested Claims

**Claim 1 — Predictive performance:** Under a comparable classification configuration, XGBoost achieves Test AUC similar to the scikit-learn tree boosting baseline.

**Claim 2 — Training efficiency:** Under a comparable configuration, XGBoost offers lower training time per tree than the paper's scikit-learn baseline.

These are hypotheses to test, **not established conclusions of this reproduction**. The original Table 3 reference values copied into the existing replication plan are reproduced below; confirm them against the source paper before final PDF submission.

| Model in the 2016 reference table | Test AUC | Time per tree (s) |
|---|---:|---:|
| XGBoost | 0.8304 | 0.6841 |
| scikit-learn | 0.8302 | 28.51 |

**Scope:** HIGGS-1M binary classification with up to 500 boosting rounds, a maximum tree depth of 8, and learning rate 0.1. Replication of the original R.gbm and column-subsampling variants is outside the initial scope. Computational differences may prevent a strictly matched reproduction; such differences must be itemized rather than concealed.

## 2. Reproduction Setup

### 2.1 Code and data provenance

- Original paper: Chen and Guestrin (2016), https://arxiv.org/abs/1603.02754.
- Upstream XGBoost: https://github.com/dmlc/xgboost.
- Upstream scikit-learn: https://github.com/scikit-learn/scikit-learn.
- Team project: https://github.com/AdaWww1/xgboost-paper-replication.
- Current model implementations: `scripts/train_higgs.py` (XGBoost), `scripts/train_sklearn_histgb.py` (HistGradientBoostingClassifier), and `scripts/train_sklearn.py` (GradientBoostingClassifier).
- Local data preparation: `scripts/download_higgs.py`.
- Implementation approach: The project uses the Python APIs of XGBoost and scikit-learn rather than reimplementing their underlying algorithms.
- Third-party licenses: XGBoost is distributed under Apache-2.0, and scikit-learn under BSD-3-Clause.
- Exact installed package versions, corresponding upstream releases and any directly copied or modified upstream source code remain subject to verification.
- Detailed code provenance, official license references and the project-specific script inventory are documented in [code_provenance.md](code_provenance.md).

The local data script downloads the original HIGGS CSV archive from UCI and writes the **first 1,000,000 rows** into `data/HIGGS_1M.csv`. This is not necessarily the same subset-selection procedure as in the original paper.

### 2.2 Task, splitting, and model parameters

The data consists of a binary target and 28 numerical features. The current scripts use an approximately 70% training, 15% validation, and 15% test split. Within each of the seeds 42, 123, and 2026, the split is generated with `train_test_split`.

| Variable | Current team implementation | Verification needed |
|---|---|---|
| Dataset | First 1,000,000 HIGGS rows | Document original paper's sampling procedure |
| Features | 28 numeric inputs | Check source data and processing |
| Data splits | Train/validation/test = 70/15/15 | Document original paper's split |
| Seeds | 42, 123, 2026 | Confirm actual seeds of every committed run |
| XGBoost rounds | 500 | Check actual completed rounds |
| XGBoost max_depth | 8 | Check logs/settings |
| XGBoost eta | 0.1 | Check logs/settings |
| XGBoost objective | binary:logistic | Check implementation |
| XGBoost tree_method | Not explicitly set in current script | Verify actual backend setting; compare with paper |
| XGBoost nthread | Not explicitly set in current script | Record thread count and hardware |
| sklearn HistGB model | HistGradientBoostingClassifier | Modern supplementary baseline |
| sklearn HistGB parameters | 500 iterations, depth 8, learning rate 0.1, max_leaf_nodes 255, l2_regularization 1.0, early_stopping=False | Confirm actual fitted iterations |
| sklearn GBDT model | GradientBoostingClassifier | Conventional gradient boosting baseline; historical equivalence not established |
| sklearn GBDT parameters | 500 estimators, depth 8, learning rate 0.1 | Confirm actual fitted estimators |
| GBDT preprocessing | Median imputation | Document preprocessing differences |

The existing XGBoost training-time calculation measures elapsed wall time for `xgb.train()`, including per-round training and validation AUC evaluation. Both scikit-learn implementations measure the elapsed time of `model.fit()` only. These timing scopes differ, and CPU resource usage has not been fully verified. Therefore, the recorded training times should not be interpreted as a controlled efficiency comparison.

### 2.3 Environment record — complete after B provides evidence

| Property | Verified value | Evidence |
|---|---|---|
| Operating system | [PENDING] | [B: capture runtime output] |
| Python | [PENDING] | [B: `python --version`] |
| XGBoost | [PENDING] | [B: installed version] |
| scikit-learn | [PENDING] | [B: installed version] |
| NumPy, pandas, matplotlib | [PENDING] | [B: installed versions] |
| CPU model / available threads | [PENDING] | [B: machine record] |
| Memory | [PENDING] | [B: machine record] |
| Training runtime (per model/seed) | [PENDING] | [B: measured log] |
| Tested clean install / command | [PENDING] | [B: fresh Colab or conda execution] |

**Do not substitute version strings from an unverified requirements file for installed versions.** The current `requirements.txt` needs syntax repair and environment testing.

### 2.4 Deviations from the original paper

| Item | Original setup / reference | Team setup | Reason and consequence |
|---|---|---|---|
| HIGGS subset selection | Randomly selected subset (Sections 6.2 and 6.3) | First 1,000,000 HIGGS records | Simplified data preparation; sample composition may differ |
| Train/test protocol | Exact split for Table 3 not explicitly reported | 70/15/15 train/validation/test | Supports validation monitoring but limits direct comparability |
| Input features | 28 numerical features | 28 numerical features | Consistent with the original dataset |
| Boosting rounds | 500 trees | 500 rounds or iterations | Matches the intended experimental budget |
| Maximum tree depth | 8 | 8 in the main experiments | Matches the original setting |
| Learning rate | 0.1 | 0.1 | Matches the original setting |
| Column subsampling | None for the main Table 3 reference | Not explicitly configured in the XGBoost script | Actual runtime configuration requires verification |
| XGBoost tree construction | Exact greedy algorithm | Tree method not explicitly configured | Algorithmic equivalence has not been established |
| scikit-learn baseline | Exact greedy tree boosting implementation | HistGradientBoostingClassifier and GradientBoostingClassifier | HistGB is a modern supplementary baseline; GBDT provides a conventional comparison |
| Software versions | Historical implementations used in the 2016 study | Modern libraries; exact versions pending | Implementation and optimization differences may affect results |
| Hardware | Dell PowerEdge R420, two eight-core Intel Xeon E5-2470 CPUs at 2.3 GHz, 64 GB RAM | [PENDING] | Hardware equivalence has not been established |
| CPU resources | All available cores unless otherwise specified, subject to implementation capabilities | Thread configuration not explicitly established | Direct efficiency comparisons require qualification |
| Timing protocol | Time per tree reported in Table 3; detailed timing boundaries not explicitly reported | XGBoost training includes per-round AUC evaluation; sklearn measures model.fit() only | Timing scopes differ across current implementations |
| Random seeds | Not explicitly reported for Table 3 | 42, 123, 2026 | Added repeated-run statistics |

The original experimental settings and reference results were verified against Sections 6.2 and 6.3 and Table 3 of Chen and Guestrin (2016). Matching selected hyperparameters does not establish full experimental equivalence because data selection, tree construction methods, computational resources and timing protocols may differ.

## 3. Results — insert only validated evidence

### 3.1 Experimental Record Validation

An initial file-consistency audit was performed in Google Colab on November 26, 2026. All three XGBoost records failed the training-time consistency check because the result CSV files did not match the corresponding training logs.

Following the updated experimental outputs and the reorganization of the repository directories, a second validation was performed on November 29, 2026.

The updated `scripts/validate_results.py` successfully checked all three XGBoost seeds, including result records, training logs, 500-round AUC curves, and required ROC files.

**XGBoost validation result: 3/3 PASS.**

| Seed | Test AUC | Time per Tree (s) | Validation |
|---|---:|---:|---|
| 42 | 0.832240 | 0.167069 | PASS |
| 123 | 0.830218 | 0.194028 | PASS |
| 2026 | 0.831036 | 0.181775 | PASS |

A separate basic CSV/log consistency check was also performed for XGBoost, sklearn HistGB, and sklearn GBDT across the same three random seeds.

**Three-model basic consistency result: 9/9 PASS.**

The latest XGBoost records were then successfully processed using the data synchronization, statistical analysis, and visualization scripts.

The updated XGBoost results were:

- Mean Test AUC: 0.831164
- Sample standard deviation of Test AUC: 0.001017
- Mean time per tree: 0.180957 seconds
- Sample standard deviation of time per tree: 0.013498 seconds

Total training times in the preliminary analysis input were derived from time per tree multiplied by 500 boosting rounds, rather than independently measured.

These results establish consistency among the committed experimental artifacts and successful execution of the analysis pipeline.

However, file-level validation does not replace independent model retraining or fresh-environment reproducibility testing. These additional checks remain pending.

### 3.2 Three-Model Statistical Summary

The latest committed experimental records cover three models across three random seeds: 42, 123 and 2026.

All three implementations use 500 boosting rounds or iterations, a maximum tree depth of 8, and a learning rate of 0.1. The same seed-specific data splitting procedure is used.

The results below report the mean and sample standard deviation across the three runs.

| Model | Test AUC (Mean ± SD) | Time per Tree (s, Mean ± SD) |
|---|---:|---:|
| XGBoost | 0.831164 ± 0.001017 | 0.180957 ± 0.013498 |
| sklearn GBDT | 0.828321 ± 0.000728 | 13.693213 ± 0.336326 |
| sklearn HistGB | 0.831379 ± 0.000691 | 0.059546 ± 0.001169 |

**Model implementation details:**

- XGBoost: `xgb.train()` with maximum depth 8, learning rate 0.1 and 500 boosting rounds.
- sklearn GBDT: `GradientBoostingClassifier` with 500 estimators, maximum depth 8 and learning rate 0.1.
- sklearn HistGB: `HistGradientBoostingClassifier` with 500 iterations, maximum depth 8, 255 maximum leaf nodes, L2 regularization of 1.0 and early stopping disabled.

The sklearn GBDT implementation provides a conventional gradient boosting baseline. However, it has not been verified as an exact reproduction of the historical scikit-learn implementation used in the original paper.

HistGB is included as a supplementary modern histogram-based baseline rather than an equivalent reproduction of the original benchmark.

**Validation status:**

The XGBoost records passed the implemented file-consistency validation for all three seeds (3/3 PASS). A separate basic CSV/log consistency check across the three models also passed (9/9 PASS).

These checks establish consistency of the committed records but do not demonstrate independent experimental reproducibility.

**Timing limitations:**

The reported time-per-tree values are descriptive measurements rather than a fully controlled efficiency comparison. XGBoost training time includes evaluation on training and validation data during boosting, whereas the sklearn scripts measure the model fitting operation without including the subsequent staged AUC calculations.

CPU thread settings, hardware conditions and complete environment information have not yet been fully established. Therefore, the observed timing differences should not be interpreted as definitive model speedup ratios.

The results provide preliminary evidence for comparing predictive performance and computational behavior. Further controlled experiments and independent reruns are required before drawing final conclusions.

### 3.3 Paper vs. Ours (placeholder)

| Metric | Paper result | Our validated result | Absolute difference | Relative difference | Same setting? |
|---|---:|---:|---:|---:|---|
| XGBoost Test AUC | 0.8304 | [PENDING] | [PENDING] | [PENDING] | [TO VERIFY] |
| XGBoost time/tree (s) | 0.6841 | [PENDING] | [PENDING] | [PENDING] | [TO VERIFY] |
| Original-paper-aligned sklearn AUC | 0.8302 | [PENDING] | [PENDING] | [PENDING] | [TO VERIFY] |
| Original-paper-aligned sklearn time/tree (s) | 28.51 | [PENDING] | [PENDING] | [PENDING] | [TO VERIFY] |

For each result, compute **signed difference** = Ours − Paper, **absolute difference** = |Ours − Paper|, and **relative difference (%)** = 100 × (Ours − Paper)/Paper. Explain both magnitude and sign. Only compare numerically across unmatched environments with clear qualification.

### 3.4 Figures and traceability

- **Figure 1:** Test AUC comparison across matched models/seeds — [C TO PROVIDE].
- **Figure 2:** Training time per tree comparison with hardware/timing caveats — [C TO PROVIDE].
- **Figure 3:** Train/validation AUC learning curves — [C TO PROVIDE / VALIDATE].
- **Traceability table:** For every table cell or plotted series, cite the exact per-seed CSV/log filename, validated commit SHA and generating script — [C TO PROVIDE].

## 4. Analysis of Discrepancies

### 4.1 Verdicts

| Tested claim | Verdict | Required evidence |
|---|---|---|
| Claim 1: Similar classification quality | **[PENDING: choose Supported / Partially Supported / Not Supported / Inconclusive]** | Validated AUC comparison with same split and matched model setup |
| Claim 2: Training efficiency advantage | **[PENDING: choose verdict]** | Validated timing on comparable hardware and timing boundaries |

The current records are insufficient for a final efficiency verdict.

### 4.2 Evidence-backed explanations

Potential contributors to observed differences include sample selection, data partitioning, the XGBoost tree-construction backend, historical versus current library implementations, and hardware/timing protocols. These are **possible explanations**, not proven causes. C should support at least the main explanation with controlled checks or reruns whenever feasible, and quantify how each measured change affects AUC or time/tree.

## 5. Extension — maximum tree depth

**Question:** How does maximum tree depth affect the accuracy–training-time trade-off on HIGGS-1M?

**Planned design:** Change `max_depth` only, with candidate values 4, 6, 8, and 10. Keep dataset sampling, split procedure, learning rate, boosting rounds, random seeds and computational environment matched across conditions. The final study must record actual runs rather than inferred values.

| max_depth | Seeds | Mean Test AUC ± SD | Mean time/tree ± SD | Actual budget / notes |
|---|---|---|---|---|
| 4 | 42, 123, 2026 | [PENDING] | [PENDING] | [PENDING] |
| 6 | 42, 123, 2026 | [PENDING] | [PENDING] | [PENDING] |
| 8 | 42, 123, 2026 | [PENDING] | [PENDING] | [PENDING] |
| 10 | 42, 123, 2026 | [PENDING] | [PENDING] | [PENDING] |

**Interpretation:** [C TO WRITE using validated measurements]. If reduced-scale experiments become necessary, document the scale and explain which comparisons remain valid.

## 6. Conclusion — complete after validation

**One-sentence overall verdict:** [PENDING: Reproduced / Partially reproduced / Not reproduced, supported by final evidence].

Summarize lessons about artifact consistency, controlled model comparisons, dependency pinning, and the challenges of comparing present-day implementations against older published benchmarks. Avoid definitive speedup claims until timing evidence is validated.

## 7. References

1. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of KDD 2016. https://arxiv.org/abs/1603.02754
2. XGBoost project repository. https://github.com/dmlc/xgboost
3. scikit-learn project repository. https://github.com/scikit-learn/scikit-learn
4. UCI Machine Learning Repository, HIGGS dataset. [Add exact dataset citation and access information.]
5. MIAE01. *Research Paper Replication Instruction*, 2026–2027.

## 8. Contribution Statement — verify with the group before submission

- **Xinyi Zhang (2260031561):** Overall experimental planning, reproduction protocol, validation and integration workflows, README and report coordination.
- **Qiongwen Zhang (2260032491):** Dataset preparation, training implementations, primary experimental runs, model outputs, environment verification. **[Update with verified final contributions.]**
- **ZHANG YU (2260032265):** Statistical analysis scripts, preliminary visualizations, comparison and extension analysis. **[Update with verified final contributions.]**

Contribution claims must match members' Git histories and actual work.

## 9. AI Usage Statement — truthful disclosure required

**Draft for the team's review (edit to match actual uses):** "AI assistance was used for drafting and improving documentation, structuring the reproduction plan, and assisting with validation/checklist design. All experimental results, code execution, numerical analysis and scientific claims are the responsibility of the group and must be independently reviewed and verified. AI-generated suggestions were not treated as experimental evidence."

**[TO CONFIRM WITH EACH MEMBER]:** Tools used, whether AI assisted with code, analysis or report text, and what human verification took place. Do not imply manual independence for work that used AI; do not claim tools were used by members unless confirmed.

---

**Before PDF export:** Reconcile every placeholder; verify all numbers against final GitHub logs and version-tagged code; number/cite figures and tables in the narrative; confirm group number and required filename; check the separate Presentation Instruction for slides.
