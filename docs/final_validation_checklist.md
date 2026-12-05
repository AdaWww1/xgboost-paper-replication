# Final Code Readiness and Validation Checklist

**Course:** MIAE01 – Machine Learning Programming and Tools  
**Project:** XGBoost: A Scalable Tree Boosting System (KDD 2016), Section 6.3 / Table 3  
**Maintainer:** Xinyi Zhang (2260031561), project planning and integration  
**Snapshot date:** December 5, 2026
**Extension records checked:** integration/final-readiness-review at `b9422bfc4d1459275f78f177e8455b57960896fe` (December 1, 2026)

> This is an internal *acceptance checklist*, not a claim that the remaining experiments are complete. A checked item requires linked evidence. Do not mark an experiment as verified merely because a script or CSV exists.

## 1. Deadlines and release rule

| Milestone | Deadline | Required action |
|---|---|---|
| Weekly GitHub check | November 29, 2026, 23:59 | Ensure each member's meaningful work is pushed with student ID and full name in the commit message |
| Final GitHub check | December 6, 2026, 23:59 | Finish and verify code, merge approved work into main, and tag the final commit `v1.0` |
| Final report | December 15, 2026 | Submit one English PDF through Moodle under the announced group-number filename |
| Final presentation | December 12, 2026 (tentative, per assignment) | Check the separate Presentation Instruction and subsequent announcements |

**Release gate:** Create `v1.0` only after the final main commit is inspected. A Git tag points to a specific commit; it does not validate the experiments by itself.

## 2. Current repository snapshot — pending final acceptance

| Item | Repository evidence | Status on December 5 | Next action / owner |
|---|---|---|---|
| XGBoost multi-seed implementation | `scripts/train_higgs.py`; `results/xgboost/`; `logs/xgboost/` | Results and logs for seeds 42, 123 and 2026 are committed. Independent clean-environment reruns remain pending. | B executes and documents reruns; Xinyi reviews |
| XGBoost file consistency | `scripts/validate_results.py`; per-seed CSVs, 500-round curves, logs, ROC files and `logs/xgboost_validation_2026-12-02.log` | **PASS: 3/3** in Google Colab on December 2. All three seeds passed the implemented file-consistency checks. Dated validation evidence is committed. This does not prove independent model retraining. | Xinyi retains validation evidence; B performs independent reruns |
| XGBoost preliminary statistics | `results/raw/xgb_preliminary_seed_results.csv`; `results/summary/model_summary.csv` | Updated from the three latest seed records. Mean Test AUC: 0.831164 ± 0.001017. Mean time per tree: 0.180957 ± 0.013498 seconds. Total training time in the analysis input is derived by multiplying time per tree by 500, not independently measured. | Xinyi maintains synchronization; C reviews the statistical interpretation |
| sklearn HistGB implementation | `scripts/train_sklearn_histgb.py`; `results/sklearn_histgb/`; `logs/sklearn_histgb/` | Three-seed CSV results and logs are committed. This is a modern histogram-based baseline, not an exact reproduction of the 2016 scikit-learn benchmark. | B verifies configuration and reruns; C reviews comparison |
| sklearn GBDT implementation | `scripts/train_sklearn.py`; `results/sklearn_gbdt/`; `logs/sklearn_gbdt/` | Three-seed results and logs are committed using `GradientBoostingClassifier`, with 500 estimators, learning rate 0.1 and maximum depth 8. Independent reruns and full comparison review remain pending. | B verifies experiment settings; C includes the model in the comparison |
| Three-model basic file checks | Latest XGBoost, HistGB and GBDT CSV and log records | **PASS: 9/9** in Google Colab on November 29. These were basic checks of seed, round count and final CSV/log metrics. They do not replace full independent reruns or comprehensive model validation. | Xinyi retains evidence; B performs further verification |
| Model comparison and paper reference | C's PR #5 and `docs/preliminary_results_analysis.md` | PR #5 is open and currently focuses on XGBoost versus HistGB. The newly committed GBDT results still need to be incorporated into the formal comparison. | C updates analysis; Xinyi reviews claims and limitations |
| Environment reproducibility | `requirements.txt`; `logs/clean_environment_validation_2026-12-05.log` | **PASS:** Pinned dependencies installed successfully in an isolated Google Colab environment on December 5. All five libraries imported successfully, pip check reported no broken requirements, and both validation scripts passed (3/3 and 27/27). Original training environment remains unverified. | B corrected dependencies; Xinyi independently verified installation and documented evidence |
| Tree construction and computational settings | `scripts/train_higgs.py`; `scripts/train_sklearn.py` | XGBoost tree method and CPU thread configuration are not explicitly established. Timing boundaries also differ between XGBoost training and sklearn model fitting. Direct efficiency equivalence has not been established. | B documents settings; Xinyi reviews comparability |
| Maximum-depth extension | `scripts/validate_extension_results.py`; `logs/extension_validation_2026-12-01.log`; extension CSVs and training logs | All 27 extension records passed file-consistency validation on December 1 (27/27 PASS). Statistical interpretation and independent retraining remain pending. | B provides experiment records; Xinyi validates; C completes statistical analysis and interpretation |
| Final report and acceptance documentation | PR #4: `docs/final_validation_checklist.md` and `docs/final_report_working_draft.md` | Working documents exist but require updates based on the November 29 experiment outputs and validation evidence. | Xinyi updates and integrates |

**Current acceptance position:** XGBoost file-level consistency (3/3 PASS), three-model basic CSV/log checks (9/9 PASS), maximum-depth extension file-consistency validation (27/27 PASS), and independent clean-environment installation and dependency verification have been completed. Independent model retraining, verification of the original training environment, controlled model comparison and statistical interpretation of the extension results remain outstanding. Do not describe the overall paper reproduction as complete.

## 3. Mandatory acceptance gates — priority P0

- [ ] **P0.1: Matching XGBoost records.** For each seed 42, 123 and 2026, the result CSV, log, 500-round training/validation AUC curve and ROC figure belong to the corresponding experimental run. Record the actual seed/configuration in the logs or run metadata. **Owner: B.**
- [x] **P0.2: XGBoost validation succeeds.** From an unchanged checkout at source commit `aa787f9`, ran `python scripts/validate_results.py` in Google Colab on December 2, 2026 and obtained **3/3 PASS**. Evidence: [`logs/xgboost_validation_2026-12-02.log`](../logs/xgboost_validation_2026-12-02.log). This is file-consistency validation, not independent model retraining. **Owner: Xinyi.**
- [ ] **P0.3: Complete baseline artifacts.** Commit all scikit-learn per-seed result CSVs and logs, identify model class and hyperparameters, and verify AUC and timing consistency. Existing `validate_results.py` checks XGBoost only; scikit-learn needs its own checks. **Owner: B; Xinyi reviews.**
- [ ] **P0.4: Fair comparison.** Use the same dataset and the same seed-specific train/test split for both models. Record both models' actual computational resources, number of fitted boosting stages/trees, and exact timing boundaries. Explain any unmatched training/validation evaluations. **Owner: B and C.**
- [ ] **P0.5: Distinguish baseline variants.** `HistGradientBoostingClassifier` is a modern histogram-based baseline, not automatically equivalent to the original paper's scikit-learn benchmark. Add a closer baseline only if feasible; otherwise label comparisons and their limitations correctly. **Owner: B, with Xinyi reviewing the claim.**
- [x] **P0.6: Fresh environment reproducibility.** The pinned dependency file was corrected by B and independently verified by Xinyi in an isolated Google Colab environment on December 5, 2026, using source commit `87f17ca`. Dependency installation, library imports, pip check and both validation scripts passed. Python/library versions, OS, CPU and memory were recorded. Evidence: [`logs/clean_environment_validation_2026-12-05.log`](../logs/clean_environment_validation_2026-12-05.log). This verifies the validation environment, not the original training environment or independent model retraining. **Owners: B and Xinyi.**
- [ ] **P0.7: Final paper comparison.** Report Test AUC and time/tree mean ± sample SD over at least three valid seeds; provide Paper vs. Ours values and absolute/relative gaps; link each number to committed artifacts. Do not present the old timing numbers as validated. **Owner: C; Xinyi reviews.**

## 4. Report requirements — priority P1

- [ ] **P1.1: Claim verdicts.** For each tested claim, choose Supported / Partially Supported / Not Supported / Inconclusive, supported by specific figures and logs.
- [ ] **P1.2: Discrepancy evidence.** Quantify absolute and relative differences. Where explanations are uncertain, describe them as hypotheses. Perform a controlled check when feasible.
- [ ] **P1.3: Extension.** Experimental records for max_depth = 4, 6 and 10 across all three models and three seeds have passed file-consistency validation (27/27 PASS). The depth-8 main experiments provide the reference condition. Statistical summaries, figures, computational comparability checks and interpretation remain pending. **Owner: C; Xinyi reviews.**
- [ ] **P1.4: Provenance and license.** Document library repositories/versions, starting commit or revision where applicable, any copied/modified upstream source, licenses, and an accurate modified-file list.
- [ ] **P1.5: Writing requirements.** Number tables/figures; include citations, group contribution statement, and an accurate AI usage statement.
- [ ] **P1.6: Separate submission.** Produce the English final report PDF with the exact course group-number filename. The project group number is **not yet confirmed in this checklist**.

## 5. Suggested evidence manifest

| Evidence | File or record to inspect | Acceptance rule |
|---|---|---|
| XGBoost per-run metrics | `results/xgboost/higgs_xgb_seed{seed}.csv` | Correct model, seed, round count, numeric AUC and positive timing |
| XGBoost per-run log | `logs/xgboost/higgs_xgb_seed{seed}.log` | All 500 rounds and final metrics agree with the CSV and curve records |
| XGBoost curves | `results/xgboost/higgs_xgb_seed{seed}_curve.csv` | 500 ordered iterations consistent with the corresponding log |
| HistGB per-run metrics | `results/sklearn_histgb/higgs_sklearn_histgb_seed{seed}.csv` | Metrics agree with the corresponding training log |
| HistGB per-run log | `logs/sklearn_histgb/higgs_sklearn_histgb_seed{seed}.log` | Seed, model configuration and final metrics are traceable |
| GBDT per-run metrics | `results/sklearn_gbdt/higgs_sklearn_gbdt_seed{seed}.csv` | Metrics agree with the corresponding training log |
| GBDT per-run log | `logs/sklearn_gbdt/higgs_sklearn_gbdt_seed{seed}.log` | Seed, model configuration and final metrics are traceable |
| GBDT curves | `results/sklearn_gbdt/higgs_sklearn_seed{seed}_curve.csv` | 500 ordered iterations consistent with the corresponding experimental records |
| XGBoost statistical summary | `results/summary/model_summary.csv` | Recomputed from validated XGBoost per-seed records |
| Three-model comparison | Final analysis outputs provided by C | Mean and sample standard deviation across three seeds, with traceable source records |
| Figures and conclusions | `results/figures/`, `docs/preliminary_results_analysis.md` | Values match validated summaries and limitations are stated |
| Extension validation script | `scripts/validate_extension_results.py` | All 27 extension records pass the implemented file-consistency checks |
| Extension validation evidence | `logs/extension_validation_2026-12-01.log` | Recorded validation result, date, scope and source commit are traceable |
| Environment manifest | `requirements.txt`; `logs/clean_environment_validation_2026-12-05.log` | Clean installation, pinned versions, dependency consistency, library imports and validation script execution verified |
| Final commit | main SHA + `v1.0` tag | Tag points to the inspected and accepted main commit |
| XGBoost validation evidence | `logs/xgboost_validation_2026-12-02.log` | Dated 3/3 PASS output and source commit recorded; file-consistency validation only |

File-level consistency checks do not establish independent experimental reproducibility or controlled timing equivalence.

## 6. Validation workflow after B updates the results

Run from the repository root:

~~~bash
git switch main
git pull origin main
python scripts/validate_results.py
~~~

**Stop if validation fails.** Do not overwrite old result CSVs or regenerate summary plots using unmatched records.

After XGBoost validation succeeds and the baseline records have been checked, rerun the existing analysis pipeline:

~~~bash
python scripts/sync_analysis_data.py
python scripts/analyze_results.py results/raw/xgb_preliminary_seed_results.csv
python scripts/plot_results.py
~~~

The current analysis pipeline is XGBoost-focused; a final three-model comparison and depth-extension summary require additional validated inputs and analysis from C. These commands alone do not train any model.

Following successful clean-environment dependency verification, the remaining independent model retraining can be performed using the following script entry points:

~~~bash
python -m pip install -r requirements.txt
python scripts/download_higgs.py
python scripts/train_higgs.py
python scripts/train_sklearn_histgb.py
python scripts/train_sklearn.py
~~~

The HIGGS raw download is large (approximately 2.7 GB compressed according to the download script). Record real runtime and machine resources; do not invent expected times. Run the full pipeline on a machine with sufficient data storage and memory.

## 7. Known integration hazards

1. Dependency installation has been verified in an isolated environment. The original training environment, runtime configuration and independent model retraining remain unverified.
2. Existing sklearn logs contain final metrics but do not by themselves establish a complete, independently reproducible experiment configuration.
3. The `c-analysis-verification` branch includes edits to `scripts/train_higgs.py`; C should migrate only reviewed analysis changes to a clean branch based on the latest main.
4. The `v1.0` tag is a **finalization step**, not a substitute for a validation pass.

## 8. Responsibility, review, and final sign-off

| Member | Responsibilities | Evidence for sign-off |
|---|---|---|
| Qiongwen Zhang (2260032491), B | Data preparation, XGBoost/sklearn scripts, reruns, environment, original outputs | Runnable code, validated CSVs/logs, parameter/environment record |
| ZHANG YU (2260032265), C | Statistical comparison, figures, depth-extension analysis, discrepancy evidence | Recomputable tables/plots and analysis narrative |
| Xinyi Zhang (2260031561) | Experimental design, verification, coordination, final documentation, PR review, release tagging | Independent validation output, reviewed PRs, reconciled report and final SHA |

**Final acceptance:** Confirm the P0 gates, review the final diffs on main, then create `v1.0` on the accepted commit before the December 6 GitHub check. If any critical gate remains unresolved, record the limitation honestly rather than silently claiming completion.

## 9. References

- MIAE01, *Research Paper Replication Instruction*, academic year 2026–2027, Sections 1 and 3.
- Chen, T. and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016. https://arxiv.org/abs/1603.02754
- Internal project files: `docs/replication_plan.md`, `README.md`, and the linked scripts/results/logs.
