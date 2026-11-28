# Final Code Readiness and Validation Checklist

**Course:** MIAE01 – Machine Learning Programming and Tools  
**Project:** XGBoost: A Scalable Tree Boosting System (KDD 2016), Section 6.3 / Table 3  
**Maintainer:** Xinyi Zhang (2260031561), project planning and integration  
**Snapshot date:** November 29, 2026  
**Baseline checked:** main at \`006e2fa5f469\` (November 28, 2026)

> This is an internal *acceptance checklist*, not a claim that the remaining experiments are complete. A checked item requires linked evidence. Do not mark an experiment as verified merely because a script or CSV exists.

## 1. Deadlines and release rule

| Milestone | Deadline | Required action |
|---|---|---|
| Weekly GitHub check | November 29, 2026, 23:59 | Ensure each member's meaningful work is pushed with student ID and full name in the commit message |
| Final GitHub check | December 6, 2026, 23:59 | Finish and verify code, merge approved work into main, and tag the final commit \`v1.0\` |
| Final report | December 15, 2026 | Submit one English PDF through Moodle under the announced group-number filename |
| Final presentation | December 12, 2026 (tentative, per assignment) | Check the separate Presentation Instruction and subsequent announcements |

**Release gate:** Create \`v1.0\` only after the final main commit is inspected. A Git tag points to a specific commit; it does not validate the experiments by itself.

## 2. Current repository snapshot — not yet accepted

| Item | Evidence currently in main | Status on November 29 | Next action / owner |
|---|---|---|---|
| XGBoost multi-seed implementation | \`scripts/train_higgs.py\` iterates seeds 42, 123, 2026 | Implemented; independent rerun pending | B executes; Xinyi reviews |
| XGBoost file consistency | \`scripts/validate_results.py\`, results and logs for all three seeds | **FAIL: 0/3** in Colab validation on November 26; time/tree conflicts | B reconciles same-run artifacts; Xinyi reruns validator |
| XGBoost preliminary statistics | \`results/raw/xgb_preliminary_seed_results.csv\` and \`results/summary/model_summary.csv\` | Provisional only; time values derived from earlier CSVs | C recalculates *after* validation passes |
| scikit-learn HistGB implementation | \`scripts/train_sklearn_histgb.py\` | Script exists; modern comparison, not a strict copy of the paper's baseline | B confirms baseline protocol |
| scikit-learn outputs | Three \`logs/higgs_sklearn_seed*.log\` files | No matching \`results/higgs_sklearn_seed*.csv\` committed to main | B supplies CSVs and execution settings |
| Environment | \`requirements.txt\` | Format/version compatibility not verified; not suitable for direct pip installation as written | B repairs and tests |
| Tree construction and compute | XGBoost currently omits explicit tree_method and nthread | Paper-setting alignment not established | B documents or runs controlled comparison |
| Learning curves and statistical discussion | \`c-analysis-verification\` contains pending work | Branch diverged from main; contains training script edits | C ports analysis-only changes onto latest main |
| Maximum depth extension | \`docs/replication_plan.md\` proposes 4, 6, 8, 10 | Planned, not completed | B runs; C analyses |
| Report | Draft material in docs and preliminary tables | No validated final comparison or verdict | Xinyi integrates after B/C evidence |

## 3. Mandatory acceptance gates — priority P0

- [ ] **P0.1: Matching XGBoost records.** For each seed 42, 123 and 2026, the result CSV, log, 500-round training/validation AUC curve and ROC figure belong to the corresponding experimental run. Record the actual seed/configuration in the logs or run metadata. **Owner: B.**
- [ ] **P0.2: XGBoost validation succeeds.** From an unchanged checkout, run \`python scripts/validate_results.py\` and obtain **3/3 PASS**. Preserve the dated terminal output or validation evidence. **Owner: Xinyi; B fixes failures.**
- [ ] **P0.3: Complete baseline artifacts.** Commit all scikit-learn per-seed result CSVs and logs, identify model class and hyperparameters, and verify AUC and timing consistency. Existing \`validate_results.py\` checks XGBoost only; scikit-learn needs its own checks. **Owner: B; Xinyi reviews.**
- [ ] **P0.4: Fair comparison.** Use the same dataset and the same seed-specific train/test split for both models. Record both models' actual computational resources, number of fitted boosting stages/trees, and exact timing boundaries. Explain any unmatched training/validation evaluations. **Owner: B and C.**
- [ ] **P0.5: Distinguish baseline variants.** \`HistGradientBoostingClassifier\` is a modern histogram-based baseline, not automatically equivalent to the original paper's scikit-learn benchmark. Add a closer baseline only if feasible; otherwise label comparisons and their limitations correctly. **Owner: B, with Xinyi reviewing the claim.**
- [ ] **P0.6: Fresh environment reproducibility.** Fix package requirement syntax and test \`pip install -r requirements.txt\` in a new Colab or conda environment; capture actual Python/library versions, OS, CPU configuration and memory. **Owner: B; Xinyi independently verifies README.**
- [ ] **P0.7: Final paper comparison.** Report Test AUC and time/tree mean ± sample SD over at least three valid seeds; provide Paper vs. Ours values and absolute/relative gaps; link each number to committed artifacts. Do not present the old timing numbers as validated. **Owner: C; Xinyi reviews.**

## 4. Report requirements — priority P1

- [ ] **P1.1: Claim verdicts.** For each tested claim, choose Supported / Partially Supported / Not Supported / Inconclusive, supported by specific figures and logs.
- [ ] **P1.2: Discrepancy evidence.** Quantify absolute and relative differences. Where explanations are uncertain, describe them as hypotheses. Perform a controlled check when feasible.
- [ ] **P1.3: Extension.** Test one factor at a time, preferably max_depth = 4, 6, 8, 10 with matched seeds and budget. If the team must reduce scale, state the actual scale and limitations explicitly.
- [ ] **P1.4: Provenance and license.** Document library repositories/versions, starting commit or revision where applicable, any copied/modified upstream source, licenses, and an accurate modified-file list.
- [ ] **P1.5: Writing requirements.** Number tables/figures; include citations, group contribution statement, and an accurate AI usage statement.
- [ ] **P1.6: Separate submission.** Produce the English final report PDF with the exact course group-number filename. The project group number is **not yet confirmed in this checklist**.

## 5. Suggested evidence manifest

| Evidence | File or record to inspect | Acceptance rule |
|---|---|---|
| XGBoost per-run metrics | \`results/higgs_xgb_seed{seed}.csv\` | Correct method, seed, round count, numeric AUC and positive timing |
| XGBoost per-run log | \`logs/higgs_xgb_seed{seed}.log\` | All 500 rounds and final metrics agree with CSV/curve, including rounding |
| XGBoost curves | \`results/higgs_xgb_seed{seed}_curve.csv\` | 500 ordered iterations, values match corresponding log |
| sklearn per-run metrics | \`results/higgs_sklearn_seed{seed}.csv\` | File exists and agrees with corresponding same-run log; method label is standardized |
| sklearn per-run log | \`logs/higgs_sklearn_seed{seed}.log\` | Seed, model class/configuration and metrics traceable |
| Statistical summary | \`results/summary/model_summary.csv\` | Recomputed from validated per-seed records; no mixing runs |
| Figures and conclusions | \`results/figures/\`, \`docs/preliminary_results_analysis.md\` | Values match validated summary; limitations are stated |
| Environment manifest | \`requirements.txt\` and captured runtime versions | Fresh install works; pinned versions are genuine and compatible |
| Final commit | main SHA + \`v1.0\` tag | Tag points to inspected, accepted main commit |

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

The current analysis pipeline is XGBoost-focused; a final two-model comparison and depth-extension summary require appropriate additional validated inputs/analysis work from C. These commands alone do not train any model.

For a full fresh-environment test, **after B repairs requirements**, the expected script entry points are:

~~~bash
python -m pip install -r requirements.txt
python scripts/download_higgs.py
python scripts/train_higgs.py
python scripts/train_sklearn_histgb.py
~~~

The HIGGS raw download is large (approximately 2.7 GB compressed according to the download script). Record real runtime and machine resources; do not invent expected times. Run the full pipeline on a machine with sufficient data storage and memory.

## 7. Known integration hazards

1. The current \`requirements.txt\` uses a colon rather than the \`package==version\` syntax expected for pinned requirements; the listed version combinations need confirmation.
2. The current \`train_sklearn_histgb.py\` writes the model name as \`ssklearn_HistGB\` (extra leading "s"); B should standardize the label before final analysis.
3. Existing sklearn logs contain final metrics but do not by themselves establish a complete, independently reproducible experiment configuration.
4. The \`c-analysis-verification\` branch includes edits to \`scripts/train_higgs.py\`; C should migrate only reviewed analysis changes to a clean branch based on the latest main.
5. The \`v1.0\` tag is a **finalization step**, not a substitute for a validation pass.

## 8. Responsibility, review, and final sign-off

| Member | Responsibilities | Evidence for sign-off |
|---|---|---|
| Qiongwen Zhang (2260032491), B | Data preparation, XGBoost/sklearn scripts, reruns, environment, original outputs | Runnable code, validated CSVs/logs, parameter/environment record |
| ZHANG YU (2260032265), C | Statistical comparison, figures, depth-extension analysis, discrepancy evidence | Recomputable tables/plots and analysis narrative |
| Xinyi Zhang (2260031561) | Experimental design, verification, coordination, final documentation, PR review, release tagging | Independent validation output, reviewed PRs, reconciled report and final SHA |

**Final acceptance:** Confirm the P0 gates, review the final diffs on main, then create \`v1.0\` on the accepted commit before the December 6 GitHub check. If any critical gate remains unresolved, record the limitation honestly rather than silently claiming completion.

## 9. References

- MIAE01, *Research Paper Replication Instruction*, academic year 2026–2027, Sections 1 and 3.
- Chen, T. and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016. https://arxiv.org/abs/1603.02754
- Internal project files: \`docs/replication_plan.md\`, \`README.md\`, and the linked scripts/results/logs.
