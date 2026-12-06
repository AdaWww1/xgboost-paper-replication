# Final Code Readiness and Validation Checklist

**Course:** MIAE01 – Machine Learning Programming and Tools  
**Project:** XGBoost: A Scalable Tree Boosting System (KDD 2016), Section 6.3 / Table 3  
**Maintainer:** Xinyi Zhang (2260031561), project planning and integration  
**Snapshot date:** December 6, 2026  
**Final statistical integration:** PR #9 (three-model statistical analysis) and PR #10 (supplementary paired-seed AUC audit).

This checklist records the current acceptance status of the repository. File-consistency validation and dependency verification do not establish independent experimental reproduction.

## 1. Deadlines and Release Rule

| Milestone | Deadline |
|---|---|
| Final GitHub check | December 6, 2026, 23:59 |
| Final presentation | December 12, 2026 (tentative) |
| Final report | December 15, 2026 |

Confirm submission arrangements against the latest course announcements.

The final repository version must be tagged `v1.0` after inspection of the final main commit.

The release tag identifies the submitted repository version and does not imply complete scientific reproduction.

## 2. Current Repository Status

| Item | Status | Evidence |
|---|---|---|
| XGBoost main experiments | Three seed records available | `results/xgboost/` |
| sklearn GBDT main experiments | Three seed records available | `results/sklearn_gbdt/` |
| sklearn HistGB main experiments | Three seed records available | `results/sklearn_histgb/` |
| XGBoost file consistency | 3/3 PASS | `logs/xgboost_validation_2026-12-02.log` |
| Three-model basic CSV/log checks | 9/9 PASS, previously reported | Main experiment CSVs and logs |
| Maximum-depth extension | 27/27 PASS | `logs/extension_validation_2026-12-01.log` |
| Clean-environment dependency verification | PASS | `logs/clean_environment_validation_2026-12-05.log` |
| Final statistical record consistency | 36/36 records matched | `scripts/analyze_final_results.py` |
| Three-model statistical analysis | Completed | `results/summary/final_model_comparison.csv` |
| Maximum-depth statistical analysis | Completed | `results/summary/final_depth_summary.csv` |
| Final analysis figures | Completed | `results/figures/final_depth_*.png` |
| Final statistical analysis report | Completed | `docs/final_results_analysis.md` |
| Supplementary paired-seed AUC audit | PASS (3 seeds, 3 model pairs) | `docs/paired_seed_statistical_audit.md`; `scripts/paired_seed_auc_analysis.py` |
| Original training environment | Reported by B | README |
| Code provenance documentation | Updated | `docs/code_provenance.md` |
| Independent full model retraining | Not completed | Outstanding limitation |
| Controlled training-efficiency comparison | Inconclusive | Timing scopes and computational settings differ |

PR #9 integrates the final three-model statistical analysis, paper comparison and maximum-depth extension results into main.

PR #10 adds a supplementary paired-seed AUC audit using the same three random seeds across the three models. It reports three pairwise comparisons using existing experimental records, without additional model training.

PR #5 was closed because its earlier analysis was superseded by PR #9. Earlier individual contributions remain documented in the Git history.

## 3. Code and Experimental Acceptance

- [x] XGBoost file-consistency validation: 3/3 PASS.
- [x] Three-model basic main experiment checks: 9/9 PASS, as previously reported.
- [x] Maximum-depth extension file-consistency validation: 27/27 PASS.
- [x] Final summary-to-per-run CSV consistency: 36/36 records matched.
- [x] Three random seeds used: 42, 123 and 2026.
- [x] Supplementary paired-seed AUC audit completed: 3 seeds and 3 model pairs.
- [x] Paired AUC differences and summary statistics generated from existing records; no model retraining performed.
- [x] Main experiment and extension records available for all three models.
- [x] HistGB identified as a supplementary modern baseline.
- [x] GBDT identified as a conventional baseline without claiming exact historical equivalence.
- [x] Pinned dependencies independently installed and imported in an isolated Google Colab environment.
- [x] Dependency consistency and validation script execution checked.
- [x] README includes main experiment commands, expected outputs and derived runtime estimates.
- [ ] Actual runtime tree-construction methods and CPU thread configurations independently confirmed.
- [ ] Complete run-level configuration metadata independently verified.
- [ ] Independent full model retraining completed.
- [ ] Controlled timing comparison completed.

The unchecked experimental items must remain explicit limitations. They must not be marked as completed solely on the basis of existing CSV files or successful dependency installation.

## 4. Final Report Acceptance

- [x] Three-model mean and sample standard deviation calculated.
- [x] Paper reference results and numerical comparison documented.
- [x] Preliminary claim verdicts established.
- [x] Maximum-depth extension statistical summaries and figures completed.
- [x] Extension findings and limitations documented.
- [ ] Complete signed, absolute and relative differences incorporated into the final report.
- [ ] Discrepancy explanations supported by available evidence, with unverified causes identified as hypotheses.
- [ ] Original training environment and independently verified environment incorporated separately.
- [ ] All reported results linked to source records and analysis scripts.
- [ ] Upstream source provenance and applicable license notices confirmed where required.
- [ ] Final report working draft reconciled with the latest repository evidence.
- [ ] Numbered figures, tables and references checked.
- [ ] Individual contribution statement confirmed.
- [ ] AI usage statement confirmed.
- [ ] English final report PDF prepared with the required group-number filename.

Current claim assessments:

- Claim 1 — Comparable predictive performance: **Partially Supported**.
- Claim 2 — Training efficiency advantage under comparable conditions: **Inconclusive**.

Detailed evidence is available in [Final Statistical Analysis](final_results_analysis.md).

## 5. Evidence Manifest

| Evidence | Repository location |
|---|---|
| XGBoost main validation | `logs/xgboost_validation_2026-12-02.log` |
| Extension validation | `logs/extension_validation_2026-12-01.log` |
| Clean-environment verification | `logs/clean_environment_validation_2026-12-05.log` |
| Original training records | `logs/xgboost/`, `logs/sklearn_gbdt/`, `logs/sklearn_histgb/` |
| Per-run experimental results | Corresponding model directories under `results/` |
| Final per-seed records | `results/summary/final_seed_level_results.csv` |
| Main model comparison | `results/summary/final_model_comparison.csv` |
| Maximum-depth summary | `results/summary/final_depth_summary.csv` |
| Test AUC figure | `results/figures/final_depth_auc_comparison.png` |
| Training-time figure | `results/figures/final_depth_time_comparison.png` |
| Final statistical analysis | `docs/final_results_analysis.md` |
| Paired-seed statistical audit | `docs/paired_seed_statistical_audit.md` |
| Paired-seed AUC analysis script | `scripts/paired_seed_auc_analysis.py` |
| Per-seed paired AUC differences | `results/summary/paired_seed_auc_differences.csv` |
| Paired-seed comparison summary | `results/summary/paired_seed_auc_summary.csv` |
| Code provenance | `docs/code_provenance.md` |
| Pinned dependencies | `requirements.txt` |

The analysis uses existing experimental records. No additional model training was performed during the final statistical integration.

## 6. Final Validation Workflow

Run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip check
python scripts/validate_results.py
python scripts/validate_extension_results.py
python scripts/analyze_final_results.py
python scripts/plot_final_results.py
python scripts/paired_seed_auc_analysis.py
```

Expected file-consistency results:

- XGBoost main validation: 3/3 PASS.
- Extension validation: 27/27 PASS.
- Final statistical analysis: 36/36 records matched.
- Main model comparison: 3 groups.
- Maximum-depth analysis: 12 model-depth groups.
- Paired-seed AUC audit: 3 seeds and 3 model pairs.

Stop and investigate if any validation check fails.

For independent model retraining, follow the main experiment execution commands in the README using a separate checkout to avoid overwriting the committed experimental records.

## 7. Remaining Scientific Limitations

- Exact equivalence to the original paper's HIGGS-1M subset has not been established.
- XGBoost tree construction and CPU thread settings are not explicitly configured.
- Historical and current scikit-learn implementations are not established as equivalent.
- XGBoost and scikit-learn timing scopes differ.
- The reported original training environment has not been independently verified.
- HistGB uses a fixed maximum leaf-node constraint.
- Each model-depth condition contains only three recorded random seeds.
- Independent full model retraining and controlled timing comparisons remain outstanding.

The current evidence supports a partial reproduction rather than complete experimental equivalence.

## 8. Individual Contributions

| Member | Actual contribution |
|---|---|
| Qiongwen Zhang (2260032491) | Dataset preparation, model implementation, main and extension training records, dependency corrections and reported original training environment |
| ZHANG YU (2260032265) | Preliminary statistical analysis framework, preliminary visualizations and model comparison work |
| Xinyi Zhang (2260031561) | Project planning, experimental design, validation, environment verification, coordination, three-model statistical integration, extension summaries, final figures and documentation |

The final contribution statement must remain consistent with actual work and the individual Git commit histories.

## 9. Final Repository Release Checklist

- [ ] Final main commit inspected.
- [ ] README and final documentation reconciled.
- [ ] Repository checked for datasets, checkpoints, oversized files and credentials.
- [ ] Final commits include student ID and full name.
- [ ] Final repository commit recorded.
- [ ] `v1.0` tag created and pushed to GitHub.

Unresolved scientific limitations must be disclosed in the final report. The release tag marks the submitted version of the project, not proof of complete reproduction.

## 10. References

- MIAE01, Research Paper Replication Instruction, Academic Year 2026–2027.
- Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD 2016. https://arxiv.org/abs/1603.02754
- [Final Statistical Analysis](final_results_analysis.md)
- [Replication Plan](replication_plan.md)
- [Code Provenance](code_provenance.md)
