# Code Provenance and Third-Party Licenses

## 1. Original Paper

Chen, T., and Guestrin, C. (2016).
XGBoost: A Scalable Tree Boosting System.
Proceedings of KDD 2016.

Paper: https://arxiv.org/abs/1603.02754

## 2. Upstream Software

| Software | Official repository | License | Verified installed version |
|---|---|---|---|
| XGBoost | https://github.com/dmlc/xgboost | Apache-2.0 | 2.0.3 |
| scikit-learn | https://github.com/scikit-learn/scikit-learn | BSD-3-Clause | 1.9.1 |

Official license files:

- XGBoost: https://github.com/dmlc/xgboost/blob/master/LICENSE
- scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/main/COPYING

The installed package versions were independently verified in an isolated Google Colab environment on December 5, 2026.

Evidence:

[Clean environment validation log](../logs/clean_environment_validation_2026-12-05.log)

The same library versions were reported by the model implementation workstream for the original training environment.

The original training environment and the independently verified Colab environment are documented separately in the README.

## 3. Implementation Approach

This project reproduces selected experimental results from the original paper using existing Python machine learning libraries.

The project scripts import XGBoost and scikit-learn through their Python APIs rather than reimplementing the underlying algorithms.

The installed package versions provide the software reference for this replication.

No specific upstream source commit is claimed as the starting code revision because an upstream source checkout has not been independently established.

The project-specific implementation and subsequent modifications are documented through the repository's Git commit history.

## 4. Project-Specific Scripts

| File | Purpose |
|---|---|
| `scripts/download_higgs.py` | Dataset preparation |
| `scripts/train_higgs.py` | XGBoost main experiments |
| `scripts/train_sklearn.py` | Conventional GBDT main experiments |
| `scripts/train_sklearn_histgb.py` | HistGB main experiments |
| `scripts/train_higgs_ext.py` | XGBoost maximum-depth extension |
| `scripts/train_sklearn_ext.py` | GBDT maximum-depth extension |
| `scripts/train_sklearn_histgb_ext.py` | HistGB maximum-depth extension |
| `scripts/validate_results.py` | XGBoost result consistency validation |
| `scripts/validate_extension_results.py` | Extension result consistency validation |
| `scripts/sync_analysis_data.py` | Preliminary experimental data synchronization |
| `scripts/analyze_results.py` | Preliminary statistical analysis |
| `scripts/plot_results.py` | Preliminary result visualization |
| `scripts/analyze_final_results.py` | Final three-model statistical analysis and record consistency checks |
| `scripts/plot_final_results.py` | Final maximum-depth comparison figures |

The final statistical analysis integrates 36 existing experimental records without additional model training.

Detailed results are documented in [Final Statistical Analysis](final_results_analysis.md).

Individual contributions are documented through the Git commit history and the final report contribution statement.

## 5. Verification Status and Remaining Limitations

### Completed

- Documented official upstream repositories and license types.
- Recorded the installed XGBoost and scikit-learn package versions.
- Independently verified dependency installation and library imports.
- Recorded the reported original training environment separately from the independent validation environment.
- Updated the project-specific script inventory.

### Remaining Limitations

- Exact upstream source revisions have not been independently established.
- Any directly copied or modified upstream source code requires confirmation from the implementation workstream.
- Applicable third-party license notices must be retained if upstream source code is redistributed.
- Independent full model retraining and controlled timing comparisons remain outstanding.
