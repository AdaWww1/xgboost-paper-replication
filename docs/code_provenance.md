
# Code Provenance and Third-Party Licenses

## 1. Original Paper

Chen, T., and Guestrin, C. (2016).
XGBoost: A Scalable Tree Boosting System.
Proceedings of KDD 2016.

Paper: https://arxiv.org/abs/1603.02754

## 2. Upstream Software

| Software | Official repository | License | Verified runtime version |
|---|---|---|---|
| XGBoost | https://github.com/dmlc/xgboost | Apache-2.0 | Pending confirmation |
| scikit-learn | https://github.com/scikit-learn/scikit-learn | BSD-3-Clause | Pending confirmation |

Official license files:

- XGBoost: https://github.com/dmlc/xgboost/blob/master/LICENSE
- scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/main/COPYING

The license types have been verified against the official upstream repositories.

The exact package versions and corresponding release tags or source revisions will be recorded after the experimental environment has been verified.

## 3. Implementation Approach

This project reproduces selected experimental results from the original paper using existing Python machine learning libraries.

The current project scripts import XGBoost and scikit-learn through their Python APIs rather than reimplementing the underlying algorithms.

No specific upstream commit is claimed as the starting code revision until the actual installed package versions and source provenance have been confirmed.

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
| `scripts/sync_analysis_data.py` | Experimental data synchronization |
| `scripts/analyze_results.py` | Statistical analysis |
| `scripts/plot_results.py` | Result visualization |

This inventory describes the current integration branch and will be updated when the remaining analysis scripts are integrated.

Individual contributions are documented through the Git commit history and the final report contribution statement.

## 5. Remaining Verification

- Confirm the actual installed Python and library versions.
- Identify the corresponding upstream release tags or source revisions.
- Confirm whether any upstream source code was directly copied or modified.
- Preserve the license notices corresponding to the verified software versions.
- Update the final report and README with the verified environment information.
