import os
import pandas as pd
import time
import matplotlib.pyplot as plt
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score,roc_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    data_path = os.path.join(base_dir,"data","HIGGS_1M.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError("Can't find the data file.Please run download_higgs.py")
    
   
    print("Loading data...")
    df = pd.read_csv(data_path,header=None)
    y = df.iloc[:,0].values
    X = df.iloc[:,1:].values
    
    seeds = [42,123,2026]
    max_depths = [4,6,10]

    all_results = []
    for depth in max_depths:
        results_dir = os.path.join(base_dir, "results","sklearn_gbdt",f"max_depth_{depth}")
        logs_dir = os.path.join(base_dir, "logs","sklearn_gbdt",f"max_depth_{depth}")
        os.makedirs(results_dir,exist_ok=True)
        os.makedirs(logs_dir,exist_ok=True)

        for seed in seeds:
            print(f"\n===== Running sklearn GBDT with depth={depth} seed={seed} =====")

            log_path = os.path.join(logs_dir,f"higgs_sklearn_gbdt_depth{depth}_seed{seed}.log")
            logger = logging.getLogger(f"sklearn_gbdt_depth{depth}_seed_{seed}")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            handler = logging.FileHandler(log_path, mode="w",encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)

            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=seed)
            X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed)

            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(X_train)
            X_valid = imputer.transform(X_valid)
            X_test = imputer.transform(X_test)

            n_estimators = 500
            model = GradientBoostingClassifier(
                n_estimators=n_estimators,
                learning_rate=0.1,
                max_depth=depth,
                random_state=seed,
            )

            start_time = time.time()
            model.fit(X_train,y_train)
            elapsed_time = time.time() - start_time

            time_per_tree = elapsed_time / n_estimators

            train_auc_curve = []
            valid_auc_curve = []
            
            for train_proba in model.staged_predict_proba(X_train):
                train_auc_curve.append(roc_auc_score(y_train,train_proba[:, 1]))
            for valid_proba in model.staged_predict_proba(X_valid):
                valid_auc_curve.append(roc_auc_score(y_valid,valid_proba[:, 1]))

            for i in range(n_estimators):
                logger.info(
                    f"[{i}] train-auc:{train_auc_curve[i]:.6f} "
                    f"valid-auc:{valid_auc_curve[i]:.6f}"
                )
            
            curve_df = pd.DataFrame({
                "iteration": range(1, n_estimators + 1),
                "train_auc": train_auc_curve,
                "valid_auc": valid_auc_curve,
            })
            curve_df.to_csv(
                os.path.join(results_dir, f"higgs_sklearn_depth{depth}_seed{seed}_curve.csv"), index=False
            )

            preds = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test,preds)
            logger.info(f"Average time per tree:{time_per_tree:.4f}s")
            logger.info(f"Test AUC:{auc:.4f}")

            print(f"Average time per tree:{time_per_tree:.4f}s")
            print(f"Test AUC:{auc:.4f}")

            fpr,tpr,thresholds = roc_curve(y_test,preds)
            plt.figure(figsize=(8,6))
            plt.plot(fpr,tpr,color='darkorange',lw=2,label=f'sklearn GBDT depth={depth} (AUC={auc:.4f})')
            plt.plot([0,1],[0,1],color='navy',lw=2,linestyle='--')
            plt.xlim([0.0,1.0])
            plt.ylim([0.0,1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC - sklearn GBDT depth={depth} (seed={seed})')
            plt.legend(loc="lower right")
            
            roc_path = os.path.join(results_dir,f"roc_curve_sklearn_gbdt_depth{depth}_seed{seed}.png")
            plt.savefig(roc_path, bbox_inches='tight')
            plt.close()
        
            print(f"ROC curve saved to {roc_path}")
            
            
            results_row = {
                "method": "sklearn_GBDT",
                "max_depth":depth,
                "time_per_tree_sec":time_per_tree,
                "test_auc":auc,
                "seed":seed,
                "num_rounds": n_estimators,
            }

            out_path = os.path.join(results_dir,f"higgs_sklearn_gbdt_depth{depth}_seed{seed}.csv")
            pd.DataFrame([results_row]).to_csv(out_path,index=False)
            print(f"Results saved to {out_path}")

            all_results.append(results_row)

            current_summary_df = pd.DataFrame(all_results).sort_values(by=["max_depth", "seed"]).reset_index(drop=True)
            temp_summary_path = os.path.join(base_dir, "results", "sklearn_gbdt", "higgs_sklearn_gbdt_extended_summary.csv")
            current_summary_df.to_csv(temp_summary_path, index=False)
                    
            logger.removeHandler(handler)
            handler.close()
    print(f"Summary results saved to {temp_summary_path}")

if __name__ == "__main__":
    main()