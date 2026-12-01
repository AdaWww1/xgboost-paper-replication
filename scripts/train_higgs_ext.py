import os
import pandas as pd
import xgboost as xgb
import time
import matplotlib.pyplot as plt
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score,roc_curve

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
        results_dir = os.path.join(base_dir, "results","xgboost",f"max_depth_{depth}")
        logs_dir = os.path.join(base_dir, "logs","xgboost",f"max_depth_{depth}")
        os.makedirs(results_dir,exist_ok=True)
        os.makedirs(logs_dir,exist_ok=True)

        
        for seed in seeds:
            print(f"\n===== Running with depth={depth} seed={seed} =====")

            log_path = os.path.join(logs_dir,f"higgs_xgb_depth{depth}_seed{seed}.log")
            logger = logging.getLogger(f"xgb_depth{depth}_seed_{seed}")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            handler = logging.FileHandler(log_path, mode="w",encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)

            X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=seed)
            X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=seed)

            dtrain = xgb.DMatrix(X_train,label = y_train)
            dvalid = xgb.DMatrix(X_valid,label = y_valid)
            dtest = xgb.DMatrix(X_test,label = y_test)

            params = {
                "max_depth":depth,
                "eta":0.1,
                "objective":"binary:logistic",
                "eval_metric":"auc",
                "seed":seed
            }
            num_rounds = 500

            evals_result = {}
            start_time = time.time()
            model = xgb.train(
                params,
                dtrain,
                num_boost_round = num_rounds,
                evals = [(dtrain, "train"), (dvalid, "valid")],
                evals_result = evals_result,
                verbose_eval=False
            )
            elapsed_time = time.time() - start_time

            for i in range(num_rounds):
                logger.info(
                    f"[{i}] train-auc:{evals_result['train']['auc'][i]:.6f} "
                    f"valid-auc:{evals_result['valid']['auc'][i]:.6f}"
                )

            time_per_tree = elapsed_time / num_rounds

            curve_df = pd.DataFrame({
                "iteration": range(1, num_rounds + 1),
                "train_auc": evals_result["train"]["auc"],
                "valid_auc": evals_result["valid"]["auc"],
            })
            curve_df.to_csv(
                os.path.join(results_dir, f"higgs_xgb_depth{depth}_seed{seed}_curve.csv"), index=False
            )

            preds = model.predict(dtest)
            auc = roc_auc_score(y_test,preds)
            logger.info(f"Average time per tree:{time_per_tree:.4f}s")
            logger.info(f"Test AUC:{auc:.4f}")

            print(f"Average time per tree:{time_per_tree:.4f}s")
            print(f"Test AUC:{auc:.4f}")

            fpr,tpr,thresholds = roc_curve(y_test,preds)
            plt.figure(figsize=(8,6))
            plt.plot(fpr,tpr,color='darkorange',lw=2,label=f'XGBoost depth={depth} (AUC={auc:.4f})')
            plt.plot([0,1],[0,1],color='navy',lw=2,linestyle='--')
            plt.xlim([0.0,1.0])
            plt.ylim([0.0,1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC - XGBoost depth={depth} (seed={seed})')
            plt.legend(loc="lower right")
            
            roc_path = os.path.join(results_dir,f"roc_curve_xgb_depth{depth}_seed{seed}.png")
            plt.savefig(roc_path, bbox_inches='tight')
            plt.close()
        
            print(f"ROC curve saved to {roc_path}")
            
            
            results_row = {
                "method": "XGBoost",
                "max_depth":depth,
                "time_per_tree_sec":time_per_tree,
                "test_auc":auc,
                "seed":seed,
                "num_rounds": num_rounds,
            }

            out_path = os.path.join(results_dir,f"higgs_xgb_depth{depth}_seed{seed}.csv")
            pd.DataFrame([results_row]).to_csv(out_path,index=False)
            print(f"Results saved to {out_path}")

            all_results.append(results_row)
            logger.removeHandler(handler)
            handler.close()

    summary_df = pd.DataFrame(all_results)
    summary_df = summary_df.sort_values(by=["max_depth","seed"]).reset_index(drop=True)
    summary_path = os.path.join(base_dir,"results","xgboost","higgs_xgb_extended_summary.csv")
    summary_df.to_csv(summary_path,index=False)
    print(f"Summary results saved to {summary_path}")


if __name__ == "__main__":
    main()