import pandas as pd
import numpy as np
import time
from pathlib import Path
import os

from run_eswa_experiments import (
    load_datasets, EXP_DIR,
    run_e1_main, run_e2_costs, run_e3_dfs_bfs,
    run_e4_order_sensitivity, run_e5_depth_ablation,
    run_e6_fulldata, run_e7_statistics, run_e8_deployment_case
)

def main():
    print("Loading all datasets to get Bank...")
    datasets = load_datasets()
    bank_ds = {"Bank": datasets["Bank"]}
    
    # 1. E1
    print("\n--- Running E1 for Bank ---")
    df_e1_bank = run_e1_main(bank_ds)
    df_e1_old = pd.read_csv(EXP_DIR / "E1_eswa_main.csv")
    df_e1_old = df_e1_old[df_e1_old.dataset != "Bank"]
    df_e1_merged = pd.concat([df_e1_old, df_e1_bank], ignore_index=True)
    df_e1_merged.to_csv(EXP_DIR / "E1_eswa_main.csv", index=False)
    print(f"E1 Merged: {len(df_e1_merged)} rows")

    # 2. E2
    print("\n--- Running E2 for Bank ---")
    df_e2_bank = run_e2_costs(bank_ds)
    df_e2_old = pd.read_csv(EXP_DIR / "E2_eswa_costs.csv")
    df_e2_old = df_e2_old[df_e2_old.dataset != "Bank"]
    df_e2_merged = pd.concat([df_e2_old, df_e2_bank], ignore_index=True)
    df_e2_merged.to_csv(EXP_DIR / "E2_eswa_costs.csv", index=False)
    print(f"E2 Merged: {len(df_e2_merged)} rows")

    # 3. E3
    print("\n--- Running E3 for Bank ---")
    df_e3_bank = run_e3_dfs_bfs(bank_ds)
    df_e3_old = pd.read_csv(EXP_DIR / "E3_eswa_dfs_bfs.csv")
    df_e3_old = df_e3_old[df_e3_old.dataset != "Bank"]
    df_e3_merged = pd.concat([df_e3_old, df_e3_bank], ignore_index=True)
    df_e3_merged.to_csv(EXP_DIR / "E3_eswa_dfs_bfs.csv", index=False)
    print(f"E3 Merged: {len(df_e3_merged)} rows")

    # 4. E4 (Bank is 4th, BreastCancer is removed to make it exactly the first 4: Synthetic, Adult, German, Bank)
    print("\n--- Running E4 for Bank ---")
    df_e4_bank = run_e4_order_sensitivity(bank_ds)
    df_e4_old = pd.read_csv(EXP_DIR / "E4_eswa_order_sensitivity.csv")
    df_e4_old = df_e4_old[(df_e4_old.dataset != "Bank") & (df_e4_old.dataset != "BreastCancer")]
    df_e4_merged = pd.concat([df_e4_old, df_e4_bank], ignore_index=True)
    df_e4_merged.to_csv(EXP_DIR / "E4_eswa_order_sensitivity.csv", index=False)
    print(f"E4 Merged: {len(df_e4_merged)} rows")

    # 5. E5
    print("\n--- Running E5 for Bank ---")
    df_e5_bank = run_e5_depth_ablation(bank_ds)
    df_e5_old = pd.read_csv(EXP_DIR / "E5_eswa_depth_ablation.csv")
    df_e5_old = df_e5_old[df_e5_old.dataset != "Bank"]
    df_e5_merged = pd.concat([df_e5_old, df_e5_bank], ignore_index=True)
    df_e5_merged.to_csv(EXP_DIR / "E5_eswa_depth_ablation.csv", index=False)
    print(f"E5 Merged: {len(df_e5_merged)} rows")

    # 6. E6 (Adult is already in E6, we run Bank full-data and merge)
    print("\n--- Running E6 for Bank ---")
    df_e6_bank = run_e6_fulldata(bank_ds)
    df_e6_old = pd.read_csv(EXP_DIR / "E6_eswa_fulldata.csv")
    df_e6_old = df_e6_old[df_e6_old.dataset != "Bank_full"]
    df_e6_merged = pd.concat([df_e6_old, df_e6_bank], ignore_index=True)
    df_e6_merged.to_csv(EXP_DIR / "E6_eswa_fulldata.csv", index=False)
    print(f"E6 Merged: {len(df_e6_merged)} rows")

    # 7. Rerun E7 and E8 statistics with the full merged data
    print("\n--- Rerunning E7 & E8 for all datasets ---")
    df_main = pd.read_csv(EXP_DIR / "E1_eswa_main.csv")
    wdf, bdf = run_e7_statistics(df_main)
    df_deploy = run_e8_deployment_case(datasets)
    
    print("\nAll Bank Marketing results successfully integrated!")

if __name__ == "__main__":
    main()
