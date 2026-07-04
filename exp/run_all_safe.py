import pandas as pd
import numpy as np
import time
from pathlib import Path
import os
import sys

# Add parent dir to path
sys.path.append(str(Path(__file__).resolve().parent))

from run_eswa_experiments import (
    load_datasets, EXP_DIR,
    run_e1_main, run_e2_costs, run_e3_dfs_bfs,
    run_e4_order_sensitivity, run_e5_depth_ablation,
    run_e6_fulldata, run_e7_statistics, run_e8_deployment_case
)

def safe_run_cost_aware_step(step_name, func, bank_ds, filename):
    print(f"\n--- Safely running {step_name} for Bank Marketing ---")
    file_path = EXP_DIR / filename
    old_file_path = EXP_DIR / f"{filename}.old"
    
    # Rename original file if it exists to protect it
    if file_path.exists():
        if old_file_path.exists():
            os.remove(old_file_path)
        os.rename(file_path, old_file_path)
        print(f"  [PROTECT] Renamed {filename} to {filename}.old")
    
    # Run the step for Bank only (will write Bank-only to file_path)
    df_bank = func(bank_ds)
    
    # Merge if old file existed
    if old_file_path.exists():
        df_old = pd.read_csv(old_file_path)
        # Filter out any existing Bank/Bank_full data in the old file
        df_old = df_old[~df_old.dataset.isin(["Bank", "Bank_full"])]
        df_merged = pd.concat([df_old, df_bank], ignore_index=True)
        df_merged.to_csv(file_path, index=False)
        os.remove(old_file_path)
        print(f"  [MERGE] Merged and cleaned up old {filename}. Merged size: {len(df_merged)}")
    else:
        print(f"  [WRITE] Wrote new {filename}. Size: {len(df_bank)}")

def main():
    t0 = time.time()
    print("Loading datasets...")
    datasets = load_datasets()
    bank_ds = {"Bank": datasets["Bank"]}
    
    # 1. Rerun E1 and E2 from scratch for all 7 datasets to get clean complete CSVs
    print("\n========================================================")
    print("E1: Rerunning E1 for ALL 7 datasets (including Bank)")
    print("========================================================")
    df_main = run_e1_main(datasets)
    
    print("\n========================================================")
    print("E2: Rerunning E2 for ALL 7 datasets (including Bank)")
    print("========================================================")
    df_costs = run_e2_costs(datasets)
    
    # 2. Safely run E3 - E6 for Bank Marketing only and merge
    safe_run_cost_aware_step("E3", run_e3_dfs_bfs, bank_ds, "E3_eswa_dfs_bfs.csv")
    
    # For E4, Bank is the 4th dataset. We also want to strip BreastCancer from E4 since E4 is for the first 4 datasets.
    safe_run_cost_aware_step("E4", run_e4_order_sensitivity, bank_ds, "E4_eswa_order_sensitivity.csv")
    
    safe_run_cost_aware_step("E5", run_e5_depth_ablation, bank_ds, "E5_eswa_depth_ablation.csv")
    safe_run_cost_aware_step("E6", run_e6_fulldata, bank_ds, "E6_eswa_fulldata.csv")
    
    # 3. Rerun E7 and E8 statistics with the full merged data
    print("\n========================================================")
    print("E7 & E8: Rerunning statistics and case study")
    print("========================================================")
    df_main_full = pd.read_csv(EXP_DIR / "E1_eswa_main.csv")
    wdf, bdf = run_e7_statistics(df_main_full)
    df_deploy = run_e8_deployment_case(datasets)
    
    elapsed = time.time() - t0
    print(f"\nAll ESWA experiments securely populated and completed in {elapsed:.1f}s!")

if __name__ == "__main__":
    main()
