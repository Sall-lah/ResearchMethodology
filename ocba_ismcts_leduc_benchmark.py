#!/usr/bin/env python3
import argparse
import os
from typing import List, Optional, Tuple
import pandas as pd
from ocba_leduc import (
    load_leduc_env, run_exp1_root_pcs_eoc, run_exp2_exploitability_convergence, run_exp3_factorial_ablation,
    run_exp4_duplicate_tournament, run_stage0_verification, save_benchmark_plots, select_contested_infosets,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenSpiel 2-Player Leduc Hold'em OCBA-ISMCTS benchmark.")
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args(argv)


def run_benchmark(out_dir: str = "output", skip_plots: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)
    env = load_leduc_env()
    oracle_df, oracle_q = run_stage0_verification(env)
    oracle_df.to_csv(os.path.join(out_dir, "poker_infoset_ground_truth_oracle_dataset.csv"), index=False)
    contested = select_contested_infosets(env, oracle_q)
    results_df = pd.DataFrame([
        *run_exp1_root_pcs_eoc(env, contested), *run_exp2_exploitability_convergence(env),
        *run_exp3_factorial_ablation(env, contested), *run_exp4_duplicate_tournament(env),
    ])
    results_df.to_csv(os.path.join(out_dir, "ocba_ismcts_experimental_results.csv"), index=False)
    if not skip_plots:
        save_benchmark_plots(results_df, out_dir)
    return oracle_df, results_df


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_benchmark(out_dir=args.out_dir, skip_plots=args.skip_plots)


if __name__ == "__main__":
    main()
