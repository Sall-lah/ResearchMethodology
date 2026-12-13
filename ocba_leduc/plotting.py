import os
from typing import Any, List, Sequence
import pandas as pd
from ocba_leduc.experiments import EVALUATED_POLICIES

PALETTE = {"UCT": "#64748b", "UCB-C": "#1e3a5f", "OCBA": "#0f766e"}
MARKERS = {"UCT": "s", "UCB-C": "o", "OCBA": "^"}
BAR_PALETTE = {"Zero-Var Fold (%)": "#94a3b8", "2nd-Best Contender (%)": "#0f766e", "True Optimal Action (%)": "#1e3a5f"}


def _render_line_panel(
    sns: Any, ax: Any, data: pd.DataFrame, y_col: str, y_label: str, title: str, loc: str, policies: Sequence[str],
) -> None:
    sns.lineplot(
        data=data, x="budget_N", y=y_col, hue="algorithm", style="algorithm", hue_order=list(policies),
        style_order=list(policies), palette=PALETTE, markers=MARKERS, dashes=False, linewidth=2.0, markersize=6.0, ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Total Self-Play Rollouts ($T$, log scale)" if y_col == "exploitability_mean" else "Simulation Budget per Decision ($N$ rollouts, log scale)")
    ax.set_ylabel(y_label)
    ax.set_title(title, fontweight="bold")
    ax.legend(title=None, loc=loc, frameon=True)


def _render_allocation_panel(sns: Any, ax: Any, melted: pd.DataFrame, title: str, policies: Sequence[str]) -> None:
    sns.barplot(data=melted, x="algorithm", y="share_pct", hue="bucket", order=list(policies), hue_order=list(BAR_PALETTE), palette=BAR_PALETTE, ax=ax)
    ax.set_ylim(0, 88)
    ax.set_xlabel("Evaluated ISMCTS Selection Policy")
    ax.set_ylabel("Simulation Budget Share (%) at $N=250$")
    ax.set_title(title, fontweight="bold")
    ax.legend(title=None, loc="upper right", frameon=True)


def save_benchmark_plots(results_df: pd.DataFrame, out_dir: str, policies: Sequence[str] = EVALUATED_POLICIES) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    df_e1 = results_df[results_df["experiment"] == "Exp1_Root_PCS_EOC"]
    df_e2 = results_df[results_df["experiment"] == "Exp2_Exploitability_Convergence"]
    melted = df_e1[df_e1["budget_N"] == 250].rename(columns={
        "fold_share_pct": "Zero-Var Fold (%)", "top2_share_pct": "2nd-Best Contender (%)", "top1_share_pct": "True Optimal Action (%)",
    }).melt(id_vars=["algorithm"], value_vars=list(BAR_PALETTE), var_name="bucket", value_name="share_pct")

    line_specs = (
        (df_e1, "pcs_pct", "Root Probability of Correct Selection (%)", "(a) Leduc Poker Root PCS vs. Simulation Budget $N$", "Leduc Poker Root PCS vs. Simulation Budget $N$", "lower right", "fig1_root_pcs.png"),
        (df_e1, "eoc_chips", "Expected Opportunity Cost (Chips / Hand)", "(b) Leduc Poker Root EOC vs. Simulation Budget $N$", "Leduc Poker Root EOC vs. Simulation Budget $N$", "upper right", "fig2_root_eoc.png"),
        (df_e2, "exploitability_mean", "Exact Leduc Poker Exploitability $e(\\bar{\\sigma})$", "(c) 2-Player Leduc Poker Full-Tree Exploitability Convergence", "2-Player Leduc Poker Full-Tree Exploitability Convergence", "upper right", "fig4_exploitability.png"),
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    for ax, (data, y_col, y_label, grid_title, _, loc, _) in zip((axes[0, 0], axes[0, 1], axes[1, 0]), line_specs):
        _render_line_panel(sns, ax, data, y_col, y_label, grid_title, loc, policies)
    _render_allocation_panel(sns, axes[1, 1], melted, "(d) Empirical Rollout Allocation Across Actions ($N=250$)", policies)

    paths = [os.path.join(out_dir, "ocba_ismcts_benchmark_plots.png"), os.path.join(out_dir, "ocba_ismcts_benchmark_plots.pdf")]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)

    for data, y_col, y_label, _, single_title, loc, filename in line_specs:
        single_fig, single_ax = plt.subplots(figsize=(5.6, 4.0), constrained_layout=True)
        _render_line_panel(sns, single_ax, data, y_col, y_label, single_title, loc, policies)
        single_path = os.path.join(out_dir, filename)
        single_fig.savefig(single_path, dpi=300)
        plt.close(single_fig)
        paths.append(single_path)

    bar_fig, bar_ax = plt.subplots(figsize=(5.6, 4.0), constrained_layout=True)
    _render_allocation_panel(sns, bar_ax, melted, "Empirical Rollout Allocation Across Actions ($N=250$)", policies)
    bar_path = os.path.join(out_dir, "fig3_action_allocation.png")
    bar_fig.savefig(bar_path, dpi=300)
    plt.close(bar_fig)
    paths.append(bar_path)
    return paths
