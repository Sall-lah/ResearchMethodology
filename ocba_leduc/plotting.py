import os
from typing import List, Sequence
import pandas as pd
from ocba_leduc.experiments import EVALUATED_POLICIES

PALETTE = {"UCT": "#64748b", "UCB-C": "#1e3a5f", "OCBA": "#0f766e"}
MARKERS = {"UCT": "s", "UCB-C": "o", "OCBA": "^"}
BAR_PALETTE = {"Zero-Var Fold (%)": "#94a3b8", "2nd-Best Contender (%)": "#0f766e", "True Optimal Action (%)": "#1e3a5f"}


def save_benchmark_plots(results_df: pd.DataFrame, out_dir: str, policies: Sequence[str] = EVALUATED_POLICIES) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    df_e1 = results_df[results_df["experiment"] == "Exp1_Root_PCS_EOC"]
    df_e2 = results_df[results_df["experiment"] == "Exp2_Exploitability_Convergence"]
    panels = (
        (axes[0, 0], df_e1, "pcs_pct", "Root Probability of Correct Selection (%)", "(a) Leduc Poker Root PCS vs. Simulation Budget $N$", "lower right"),
        (axes[0, 1], df_e1, "eoc_chips", "Expected Opportunity Cost (Chips / Hand)", "(b) Leduc Poker Root EOC vs. Simulation Budget $N$", "upper right"),
        (axes[1, 0], df_e2, "exploitability_mean", "Exact Leduc Poker Exploitability $e(\\bar{\\sigma})$", "(c) 2-Player Leduc Poker Full-Tree Exploitability Convergence", "upper right"),
    )
    for ax, data, y_col, y_label, title, loc in panels:
        sns.lineplot(
            data=data, x="budget_N", y=y_col, hue="algorithm", style="algorithm", hue_order=list(policies),
            style_order=list(policies), palette=PALETTE, markers=MARKERS, dashes=False, linewidth=2.0, markersize=6.0, ax=ax,
        )
        ax.set_xscale("log")
        ax.set_xlabel("Total Self-Play Rollouts ($T$, log scale)" if y_col == "exploitability_mean" else "Simulation Budget per Decision ($N$ rollouts, log scale)")
        ax.set_ylabel(y_label)
        ax.set_title(title, fontweight="bold")
        ax.legend(title=None, loc=loc, frameon=True)

    melted = df_e1[df_e1["budget_N"] == 250].rename(columns={
        "fold_share_pct": "Zero-Var Fold (%)", "top2_share_pct": "2nd-Best Contender (%)", "top1_share_pct": "True Optimal Action (%)",
    }).melt(id_vars=["algorithm"], value_vars=list(BAR_PALETTE), var_name="bucket", value_name="share_pct")
    ax_bar = axes[1, 1]
    sns.barplot(data=melted, x="algorithm", y="share_pct", hue="bucket", order=list(policies), hue_order=list(BAR_PALETTE), palette=BAR_PALETTE, ax=ax_bar)
    ax_bar.set_ylim(0, 88)
    ax_bar.set_xlabel("Evaluated ISMCTS Selection Policy")
    ax_bar.set_ylabel("Simulation Budget Share (%) at $N=250$")
    ax_bar.set_title("(d) Empirical Rollout Allocation Across Actions ($N=250$)", fontweight="bold")
    ax_bar.legend(title=None, loc="upper right", frameon=True)

    paths = [os.path.join(out_dir, "ocba_ismcts_benchmark_plots.png"), os.path.join(out_dir, "ocba_ismcts_benchmark_plots.pdf")]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths
