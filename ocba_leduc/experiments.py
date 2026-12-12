from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from open_spiel.python import policy
from statsmodels.stats.proportion import std_prop
from statsmodels.stats.weightstats import DescrStatsW
from ocba_leduc.ismcts import ISMCTSSolver
from ocba_leduc.openspiel_leduc import LeducOpenSpielEnv, evaluate_policy, expected_match_p0, format_action_symbols, solve_dcfr_oracle

EVALUATED_POLICIES = ("UCT", "UCB-C", "OCBA")


@dataclass(frozen=True)
class ContestedInfoset:
    infoset_key: str
    true_best_idx: int
    true_q: np.ndarray
    gap_top2: float


def _train_policy(env: LeducOpenSpielEnv, policy_name: str, rollouts: int, seed: int, n0: int = 3, sigma0_sq: float = 8.0, use_bellman: Optional[bool] = None) -> policy.Policy:
    solver = ISMCTSSolver(env, policy_name, n0, sigma0_sq, use_bellman_backup=use_bellman, seed=seed)
    for _ in range(rollouts):
        solver.run_rollout()
    return solver.extract_policy("hybrid")


def run_stage0_verification(env: LeducOpenSpielEnv, dcfr_iterations: int = 400) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    assert len(env.infoset_actions) == 288 and env.touches_per_pass == 7560
    e_unif, _ = evaluate_policy(env, policy.UniformRandomPolicy(env.game))
    assert abs(e_unif - 2.374) < 0.01
    oracle, e_dcfr, ev_dcfr, oracle_q = solve_dcfr_oracle(env, dcfr_iterations)
    print(f"[Stage 0] Infosets=288, UniformExpl={e_unif:.6f}, DCFR({dcfr_iterations}) Expl={e_dcfr:.6e}, EV_P0={ev_dcfr:.6f}")
    rows = []
    for key, actions in env.infoset_actions.items():
        labels, qv, sv = format_action_symbols(actions), oracle_q[key], np.sort(oracle_q[key])
        pmap = oracle.action_probabilities(env.infoset_states[key][0])
        pr = [float(pmap.get(a, 0.0)) for a in actions]
        rows.append({
            "game": env.name, "infoset_key": key, "acting_player": env.infoset_player[key], "round": env.infoset_round[key],
            "num_legal_actions": len(actions), "legal_actions": "/".join(labels), "optimal_action": labels[int(np.argmax(qv))],
            "top2_value_gap_chips": round(float(sv[-1] - sv[-2]) if len(sv) >= 2 else 0.0, 5),
            "q_action_0": round(float(qv[0]), 5), "q_action_1": round(float(qv[1]), 5), "q_action_2": round(float(qv[2]), 5) if len(qv) > 2 else None,
            "nash_prob_action_0": round(pr[0], 5), "nash_prob_action_1": round(pr[1], 5), "nash_prob_action_2": round(pr[2], 5) if len(pr) > 2 else None,
        })
    return pd.DataFrame(rows), oracle_q


def select_contested_infosets(env: LeducOpenSpielEnv, oracle_q: Dict[str, np.ndarray], min_gap: float = 0.04, max_gap: float = 0.65, limit: int = 10) -> List[ContestedInfoset]:
    candidates = [
        ContestedInfoset(k, int(np.argmax(oracle_q[k])), oracle_q[k], gap)
        for k, acts in env.infoset_actions.items()
        if len(acts) == 3 and min_gap <= (gap := float(np.sort(oracle_q[k])[-1] - np.sort(oracle_q[k])[-2])) <= max_gap
    ]
    return sorted(candidates, key=lambda item: item.gap_top2)[:limit]


def _run_root_trials(
    env: LeducOpenSpielEnv, test_nodes: Sequence[ContestedInfoset], policy_name: str, budgets: Sequence[int],
    n_reps: int, seed_base: int, seed_stride: int, n0: int = 3, sigma0_sq: float = 8.0, use_bellman: Optional[bool] = None,
) -> Dict[int, Dict[str, float]]:
    stats_by_b = {b: {"correct": 0, "eoc": 0.0, "fold": 0.0, "top1": 0.0, "top2": 0.0, "runs": 0} for b in budgets}
    for idx, node in enumerate(test_nodes):
        states, cdf, rnd = env.infoset_states[node.infoset_key], np.cumsum(env.infoset_state_probs[node.infoset_key]), env.infoset_round[node.infoset_key]
        second_best = int(np.argsort(node.true_q)[-2])
        for rep in range(n_reps):
            solver = ISMCTSSolver(env, policy_name, n0, sigma0_sq, use_bellman_backup=use_bellman, seed=seed_base + idx * seed_stride + rep)
            cur = 0
            for budget in budgets:
                while cur < budget:
                    solver.run_rollout(states[int(np.searchsorted(cdf, solver.rng.random()))], rnd)
                    cur += 1
                st = solver.tree[node.infoset_key]
                est, sb, tot = int(np.argmax(st.q_mean)), stats_by_b[budget], max(1.0, float(np.sum(st.n_visits)))
                sb["correct"] += int(est == node.true_best_idx)
                sb["eoc"] += float(node.true_q[node.true_best_idx] - node.true_q[est])
                sb["fold"] += float(st.n_visits[0] / tot) * 100.0
                sb["top1"] += float(st.n_visits[node.true_best_idx] / tot) * 100.0
                sb["top2"] += float(st.n_visits[second_best] / tot) * 100.0
                sb["runs"] += 1
    return stats_by_b


def run_exp1_root_pcs_eoc(
    env: LeducOpenSpielEnv, test_nodes: Sequence[ContestedInfoset], policies: Sequence[str] = EVALUATED_POLICIES,
    budgets: Sequence[int] = (30, 50, 100, 150, 250, 500, 1000), n_reps: int = 35,
) -> List[Dict[str, Any]]:
    records = []
    for pol in policies:
        stats_by_b = _run_root_trials(env, test_nodes, pol, budgets, n_reps, 10000, 500)
        for b in budgets:
            sb, runs = stats_by_b[b], int(stats_by_b[b]["runs"])
            pcs = sb["correct"] / runs
            records.append({
                "experiment": "Exp1_Root_PCS_EOC", "game": env.name, "algorithm": pol, "budget_N": b,
                "pcs_pct": round(pcs * 100.0, 2), "pcs_se_pct": round(float(std_prop(pcs, runs)) * 100.0, 2),
                "eoc_chips": round(sb["eoc"] / runs, 4), "fold_share_pct": round(sb["fold"] / runs, 2),
                "top1_share_pct": round(sb["top1"] / runs, 2), "top2_share_pct": round(sb["top2"] / runs, 2),
                "top2_combined_pct": round((sb["top1"] + sb["top2"]) / runs, 2),
            })
    return records


def run_exp2_exploitability_convergence(
    env: LeducOpenSpielEnv, policies: Sequence[str] = EVALUATED_POLICIES,
    checkpoints: Sequence[int] = (100, 250, 500, 1000, 2500, 5000, 10000), n_seeds: int = 3,
) -> List[Dict[str, Any]]:
    records = []
    for pol in policies:
        expl_cp, ev_cp, touch_cp, speeds = {c: [] for c in checkpoints}, {c: [] for c in checkpoints}, {c: [] for c in checkpoints}, []
        for sd in range(n_seeds):
            solver, t0, cur_t = ISMCTSSolver(env, pol, seed=500 + sd), time.time(), 0
            for cp in checkpoints:
                while cur_t < cp:
                    solver.run_rollout()
                    cur_t += 1
                if cp == checkpoints[-1]:
                    speeds.append(cp / max(1e-6, time.time() - t0))
                expl, ev = evaluate_policy(env, solver.extract_policy("hybrid"))
                expl_cp[cp].append(expl); ev_cp[cp].append(ev); touch_cp[cp].append(solver.cumulative_touches)
        mean_speed = float(np.mean(speeds))
        for cp in checkpoints:
            records.append({
                "experiment": "Exp2_Exploitability_Convergence", "game": env.name, "algorithm": pol, "budget_N": cp,
                "exploitability_mean": round(float(np.mean(expl_cp[cp])), 5), "exploitability_std": round(float(np.std(expl_cp[cp])), 5),
                "utility_p0": round(float(np.mean(ev_cp[cp])), 5), "itr_per_sec": round(mean_speed, 1),
                "cumulative_touches": int(np.mean(touch_cp[cp])),
            })
    return records


def run_exp3_factorial_ablation(env: LeducOpenSpielEnv, test_nodes: Sequence[ContestedInfoset]) -> List[Dict[str, Any]]:
    configs = (
        ("UCB-C + AvgBackup (Baseline)", "UCB-C", False, 3, 8.0), ("UCB-C + BellmanBackup", "UCB-C+Bellman", True, 3, 8.0),
        ("OCBA + AvgBackup", "OCBA+AvgBackup", False, 3, 8.0), ("OCBA + BellmanBackup (Full OCBA-ISMCTS)", "OCBA", True, 3, 8.0),
        ("OCBA (n0=2, sigma0^2=2)", "OCBA", True, 2, 2.0), ("OCBA (n0=4, sigma0^2=20)", "OCBA", True, 4, 20.0),
    )
    records = []
    for label, pol, bell, n0, sig in configs:
        sb = _run_root_trials(env, test_nodes, pol, (250,), 30, 30000, 200, n0, sig, bell)[250]
        expls = [evaluate_policy(env, _train_policy(env, pol, 5000, 40000 + sd, n0, sig, bell))[0] for sd in range(2)]
        runs = int(sb["runs"])
        records.append({
            "experiment": "Exp3_Factorial_Ablation", "game": env.name, "algorithm": label, "budget_N": 250,
            "pcs_pct": round((sb["correct"] / runs) * 100.0, 2), "eoc_chips": round(sb["eoc"] / runs, 4),
            "exploitability_mean": round(float(np.mean(expls)), 4),
        })
    return records


def run_exp4_duplicate_tournament(env: LeducOpenSpielEnv, tree_budgets: Sequence[int] = (1000, 2500, 5000), n_seeds: int = 5) -> List[Dict[str, Any]]:
    records = []
    for b_tree in tree_budgets:
        trained = {pol: [_train_policy(env, pol, b_tree, 60000 + b_tree + sd) for sd in range(n_seeds)] for pol in EVALUATED_POLICIES}
        for pol_a, pol_b in (("OCBA", "UCB-C"), ("OCBA", "UCT"), ("UCB-C", "UCT")):
            diffs = [0.5 * (expected_match_p0(env, a, b) - expected_match_p0(env, b, a)) * 250.0 for a in trained[pol_a] for b in trained[pol_b]]
            summary = DescrStatsW(np.asarray(diffs, dtype=np.float64), ddof=1)
            low, high = summary.tconfint_mean(alpha=0.05)
            _, p_val, _ = summary.ttest_mean(0.0)
            records.append({
                "experiment": "Exp4_Duplicate_HeadToHead", "game": env.name, "algorithm": f"{pol_a} vs. {pol_b}", "budget_N": b_tree,
                "mbb_per_game_mean": round(float(summary.mean), 2), "mbb_per_game_ci95": round(float((high - low) / 2.0), 2),
                "p_value": float(f"{float(p_val):.4e}"),
            })
    return records
