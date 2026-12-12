from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pyspiel
from open_spiel.python import policy
from open_spiel.python.algorithms import best_response, discounted_cfr, expected_game_score, exploitability


@dataclass
class LeducOpenSpielEnv:
    game: pyspiel.Game
    infoset_actions: Dict[str, List[int]]
    infoset_player: Dict[str, int]
    infoset_round: Dict[str, int]
    infoset_states: Dict[str, List[pyspiel.State]]
    infoset_state_probs: Dict[str, np.ndarray]
    touches_per_pass: int
    name: str = "Leduc Poker"


def format_action_symbols(actions: List[int]) -> List[str]:
    return (["c" if a == 1 else "b" for a in actions] if 0 not in actions else [{0: "f", 1: "c", 2: "r"}[a] for a in actions])


def load_leduc_env() -> LeducOpenSpielEnv:
    game = pyspiel.load_game("leduc_poker(suit_isomorphism=true)")
    actions_map, player_map, round_map, raw_states, physical_touches = {}, {}, {}, {}, 0
    def walk(state: pyspiel.State, chance_prob: float, round_num: int) -> None:
        nonlocal physical_touches
        if state.is_terminal():
            return
        if state.is_chance_node():
            next_round = 2 if round_num == 1 and len(state.history()) >= 2 else round_num
            for outcome, prob in state.chance_outcomes():
                child = state.clone(); child.apply_action(outcome)
                walk(child, chance_prob * prob, next_round)
            return
        key = state.information_state_string()
        if key not in actions_map:
            actions_map[key], player_map[key], round_map[key], raw_states[key] = list(state.legal_actions()), state.current_player(), round_num, []
        raw_states[key].append((state.clone(), chance_prob))
        physical_touches += round(chance_prob * (30 if round_num == 1 else 120))
        for action in state.legal_actions():
            child = state.clone(); child.apply_action(action)
            walk(child, chance_prob, round_num)
    walk(game.new_initial_state(), 1.0, 1)
    states_map = {k: [s for s, _ in pairs] for k, pairs in raw_states.items()}
    probs_map = {k: (w := np.array([p for _, p in pairs], dtype=np.float64)) / np.sum(w) for k, pairs in raw_states.items()}
    return LeducOpenSpielEnv(game, actions_map, player_map, round_map, states_map, probs_map, 2 * physical_touches)


def expected_match_p0(env: LeducOpenSpielEnv, p0: policy.Policy, p1: policy.Policy) -> float:
    return float(expected_game_score.policy_value(env.game.new_initial_state(), [p0, p1])[0])


def evaluate_policy(env: LeducOpenSpielEnv, strat: policy.Policy) -> Tuple[float, float]:
    return float(exploitability.exploitability(env.game, strat)), expected_match_p0(env, strat, strat)


def evaluate_policy_and_q(env: LeducOpenSpielEnv, strat: policy.Policy) -> Tuple[float, float, Dict[str, np.ndarray]]:
    expl, ev_p0 = evaluate_policy(env, strat)
    q_values = {}
    for player_id in (0, 1):
        br = best_response.BestResponsePolicy(env.game, player_id, strat)
        for key, state_probs in br.infosets.items():
            scale = sum(cf for _, cf in state_probs) or 1.0
            q_values[key] = np.array([sum(cf * br.q_value(st, a) for st, cf in state_probs) / scale for a in env.infoset_actions[key]], dtype=np.float64)
    return expl, ev_p0, q_values


def solve_dcfr_oracle(env: LeducOpenSpielEnv, iterations: int = 400):
    solver = discounted_cfr.DCFRSolver(env.game)
    for _ in range(iterations):
        solver.evaluate_and_update_policy()
    oracle = solver.average_policy()
    return oracle, *evaluate_policy_and_q(env, oracle)
