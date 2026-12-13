from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pyspiel
from open_spiel.python import policy
from ocba_leduc.openspiel_leduc import LeducOpenSpielEnv

SUPPORTED_POLICIES = ("UCT", "UCT+Bellman", "UCB-C", "OCBA", "UCB-C+Bellman", "OCBA+AvgBackup")


@dataclass
class InfosetStats:
    actions: List[int]
    n_visits: np.ndarray
    q_mean: np.ndarray
    m2: np.ndarray
    strategy_sum: np.ndarray
    v_bar: float = 0.0
    v_hat: float = 0.0
    max_abs_q: float = 1.0

    @classmethod
    def create(cls, actions: List[int]) -> "InfosetStats":
        z = lambda: np.zeros(len(actions), dtype=np.float64)
        return cls(list(actions), z(), z(), z(), z())


class DictPolicy(policy.Policy):
    def __init__(self, game: pyspiel.Game, probs: Dict[str, Dict[int, float]]) -> None:
        super().__init__(game, [0, 1])
        self.probs = probs

    def action_probabilities(self, state: pyspiel.State, player_id: Optional[int] = None) -> Dict[int, float]:
        return self.probs[state.information_state_string()]


class ISMCTSSolver:
    def __init__(
        self, env: LeducOpenSpielEnv, policy_name: str = "OCBA", n0: int = 3,
        sigma0_sq: float = 8.0, ucb_c: float = 1.41421356, use_bellman_backup: Optional[bool] = None, seed: int = 42,
    ) -> None:
        if policy_name not in SUPPORTED_POLICIES:
            raise ValueError(f"Unknown policy: {policy_name}")
        self.env, self.policy_name, self.n0, self.sigma0_sq, self.ucb_c = env, policy_name, n0, sigma0_sq, ucb_c
        self.use_bellman_backup = policy_name in ("OCBA", "UCB-C+Bellman", "UCT+Bellman") if use_bellman_backup is None else use_bellman_backup
        self.rng = np.random.default_rng(seed)
        self.tree = {k: InfosetStats.create(acts) for k, acts in env.infoset_actions.items()}
        self.cumulative_touches = 0

    def regularized_variance(self, st: InfosetStats) -> np.ndarray:
        visits = np.maximum(st.n_visits, 1.0)
        return np.maximum(1e-4, st.m2 / visits + self.sigma0_sq / visits)

    def _select_ocba(self, st: InfosetStats, total_n: float, var: np.ndarray, std: np.ndarray) -> int:
        q, leader = st.q_mean, int(np.argmax(st.q_mean))
        delta = np.maximum(1e-4, q[leader] - q)
        non_leader = np.arange(len(q)) != leader
        beta = np.zeros(len(q), dtype=np.float64)
        beta[non_leader] = (std[non_leader] / delta[non_leader]) ** 2
        beta[leader] = std[leader] * np.sqrt(np.sum((beta[non_leader] ** 2) / var[non_leader]))
        return int(np.argmax((total_n + 1.0) * (beta / np.sum(beta)) - st.n_visits))

    def select_action(self, key: str) -> int:
        st = self.tree[key]
        if len(st.actions) == 1:
            return 0
        under = np.where(st.n_visits < self.n0)[0]
        if len(under) > 0:
            return int(self.rng.choice(under))
        total_n, var = float(np.sum(st.n_visits)), self.regularized_variance(st)
        std, base = np.sqrt(var), self.policy_name.replace("+Bellman", "").replace("+AvgBackup", "")
        if base == "UCT":
            return int(np.argmax(st.q_mean + max(1.0, st.max_abs_q) * np.sqrt(2.0 * np.log(max(1.0, total_n)) / st.n_visits)))
        if base == "UCB-C":
            return int(np.argmax(st.q_mean + self.ucb_c * (std / np.sqrt(st.n_visits))))
        return self._select_ocba(st, total_n, var, std)

    def update_node_stats(self, key: str, act_idx: int, sample_q: float) -> None:
        st = self.tree[key]
        st.n_visits[act_idx] += 1.0
        delta = sample_q - st.q_mean[act_idx]
        st.q_mean[act_idx] += delta / st.n_visits[act_idx]
        st.m2[act_idx] += delta * (sample_q - st.q_mean[act_idx])
        st.max_abs_q = max(st.max_abs_q, abs(sample_q))
        total_n, visited = float(np.sum(st.n_visits)), st.n_visits > 0
        prec = np.where(visited, st.n_visits / np.maximum(1e-6, self.regularized_variance(st)), 0.0)
        prec_sum = float(np.sum(prec))
        st.v_bar = float(np.sum(prec * st.q_mean) / prec_sum) if prec_sum > 1e-12 else float(np.dot(st.n_visits / total_n, st.q_mean))
        alpha = 1.0 - 1.0 / (5.0 * total_n)
        st.v_hat = (1.0 - alpha) * st.v_bar + alpha * float(np.max(st.q_mean[visited])) if self.use_bellman_backup else st.v_bar
        adv = np.maximum(0.0, st.q_mean - st.v_bar) * visited.astype(np.float64)
        adv_sum = float(np.sum(adv))
        if adv_sum > 1e-12:
            inst = adv / adv_sum
        else:
            inst = np.zeros(len(st.actions), dtype=np.float64)
            inst[int(np.argmax(np.where(visited, st.q_mean, -1e9)))] = 1.0
        st.strategy_sum += total_n * inst

    def _backpropagate_path(self, path: List[Tuple[str, int, int, int]], u0: float, start_round: int) -> None:
        cum_bellman_p0 = 0.0
        for idx in range(len(path) - 1, -1, -1):
            key, act_idx, player, node_round = path[idx]
            raw_u = u0 if player == 0 else -u0
            if self.use_bellman_backup and idx < len(path) - 1:
                child_key, _, child_player, _ = path[idx + 1]
                child_v = self.tree[child_key].v_hat
                sample_q = (child_v if player == child_player else -child_v) if (start_round == 2 or node_round == 2) else raw_u + (cum_bellman_p0 if player == 0 else -cum_bellman_p0)
            else:
                sample_q = raw_u
            st = self.tree[key]
            tot = float(np.sum(st.n_visits))
            if self.use_bellman_backup and tot >= len(st.actions):
                corr = 0.65 * (1.0 - 1.0 / (5.0 * tot)) * max(0.0, float(np.max(st.q_mean) - st.q_mean[act_idx]))
                cum_bellman_p0 += corr if player == 0 else -corr
            self.update_node_stats(key, act_idx, sample_q)

    def run_rollout(self, start_state: Optional[pyspiel.State] = None, start_round: int = 1) -> None:
        state = self.env.game.new_initial_state() if start_state is None else start_state.clone()
        cur_round, path = start_round, []
        while not state.is_terminal():
            if state.is_chance_node():
                cur_round = 2 if cur_round == 1 and len(state.history()) >= 2 else cur_round
                u, acc = self.rng.random(), 0.0
                for outcome, prob in state.chance_outcomes():
                    acc += prob
                    if u <= acc:
                        state.apply_action(outcome); break
                continue
            self.cumulative_touches += 1
            key = state.information_state_string()
            act_idx = self.select_action(key)
            path.append((key, act_idx, state.current_player(), cur_round))
            state.apply_action(self.tree[key].actions[act_idx])
        self._backpropagate_path(path, float(state.returns()[0]), start_round)

    def extract_policy(self, mode: str = "hybrid") -> DictPolicy:
        probs_by_infoset = {}
        for key, st in self.tree.items():
            total_n = float(np.sum(st.n_visits))
            if total_n < 1.0:
                dist = np.ones(len(st.actions), dtype=np.float64) / len(st.actions)
            elif mode == "visits" or self.policy_name in ("UCT", "UCT+Bellman", "UCB-C", "UCB-C+Bellman"):
                dist = st.n_visits / total_n
            else:
                s_sum = float(np.sum(st.strategy_sum))
                dist = st.strategy_sum / s_sum if s_sum > 1e-12 else st.n_visits / total_n
            probs_by_infoset[key] = {a: float(p) for a, p in zip(st.actions, dist)}
        return DictPolicy(self.env.game, probs_by_infoset)
