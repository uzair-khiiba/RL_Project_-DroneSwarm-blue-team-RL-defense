"""Tabular methods on a hand-designed abstraction of the DroneSwarm problem.

State abstraction (24 states, features.tab_state):
    success of last action (3) x malicious process on own drone (2)
    x any flagged malicious connection (2) x any IP currently blocked (2)
Action abstraction (5 macro-actions, features.MACROS):
    Sleep | Remove (own drone) | RetakeSuspect | BlockSuspect | AllowAll

One Q-table is shared by all 18 blue agents (each agent's experience updates the same table).

Methods (Sutton & Barto chapter references):
    dp         - certainty-equivalence model learning + Value Iteration (Ch. 4)
    mc         - on-policy first-visit Monte Carlo control with epsilon-soft policies (Ch. 5.4)
    sarsa      - on-policy TD control (Ch. 6.4)
    qlearning  - off-policy TD control (Ch. 6.5)

Experience is gathered 4 episodes at a time in parallel processes; the updates are then applied
in time order. The behaviour policy is therefore refreshed once per batch of episodes, not every
step (this is noted as a deviation from fully online SARSA / Q-learning in the report).
"""
from __future__ import annotations

import numpy as np

from .. import features as F
from ..policies import Policy
from ..rollout import run_many
from .common import RunLogger, set_seed, summarise
from .nn import agent_segments, shaped_reward

DEFAULTS = dict(iters=60, episodes_per_iter=4, gamma=0.95, alpha=0.05, eps_start=0.5, eps_end=0.05,
                eps_decay_iters=40, shaping=0.0, credit=(2.0, 1.0), scenario=None)


class TabularPolicy(Policy):
    def __init__(self, Q: np.ndarray, name: str, eps: float = 0.0):
        self.Q, self.name, self.eps = Q, name, eps

    def act(self, obs, t):
        acts, info = {}, {}
        for a, o in obs.items():
            s = F.tab_state(o, a)
            if self.rng.random() < self.eps:
                m = int(self.rng.integers(F.N_MACROS))
            else:
                q = self.Q[s]
                m = int(self.rng.choice(np.flatnonzero(q == q.max())))  # random tie-break
            acts[a] = F.macro_to_raw(m, o, a, self.rng)
            info[a] = {"s": s, "m": m}
        return acts, info


def _segments(results, gamma=0.95, beta=(0.0, (0.0, 0.0))):
    """Per agent segment: arrays of (s, m, r, s_next or -1 if evicted, done)."""
    for _, trans in results:
        for agent, seg in agent_segments(trans):
            S = [st["info"]["s"] for st in seg]
            M = [st["info"]["m"] for st in seg]
            R = [shaped_reward(st, gamma, *beta) for st in seg]
            S2 = [F.tab_state(st["next_obs"], agent) if st["next_obs"] is not None else -1 for st in seg]
            D = [st["done"] for st in seg]
            yield S, M, R, S2, D


def _td_update(Q, results, cfg, method):
    g, al = cfg["gamma"], cfg["alpha"]
    td = []
    for S, M, R, S2, D in _segments(results, cfg["gamma"], (cfg["shaping"], cfg["credit"])):
        for k in range(len(S)):
            s, m, r = S[k], M[k], R[k]
            if D[k]:
                target = r
            elif S2[k] < 0:  # evicted: truncation, bootstrap from own state
                target = r + g * Q[s].max()
            elif method == "qlearning":
                target = r + g * Q[S2[k]].max()
            else:  # sarsa: next action actually taken by this agent (if any)
                m2 = M[k + 1] if k + 1 < len(S) else int(Q[S2[k]].argmax())
                target = r + g * Q[S2[k], m2]
            td.append(target - Q[s, m])
            Q[s, m] += al * (target - Q[s, m])
    return float(np.mean(np.abs(td))) if td else 0.0


def _mc_update(Q, N, results, cfg):
    """First-visit MC: average of returns following the first visit of (s, m) in each segment."""
    g = cfg["gamma"]
    for S, M, R, S2, D in _segments(results, cfg["gamma"], (cfg["shaping"], cfg["credit"])):
        G = 0.0 if D[-1] else Q[S[-1]].max()
        returns = np.zeros(len(S))
        for k in reversed(range(len(S))):
            G = R[k] + g * G
            returns[k] = G
        seen = set()
        for k in range(len(S)):
            sm = (S[k], M[k])
            if sm in seen:
                continue
            seen.add(sm)
            N[sm] += 1
            Q[sm] += (returns[k] - Q[sm]) / N[sm]
    return 0.0


def value_iteration(P, R, gamma, tol=1e-8):
    """P[s,a,s'], R[s,a] -> (V, greedy policy, iterations)."""
    V = np.zeros(P.shape[0])
    for it in range(10_000):
        Qsa = R + gamma * P @ V
        V_new = Qsa.max(1)
        if np.max(np.abs(V_new - V)) < tol:
            break
        V = V_new
    return V_new, Qsa, it


def train(method: str, seed: int, **overrides):
    assert method in ("dp", "mc", "sarsa", "qlearning")
    cfg = {**DEFAULTS, **overrides}
    set_seed(seed)
    name = method + cfg.pop("suffix", "")
    log = RunLogger(name, seed, {"algo": method, "seed": seed, **cfg})
    Q = np.zeros((F.N_TAB_STATES, F.N_MACROS))
    Ncount = np.zeros_like(Q)
    counts = np.zeros((F.N_TAB_STATES, F.N_MACROS, F.N_TAB_STATES))
    rsum = np.zeros_like(Q)
    ep_seed = seed * 100_000 + 70_000
    best = -1e18
    for it in range(cfg["iters"]):
        frac = min(1.0, it / cfg["eps_decay_iters"])
        eps = cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])
        if method == "dp":
            eps = 1.0 if it < cfg["iters"] // 2 else 0.0  # explore to fit the model, then exploit
        pol = TabularPolicy(Q.copy(), method, eps=eps)
        seeds = list(range(ep_seed, ep_seed + cfg["episodes_per_iter"]))
        ep_seed += cfg["episodes_per_iter"]
        results = run_many(pol, seeds, cfg["scenario"], collect=True)
        extra = {}
        if method in ("sarsa", "qlearning"):
            extra["mean_abs_td"] = _td_update(Q, results, cfg, method)
        elif method == "mc":
            _mc_update(Q, Ncount, results, cfg)
        else:  # dp: fit model P(s'|s,a), R(s,a) from all experience, then solve it by value iteration
            for S, M, R, S2, D in _segments(results, cfg["gamma"], (cfg["shaping"], cfg["credit"])):
                for s, m, r, s2, d in zip(S, M, R, S2, D):
                    if s2 >= 0 and not d:
                        counts[s, m, s2] += 1
                    rsum[s, m] += r
                    Ncount[s, m] += 1
            n_sa = counts.sum(-1, keepdims=True)
            P = np.where(n_sa > 0, counts / np.maximum(n_sa, 1), np.eye(F.N_TAB_STATES)[:, None, :])
            Rm = np.where(Ncount > 0, rsum / np.maximum(Ncount, 1), -1.0)
            V, Qvi, n_vi = value_iteration(P, Rm, cfg["gamma"])
            Q[:] = Qvi
            extra["vi_iterations"] = n_vi
            np.save(log.dir / "P.npy", P); np.save(log.dir / "R.npy", Rm)
        s = summarise(results)
        log.log({"iter": it, "episodes": (it + 1) * cfg["episodes_per_iter"], "eps": eps, **s, **extra})
        np.save(log.dir / "last.npy", Q)
        if s["ret_mean"] > best and eps <= 0.2:
            best = s["ret_mean"]
            np.save(log.dir / "best.npy", Q)
    np.save(log.dir / "visits.npy", Ncount)
    return log.dir


def load_policy(path, name):
    return TabularPolicy(np.load(path), name, eps=0.0)
