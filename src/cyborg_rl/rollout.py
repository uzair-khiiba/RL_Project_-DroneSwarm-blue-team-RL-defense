"""Episode runner shared by training, evaluation and visualisation.

Rewards: CybORG gives every blue agent the same team reward each step:
    -1 per failed green data transfer (18 green agents -> range [-18, 0]),
    plus, if every blue agent is evicted, a terminal penalty of -18 x (remaining steps).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import warnings
from collections import Counter

import numpy as np

from . import features as F
from .env_utils import make_env, snapshot

warnings.filterwarnings("ignore")


def _true_counts(cyborg):
    st = cyborg.environment_controller.state
    blue, red_root, red_user = set(), set(), set()
    for agent, sessions in st.sessions.items():
        for s in sessions.values():
            if not s.active:
                continue
            if "blue" in agent:
                blue.add(s.hostname)
            elif "red" in agent:
                (red_root if s.username in ("root", "SYSTEM") else red_user).add(s.hostname)
    return len(blue), len(red_root), len(red_user - red_root)


GLOBAL_DIM = 3 * F.N_DRONES + 4


def global_state(cyborg, step: int) -> np.ndarray:
    """True swarm state for the centralised critic (training only; actors never see it).

    per drone: defender present, red foothold (user), red seized (root)  + team counts + time.
    """
    st = cyborg.environment_controller.state
    g = np.zeros((F.N_DRONES, 3), np.float32)
    for agent, sessions in st.sessions.items():
        for s in sessions.values():
            if not s.active or not s.hostname.startswith("drone_"):
                continue
            j = int(s.hostname.split("_")[-1])
            if "blue" in agent:
                g[j, 0] = 1
            elif "red" in agent:
                g[j, 2 if s.username in ("root", "SYSTEM") else 1] = 1
    g[:, 1] *= 1 - g[:, 2]
    counts = g.sum(0) / F.N_DRONES
    return np.concatenate([g.ravel(), counts, [step / F.MAX_STEPS]]).astype(np.float32)


def potentials(cyborg, g: np.ndarray) -> np.ndarray:
    """Per-agent shaping potential Phi_i(s) (one value per drone/agent).

    Phi_i = -( #seized + 0.5 * #red-foothold ) over drone i and its current radio neighbours.
    Used for potential-based shaping  F_i = gamma * Phi_i(s') - Phi_i(s)  (Ng et al., 1999), which in a
    multi-agent stochastic game leaves the Nash equilibria unchanged (Devlin & Kudenko, 2011).
    """
    status = g[:3 * F.N_DRONES].reshape(F.N_DRONES, 3)
    bad = status[:, 2] + 0.5 * status[:, 1]
    adj = np.eye(F.N_DRONES, dtype=np.float32)
    for a, b in cyborg.environment_controller.state.link_diagram.edges:
        if a.startswith("drone_") and b.startswith("drone_"):
            i, j = int(a.split("_")[-1]), int(b.split("_")[-1])
            adj[i, j] = adj[j, i] = 1
    return -(adj @ bad)


def run_episode(policy, seed: int, scenario: dict | None = None, collect: bool = False,
                trace: bool = False, max_steps: int = F.MAX_STEPS):
    """Play one episode. Returns (metrics, transitions or None, trace or None).

    transitions: dict agent -> list of steps, each a dict with keys
        obs, act, rew, t, info, next_obs (None when the agent was evicted), done (episode end)
    """
    scenario = dict(scenario or {})
    scenario.setdefault("maximum_steps", max_steps)
    cyborg, env = make_env(seed=seed, **scenario)
    obs = env.reset()
    policy.reset(seed)

    trans = {} if collect else None
    frames = [snapshot(cyborg, 0, {}, 0.0, False)] if trace else None
    ret, step, lost = 0.0, 0, False
    alive = set()
    rewards, blue_hist, red_hist = [], [], []
    act_counts = Counter()

    while True:
        agents = [a for a in (alive if step else env.agents) if a in obs]
        if collect:
            g = g_next if step else global_state(cyborg, step)
            phi = phi_next if step else potentials(cyborg, g)
        acts, info = policy.act({a: obs[a] for a in agents}, step)
        next_obs, rew, dones, _ = env.step(acts)
        step += 1
        r = float(np.mean(list(rew.values()))) if rew else 0.0
        alive = set(env.agents)  # computed once: env.agents is expensive in CybORG
        done = (not alive) or step >= scenario["maximum_steps"] or bool(dones and any(dones.values()))
        if done and step < scenario["maximum_steps"]:
            lost = True  # every blue agent evicted before the mission ended
        ret += r
        rewards.append(r)
        b, rr, _ = _true_counts(cyborg)
        blue_hist.append(b)
        red_hist.append(rr)
        for a, i in acts.items():
            act_counts[F.raw_action_type(i)] += 1
        if collect:
            g_next = global_state(cyborg, step)
            phi_next = potentials(cyborg, g_next)
            for a in agents:
                trans.setdefault(a, []).append({
                    "obs": obs[a], "act": acts[a], "rew": float(rew.get(a, r)), "t": step - 1,
                    "info": info.get(a, {}), "g": g,
                    "phi": float(phi[int(a.split("_")[-1])]), "phi_next": float(phi_next[int(a.split("_")[-1])]),
                    "next_obs": next_obs.get(a) if a in alive else None,
                    "done": done,
                })
        if trace:
            labels = {a: env.get_action_space(a)[i] for a, i in acts.items()}
            frames.append(snapshot(cyborg, step, labels, r, done))
        obs = next_obs
        if done:
            break

    total_acts = max(sum(act_counts.values()), 1)
    metrics = {
        "seed": seed,
        "return": ret,
        "steps": step,
        "lost": lost,
        # share of the mission's 18 x 500 green transfers that succeeded (a lost mission delivers nothing more)
        "delivery_rate": 1.0 + ret / (18.0 * scenario["maximum_steps"]),
        "mean_blue": float(np.mean(blue_hist)),
        "final_blue": blue_hist[-1],
        "mean_red_root": float(np.mean(red_hist)),
        "action_share": {k: v / total_acts for k, v in act_counts.items()},
    }
    return metrics, trans, frames


# ---------------------------------------------------------------- parallel helpers
def _worker_init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    warnings.filterwarnings("ignore")


def _run(args):
    policy, seed, scenario, collect = args
    return run_episode(policy, seed, scenario, collect=collect)


_POOL = None


def pool(n_workers: int | None = None):
    global _POOL
    if _POOL is None:
        n = n_workers or max(1, (os.cpu_count() or 2))
        _POOL = mp.get_context("fork").Pool(n, initializer=_worker_init)
    return _POOL


def run_many(policy, seeds, scenario=None, collect=False, n_workers=None):
    """Run episodes in parallel (one process per CPU core). Returns list of (metrics, transitions)."""
    out = pool(n_workers).map(_run, [(policy, s, scenario, collect) for s in seeds])
    return [(m, t) for m, t, _ in out]
