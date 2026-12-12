"""k-armed bandits (Sutton & Barto, Chapter 2) for choosing a defence STRATEGY per mission.

Each arm is one fixed defence strategy (policies.BASELINES). Pulling an arm = flying one whole
500-step mission with that strategy; the bandit reward is the mission's delivery rate in [0, 1].
The bandit sees no state at all, which is exactly what separates it from full RL.

Because a pull costs a full simulation (~5 s), we first fly `episodes_per_arm` REAL CybORG missions
per arm, then replay bandit runs by sampling (with replacement) from those real outcomes. This lets
us average 2000 independent bandit runs, as in Sutton & Barto Fig. 2.2-2.6.

Algorithms: epsilon-greedy (sample average), optimistic greedy (Q0=1, constant alpha),
UCB (c), gradient bandit (soft-max preferences with average-reward baseline).
"""
from __future__ import annotations

import json

import numpy as np

from ..policies import BASELINES, make_baseline
from ..rollout import run_many
from .common import RESULTS


def collect_arm_rewards(episodes_per_arm=40, seed0=2_000_000):
    out = {}
    for k, arm in enumerate(BASELINES):
        seeds = range(seed0 + k * 10_000, seed0 + k * 10_000 + episodes_per_arm)
        res = run_many(make_baseline(arm), seeds)
        out[arm] = [m["delivery_rate"] for m, _ in res]
        print(f"arm {arm:13s} mean delivery {np.mean(out[arm]):.3f} ± {np.std(out[arm]):.3f}", flush=True)
    return out


def run_bandit(algo, pools, steps, rng, eps=0.1, c=0.5, alpha=0.1, q0=0.0):
    arms = list(pools)
    k = len(arms)
    Q = np.full(k, q0, float)
    N = np.zeros(k)
    H = np.zeros(k)
    rbar = 0.0
    chosen, rewards = np.zeros(steps, int), np.zeros(steps)
    for t in range(steps):
        if algo == "eps_greedy":
            a = rng.integers(k) if rng.random() < eps else rng.choice(np.flatnonzero(Q == Q.max()))
        elif algo == "optimistic":
            a = rng.choice(np.flatnonzero(Q == Q.max()))
        elif algo == "ucb":
            if (N == 0).any():
                a = int(np.flatnonzero(N == 0)[0])
            else:
                ucb = Q + c * np.sqrt(np.log(t + 1) / N)
                a = rng.choice(np.flatnonzero(ucb == ucb.max()))
        elif algo == "gradient":
            pi = np.exp(H - H.max()); pi /= pi.sum()
            a = rng.choice(k, p=pi)
        r = float(rng.choice(pools[arms[a]]))
        N[a] += 1
        if algo == "optimistic":
            Q[a] += alpha * (r - Q[a])
        elif algo == "gradient":
            rbar += (r - rbar) / (t + 1)
            onehot = np.eye(k)[a]
            H += alpha * (r - rbar) * (onehot - pi)
        else:
            Q[a] += (r - Q[a]) / N[a]
        chosen[t], rewards[t] = a, r
    return chosen, rewards


ALGOS = {
    "eps_greedy (ε=0.1)": dict(algo="eps_greedy", eps=0.1),
    "eps_greedy (ε=0.01)": dict(algo="eps_greedy", eps=0.01),
    "optimistic (Q0=1, α=0.1)": dict(algo="optimistic", q0=1.0, alpha=0.1),
    "UCB (c=0.2)": dict(algo="ucb", c=0.2),
    "gradient (α=0.1)": dict(algo="gradient", alpha=0.1),
}


def experiment(pools, runs=2000, steps=300, seed=0):
    rng = np.random.default_rng(seed)
    arms = list(pools)
    means = np.array([np.mean(pools[a]) for a in arms])
    best = int(means.argmax())
    out = {"arms": arms, "arm_means": means.tolist(), "best_arm": arms[best], "curves": {}}
    for label, kw in ALGOS.items():
        R = np.zeros((runs, steps))
        OPT = np.zeros((runs, steps))
        PICK = np.zeros((len(arms), steps))
        for i in range(runs):
            ch, r = run_bandit(pools=pools, steps=steps, rng=rng, **kw)
            R[i], OPT[i] = r, ch == best
            PICK[ch, np.arange(steps)] += 1
        out["curves"][label] = {
            "avg_reward": R.mean(0).tolist(),
            "pct_optimal": OPT.mean(0).tolist(),
            "cum_regret": np.cumsum(means[best] - R.mean(0)).tolist(),
            "arm_share": (PICK / runs).tolist(),
        }
        print(f"{label:26s} final %opt {OPT[:, -50:].mean():.2f}  avg reward {R[:, -50:].mean():.3f}", flush=True)
    return out


def main(episodes_per_arm=40, runs=2000, steps=300):
    d = RESULTS / "bandit"
    d.mkdir(parents=True, exist_ok=True)
    pools = collect_arm_rewards(episodes_per_arm)
    (d / "arm_rewards.json").write_text(json.dumps(pools))
    out = experiment(pools, runs, steps)
    (d / "bandit_results.json").write_text(json.dumps(out))
    return out
