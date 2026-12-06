"""Deep Q-Network (Mnih et al., 2015) with Double-DQN targets (van Hasselt et al., 2016).

    target = r + gamma * Q_target(s', argmax_a Q_online(s', a))   (0 at episode end)
    loss   = Huber(Q_online(s, a) - target)

One shared Q-network for all blue agents. Experience is gathered by 4 parallel actor processes
with an epsilon-greedy policy; the learner samples minibatches from a replay buffer and Polyak-
averages a target network.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as Fnn

from .. import features as F
from ..rollout import run_many
from .common import RunLogger, set_seed, summarise
from .nn import NNPolicy, QNet, agent_segments, shaped_reward

DEFAULTS = dict(
    iters=120, episodes_per_iter=4, gamma=0.99, lr=3e-4, batch=256, updates_per_iter=600,
    buffer=300_000, tau=0.005, eps_start=1.0, eps_end=0.05, eps_decay_iters=60, hidden=(256, 256),
    macro=True, shaping=0.0, credit=(2.0, 1.0), scenario=None,
)


class Replay:
    def __init__(self, cap):
        self.cap, self.n, self.i = cap, 0, 0
        self.x = np.zeros((cap, F.FEATURE_DIM), np.float32)
        self.x2 = np.zeros((cap, F.FEATURE_DIM), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)

    def add(self, x, a, r, x2, d):
        k = len(x)
        idx = (self.i + np.arange(k)) % self.cap
        self.x[idx], self.a[idx], self.r[idx], self.x2[idx], self.d[idx] = x, a, r, x2, d
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, b, rng):
        idx = rng.integers(self.n, size=b)
        t = torch.as_tensor
        return t(self.x[idx]), t(self.a[idx]), t(self.r[idx]), t(self.x2[idx]), t(self.d[idx])


def _transitions(results, gamma, beta):
    X, A, R, X2, D = [], [], [], [], []
    for _, trans in results:
        for agent, seg in agent_segments(trans):
            for k, s in enumerate(seg):
                X.append(s["info"]["x"]); A.append(s["info"]["a"]); R.append(shaped_reward(s, gamma, *beta))
                if s["done"]:
                    X2.append(s["info"]["x"]); D.append(1.0)
                elif s["next_obs"] is not None:
                    X2.append(F.nn_features(s["next_obs"], agent, s["t"] + 1, s["act"])); D.append(0.0)
                else:  # evicted: truncation, bootstrap from own last observation
                    X2.append(s["info"]["x"]); D.append(0.0)
    return np.array(X), np.array(A), np.array(R, np.float32), np.array(X2), np.array(D, np.float32)


def train(seed: int, **overrides):
    cfg = {**DEFAULTS, **overrides}
    name = "dqn" + ("" if cfg["macro"] else "_raw") + cfg.pop("suffix", "")
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n_act = F.N_MACROS if cfg["macro"] else F.N_RAW_ACTIONS
    q, q_targ = QNet(n_act, cfg["hidden"]), QNet(n_act, cfg["hidden"])
    q_targ.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg["lr"])
    buf = Replay(cfg["buffer"])
    log = RunLogger(name, seed, {"algo": "dqn", "seed": seed, **cfg})
    best = -1e18
    ep_seed = seed * 100_000 + 50_000
    for it in range(cfg["iters"]):
        frac = min(1.0, it / cfg["eps_decay_iters"])
        eps = cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])
        policy = NNPolicy(q, "q", name, mode="eps", eps=eps, macro=cfg["macro"])
        seeds = list(range(ep_seed, ep_seed + cfg["episodes_per_iter"]))
        ep_seed += cfg["episodes_per_iter"]
        results = run_many(policy, seeds, cfg["scenario"], collect=True)
        buf.add(*_transitions(results, cfg["gamma"], (cfg["shaping"], cfg["credit"])))
        losses, qs = [], []
        for _ in range(cfg["updates_per_iter"]):
            x, a, r, x2, d = buf.sample(cfg["batch"], rng)
            with torch.no_grad():
                a2 = q(x2).argmax(-1, keepdim=True)
                target = r + cfg["gamma"] * (1 - d) * q_targ(x2).gather(1, a2).squeeze(1)
            qsa = q(x).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = Fnn.smooth_l1_loss(qsa, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
            with torch.no_grad():
                for p, pt in zip(q.parameters(), q_targ.parameters()):
                    pt.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
            losses.append(float(loss)); qs.append(float(qsa.mean()))
        s = summarise(results)
        log.log({"iter": it, "episodes": (it + 1) * cfg["episodes_per_iter"], "eps": eps, "buffer": buf.n,
                 **s, "td_loss": float(np.mean(losses)), "mean_q": float(np.mean(qs))})
        torch.save(q.state_dict(), log.dir / "last.pt")
        if s["ret_mean"] > best and eps <= 0.2:
            best = s["ret_mean"]
            torch.save(q.state_dict(), log.dir / "best.pt")
    return log.dir


def load_policy(path, name="dqn", hidden=(256, 256), macro=True):
    q = QNet(F.N_MACROS if macro else F.N_RAW_ACTIONS, hidden)
    q.load_state_dict(torch.load(path))
    q.eval()
    return NNPolicy(q, "q", name, mode="greedy", macro=macro)
