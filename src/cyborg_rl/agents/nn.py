"""Neural-network building blocks and the policy wrapper used by DQN, REINFORCE and PPO.

All 18 blue agents share ONE network (parameter sharing). Each agent feeds its own local
observation (plus a one-hot agent id) through it, so the policy is decentralised at execution time.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .. import features as F
from ..policies import Policy


def mlp(inp: int, out: int, hidden=(256, 256)) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Decentralised actor pi(a | own obs).  Critic V(own obs [, global state]).

    central=True gives a centralised critic (CTDE, as in MAPPO): during training only, the critic
    also sees the true swarm state, which lowers the variance of advantage estimates. Execution
    uses the actor alone, so the deployed policy never sees privileged information.
    """

    def __init__(self, n_actions: int, hidden=(256, 256), central: bool = False, factored: bool = False):
        super().__init__()
        from ..rollout import GLOBAL_DIM
        self.central = central
        # factored: 5 action-type logits + 3 x N target logits (Retake / Block / Allow), see logits()
        self.factored = factored and n_actions == F.N_RAW_ACTIONS
        out = len(F.ACTION_TYPES) + 3 * F.N_DRONES if self.factored else n_actions
        self.actor = mlp(F.FEATURE_DIM, out, hidden)
        self.critic = mlp(F.FEATURE_DIM + (GLOBAL_DIM if central else 0), 1, hidden)
        # small final layer -> near-uniform initial policy
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def logits(self, x):
        """Log-probabilities over the 56 raw actions.

        Factored parameterisation: pi(a) = pi(type) * pi(target | type), where type is one of
        Retake / Remove / Block / Allow / Sleep and only Retake, Block and Allow take a target drone.
        This is still a full distribution over the 56 raw CybORG actions, so PPO is unchanged, but
        the initial policy is uniform over action TYPES (20% each) instead of over the 56 actions
        (where 64% of the mass would fall on Block/Allow), and credit for 'what to do' is shared
        across targets.
        """
        z = self.actor(x)
        if not self.factored:
            return z
        n = F.N_DRONES
        lt = torch.log_softmax(z[..., :5], -1)
        tr, tb, ta = (torch.log_softmax(z[..., 5 + k * n:5 + (k + 1) * n], -1) for k in range(3))
        # raw layout: Retake 0..n-1 | Remove n | Block n+1..2n | Allow 2n+1..3n | Sleep 3n+1
        return torch.cat([lt[..., 0:1] + tr, lt[..., 1:2], lt[..., 2:3] + tb, lt[..., 3:4] + ta, lt[..., 4:5]], -1)

    def dist(self, x):
        return torch.distributions.Categorical(logits=self.logits(x))

    def value(self, x, g=None):
        if self.central:
            x = torch.cat([x, g], -1)
        return self.critic(x).squeeze(-1)


class QNet(nn.Module):
    def __init__(self, n_actions: int, hidden=(256, 256)):
        super().__init__()
        self.q = mlp(F.FEATURE_DIM, n_actions, hidden)

    def forward(self, x):
        return self.q(x)


class NNPolicy(Policy):
    """Executes a shared network for every active blue agent.

    kind:  "pg" (ActorCritic) or "q" (QNet)
    mode:  "sample" (stochastic policy), "greedy" (argmax), "eps" (epsilon-greedy, for DQN exploration)
    macro: if True the network chooses among the 5 macro-actions instead of the 56 raw actions
    """

    def __init__(self, net, kind: str, name: str, mode: str = "sample", eps: float = 0.0, macro: bool = False):
        self.net, self.kind, self.name, self.mode, self.eps, self.macro = net, kind, name, mode, eps, macro

    def act(self, obs, t):
        agents = list(obs)
        if not agents:
            return {}, {}
        X = np.stack([F.nn_features(obs[a], a, t, self.last.get(a)) for a in agents])
        xt = torch.as_tensor(X)
        with torch.no_grad():
            if self.kind == "pg":
                logits = self.net.logits(xt)
                v = np.zeros(len(agents)) if self.net.central else self.net.value(xt).numpy()
                d = torch.distributions.Categorical(logits=logits)
                a_t = logits.argmax(-1) if self.mode == "greedy" else d.sample()
                logp = d.log_prob(a_t).numpy()
            else:
                q = self.net(xt)
                a_t = q.argmax(-1)
                v = q.max(-1).values.numpy()
                logp = np.zeros(len(agents))
        a_net = a_t.numpy()
        n_out = F.N_MACROS if self.macro else F.N_RAW_ACTIONS
        acts, info = {}, {}
        for i, a in enumerate(agents):
            an = int(a_net[i])
            if self.mode == "eps" and self.rng.random() < self.eps:
                an = int(self.rng.integers(n_out))
            raw = F.macro_to_raw(an, obs[a], a, self.rng) if self.macro else an
            acts[a] = raw
            info[a] = {"x": X[i], "a": an, "logp": float(logp[i]), "v": float(v[i])}
            self.last[a] = raw
        return acts, info


def agent_segments(trans: dict):
    """Split each agent's trajectory into contiguous segments.

    Yields lists of steps. A segment ends either at episode end (terminal) or when the agent is
    evicted from its drone (truncated: we bootstrap from the value of its last observation rather
    than treating eviction as a zero-reward terminal state, which would reward getting evicted).
    """
    for agent, steps in trans.items():
        seg = []
        for k, s in enumerate(steps):
            seg.append(s)
            nxt = steps[k + 1] if k + 1 < len(steps) else None
            if s["done"] or nxt is None or nxt["t"] != s["t"] + 1:
                yield agent, seg
                seg = []


REWARD_SCALE = 1.0 / 18.0  # per-step reward in [-1, 0]; terminal eviction penalty up to -500


def shaped_reward(step: dict, gamma: float, beta: float = 0.0, credit: tuple = (0.0, 0.0)) -> float:
    """Per-agent learning reward = scaled team reward + optional credit-assignment terms.

    beta   : weight of potential-based shaping  beta * (gamma * Phi_i(s') - Phi_i(s)), Phi_i from the agent's
             radio neighbourhood (Ng et al., 1999; Devlin & Kudenko, 2011).
    credit : (c_retake, c_remove) difference-reward approximation (Wolpert & Tumer, 2002; Agogino & Tumer,
             2008). A successful RetakeControl means THIS agent recaptured a seized drone (verified: success
             <=> target had no defender and now has one), and a successful RemoveOtherSessions means it
             evicted a red foothold from its own drone. Without the action that drone stays lost, so the
             agent's own contribution D_i is approximated by a constant per recapture / purge.
    Evaluation never uses this: all reported returns are CybORG's team reward.
    """
    r = step["rew"] * REWARD_SCALE
    if beta:
        phi_next = 0.0 if step["done"] else step["phi_next"]  # Phi(terminal) = 0
        r += beta * (gamma * phi_next - step["phi"])
    if (credit[0] or credit[1]) and step["next_obs"] is not None and int(step["next_obs"][0]) == 0:
        kind = F.raw_action_type(step["act"])
        if kind == "RetakeControl":
            r += credit[0]
        elif kind == "RemoveOtherSessions":
            r += credit[1]
    return r
