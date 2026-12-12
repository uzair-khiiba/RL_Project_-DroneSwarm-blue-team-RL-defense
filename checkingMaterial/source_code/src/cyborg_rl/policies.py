"""Policy interface plus the non-learning reference defenders.

A policy maps the observations of all active blue agents to raw action indices:

    policy.reset(seed)                     # start of an episode
    acts, info = policy.act(obs, t)        # obs: {agent: raw obs}, returns {agent: int}, {agent: dict}

Every learner in this project (bandit, tabular, DQN, REINFORCE, PPO) implements the same
interface, so the same evaluation, visualisation and demo code is used for all of them.
"""
from __future__ import annotations

import numpy as np

from . import features as F


class Policy:
    name = "policy"

    def reset(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.last = {}

    def act(self, obs: dict, t: int):
        raise NotImplementedError


class MacroRulePolicy(Policy):
    """A fixed (state-independent or hand-written) rule over the 5 macro-actions."""

    def __init__(self, name: str):
        self.name = name  # key into RULES; rule(parsed_obs, rng) -> macro index (looked up so it pickles)

    def act(self, obs, t):
        acts, info = {}, {}
        rule = RULES[self.name]
        for a, o in obs.items():
            m = rule(F.parse(o, a), self.rng)
            acts[a] = F.macro_to_raw(m, o, a, self.rng)
            info[a] = {"m": m}
        return acts, info


class RandomRawPolicy(Policy):
    name = "random"

    def act(self, obs, t):
        return {a: int(self.rng.integers(F.N_RAW_ACTIONS)) for a in obs}, {}


M = {name: i for i, name in enumerate(F.MACROS)}


def _flag(p):
    return bool(np.any(np.delete(p.flagged, p.own) > 0))


RULES = {
    # never act
    "sleep": lambda p, rng: M["Sleep"],
    # always purge non-root sessions on own drone
    "remove": lambda p, rng: M["Remove"],
    # classic IDS reaction: clean own drone, firewall the source of malicious traffic
    "react_block": lambda p, rng: M["Remove"] if p.proc else (M["BlockSuspect"] if _flag(p) else M["Sleep"]),
    # clean own drone, re-take control of drones that are sending malicious traffic
    "react_retake": lambda p, rng: M["Remove"] if p.proc else (M["RetakeSuspect"] if _flag(p) else M["Remove"]),
    # mostly purge; sometimes try to recapture a (random or suspicious) drone
    "patrol": lambda p, rng: M["RetakeSuspect"] if (_flag(p) or rng.random() < 0.3) else M["Remove"],
}


def make_baseline(name: str) -> Policy:
    if name == "random":
        return RandomRawPolicy()
    return MacroRulePolicy(name)


BASELINES = ["sleep", "random", "remove", "react_block", "react_retake", "patrol"]
