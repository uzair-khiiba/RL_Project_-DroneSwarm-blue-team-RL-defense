"""Load any policy by name: a baseline ("react_retake") or a trained run ("ppo/seed0")."""
from __future__ import annotations

import json
from pathlib import Path

from .policies import BASELINES, make_baseline

TRAIN = Path(__file__).resolve().parents[2] / "results" / "train"
LEARNED = ["bc", "ppo_macro_bc", "dp", "mc", "sarsa", "qlearning", "dqn", "reinforce_macro", "reinforce_macro_lr1e4",
           "ppo_macro", "ppo", "ppo_macro_bc_nocredit", "ppo_macro_bc_local"]


def get_policy(name: str, checkpoint: str = "last"):
    if name in BASELINES:
        return make_baseline(name)
    algo, _, run = name.partition("/")
    run = run or "seed0"
    from .agents import dqn, pg, tabular
    if algo in ("dp", "mc", "sarsa", "qlearning"):
        return tabular.load_policy(TRAIN / algo / run / f"{checkpoint}.npy", algo)
    if algo in ("dqn", "dqn_raw"):
        d = TRAIN / algo / run
        cfg = json.loads((d / "config.json").read_text())
        return dqn.load_policy(d / f"{checkpoint}.pt", name=algo, macro=cfg.get("macro", False))
    if algo == "bc":  # the behaviour-cloned initialisation of the BC+PPO run, before any RL
        d = TRAIN / "ppo_macro_bc" / run
        return pg.load_policy(d / "bc.pt", macro=True, name="bc", central=True)
    if algo.startswith(("ppo", "reinforce")):
        d = TRAIN / ("ppo" if algo == "ppo_greedy" else algo) / run
        cfg = json.loads((d / "config.json").read_text())
        return pg.load_policy(d / f"{checkpoint}.pt", macro=cfg.get("macro", False),
                              mode="greedy" if algo == "ppo_greedy" else "sample", name=algo,
                              hidden=tuple(cfg.get("hidden", (256, 256))),
                              central=cfg.get("central", False), factored=cfg.get("factored", False))
    raise KeyError(f"unknown policy {name!r}; baselines: {BASELINES}, learned: {LEARNED}")


def available():
    names = list(BASELINES)
    for algo in LEARNED:
        d = TRAIN / {"ppo_greedy": "ppo", "bc": "ppo_macro_bc"}.get(algo, algo)
        for run in sorted(d.glob("seed*")):
            if any(run.glob("bc.pt" if algo == "bc" else "last.*")):
                names.append(f"{algo}/{run.name}")
    return names
