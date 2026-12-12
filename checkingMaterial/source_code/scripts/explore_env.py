"""Run the CybORG DroneSwarm (CAGE Challenge 3) scenario and report its RL interface.

Usage: python scripts/explore_env.py [--episodes N]
"""
import argparse
import time
from collections import Counter

import numpy as np
from CybORG import CybORG, CYBORG_VERSION
from CybORG.Agents.Wrappers.PettingZooParallelWrapper import PettingZooParallelWrapper
from CybORG.Simulator.Scenarios import DroneSwarmScenarioGenerator


def make_env(seed):
    sg = DroneSwarmScenarioGenerator()
    cyborg = CybORG(sg, "sim", seed=seed)
    return cyborg, PettingZooParallelWrapper(cyborg)


def describe(cyborg, env):
    obs = env.reset()
    a0 = env.possible_agents[0]
    print(f"CybORG v{CYBORG_VERSION}")
    print(f"possible agents ({len(env.possible_agents)}): {env.possible_agents[:3]} ...")
    print(f"observation space ({a0}): MultiDiscrete, length {len(env.observation_space(a0).nvec)}")
    print(f"action space ({a0}): Discrete({env.action_space(a0).n})")
    kinds = Counter(a.split()[0] for a in env.get_action_space(a0))
    print(f"action breakdown: {dict(kinds)}")
    print(f"sample obs[:25] for {a0}: {obs[a0][:25].tolist()}")
    all_agents = list(cyborg.environment_controller.agent_interfaces.keys())
    print(f"all agents in controller: red={sum('red' in a for a in all_agents)}, "
          f"green={sum('green' in a for a in all_agents)}, blue={sum('blue' in a for a in all_agents)}")


def run_episode(env, cyborg, policy, rng):
    env.reset()
    total, steps, t0 = 0.0, 0, time.time()
    red_counts, blue_counts = [], []
    while True:
        actions = {a: policy(a, env, rng) for a in env.agents}
        _, rew, done, _ = env.step(actions)
        steps += 1
        if rew:
            total += float(np.mean(list(rew.values())))
        ctrl = cyborg.environment_controller
        red_counts.append(sum(ctrl.is_active(a) for a in ctrl.agent_interfaces if "red" in a))
        blue_counts.append(sum(ctrl.is_active(a) for a in ctrl.agent_interfaces if "blue" in a))
        if not env.agents or (done and all(done.values())):
            break
    return total, steps, time.time() - t0, red_counts, blue_counts


POLICIES = {
    "sleep": lambda a, env, rng: env.get_action_space(a).index("Sleep"),
    "always_remove": lambda a, env, rng: next(i for i, x in enumerate(env.get_action_space(a))
                                              if x.startswith("RemoveOtherSessions")),
    "random": lambda a, env, rng: int(rng.integers(env.action_space(a).n)),
}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=2)
    args = p.parse_args()

    cyborg, env = make_env(seed=0)
    describe(cyborg, env)
    rng = np.random.default_rng(0)
    for name, pol in POLICIES.items():
        for ep in range(args.episodes):
            cyborg, env = make_env(seed=ep)
            total, steps, dt, reds, blues = run_episode(env, cyborg, pol, rng)
            print(f"[{name}] ep{ep}: return={total:.1f} steps={steps} time={dt:.1f}s "
                  f"({steps/dt:.1f} steps/s) max_red={max(reds)} final_red={reds[-1]} "
                  f"min_blue={min(blues)} final_blue={blues[-1]}")
