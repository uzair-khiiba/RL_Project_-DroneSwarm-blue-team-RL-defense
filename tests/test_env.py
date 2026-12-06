"""Checks that our adapters do not change CybORG's behaviour."""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyborg_rl import features as F  # noqa: E402
from cyborg_rl.env_utils import make_env  # noqa: E402


def test_fast_wrapper_matches_original():
    """Same seed + same actions -> identical observations, rewards and agent sets for 120 steps."""
    rng = np.random.default_rng(0)
    c1, e1 = make_env(seed=7, fast=False)
    c2, e2 = make_env(seed=7, fast=True)
    o1, o2 = e1.reset(), e2.reset()
    for t in range(120):
        assert sorted(e1.agents) == sorted(e2.agents)
        for a in o1:
            assert np.array_equal(o1[a], o2[a]), (t, a)
        acts = {a: int(rng.integers(F.N_RAW_ACTIONS)) for a in sorted(e1.agents)}
        o1, r1, d1, _ = e1.step(acts)
        o2, r2, d2, _ = e2.step(acts)
        assert r1 == r2 and d1 == d2
        if not e1.agents:
            break


def test_action_layout():
    """Raw action index layout used by features.py matches the CybORG action objects."""
    cyborg, env = make_env(seed=0)
    env.reset()
    ip_host = {ip: h for h, ip in cyborg.get_ip_map().items()}
    for agent in env.possible_agents:
        for k, act in env.agent_actions[agent].items():
            assert type(act).__name__ == F.raw_action_type(k)
            if hasattr(act, "ip_address"):
                assert ip_host[act.ip_address] == f"drone_{k % (F.N_DRONES + 1) if k < F.N_DRONES else (k - F.N_DRONES - 1) % F.N_DRONES}"


def test_shaping_potential():
    """Potential is 0 with no attacker, negative once red seizes drones, and only uses true state."""
    from cyborg_rl.rollout import global_state, potentials
    cyborg, env = make_env(seed=3, red_spawn_rate=0.0, starting_num_red=0)
    env.reset()
    assert np.all(potentials(cyborg, global_state(cyborg, 0)) == 0)
    cyborg, env = make_env(seed=3, starting_num_red=4)
    env.reset()
    for t in range(30):
        env.step({a: F.sleep_idx() for a in env.agents})
    phi = potentials(cyborg, global_state(cyborg, 30))
    assert phi.shape == (F.N_DRONES,) and phi.max() <= 0 and phi.min() < 0


def test_rejoining_agent_created_compromised():
    """Drones compromised at t=0 have no defender at reset; recapturing one must not crash (upstream bug)."""
    from cyborg_rl.policies import make_baseline
    from cyborg_rl.rollout import run_episode
    m = run_episode(make_baseline("react_retake"), 10_000_000, {"starting_num_red": 3})[0]
    assert m["steps"] > 0
