"""Observation parsing, feature construction and macro-actions for DroneSwarm.

Raw observation (PettingZooParallelWrapper, N drones), length 1 + N + 1 + N + 2 + 4(N-1):
    [0]               success of the agent's last action (0, 1, 2)
    [1 : 1+N]         IPs this drone currently blocks
    [1+N]             malicious process detected on own drone
    [2+N : 2+2N]      flagged (malicious) network connections, indexed by source drone
    [2+2N : 4+2N]     own (x, y)
    [4+2N : ]         for each other drone: (index, x, y, has_session)

Raw action layout (verified against CybORG for every agent, see scripts/check_env.py):
    0..N-1            RetakeControl drone_j
    N                 RemoveOtherSessions (own drone)
    N+1..2N           BlockTraffic drone_j
    2N+1..3N          AllowTraffic drone_j
    3N+1              Sleep
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_DRONES = 18
MAX_STEPS = 500

# ---------------------------------------------------------------- raw action indices
def retake_idx(j, n=N_DRONES):
    return j


def remove_idx(n=N_DRONES):
    return n


def block_idx(j, n=N_DRONES):
    return n + 1 + j


def allow_idx(j, n=N_DRONES):
    return 2 * n + 1 + j


def sleep_idx(n=N_DRONES):
    return 3 * n + 1


N_RAW_ACTIONS = 3 * N_DRONES + 2  # 56

RAW_ACTION_TYPES = (["RetakeControl"] * N_DRONES + ["RemoveOtherSessions"] + ["BlockTraffic"] * N_DRONES
                    + ["AllowTraffic"] * N_DRONES + ["Sleep"])
ACTION_TYPES = ["RetakeControl", "RemoveOtherSessions", "BlockTraffic", "AllowTraffic", "Sleep"]


def raw_action_type(a: int) -> str:
    return RAW_ACTION_TYPES[a]


# ---------------------------------------------------------------- parsing
@dataclass
class Parsed:
    own: int
    success: int
    blocked: np.ndarray      # (N,)
    proc: int
    flagged: np.ndarray      # (N,)
    pos: np.ndarray          # (N, 2), own position included at index own
    session: np.ndarray      # (N,)


def parse(obs: np.ndarray, agent: str, n: int = N_DRONES) -> Parsed:
    own = int(agent.split("_")[-1])
    o = np.asarray(obs)
    pos = np.zeros((n, 2), dtype=np.float32)
    sess = np.zeros(n, dtype=np.float32)
    pos[own] = o[2 + 2 * n:4 + 2 * n]
    base = 4 + 2 * n
    for k in range(n - 1):
        j = int(o[base + 4 * k])
        pos[j] = o[base + 4 * k + 1:base + 4 * k + 3]
        sess[j] = o[base + 4 * k + 3]
    return Parsed(own=own, success=int(o[0]), blocked=o[1:1 + n].astype(np.float32), proc=int(o[1 + n]),
                  flagged=o[2 + n:2 + 2 * n].astype(np.float32), pos=pos, session=sess)


# ---------------------------------------------------------------- neural-network features
N_LAST_ACTION = len(ACTION_TYPES)
FEATURE_DIM = 3 + N_DRONES + 1 + N_DRONES + 2 * N_DRONES + N_DRONES + N_DRONES + N_DRONES + 1 + N_LAST_ACTION


def nn_features(obs: np.ndarray, agent: str, t: int, last_action: int | None) -> np.ndarray:
    """Fixed-length, normalised feature vector for function approximators.

    success one-hot (3) | blocked (N) | proc flag (1) | flagged sources (N) | positions/100 (2N)
    | distance to each drone / 100 (N) | session (N) | agent one-hot (N) | time fraction (1)
    | type of last action one-hot (5)
    """
    p = parse(obs, agent)
    succ = np.zeros(3, np.float32)
    succ[min(max(p.success, 0), 2)] = 1
    dist = np.linalg.norm(p.pos - p.pos[p.own], axis=1) / 100.0
    ident = np.zeros(N_DRONES, np.float32)
    ident[p.own] = 1
    last = np.zeros(N_LAST_ACTION, np.float32)
    if last_action is not None:
        last[ACTION_TYPES.index(raw_action_type(last_action))] = 1
    return np.concatenate([succ, p.blocked, [p.proc], p.flagged, (p.pos / 100.0).ravel(), dist, p.session,
                           ident, [t / MAX_STEPS], last]).astype(np.float32)


# ---------------------------------------------------------------- tabular abstraction + macro actions
MACROS = ["Sleep", "Remove", "RetakeSuspect", "BlockSuspect", "AllowAll"]
N_MACROS = len(MACROS)
N_TAB_STATES = 3 * 2 * 2 * 2  # success x proc x any-flagged x any-blocked = 24


def tab_state(obs: np.ndarray, agent: str) -> int:
    p = parse(obs, agent)
    s = min(max(p.success, 0), 2)
    anyflag = int(np.any(np.delete(p.flagged, p.own) > 0))
    anyblock = int(np.any(p.blocked > 0))
    return ((s * 2 + p.proc) * 2 + anyflag) * 2 + anyblock


def tab_state_label(s: int) -> str:
    anyblock = s % 2
    anyflag = (s // 2) % 2
    proc = (s // 4) % 2
    succ = s // 8
    return f"succ={succ} proc={proc} flag={anyflag} blk={anyblock}"


def macro_to_raw(m: int, obs: np.ndarray, agent: str, rng: np.random.Generator) -> int:
    """Translate a macro-action into one of the 56 raw CybORG actions."""
    p = parse(obs, agent)
    others = [j for j in range(N_DRONES) if j != p.own]
    suspects = [j for j in others if p.flagged[j] > 0]
    name = MACROS[m]
    if name == "Sleep":
        return sleep_idx()
    if name == "Remove":
        return remove_idx()
    if name == "RetakeSuspect":
        j = rng.choice(suspects) if suspects else rng.choice(others)
        return retake_idx(int(j))
    if name == "BlockSuspect":
        cand = [j for j in suspects if p.blocked[j] == 0]
        return block_idx(int(rng.choice(cand))) if cand else sleep_idx()
    if name == "AllowAll":
        blocked = np.flatnonzero(p.blocked > 0)
        return allow_idx(int(blocked[0])) if len(blocked) else sleep_idx()
    raise ValueError(m)
