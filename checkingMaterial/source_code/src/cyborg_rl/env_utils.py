"""Helpers for building the DroneSwarm environment and reading its true state."""
from __future__ import annotations

import numpy as np

from CybORG import CybORG
from CybORG.Agents.Wrappers.PettingZooParallelWrapper import PettingZooParallelWrapper
from CybORG.Simulator.Scenarios import DroneSwarmScenarioGenerator


def make_env(seed: int = 0, fast: bool = True, **scenario_kwargs):
    """Return (cyborg, wrapper) for the DroneSwarm scenario (the cached wrapper by default)."""
    sg = DroneSwarmScenarioGenerator(**scenario_kwargs)
    cyborg = CybORG(sg, "sim", seed=seed)
    return cyborg, (FastPettingZooWrapper if fast else PettingZooParallelWrapper)(cyborg)


def snapshot(cyborg, step: int, actions: dict[str, str], reward: float, done: bool) -> dict:
    """Capture the simulator's ground-truth state for visualisation (not given to the agent)."""
    ctrl = cyborg.environment_controller
    st = ctrl.state
    ip_to_host = {str(ip): h for h, ip in cyborg.get_ip_map().items()}

    drones = {}
    for h, host in st.hosts.items():
        drones[h] = {
            "pos": [float(host.position[0]), float(host.position[1])],
            "blue": False,
            "red": None,  # None | "user" | "root"
            "blocked": sorted({ip_to_host.get(str(ip), str(ip))
                               for iface in host.interfaces for ip in iface.blocked_ips}),
        }
    for agent, sessions in st.sessions.items():
        for s in sessions.values():
            if not s.active or s.hostname not in drones:
                continue
            if "blue" in agent:
                drones[s.hostname]["blue"] = True
            elif "red" in agent:
                level = "root" if s.username in ("root", "SYSTEM") else "user"
                if drones[s.hostname]["red"] != "root":
                    drones[s.hostname]["red"] = level

    links = sorted({tuple(sorted(e)) for e in st.link_diagram.edges if e[0] != e[1]})
    return {
        "step": step,
        "reward": reward,
        "done": done,
        "drones": drones,
        "links": [list(l) for l in links],
        "actions": actions,
    }


class FastPettingZooWrapper(PettingZooParallelWrapper):
    """Identical observations to PettingZooParallelWrapper, but caches per-step lookups.

    The original recomputes CybORG's active-agent list and IP maps for every agent on every step,
    which costs ~35% of the runtime. Here they are computed once per step. Equivalence with the
    original wrapper is checked in tests/test_env.py.
    """

    def _refresh(self):
        self._active = set(self.env.active_agents)
        ip_map = self.env.get_ip_map()
        self.ip_addresses = list(ip_map.values())
        self._ip_host = {ip: h for h, ip in ip_map.items()}

    def reset(self, seed=None, return_info=False, options=None):
        res = self.env.reset()
        self.agent_actions = self.int_to_cyborg_action()
        self.dones = {agent: False for agent in self.possible_agents}
        self.rewards = {agent: 0. for agent in self.possible_agents}
        self.infos = {}
        self._refresh()
        return {agent: self.observation_change(agent, obs=self.env.get_observation(agent)) for agent in self.agents}

    def step(self, actions):
        if not set(actions) <= set(self.agent_actions):
            # Upstream bug: the action map is built only for agents alive at reset, so a defender whose
            # drone started compromised (starting_num_red > 0) crashes once a teammate recaptures it.
            self.agent_actions.update({a: m for a, m in self.int_to_cyborg_action().items()
                                       if a not in self.agent_actions})
        actions_dict = {agent: self.agent_actions[agent][act] for agent, act in actions.items()}
        raw_obs, rews, dones, infos = self.env.parallel_step(actions_dict, messages={})
        self._refresh()
        obs = {agent: self.observation_change(agent, raw) for agent, raw in raw_obs.items()}
        self.dones.update(dones)
        self.rewards = {agent: float(sum(r.values())) for agent, r in rews.items()}
        return obs, self.rewards, dones, infos

    @property
    def agents(self):
        return sorted(a for a in self._active if not self.dones[a]) if hasattr(self, "_active") else super().agents

    def observation_change(self, agent, obs):
        n = len(self.ip_addresses)
        new_obs = np.zeros(int(1 + n + 1 + n + 2 + (n - 1) * 4), dtype=np.int64)
        if obs is None:
            return new_obs
        own = f'drone_{agent.split("_")[-1]}'
        new_obs[0] = obs['success'].value - 1
        if agent in self._active:
            idx = 1
            ifaces = obs[own]['Interface']
            blocked = {b for i in ifaces if 'blocked_ips' in i for b in i['blocked_ips']}
            for i, ip in enumerate(self.ip_addresses):
                new_obs[idx + i] = 1 if ip in blocked else 0
            idx += n
            new_obs[idx] = 1 if 'Processes' in obs[own] else 0
            idx += 1
            conns = {c['remote_address'] for i in ifaces if 'NetworkConnections' in i for c in i['NetworkConnections']}
            for i, ip in enumerate(self.ip_addresses):
                new_obs[idx + i] = 1 if ip in conns else 0
            idx += n
            pos = obs[own]['System info'].get('position', (0, 0))
            new_obs[idx], new_obs[idx + 1] = max(int(pos[0]), 0), max(int(pos[1]), 0)
            idx += 2
            for i, ip in enumerate(self.ip_addresses):
                host = self._ip_host[ip]
                if host == own:
                    continue
                new_obs[idx] = i
                if host in obs:
                    pos = obs[host]['System info'].get('position', (0, 0))
                    new_obs[idx + 1], new_obs[idx + 2] = max(int(pos[0]), 0), max(int(pos[1]), 0)
                    new_obs[idx + 3] = 1 if 'Sessions' in obs[host] else 0
                idx += 4
        return new_obs
