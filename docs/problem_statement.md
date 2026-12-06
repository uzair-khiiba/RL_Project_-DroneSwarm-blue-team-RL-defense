# Problem Statement

**Project:** Reinforcement Learning for Blue-Team Defense in Simulated Drone Swarm Networks
**Environment:** CybORG v3.1 (commit `dd586a3`), `DroneSwarmScenarioGenerator`, the CAGE Challenge 3 scenario

## 1. Problem

A swarm of 18 autonomous drones flies a border-patrol mission. The drones relay mission data to each other over short-range wireless links. As they move, links appear and disappear. Some drones may carry dormant hardware Trojans. When a Trojan activates, it launches a worm that does three things:
1. It exploits neighbouring drones.
2. It seizes control of them, which evicts that drone's defender.
3. It can intercept or alter data passing through the drone, or flood the network's bandwidth.

Each drone runs a **blue (defender) agent**. Every step, each defender picks one action using only its own local, partial view of the swarm. The team's goal is to keep mission data flowing for the whole 500-step mission. The defenders must contain the worm without cutting off the legitimate traffic they are protecting.

## 2. Why it is hard

- **Partial observability.** Each defender sees whether its last action succeeded, which IPs it has blocked, a flag for a malicious process on its own drone, suspicious connections by source IP, and the positions of the other drones. It cannot see the true compromise state of other drones.
- **Conflicting objectives.** `BlockTraffic` isolates an infected neighbour, but it also drops green mission traffic routed through that neighbour, which costs reward. Doing nothing lets the worm spread. Acting on the wrong drone wastes the step.
- **Delayed and irreversible consequences.** If red removes *every* blue agent, the episode ends early with a very large penalty and blue cannot recover.
- **Multi-agent and non-stationary.** 18 defenders act at once under a shared team reward, and the network topology keeps changing as the drones move.

## 3. RL formulation (measured from the running simulator)

| Element | Definition |
|---|---|
| Agents | 18 blue agents (`blue_agent_0` … `blue_agent_17`), one per drone. Red agents use the scenario's default `RedDroneWormAgent`. 18 green agents generate mission traffic. |
| Observation | Per agent: `MultiDiscrete` vector of **108** values = last-action success (1) + blocked IPs (18) + malicious-process flag (1) + flagged connections by source IP (18) + own position (2) + for each of the 17 other drones (id, x, y, has-session) (68). |
| Action | `Discrete(56)` = `RetakeControl` ×18 targets + `RemoveOtherSessions` ×1 + `BlockTraffic` ×18 + `AllowTraffic` ×18 + `Sleep` ×1. |
| Reward | Shared team reward. **−1 for each failed green data transfer** per step. A transfer fails when it is blocked, intercepted by red, has no route, or is dropped for lack of bandwidth. If all blue agents are eliminated, there is an additional terminal penalty of **−18 × (remaining steps)**. The best possible reward is 0. |
| Transitions | CybORG simulates drone motion, link formation, bandwidth, red worm spread (spawn rate 0.05) and green traffic, then applies all agents' actions in parallel. |
| Termination | 500 steps (mission complete) **or** no blue agents left (mission lost). |

## 4. Measured baselines (3 episodes each, seeds 0–2, default scenario)

| Policy | Mean return | Episode length | Blue agents left at end |
|---|---|---|---|
| Sleep (no defence) | −7,980 | 210–395 (mission lost every time) | 0 / 18 |
| Random action | −8,492 | 500 | 3–11 / 18 |
| Always `RemoveOtherSessions` (rule) | −7,354 | 500 | 2–5 / 18 |

Doing nothing loses the swarm. Acting randomly survives but does worse than doing nothing, because random `BlockTraffic` actions cut off the swarm's own traffic. A single fixed rule survives, but still loses most of the swarm to red. Simple rules leave a large gap above them and below the ideal of 0, and that gap is where a learned policy can improve.

## 5. Objective

Train one RL policy, **shared by all 18 blue agents**, that maps each agent's local observation to one of its 56 defensive actions. It should maximise the expected team return. Success means beating the random, sleep and rule-based defenders by a statistically clear margin on held-out seeds. Beyond the reward, we will also measure:
- whether the mission survives (did the episode reach 500 steps?),
- how many blue agents are still active at the end,
- how many drones red controls,
- the green data-delivery rate.

We will also test the policy on scenario variations it was not trained on: swarm size, red spawn rate, and number of red agents at the start.

## 6. Why RL rather than a fixed rule or supervised learning

- **Not a fixed rule:** the best action depends on the evolving, partly hidden state, such as which neighbours look infected and whether blocking them would cut a critical route. The measurements above show that a fixed rule leaves most of the swarm compromised.
- **Not supervised learning:** there are no labelled "correct" defensive actions, and an action's value only shows up several steps later, through worm spread and lost transfers. RL learns from this delayed reward signal through interaction.
