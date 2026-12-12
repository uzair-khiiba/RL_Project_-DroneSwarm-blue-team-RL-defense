# Presentation prep: how the simulation works

Companion to `project_explained.md` (what we did) and `defending_the_project.md` (why it matters).
This file explains the CybORG DroneSwarm environment itself, from start to end. Every fact here was
checked against CybORG's source code (file names given where useful), and the link statistics were
measured on our 5 recorded missions.

---

## 1. What one mission is

A mission is one run of the simulation, like one game: **500 steps**. In each step every drone acts once.

- **The swarm:** 18 drones fly over a 100×100 area. Two drones can talk only when they are within 30
  units of each other, so the radio network changes shape as they move.
- **The job (green):** on every step, each drone tries to send mission data to another drone. The data
  hops drone to drone. Delivering it is the whole point of the mission.
- **The attacker (red):** a hidden hardware Trojan activates on a random drone (5% chance per step). From
  there a worm spreads to neighbours and escalates to full control (**root**). A seized drone:
  - evicts its defender,
  - intercepts or drops the data passing through it,
  - floods links with junk traffic and attacks its neighbours next.
- **The defenders (blue, what we train):** one per drone, seeing only its own local view. Each step it
  picks one action: **Retake** a seized neighbour (costs bandwidth), **Remove** intruders from its own drone,
  **Block/Allow** traffic from a drone (blocking also cuts the swarm's own links), or **Sleep**.
- **Score:** −1 for every failed data transfer, every step (0 is perfect). If every defender is evicted
  the **swarm is lost** and the remaining steps count as total failure. We report **% of mission data
  delivered**.

**Our film mission (seed 10,000,000):**

| Defender | What happens |
|---|---|
| No defence | The worm seizes drones one by one; the swarm is lost at step 390 |
| Hand-written rule | Recaptures every time; survives but wastes bandwidth; ends with 9 of 18 drones defended |
| Our RL agent | Recaptures selectively; keeps 15–18 drones defended; ends with none seized |

**Say it in 30 seconds:**
> "Eighteen drones fly as a swarm and relay mission data to each other over short-range radio. A worm
> hijacks drones one by one, and each seized drone can drop data and attack its neighbours. Every drone
> carries its own defender that sees only its local view and decides each step whether to recapture a
> neighbour, clean itself, block traffic, or wait. A mission is 500 steps, and the score is how much
> mission data gets through. If the worm takes every drone, the mission is lost."

---

## 2. Real-world use case: border surveillance

**The problem:** borders are long, remote and hard to watch: mountains, desert, rivers and coastline with no
roads, no cell towers and too few guards. Smuggling and illegal crossings happen where no one is looking.

**Why drones**
- **Coverage:** a swarm can sweep tens of kilometres continuously and re-arrange itself where activity is seen.
- **No infrastructure:** a mesh network needs no towers, fibre or satellites.
- **Fast and cheap:** launched in hours, compared with years for fences, towers and radar.
- **Safety:** drones go into dangerous terrain instead of people.
- **Resilience:** losing one drone doesn't blind the system.

**Why the network is the weak point:** drones far from base relay video, thermal images and alerts drone to
drone. An attacker doesn't need to shoot a drone down; it can **hack one** (a compromised supply-chain
part, or a captured drone returned to service) and spread. Once inside, it can drop one sector's video and
open a blind spot for a crossing, feed fake data, or infect neighbours.

| In the simulation | At the border |
|---|---|
| Mission data delivered | Video and alerts reaching the command post |
| Worm seizing drones | Malware spreading across the surveillance swarm |
| Defender on every drone, local view only | Each drone defends itself, even when the link to base is lost or jammed |
| Retake | Re-flashing or resetting a compromised neighbour |
| Remove | Cleaning malicious processes from its own drone |
| Block | Isolating a suspicious drone, which also cuts its relay path |
| Bandwidth cost of defending | Video needs bandwidth, so defence must not starve the feed |

**Key point:** humans can't watch 18, or 200, links and react within seconds, especially when the base is
out of contact. Defence must be **automatic, on board and cost-aware**, and that trade-off is what our agent learned.

**Limits to state honestly:**
- It's a simulation, so real hardware testing is needed.
- The attacker follows a fixed strategy, while real attackers adapt.
- Automated defence needs human oversight.
- The work is defensive cyber only; nothing is weaponised.

**Say it:**
> "Picture a drone swarm watching a remote border, relaying video drone to drone back to base, with no towers
> out there. An attacker doesn't need to shoot a drone down; it can hack one, and spread to the rest,
> blinding a sector exactly where they want to cross. Nobody can watch every link in real time, especially if
> the base loses contact, so each drone needs its own defender that decides locally and doesn't waste the
> bandwidth the video needs."

**Backup framing:** disaster response or wildfire monitoring. The technical setup is identical.

---

## 3. Where the mission data goes

**Drone to drone, inside the swarm** (`GreenDroneAgent.py`). Every step, the green agent on each of the 18
drones sends **1 unit of data to a random other drone**: 18 transfers per step. The data follows the
**shortest path** through the radio network, using other drones as relays:

```
Drone 4 ──► Drone 9 ──► Drone 12 ──► Drone 15   (sender → relays → receiver)
```

**A transfer fails (−1 each) when** (`SendData.py`, `SimulationController.py`):
1. **No route:** the swarm has split into groups out of range of each other.
2. **Bandwidth exceeded:** a drone on the path is over its limit, so the data is dropped.
3. **A seized relay:** a drone on the path is under red root control, so the data is intercepted.
4. **Blocked:** a drone on the path blocks the sender.

These four explain the main trade-offs:
- seized relays kill every route through them, so recapturing matters;
- recaptures use the same bandwidth (failure 2), so holding back matters;
- blocking stops your own data (failure 4), which is why React+Block was as bad as no defence.

**Border note:** in a real deployment most traffic would go to a ground station. CybORG models general swarm
traffic between random pairs. The difficulty is the same: data hops through relays, and one hacked relay
or saturated drone breaks every route through it.

---

## 4. The green agent

Cyber exercises use three teams: **red** (attacker), **blue** (defenders, ours) and **green** (normal users,
the activity the system exists for).

- One green agent per drone (`GreenDroneAgent`), representing its **mission traffic**.
- **Scripted, not learned, not ours.** It just keeps sending data.
- **It defines the score:** reward = −1 per failed green transfer; "% delivered" is green's success rate.
- **Blue protects green; it doesn't hunt red.** A defender that kills the worm but blocks everyone's traffic still
  scores badly.
- **It creates false alarms:** at each drone it passes, green data has a 5% chance of leaving a
  network-connection record that defenders can see (`SendData.py`, `detection_rate = 0.05`). So normal
  traffic sometimes looks suspicious.

> "Green agents are the drones' normal mission traffic. They're scripted, they just keep sending data, and our
> score is how much of it gets through. Blue's job isn't to beat red, it's to keep green's data flowing."

---

## 5. CybORG DroneSwarm from start to end

### 5.1 At reset
- **18 drones**, each at a random spot on a 100×100 map, each with its own IP address.
- **Links** between any two drones less than **30 units** apart (section 6).
- **Bandwidth:** each drone can handle **100 units of traffic per step**.
- **Three agents per drone:**

| Team | Role | Controlled by | At start |
|---|---|---|---|
| Green | sends mission data | CybORG script | active |
| Blue | defender | **us** | active, root on its drone |
| Red | attacker slot | CybORG worm script | **inactive** until its drone is hijacked |

- **One hidden Trojan agent**, not tied to a drone, is the source of every infection.
- No drone is infected at the start.

### 5.2 Every step

**A. Everyone chooses an action at the same time**
- **Trojan** (`DroneTrojanAgent.py`): with a **5% chance**, it activates on a random drone. Red gets root
  there and **that drone's defender is evicted immediately**.
- **Red worm** (`RedDroneWorm.py`), on each drone it holds, has one behaviour:
  - *spread:* exploit a neighbour (random or farthest) for a low-level foothold, then **Seize** it next step,
    escalating to root and evicting its defender;
  - *flood:* 100 units of junk traffic;
  - *block:* cut traffic from a drone;
  - *sleep.*

  It picks a behaviour at random and has a 10% chance per step to switch.
- **Blue** (on every drone where it's still present) picks one of **56 actions**:

| Action | Target | Effect | Cost / success |
|---|---|---|---|
| RetakeControl | another drone (×18) | kicks red off, **puts that drone's defender back** | 10 bandwidth; 75% success |
| RemoveOtherSessions | own drone (×1) | deletes low-level intruders | 90% success; can't remove root |
| BlockTraffic | a drone (×18) | stops all traffic from it | also stops good data |
| AllowTraffic | a drone (×18) | undoes a block | |
| Sleep | | nothing | |

- **Green** sends 1 unit to a random other drone.

**B. Drones move** (flocking, section 6), and links are recalculated.

**C. Actions resolve in a fixed priority order:**
**Block/Allow → Exploit → Remove → Seize → Retake → Send data / Flood / Sleep**

- When the worm exploits your drone, **you get one step to Remove it** before the Seize. A defender that
  cleans its own drone in time saves it, which is why good policies remove about 90% of the time when infected.
- **Retake runs after Seize**, so a drone lost this step can be recaptured in the same step.
- **Data goes last**, through the network as it stands after all the fighting.

**D. Each data transfer succeeds or fails** (the four reasons in section 3).

**E. Reward:** −1 per failed green transfer (at most −18 per step), shared by the whole blue team.

**F. Each defender's observation:** 108 numbers about **its own drone only**:
- whether its last action worked;
- which drones it is blocking;
- whether a suspicious process is on its own drone;
- which drones sent it suspicious connections;
- every drone's position.

It **cannot see which drones red controls**, and green traffic sometimes produces false alarms.

### 5.3 Evicted defenders
When red seizes a drone, its defender **leaves the game** (no observation, no actions). If another defender
**Retakes** that drone, the defender **comes back**. That's why we treat eviction as truncation (paused, and we
bootstrap from its value), not termination (dead, value 0). With all rewards negative, a 0-valued "dead"
state would make getting evicted look attractive, a reward hack we avoided.

### 5.4 End of a mission
- **500 steps** complete, or
- **no defender is left**: the swarm is lost, and CybORG adds **−18 per remaining step**.

The final score is the sum of all rewards (0 is perfect), and we also report % of data delivered.

### 5.5 A mission as a story

| Time | What happens |
|---|---|
| Step 0 | 18 clean drones, 18 defenders, data flowing |
| ~Step 20 | The Trojan fires on drone 7; red has root and drone 7's defender is evicted |
| Next | The worm on 7 exploits neighbour 3; drone 3's defender sees a suspicious process and **Removes** it in time |
| Later | The worm gets drone 11; data routed through 7 and 11 is intercepted |
| | Drone 5's defender sees suspicious traffic from 11 and **Retakes** it (10 bandwidth, 75%); it works and 11's defender rejoins |
| Throughout | Every recapture burns bandwidth green needs, so too many cause their own failures |
| Step 500 | The mission ends; score = all failed transfers added up |

With no defence, red keeps spreading until every defender is evicted. On our film mission that happened at step 390.

### 5.6 Where our project fits
We control only **blue**; green and red are CybORG's scripts. From its local view alone, our agent learned to:
- **Remove** immediately when its own drone is infected (cheap, and it saves the drone);
- **Retake** when a neighbour looks hijacked, **but not every time**, because each retake costs 10
  bandwidth and fails 25% of the time;
- **never Block**, because it cuts the swarm's own data.

The rule always retakes. **Our agent holds back about 28% of those recaptures.** That's the result in one sentence.

---

## 6. Radio links and movement

### How a link is created
There is no handshake or pairing step. **A link exists whenever two drones are less than 30 units apart**
(`State.update_data_links()`). After every step:
1. every drone moves;
2. CybORG measures the distance between every pair;
3. pairs closer than 30 units are linked, and pairs that drifted apart lose their link;
4. the links form a graph, and data takes the shortest path through it.

### How many links a drone can have
**No limit.** A drone links to every drone within range, so it can have 0 to 17. Measured on our recorded missions:

| Measure | Value |
|---|---|
| Links per drone | **4.6 on average** (median 4, min 0, max 12) |
| Drones with no links | about 0.15 per step (rare) |
| Whole swarm connected as one network | **84% of steps** |
| At step 0 | about 3 links per drone; the swarm is often split in 2 |

The swarm starts scattered and pulls together as it flies. When it is split, data can't cross between the
pieces ("no route" failures).

### How drones move (flocking, `Drone.py`)
- **Cohesion:** steer toward the middle of nearby drones and the map centre.
- **Separation:** steer away from drones closer than about 20 units.
- **Alignment:** match neighbours' direction.
- **Edges:** turn back near the map edge (beyond 10–90).
- **Speed:** at most **0.5 units per step**, so links change gradually: a drone needs about 60 steps
  to cross a 30-unit link range.
- **Crowding:** a drone with more than 3 neighbours slows down; there is also a small random wobble.

### Bandwidth
- Every **drone** handles at most **100 units of traffic per step**. The limit is per drone, not per link.
- A packet uses bandwidth on **every drone along its path and on each of their radio neighbours**, because
  radio is shared and nearby drones hear the transmission.
- If any drone on the path exceeds 100, the packet is **dropped**.

| Traffic | Cost per drone it touches |
|---|---|
| Data packet (green) | 1 |
| Exploit (red) | 1 |
| **Retake (blue)** | **10** |
| **Flood (red)** | **100**, which saturates a drone on its own |

A well-connected **hub drone** is both important and fragile: many routes pass through it, and its
neighbours' traffic counts against it too.

**If asked "how many drones can connect?":** "Any number; a drone links to every drone within 30 units.
In our missions that's about 4–5 neighbours on average, and the swarm is fully connected about 84% of the time."

---

## 7. Cheat sheet

| Thing | Value |
|---|---|
| Drones / mission length | 18 / 500 steps |
| Map / radio range | 100×100 / 30 units |
| Bandwidth | 100 units per drone per step |
| Links per drone (measured) | about 4.6 on average; fully connected 84% of steps |
| Drone speed | at most 0.5 units per step |
| Trojan activation | 5% per step, on a random drone, straight to root |
| Retake | 75% success, 10 bandwidth |
| Remove | 90% success, own drone only, low-level intruders only |
| Data packet / Flood | 1 / 100 bandwidth |
| Action order | Block/Allow → Exploit → Remove → Seize → Retake → Data/Flood |
| Reward | −1 per failed transfer; swarm lost → −18 per remaining step |
| Observation | 108 numbers, own drone only; can't see who controls other drones |

---

## 8. Focus questions

### Why a Trojan agent when there is already a worm?
| | Trojan agent | Worm (red agents) |
|---|---|---|
| Job | **Starts** an infection ("patient zero") | **Spreads** it drone to drone |
| Where | Hidden; not on any drone | One red agent per drone, asleep until its drone is taken |
| How | 5% chance per step to activate on a random drone: red gets **root at once** and that drone's defender is evicted | From a drone it holds: exploit a neighbour, then seize it next step; or flood, or block |

The worm cannot start by itself, because red can only act from a drone it already controls. The Trojan models a
**hardware backdoor** (for example a compromised supply-chain chip). It keeps firing all mission, so new infections keep appearing.

### Are the number of steps and drones fixed?
- **Fixed** (scenario settings, `DroneSwarmScenarioGenerator`): **18 drones** (never added or removed) and **at most
  500 steps**. CAGE-3 and all our training use these defaults.
- **Dynamic within a mission:** active defenders (0–18, evicted and rejoining), active red agents, links (every
  step), and mission length (ends early if every defender is evicted).
- The neural network's input is sized for 18 drones, so a different drone count needs retraining. The rules and
  tabular methods carry over unchanged.

### Blue's 56 actions: 56 = 18 + 1 + 18 + 18 + 1
| Action | Count | Why |
|---|---|---|
| RetakeControl | 18 | one per drone (the target) |
| RemoveOtherSessions | 1 | own drone only, no target |
| BlockTraffic | 18 | one per drone |
| AllowTraffic | 18 | one per drone |
| Sleep | 1 | no target |

- **18, not 17:** the target list covers all 18 drones, own included; targeting yourself is just useless.
- **Remove's "intruders":** the attacker's low-level foothold on your own drone (before it escalates). It can't
  remove root, but by then the defender has already been evicted.
- **Sleep** costs no bandwidth, so when nothing is wrong it's the best action.

### Step C: the order actions resolve in
| Order | Action | Priority (from the code) |
|---|---|---|
| 1 | Block / Allow | 1 |
| 2 | Exploit | 4 |
| 3 | **Remove** | 5 |
| 4 | **Seize** | 10 |
| 5 | **Retake** | 15 |
| 6 | Send data / Flood / Sleep | 99 |

- **Exploit → Remove → Seize:** the worm needs 2 steps to take a drone, and Remove runs between them, so cleaning
  immediately saves the drone.
- **Retake runs after Seize:** a drone lost this step can be recaptured the same step.
- **Data goes last:** it travels through the network as it stands after all the fighting.

### CAGE Challenge 3
- **CAGE** (Cyber Autonomy Gym for Experimentation) is a series of open challenges run under **TTCP**, the
  defence-research collaboration of the US, UK, Canada, Australia and New Zealand. Its goal is autonomous cyber
  defence agents.
- **CAGE 1 and 2** had one defender on an enterprise network. **CAGE 3 (2022)** is the drone swarm: the first with
  **many decentralised defenders**, each with a local view and all sharing one reward.
- **Scoring:** submissions were scored by CybORG's `Evaluation/evaluation.py`, as a mean and standard deviation over episodes.
- **Our relation to it:** we use the CAGE-3 scenario with its default settings, but **don't compare numerically**
  with the leaderboard. The official score doesn't count the swarm-lost penalty (its loop stops first), while ours
  does, and our protocol differs.

### Step F: the 108 numbers (108 = 1 + 18 + 1 + 18 + 2 + 17×4)
| Positions | Count | Meaning |
|---|---|---|
| 0 | 1 | Did my last action work? (0 = yes, 1 = unknown, 2 = no) |
| 1–18 | 18 | Am I blocking drone j? |
| 19 | 1 | Suspicious process on my own drone? |
| 20–37 | 18 | Suspicious connection from drone j? |
| 38–39 | 2 | My position (x, y) |
| 40–107 | 68 | For each of the other 17 drones: id, x, y, session flag |

- **Suspicious process:** the worm has a foothold on my drone, so Remove now. It is unreliable: it fired on only
  6 of 33 steps where red was present.
- **Session flag on other drones:** matches whether a defender is really there only 13% of the time, so in practice
  a defender **cannot see who controls other drones**.

### Suspicious connections: who computes them?
**The simulator does. Our agent only reads the result.**
1. An action travels from sender to target through relay drones.
2. At each drone on the path, CybORG rolls a dice and, with the action's detection chance, logs "connection from drone j":

| Traffic | Detection chance at each drone it passes |
|---|---|
| Worm exploit (red) | 50% |
| Recapture (blue) | 15% |
| Mission data (green) | 5% (a false alarm) |
| Traffic hitting a block | 100% |

3. CybORG's wrapper turns the log on my drone into 18 bits.
4. Our policy reads the bits. It never sees the traffic, the dice or the traffic type.

**Real-world analogue:** an **intrusion detection system** on each drone. It misses attacks, raises false alarms
and only reports the source. The rule trusts every alert and always recaptures. Our agent learned the alerts are
noisy and holds back on about 28% of them.

> "The simulator plays the role of an intrusion detection system on each drone: when traffic passes through, it
> logs the source with some probability: 50% for an attack, 5% for normal data. Our agent just reads those alerts;
> it has to decide which ones are worth acting on."

---

## 9. The RL formulation

**In one sentence:** a cooperative, decentralised, partially observable multi-agent problem (**Dec-POMDP**):
18 defenders, each seeing only its own drone, sharing one team reward and **one shared policy**. The goal is to
keep mission data flowing for 500 steps.

| Symbol | Meaning | Ours |
|---|---|---|
| **I** | agents | 18 blue defenders |
| **S** | true state (hidden) | positions, links, who controls each drone, blocks, bandwidth, red's behaviours |
| **Aᵢ** | actions | 56 raw or 5 macro-actions |
| **T** | transitions | CybORG: Trojan, worm, green traffic, movement, priority order |
| **R** | reward | one shared team reward |
| **Ωᵢ, O** | observations | 108 numbers about the agent's own drone |
| **γ** | discount | 0.99 (deep), 0.95 (tabular) |

**Objective:** a shared policy π_θ(aᵢ | oᵢ) that maximises E[ Σₜ γᵗ rₜ ].

1. **Observation:** 108 raw numbers, given to learners as **136 features** (neural) or **24 states** (tabular).
   - **The 136 features:** success one-hot (3), blocked (18), process flag (1), flagged (18), positions ÷ 100 (36),
     distances ÷ 100 (18), session flags (18), agent id one-hot (18), time t/500 (1), last action type one-hot (5).
   - **The 24 states:** success (3) × process (2) × any flagged (2) × any blocked (2).
   - **Training only:** the centralised critic also sees the true global state (CTDE).
2. **Actions:** 56 raw, or 5 macros. Sleep, Remove, RetakeSuspect (a flagged drone, else a random one),
   BlockSuspect, AllowAll. The agent learns *when* to act; a simple rule picks *whom* to target.
3. **Reward:** −(number of failed transfers) per step, from −18 to 0 (0 is perfect). Swarm lost: −18 per remaining step.
   - **For learning:** ÷ 18, plus a credit bonus for my own successful Retake or Remove (see section 10's note on how it's applied).
   - **Evaluation:** the plain team reward only.
4. **Dynamics:** everyone acts → drones move → actions resolve by priority → transfers succeed or fail.
   - **Randomness:** Trojan 5%, exploit 50%, Retake 75%, Remove 90%, detection dice, the worm's behaviour.
5. **Termination:** 500 steps, or every defender evicted. One agent's eviction is **truncation** (bootstrap), not termination.
6. **Performance measures:**
   - **Main:** return and % of data delivered.
   - **Also reported:** drones defended, drones seized, loss rate.
   - **Protocol:** 30 unseen mission seeds, 95% confidence intervals, paired permutation tests, 4 robustness variations.

| Design choice | Why |
|---|---|
| One shared policy | identical drones, so 18 times the data |
| Macro-actions | learn when to act; a rule picks the target |
| Reward ÷ 18 plus credit bonus | one agent barely moves the team reward (SNR < 0.03) |
| Eviction = truncation | avoids the "evicted looks good" reward hack |
| γ = 0.99 (deep) | recaptures pay off hundreds of steps later |

> "We model it as a Dec-POMDP: 18 defenders, each seeing only 108 numbers about its own drone, never who controls
> the others. They share one policy and one team reward: minus one for every failed data transfer, with zero
> being perfect. Each step a defender picks one of five macro-actions: sleep, clean its own drone, recapture a
> suspicious neighbour, block, or unblock. A mission ends after 500 steps, or early if the worm evicts every
> defender. We judge success by how much mission data gets delivered on unseen missions."

---

## 10. The algorithms, with code locations

Results are % of mission data delivered on 30 unseen missions (best hand-written rule: 62.8%). Click a link to
open the file at that line (Ctrl+click in the editor, or click in the Markdown preview).

### 10.0 Shared parts (show these first)
| Part | Where | What it does |
|---|---|---|
| Entry point | [scripts/train.py:20-55](../scripts/train.py#L20) | `python scripts/train.py <algo>` picks the learner |
| Running missions | [rollout.py:77](../src/cyborg_rl/rollout.py#L77) `run_episode`, [rollout.py:178](../src/cyborg_rl/rollout.py#L178) `run_many` | plays missions (4 in parallel) and records (obs, action, reward, next obs) |
| Macro → raw action | [features.py:133-152](../src/cyborg_rl/features.py#L133) | macro → one of the 56 actions; targets a **flagged** drone |
| Tabular state (24) | [features.py:117-122](../src/cyborg_rl/features.py#L117) | success × process × any flagged × any blocked |
| Neural features (136) | [features.py:91](../src/cyborg_rl/features.py#L91) | the normalised feature vector |
| Hand-written rules | [policies.py:61-69](../src/cyborg_rl/policies.py#L61) | `react_retake` (line 67) = best rule and BC teacher |
| Eviction = truncation | [nn.py:126-140](../src/cyborg_rl/agents/nn.py#L126) `agent_segments` | splits trajectories at eviction; learners bootstrap |
| Learning reward | [nn.py:146-168](../src/cyborg_rl/agents/nn.py#L146) `shaped_reward` | team reward ÷ 18, plus credit bonus |

**Parameter sharing everywhere:** one Q-table or network for all 18 agents
([tabular.py:9](../src/cyborg_rl/agents/tabular.py#L9), [nn.py:1-4](../src/cyborg_rl/agents/nn.py#L1)).

### 10.1 k-armed bandit: [bandit.py](../src/cyborg_rl/agents/bandit.py)
- **Idea:** choose among 6 fixed defence strategies. One pull is one whole mission; the reward is the delivery rate. **No state.**
- **Code:**
  - [lines 25-32](../src/cyborg_rl/agents/bandit.py#L25): 40 real missions per arm, then 2,000 bandit runs replayed from those outcomes.
  - [lines 44-56](../src/cyborg_rl/agents/bandit.py#L44): how each method chooses: ε-greedy (45), optimistic (47), **UCB** Q + c·√(ln t / N) (52), gradient softmax (55-56).
  - [lines 59-66](../src/cyborg_rl/agents/bandit.py#L59): how each method updates: sample average (66), constant α (60), gradient H += α(r − r̄)(1 − π) (62-64).
- **Result:** all methods find React+Retake; UCB picks it 99.7% of the time with the lowest regret.
- **The point:** a bandit can't beat the best rule, because it ignores the state.

### 10.2–10.5 Tabular methods: [tabular.py](../src/cyborg_rl/agents/tabular.py)
24 states × 5 macros, one shared table ([line 123](../src/cyborg_rl/agents/tabular.py#L123)); ε-greedy acting
([lines 39-50](../src/cyborg_rl/agents/tabular.py#L39)).

**DP: value iteration on a learned model (S&B ch. 4)**
- **Idea:** CybORG gives no model, so estimate it and then solve it (certainty equivalence).
- **Code:**
  - [line 133](../src/cyborg_rl/agents/tabular.py#L133): explore for the first half of training, then exploit.
  - [lines 144-152](../src/cyborg_rl/agents/tabular.py#L144): count transitions → P(s′|s,a); average rewards → R(s,a).
  - [lines 105-114](../src/cyborg_rl/agents/tabular.py#L105): value iteration, Q = R + γ·P·V and V = max Q, until the change < 1e-8.
- **Result:** 59.9%.

**Monte Carlo control (ch. 5)**
- **Idea:** compute the actual discounted return G at the end and average it into Q (first-visit, ε-soft).
- **Code:** [lines 85-102](../src/cyborg_rl/agents/tabular.py#L85): returns computed backwards (91-93), first visit only (94-99), running average (101).
- **Detail:** after an eviction, G starts from max Q of the last state ([line 89](../src/cyborg_rl/agents/tabular.py#L89)).
- **Result:** 62.7%, level with the rule.

**SARSA (ch. 6.4) and Q-learning (ch. 6.5)**
- **Idea:** one-step TD; update towards r + γ·Q(next).
- **Code:** [lines 65-82](../src/cyborg_rl/agents/tabular.py#L65):
  - **Q-learning** (76): r + γ·max Q(s′), off-policy;
  - **SARSA** (78-79): r + γ·Q(s′, a′) with the action actually taken, on-policy;
  - **eviction** (73-74): bootstrap from own state;
  - **update** (81): Q += α(target − Q), with α = 0.05 and γ = 0.95 ([line 31](../src/cyborg_rl/agents/tabular.py#L31)).
- **Detail:** missions are collected 4 at a time, then updated, so it isn't fully online ([lines 17-19](../src/cyborg_rl/agents/tabular.py#L17)).
- **Results:** Q-learning 59.0%, SARSA 49.7%.
- **Why worse:** the cost of a Retake is immediate; its benefit is delayed and shared by 18 agents. One-step targets mostly see the cost.

### 10.6 Double DQN: [dqn.py](../src/cyborg_rl/agents/dqn.py)
- **Idea:** Q-learning with a neural network on the 136 features and 5 macros.
- **Code:**
  - [lines 28-47](../src/cyborg_rl/agents/dqn.py#L28): replay buffer (300k); random minibatches.
  - [lines 79-80](../src/cyborg_rl/agents/dqn.py#L79): ε decays 1.0 → 0.05 over 60 iterations.
  - [lines 89-91](../src/cyborg_rl/agents/dqn.py#L89): **Double-DQN target**: the online net chooses the next action (90), the target net evaluates it (91).
  - [line 93](../src/cyborg_rl/agents/dqn.py#L93): Huber loss; [line 96](../src/cyborg_rl/agents/dqn.py#L96): gradient clipping.
  - [lines 98-100](../src/cyborg_rl/agents/dqn.py#L98): Polyak target update, τ = 0.005.
  - [lines 60-61](../src/cyborg_rl/agents/dqn.py#L60): eviction = truncation.
- **Result:** 19.7%, and it **got worse** as ε decayed: the one-step TD problem plus function approximation.

### 10.7 REINFORCE with baseline: [pg.py](../src/cyborg_rl/agents/pg.py)
- **Idea:** ∇J = E[∇log π(a|o)·(G − V(o))]; push up actions that did better than expected.
- **Code:**
  - [lines 46-51](../src/cyborg_rl/agents/pg.py#L46): Monte Carlo return G; advantage = G − V.
  - [line 88](../src/cyborg_rl/agents/pg.py#L88): loss = −log π · advantage.
  - [line 70](../src/cyborg_rl/agents/pg.py#L70): 1 pass over the data (PPO uses 6).
- **Results:** at lr 1e-3 it collapsed to "always Sleep" (7.8%, the same as no defence); at lr 1e-4 it barely moved (42.4%).
- **The point:** unbiased but very high variance; with SNR < 0.03 it needs far more missions than our budget.

### 10.8 PPO (actor-critic): [pg.py](../src/cyborg_rl/agents/pg.py) + [nn.py](../src/cyborg_rl/agents/nn.py)
- **Idea:** an actor and a critic, with GAE advantages and **clipped** updates, so one noisy batch can't wreck the policy.
- **Code:**
  - **Network:** [nn.py:25-44](../src/cyborg_rl/agents/nn.py#L25). Two 2×256 networks: the actor sees the 136 local
    features (line 40); the **centralised critic** also sees the true global state (line 41, training only: CTDE).
  - **GAE:** [pg.py:52-60](../src/cyborg_rl/agents/pg.py#L52). δ = r + γV′ − V and A = δ + γλA_next, with λ = 0.95.
  - **Clip:** [pg.py:80-84](../src/cyborg_rl/agents/pg.py#L80). Ratio r = π_new/π_old; loss −min(r·A, clip(r, 0.8, 1.2)·A).
  - **Full loss:** [pg.py:90](../src/cyborg_rl/agents/pg.py#L90). Policy loss + 0.5 × value loss − entropy bonus; 6 epochs.
  - **Raw-action variant:** [nn.py:46-63](../src/cyborg_rl/agents/nn.py#L46), a factored head π(type) × π(target | type).
- **Results from scratch:** 46.1% with macros, 10.1% with the raw 56 actions. It improves, but too slowly.

### 10.9 Main agent: behaviour cloning + PPO: [pg.py:130-179](../src/cyborg_rl/agents/pg.py#L130)
- **Idea:** imitate the best rule, then improve it with PPO. This turns *finding* a policy into *improving* one.
- **Code:**
  - [lines 139-141](../src/cyborg_rl/agents/pg.py#L139): run the teacher (`react_retake`) for 24 missions, about 186k decisions.
  - [lines 147-150](../src/cyborg_rl/agents/pg.py#L147): the teacher's discounted returns.
  - [lines 159-160](../src/cyborg_rl/agents/pg.py#L159): start the critic at the mean return.
  - [lines 168-171](../src/cyborg_rl/agents/pg.py#L168): the actor copies the teacher (**cross-entropy**) and the
    critic learns its returns (**regression**); 8 epochs give 95% agreement.
  - [lines 109-111](../src/cyborg_rl/agents/pg.py#L109): then normal PPO training (lr 3e-4, entropy 0.01, 320 missions).
- **Results:** 67.2%, the best. +617 per mission over its own imitation start (p < 0.001); beats the rule on all 3
  seeds (borderline, p = 0.058). Learned to hold back about 28% of recaptures.

### 10.10 The story in one table
| Method | Uses | Result | Why |
|---|---|---|---|
| Bandit | no state | finds the best rule | can't beat it: no state |
| DP, MC | model / whole returns | about the rule | cope with delayed reward |
| SARSA, Q-learning, DQN | one-step TD | worse; DQN degrades | immediate cost vs delayed, shared benefit |
| REINFORCE | MC policy gradient | collapses or stalls | variance too high (SNR < 0.03) |
| PPO from scratch | actor-critic | slowly improves | not enough signal for our budget |
| **BC + PPO** | imitate, then improve | **best** | starts where the signal is learnable |

### 10.11 Two code-vs-report points to know
1. **The credit bonus is added *after* scaling.** The report says "+2 (before scaling)", but
   [nn.py:158-165](../src/cyborg_rl/agents/nn.py#L158) divides the team reward by 18 and **then** adds +2 or +1.
   A successful recapture is worth +2 against per-step rewards between −1 and 0 (equal to +36 unscaled). If asked:
   "the bonus is added after scaling; the report wording is wrong." The ablation showed it makes little difference anyway.
2. **The neural agent's runs can't be exactly replayed.** Actions are sampled with PyTorch's random generator
   ([nn.py:105](../src/cyborg_rl/agents/nn.py#L105)), which isn't seeded per mission, and CybORG also depends on
   Python's hash seed. Results are averages over many missions, so the conclusions hold, but don't claim exact replay.
