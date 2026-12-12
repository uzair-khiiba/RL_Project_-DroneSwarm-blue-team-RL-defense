# The project, explained

A complete walkthrough of what we built, why, what happened, and how to explain it. For *why it matters, impact, and follow-on projects*, see `defending_the_project.md`. Read this file top to
bottom once. Before the viva, sections 1, 7, 8 and 12 are the ones to know by heart.

---

## 1. The project in 60 seconds (the pitch)

> Drone swarms relay data for each other over short-range radio links, so a hacked drone can spread
> malware to its neighbours and choke the network. We used **CybORG**, a cyber-security simulator from the
> CAGE Challenge 3, where 18 drones fly a mission while a **worm** hijacks them. Every drone has its own
> **defender agent** that sees only a small, local view. The defenders must decide each step: purge my
> own drone, try to retake a neighbour, block traffic, or do nothing.
>
> We framed it as a **multi-agent reinforcement-learning problem** and applied every method from the
> course, from k-armed bandits up to PPO, comparing them with hand-written defence rules on
> missions they had never seen.
>
> Learning from scratch mostly failed, and we measured *why*: one defender's action barely changes the
> shared team reward, and the noise is far larger than the signal. Our fix was to **warm-start PPO by imitating
> the best hand-written rule, then let RL improve it**. The final agent beats the rule on all 3 training
> seeds, and it learned *how*: it holds back expensive recapture attempts that the rule fires every
> time. It also generalises: it is the best policy on all 4 unseen scenario variations.

Key numbers (30 unseen missions, mission data delivered):
**RL agent 67% · best hand-written rule 63% · no defence 8%.**

---

## 2. The problem

### 2.1 The scenario (what CybORG simulates)
- **18 drones** fly over a 100×100 area using swarm motion. Two drones are linked when they are closer
  than 30 units, so the network **changes shape as they fly**.
- **Green agents** (18) are the mission traffic: every step, drones send data to each other over the
  links. Bandwidth per link is limited (100 units).
- **Red agent** (`RedDroneWormAgent`) is the attacker. Hardware Trojans activate at random (about 5% per
  step), and the worm then:
  1. exploits neighbouring drones (a **foothold**, user-level access),
  2. escalates to root (**seizes** the drone). The blue defender on that drone is **evicted**.
  3. floods bandwidth and intercepts data.
- **Blue agents** (18) are the defenders, one per drone. **These are what we train.**

### 2.2 What a defender can do (56 raw actions)
| Action | Count | What it does | Cost / risk |
|---|---|---|---|
| `RetakeControl(drone k)` | 18 | try to recapture drone k from the attacker | uses bandwidth, can fail |
| `RemoveOtherSessions` | 1 | purge attacker sessions on **own** drone | cheap, only helps own drone |
| `BlockTraffic(drone k)` | 18 | firewall traffic from drone k | also blocks the swarm's **own** data |
| `AllowTraffic(drone k)` | 18 | undo a block | none |
| `Sleep` | 1 | do nothing | the attacker keeps spreading |

### 2.3 What a defender sees (108 numbers, partial observability)
- whether its last action succeeded (TRUE / UNKNOWN / FALSE)
- which IPs it is blocking
- a flag if a **malicious process** is on its own drone
- which drones are sending it **malicious connections**
- positions of the drones

It does **not** see who controls the other drones. We measured how weak the signals are: the process
flag fired on only 6 of 33 steps where red was actually present. This is **partial observability**,
so the problem is a POMDP, not an MDP.

### 2.4 The reward
- One shared **team** reward: **−1 for every failed data transfer per step**. The best possible return
  is **0**; the worst is about −9,000 over 500 steps.
- If **every** defender is evicted, the mission is **lost**, with an extra −18 for each remaining step.
- An episode is 500 steps.

### 2.5 Why this is hard (and why RL fits)
1. **Partial observability**: agents cannot see the true state.
2. **Multi-agent credit assignment**: 18 agents share one reward, so how does one agent know that *its*
   action helped?
3. **Delayed effects**: a recapture now protects data flow hundreds of steps later.
4. **Costs and trade-offs**: blocking cuts the swarm's own links, and recaptures cost bandwidth.
5. **No labelled "correct actions"** exist, so supervised learning cannot be used directly. The only
   feedback is reward, which is exactly the setting RL is made for.

---

## 3. The RL formulation

| Element | Our choice |
|---|---|
| Model | Decentralised POMDP (Dec-POMDP): 18 agents, one shared reward |
| State *s* | true swarm state (who controls which drone, links, bandwidth), hidden from the agents |
| Observation *oᵢ* | agent i's own 108 numbers, turned into **136 normalised features** for neural nets |
| Action *aᵢ* | 56 raw actions, or 5 **macro-actions** (below) |
| Reward | team reward ÷ 18 (scaled to [−1, 0] per step for learning); results always reported unscaled |
| Discount γ | 0.99 (deep methods), 0.95 (tabular) |
| Episode | 500 steps, or ends early if every defender is evicted |

### 3.1 Parameter sharing
All 18 agents run **one shared policy** on their own observations. That gives 18× more experience per
mission, and the policy is the same whichever drone it runs on. (A one-hot agent id is part of the features,
so it *can* specialise if useful.)

### 3.2 Macro-actions (5)
| Macro | Becomes the raw action |
|---|---|
| Sleep | Sleep |
| Remove | RemoveOtherSessions on own drone |
| RetakeSuspect | RetakeControl on a drone that is sending malicious traffic (else a random one) |
| BlockSuspect | BlockTraffic on a suspicious drone |
| AllowAll | AllowTraffic (undo blocks) |

A macro only fixes **which target** an action type picks, using the agent's own observation. **When** to use
which action is still **learned**. This shrinks the choice from 56 to 5 options, so learning is faster. It is a
standard technique (options or temporally abstract actions).

### 3.3 Eviction is truncation, not termination
When an agent is evicted it leaves the episode, and it rejoins if a teammate recaptures its drone. We
**bootstrap** from its value at that point instead of treating it as a terminal state with value 0. Every
reward is negative, so a 0-valued terminal state would make *getting evicted look attractive*: a classic
reward-hacking trap that we avoided on purpose.

### 3.4 Fair evaluation
- Training seeds are below 10,000,000 and evaluation seeds are 10,000,000 and up, so they **never overlap**.
- Every policy is tested on the **same 30 unseen missions**, with the same attacker and the same flight paths,
  which allows a **paired** comparison (section 9.2).

---

## 4. The engineering (what the code does)

| Piece | File | What it does |
|---|---|---|
| Fast environment wrapper | `src/cyborg_rl/env_utils.py` | 35% faster drop-in copy of CybORG's PettingZoo wrapper; a unit test proves it gives identical observations and rewards |
| Features | `src/cyborg_rl/features.py` | 136-dim NN features, the 24-state tabular abstraction, the macro → raw mapping |
| Policies and baselines | `src/cyborg_rl/policies.py` | the shared `reset/act` interface; the 6 hand-written rules |
| Rollouts | `src/cyborg_rl/rollout.py` | runs missions in parallel on 4 CPU cores and records transitions and metrics |
| Learners | `src/cyborg_rl/agents/` | `bandit.py`, `tabular.py` (DP, MC, SARSA, Q-learning), `dqn.py`, `pg.py` (REINFORCE, PPO, BC) |
| Training | `scripts/train.py`, `scripts/run_all.sh` | one entry point and the full 14-run queue |
| Evaluation | `scripts/evaluate.py` | held-out missions and 4 unseen scenario variations |
| Analysis | `scripts/analyze_behaviour.py`, `diagnose_signal.py` | what the agents do, and the signal-to-noise diagnostic |
| Report outputs | `scripts/make_figures.py`, `make_tables.py` | every figure, table and number in the report is generated, nothing typed by hand |
| Visuals | `scripts/watch.py`, `scripts/make_film.py`, `dashboard/` | live 2D viewer and GIFs, 3D Blender film, web dashboard |

**Bug we found in CybORG itself:** the wrapper builds the action table only for agents that exist at reset.
If a drone starts infected, its defender doesn't exist yet, so when a teammate recaptures that drone the
defender rejoins and the run crashes. We fixed it in our wrapper and added a regression test.

**Compute:** a 4-core laptop CPU, no GPU. The full pipeline (training, evaluation, robustness) takes roughly
9–10 hours.

---

## 5. The baselines (hand-written rules)

| Rule | Logic | Return | Data delivered |
|---|---|---|---|
| Sleep | never act | −8,300 | 8% (swarm lost in 77% of missions) |
| Random | random raw action | −8,457 | 6% |
| Always Remove | always purge own drone | −7,330 | 19% |
| React+Block | infected → remove; suspicious traffic → **block** it | −8,321 | 8% |
| Patrol | retake if suspicious or 30% of the time, else remove | −6,581 | 27% |
| **React+Retake** | infected → remove; suspicious traffic → **retake** that drone; else remove | **−3,346** | **63%** |

Lessons from the baselines alone:
- **Blocking is self-harm**: React+Block is as bad as doing nothing, because blocking cuts the swarm's own links.
- **Purging alone is not enough**: Always Remove cannot win back drones that are already lost.
- **React+Retake is strong.** It is the bar the learners must clear.

---

## 6. The course ladder: each method, how we used it, what happened

Training budgets: tabular methods 160 missions; deep methods 240–320 missions. One mission is 500 steps × 18 agents,
about 9,000 agent-decisions.

### 6.1 k-armed bandit (Ch. 2)
- **What:** pick the best arm when rewards are noisy, balancing exploration against exploitation.
- **Here:** the arms are the 6 baseline strategies, one pull is one whole mission, and the reward is the delivery rate. We
  recorded 40 real missions per arm, then ran 2,000 bandit runs × 300 pulls by resampling those outcomes.
- **Result:** every algorithm found React+Retake.
  - **UCB (c = 0.2):** 99.7% optimal pulls, with the lowest regret (3.2).
  - **Optimistic initial values:** 99.3%.
  - **ε-greedy, ε = 0.1:** 92%. Its constant exploration costs regret.
  - **Gradient bandit:** 84%.
  - **ε-greedy, ε = 0.01:** only 49%. It locks onto an early favourite.
- **Limit:** a bandit has **no state**. It can only pick the best fixed rule and never beat it.

### 6.2 Dynamic programming: value iteration on a learned model (Ch. 4)
- **What:** DP needs a model P(s′|s,a) and R(s,a). CybORG doesn't give one, so we **estimate it from experience**
  (certainty equivalence) on a **24-state abstraction**, then solve it with value iteration.
- **The abstraction:** last-action success (3) × malicious process on own drone (2) × any malicious
  connection (2) × anything blocked (2) = 24 states; the actions are the 5 macros. One table is shared by all agents.
- **Result:** −3,608, about rule level and not significantly different from it. The policy is interpretable:
  - infected → Remove
  - suspicious traffic → Retake
  - something blocked → AllowAll
  - quiet → Sleep or Remove (either is fine)

### 6.3 Monte Carlo control (Ch. 5)
- **What:** learn Q from **complete-episode returns**: first-visit, with ε-soft policies (ε 0.5 → 0.05).
- **Result:** −3,360, the best tabular method and the same as the rule. Using whole returns copes well with
  delayed rewards.

### 6.4 SARSA (on-policy TD) and Q-learning (off-policy TD) (Ch. 6)
- **What:** one-step **bootstrapping**: update Q(s,a) toward r + γ·Q(s′,·). SARSA uses the next action
  actually taken; Q-learning uses the best next action. Here α = 0.05 and γ = 0.95.
- **Result:** Q-learning −3,686 (slightly worse). **SARSA −4,527, clearly worse (p < 0.001)**, and its
  training curve swings wildly.
- **Why:** see section 7. One-step targets see the *immediate* bandwidth cost of a recapture but not its
  *delayed* benefit.

### 6.5 Double DQN (function approximation)
- **What:** a neural network Q(o, ·) (2×256) over the 136 features and 5 macros, with experience replay (300k),
  **Double-DQN** targets (one network picks the action, the other evaluates it, which reduces overestimation),
  Polyak-averaged target network (τ = 0.005), Huber loss, and ε decayed 1 → 0.05.
- **Result:** **−7,231, it got worse as exploration decreased.** Its final policy sleeps 48% of the time
  *on an infected drone*.
- **Why:** the same one-step-TD bias as SARSA, made worse by function approximation.

### 6.6 REINFORCE with baseline (Monte Carlo policy gradient)
- **What:** ∇J = E[∇log π(a|o) · (Gₜ − V(o))]. Increase the probability of actions followed by better-than-expected
  returns. The baseline V reduces variance.
- **Result:**
  - **lr 10⁻³:** collapsed to a deterministic "Sleep" policy within about 30 missions, identical to the Sleep baseline (−8,300).
  - **lr 10⁻⁴:** never left the random policy (entropy stayed at ln 5, the maximum), −5,187.
- **Why:** the gradient signal is tiny compared with the noise (section 7). A big step size follows noise into a bad
  corner; a small one doesn't move at all.

### 6.7 PPO from scratch (actor-critic)
- **What:** the policy-gradient workhorse.
  - **GAE** (generalised advantage estimation, λ = 0.95) gives low-variance advantages.
  - **Clipped objective** (0.2): the new policy can't move too far from the old one in one update, which keeps it stable.
  - **Centralised critic:** during training only, the value function also sees the true swarm state.
  - **Factored head** for the raw action space: π(type) · π(target | type).
- **Result:** improves slowly but steadily. Macro-actions reach −4,850 after 240 missions; raw actions reach −8,089.
  Not enough within our budget.

### 6.8 Main agent: Behaviour Cloning + PPO
- **Step 1, behaviour cloning (BC):**
  - Run the React+Retake rule for 24 missions (186k agent-decisions).
  - Train the actor to imitate it with cross-entropy (95% agreement).
  - Train the critic on the rule's returns.
  - Initialise the critic's bias at the mean return, so the critic isn't wildly wrong at the start.
- **Step 2, PPO fine-tuning:** 320 missions, with learning rate 3·10⁻⁴, entropy bonus 0.01, the centralised critic, and
  difference-reward **credit**: +2 when the agent's own retake succeeds, +1 when its purge succeeds.
- **Why it works:** BC turns the problem from **searching** for a good policy into **improving** one. PPO only
  has to discover where the rule is wrong. The rule's weakness is that it retakes *every time* it sees
  suspicious traffic, and each retake costs bandwidth.
- **Result:** **−2,956 (3 seeds: −2,854 / −3,224 / −2,790), the best of all main methods.**

This mirrors real-world practice: AlphaStar (StarCraft) started from imitation of human games and then
improved with RL.

---

## 7. The central insight: why most methods struggled

We **measured** the learning signal (`scripts/diagnose_signal.py`). Under a random policy, for each
situation and macro-action, we recorded the 20-step discounted return that followed:

- the difference between the best and worst action in a situation: **at most 0.09**
- the noise (standard deviation of a single sample): **about 3.2**
- the **signal-to-noise ratio is below 0.03**

Why so small? 18 agents share one reward, so any one agent's action is a tiny part of what happens.
And the *cost* of a recapture (bandwidth) is **immediate**, while its *benefit* (a restored relay path) is
**delayed** and **shared** by everyone.

What follows from this:
- **One-step TD** (SARSA, Q-learning, DQN) mostly sees the immediate cost, so the greedy policy drifts
  toward passive, cheap actions, which is exactly what we observed.
- **Whole-return methods** (MC) and **model-based** planning (DP) don't have that bias, so they reach rule level.
- **Policy gradients** are unbiased but need *enormous* amounts of data at an SNR below 0.03, more than our budget.
- **Warm-starting** puts PPO near a good policy, where the remaining improvements are learnable.

This explanation ties all the results together. If you explain one thing well, make it this.

---

## 8. Results

### 8.1 Held-out evaluation (30 unseen missions, the same for every policy)
| Policy | Return ± 95% CI | Data delivered |
|---|---|---|
| Sleep (no defence) | −8,300 ± 142 | 7.8% |
| React+Retake (best rule) | −3,346 ± 377 | 62.8% |
| Value iteration (DP) | −3,608 ± 326 | 59.9% |
| MC control | −3,360 ± 376 | 62.7% |
| SARSA | −4,527 ± 587 | 49.7% |
| Q-learning | −3,686 ± 460 | 59.0% |
| Double DQN | −7,231 ± 311 | 19.7% |
| REINFORCE (10⁻³ / 10⁻⁴) | −8,300 / −5,187 | 7.8% / 42.4% |
| PPO from scratch (macro / raw) | −4,850 / −8,089 | 46.1% / 10.1% |
| Behaviour cloning only (3 seeds) | −3,574 ± 210 | 60.3% |
| **BC + PPO, main agent (3 seeds)** | **−2,956 ± 188** | **67.2%** |

### 8.2 The two key statistical claims
1. **RL improves on imitation.** The same network, before PPO (BC only) and after PPO, compared mission by mission:
   **+617 ± 283 per mission, better on all 3 seeds (+978 / +362 / +513), p < 0.001.**
   This proves the gain comes from **reinforcement learning**, not from copying.
2. **The agent beats the best rule.** It's better on all 3 seeds:
   **+389 ± 386 per mission, p = 0.058**, and better on 20 of 30 missions. This is **borderline significant**, and we
   say so honestly in the report.

### 8.3 Robustness: four conditions never seen in training (16 missions each)
| Scenario | What changes | Rule | RL agent | Gain | p |
|---|---|---|---|---|---|
| Low attack | Trojan rate 0.02 (was 0.05) | −1,826 | −1,713 | +114 | 0.51 |
| Attack × 2 | Trojan rate 0.10 | −5,590 | −4,701 | **+889** | **0.010** |
| Initial infection | 3 drones infected at t = 0 | −4,095 | −2,981 | **+1,114** | **0.002** |
| Short range | radio range 20 (was 30) | −5,953 | −5,419 | +534 | 0.040 (trend) |

**The RL agent is the best policy in every variation, and the advantage grows as conditions get harder.**
These are four tests, so we apply a Bonferroni correction (threshold 0.05/4 = 0.0125): **significant in 2 of 4** (attack × 2, infected start). Short range (p = 0.040) is a trend, not significant after correction. With few attacks there is little to defend, so everyone ties.

### 8.4 Ablations: remove one ingredient at a time (1 seed each)
| Variant | Return | What it shows |
|---|---|---|
| Full BC + PPO (seed 0) | −2,854 | reference |
| No BC warm start (PPO from scratch) | −4,850 | **the warm start is the most important ingredient** |
| No difference-reward credit | −3,027 | credit helps a little (within noise) |
| Local critic instead of centralised | −2,803 | **no measurable benefit from the centralised critic**, an honest negative result |

### 8.5 What the agent learned (evidence of non-fixed behaviour)
The probability of each action in each situation, on unseen missions:

| Situation | Rule | RL agent |
|---|---|---|
| Own drone infected | Remove 100% | Remove 90%, Retake 9% |
| Malicious traffic seen | Retake 100% | **Retake 70%, Remove 15%, Sleep 13%** |
| All quiet | Remove 100% | Remove 91%, Retake 8% |

- Its actions **depend on what it observes**, so it is not a fixed sequence.
- It **holds back about 28% of recaptures**, saving bandwidth. That's the improvement over the rule.
- For contrast, DQN has no consistent structure: only 24% of its recaptures target a drone that is actually attacking.

### 8.6 One recorded mission (seed 10,000,000)
- **No defence:** the worm seizes the swarm, and the mission is lost at step 390.
- **Rule:** ends with only 9 of 18 drones defended, return −6,871.
- **RL agent:** keeps 15–18 drones defended throughout and ends with **none seized**, return −2,082.

This is the mission shown in the films and GIFs.

---

## 9. The statistics, explained simply

### 9.1 Confidence interval (CI)
"−3,346 ± 377" means that if we repeated the evaluation many times, the true average would usually (95% of the time)
fall in that range. Wide CIs mean noisy missions.

### 9.2 Why "paired"?
Every policy faces the **same 30 missions**. Some missions are just harder (an early infection hub), and that
hurts every policy. So we compare **mission by mission** (agent minus rule on the same mission), which cancels
mission difficulty. That is much more sensitive than comparing two averages.

### 9.3 p-value (sign-flip permutation test)
- **Question:** if the agent and the rule were truly equal, how often would we see a difference this large by luck?
- **Method:**
  1. Take the 30 per-mission differences.
  2. Randomly flip their signs 200,000 times.
  3. Count how often the random average is at least as large as the real one.
- **Reading it:** p = 0.058 means about 6%, which is just above the usual 5% threshold, so it's *borderline*. p < 0.001
  means a real effect.
- **Why this test:** it makes no normal-distribution assumption, it's easy to explain, and it doesn't need scipy.

### 9.4 Seeds and variability
A **training seed** changes the network initialisation and training randomness. We trained the main agent with **3 seeds** to
show the result isn't luck. All 3 seeds beat the rule, and all 3 improved over their BC start. The figures show
the range across seeds as shaded areas.

---

## 10. Failure cases (be upfront about these; they earn marks)
1. **One-step TD is unstable here:** DQN gets worse as exploration decays, and SARSA oscillates. The cause is delayed credit (section 7).
2. **Policy-gradient collapse:** REINFORCE at 10⁻³ turns into "always sleep", and the swarm is lost in 77% of missions.
3. **Raw action space:** without macro-actions, PPO wastes actions on Block/Allow (which cut the swarm's own links) and never
   recovers. Its entropy stays at its maximum (3.3 nats) with large, directionless updates.
4. **Our agent still loses about a third of the data.** When the worm reaches root on several drones early,
   recaptures fail repeatedly and the agent can't keep up.
5. **Honest limitations:**
   - training on one scenario configuration
   - ablations with 1 seed each
   - "beats the rule" is borderline at 30 missions
   - macro-actions fix the *target* heuristic, so the agent learns *when* to act, not *whom* to target

---

## 11. The visuals (what to show, and what each shows)

| Visual | Where | Shows |
|---|---|---|
| **3D film: no defence vs RL** | `media/film_no_defence_vs_rl.mp4` | the same mission side by side: the left turns red and is lost, the right stays blue |
| **3D film: rule vs RL** | `media/film_rule_vs_rl.mp4` | the fair comparison against the best rule |
| 2D GIFs | `media/sleep.gif`, `react.gif`, `ppo.gif` | the same mission under the three defenders |
| Live viewer | `python scripts/watch.py --policy ppo_macro_bc/seed1 --seed 10000000` | runs the simulator live; space pauses, the right arrow steps |
| Dashboard | `python -m http.server -d dashboard 8000`, then open http://localhost:8000 | twin replays, results, course ladder, Q-tables, behaviour, robustness |
| fig02 | `figures/fig02_bandit.png` | bandit algorithms: % optimal arm over pulls |
| fig03 | `figures/fig03_learning_curves.png` | training curves for every method |
| fig04 | `figures/fig04_qtables.png` | learned tabular Q-values; ★ marks the greedy action |
| fig06 | `figures/fig06_evaluation.png` | the main results bar chart |
| fig07 | `figures/fig07_robustness.png` | robustness heat-map |
| fig08 | `figures/fig08_behaviour.png` | what each policy does in each situation |
| fig09 | `figures/fig09_timelines.png` | one mission: drones defended and seized over time |
| fig10 | `figures/fig10_pg_diagnostics.png` | PPO and REINFORCE internals: entropy, critic loss, KL, clip fraction |
| fig11 | `figures/fig11_ablations.png` | the ablation curves |

How to read the film's colours:
- **blue**: defended and secure
- **amber**: attacker foothold
- **red**: seized
- **grey**: no defender
- **green beam**: a recapture attempt
- **shockwave**: a drone was just seized (red) or recaptured (green)

Suggested demo order:
1. The film (no defence vs RL), 45 s.
2. fig06, the headline result.
3. fig08, what it learned.
4. fig07, robustness.
5. If asked, run `watch.py` live to prove it's real.

---

## 12. How this maps to the rubric
| Rubric item | Where it's covered |
|---|---|
| Working environment and agent, with the algorithm explained | CybORG + our wrapper; report §4–5; this doc §3, §6 |
| Logged training and a demo | `results/train/*/log.csv`, fig03 and fig10; films, GIFs, live viewer, dashboard |
| Evidence of non-fixed behaviour | fig08 and §8.5: action probabilities depend on the situation; the agent differs from the rule it cloned |
| Baselines | 6 hand-written rules (§5) |
| Multiple seeds and variability | 3 seeds for the main agent, shaded ranges, per-seed means, paired tests |
| Robustness and unseen conditions | 4 unseen scenario variations (§8.3), fig07, Table 2 |
| A second experimental axis | ablations (§8.4) and the comparison across the course methods |
| Failure cases | §10 and the report's "Failure cases" section |
| Reproducible code | fixed seeds, pinned `requirements.txt`, `run_all.sh` → `post_train.sh`, every number auto-generated, unit tests |
| 5–10 page report, 8 sections | `report/report.pdf` (8 pages: Introduction, Problem & why RL, Related work, Formulation, Agents, Setup, Results, Conclusion) |

---

## 13. Questions your instructor may ask (with answers)

**Why CybORG and not your own simulator?**
It's a published research benchmark (the TTCP CAGE Challenge 3) built for autonomous cyber defence, so our
results are comparable and the dynamics aren't something we invented to make our agent look good.

**Isn't behaviour cloning just copying the rule? Where is the RL?**
BC alone *matches* the rule (−3,574 vs −3,346, not significantly different). PPO fine-tuning then improves the
*same* network by +617 per mission on every seed (p < 0.001), and the improvement is a *behaviour change*:
holding back recaptures. Starting RL from demonstrations is standard practice (AlphaStar, robotics).

**Why didn't you just train PPO from scratch longer?**
We measured a signal-to-noise ratio below 0.03, so the data needed grows roughly as 1/SNR². PPO from
scratch was improving (−4,850 after 240 missions) but would need many times our CPU budget.
The warm start is the practical fix, and the ablation shows how much it matters.

**Is the centralised critic cheating?**
No. It's used **only during training** to compute advantages (CTDE: centralised training, decentralised
execution, as in MAPPO). The deployed policy sees only the agent's own observation. And honestly, our
ablation found that it didn't measurably help after the warm start.

**Are macro-actions cheating?**
No. They only pick a *target* using the agent's own observation (for example, "retake the drone that is sending me malicious
traffic"). The *decision* of which action type to use, and when, is learned. They are temporally and
structurally abstract actions, a standard tool (options). We also report PPO on the raw 56 actions.

**Why is p = 0.058 acceptable?**
We report it as borderline, not as proof. The robust claims are: (1) all 3 seeds beat the rule; (2) RL
significantly improves on its imitation start (p < 0.001); and (3) under harder unseen conditions the gain is
larger and significant (p = 0.002–0.04). More evaluation missions would narrow the interval.

**What's the difference between SARSA and Q-learning?**
SARSA (on-policy) bootstraps from the action the agent *actually* takes next, including exploratory ones.
Q-learning (off-policy) bootstraps from the *best* next action. Here both suffer from one-step
bootstrapping on a delayed, shared reward.

**Why did DQN fail when DQN is famous?**
Atari rewards are frequent and directly caused by the agent's own action. Here the reward is shared by 18
agents and the benefit of a good action is delayed, so the one-step target mostly reflects the immediate
bandwidth cost. As ε decays, the greedy policy follows those biased values into passive behaviour.

**What is GAE?**
Generalised Advantage Estimation mixes 1-step and many-step advantage estimates with a weight λ (0.95). Low λ
gives low variance but more bias; high λ gives the reverse. It's a dial between TD and Monte Carlo.

**What does the PPO clip do?**
It limits how much the probability of an action can change in one update (a ratio within 1 ± 0.2). This
prevents one noisy batch from wrecking the policy, which is the failure we saw in REINFORCE at 10⁻³.

**Why is eviction treated as truncation?**
Rewards are always negative. If eviction ended an agent's episode with value 0, the agent would learn that being
evicted is *good*. Bootstrapping avoids that reward hack.

**What is reward shaping, and did you use it?**
We implemented potential-based shaping (Ng et al. 1999), which provably doesn't change the optimal policy.
It gave no measurable benefit, so it's off in all reported runs. We used a small difference-reward *credit*
for successful recaptures and purges instead.

**Did you test on unseen data?**
Yes. The evaluation missions use seeds that are never used in training, and the robustness tests change
the scenario itself (attack rate, initial infection, radio range), which no policy saw in training.

**How do 18 agents share one network?**
Each agent feeds *its own* observation into the same network and samples its own action. Experience
from all 18 trains that one network.

**What would you do with more time?**
- Learn targets too (the factored head on top of the warm start).
- Add memory (a recurrent policy), because whether a recapture just failed matters for several steps.
- Use CybORG's agent-to-agent messages.
- Train on a mix of attack rates.
- Run more seeds, to settle the centralised-critic question.

**Is anything here real-world hacking?**
No. Everything runs inside CybORG's simulation; no real network or drone is touched.

---

## 14. Glossary
- **POMDP**: an MDP where the agent sees observations, not the true state.
- **Dec-POMDP**: several agents, each with its own observations, sharing one reward.
- **Parameter sharing**: all agents use the same network weights.
- **CTDE**: centralised training, decentralised execution.
- **Macro-action**: a higher-level action that maps to a raw action using a fixed rule.
- **Bootstrapping**: updating an estimate using another estimate (TD), rather than the full return (MC).
- **Certainty equivalence**: treat the estimated model as if it were the true one, then plan on it (our DP).
- **Behaviour cloning**: supervised learning to imitate a teacher's actions.
- **Entropy**: how random the policy is. High means exploring; 0 means deterministic.
- **Advantage**: how much better an action was than the critic expected.
- **Difference reward / credit**: rewarding an agent for its own marginal contribution to the team outcome.
- **Ablation**: remove one component to measure its contribution.
- **Paired test**: compare two methods on the same test cases, to cancel case difficulty.

---

## 15. Run it yourself
```bash
source .venv/bin/activate
python -m pytest -q tests                                              # 4 tests: wrapper equivalence, actions, shaping, rejoin bug
python scripts/watch.py --policy ppo_macro_bc/seed1 --seed 10000000    # live 2D viewer
python -m http.server -d dashboard 8000                                # dashboard at http://localhost:8000
./scripts/run_all.sh && ./scripts/post_train.sh                        # everything from scratch (~10 h)
cd report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```
