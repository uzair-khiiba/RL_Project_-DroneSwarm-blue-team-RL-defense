# RL Blue-Team Defence of a Simulated Drone Swarm (CybORG / CAGE Challenge 3)

Group: Uzair Ahmed Khuhro (29173), Rashid Hussain (29152).
Theme C (RL for edge computing and resource-constrained systems), approved by the instructor.

Eighteen drones relay mission data while a worm hijacks them. Every drone runs a defender agent that sees
only its own local, partial view of the network. We train these defenders with the methods from the
course, from k-armed bandits up to PPO, and compare them with hand-written defence rules on unseen
missions.

Everything runs in CybORG's simulator. No real network or drone is involved.

## Contents

| Path | What it is |
|---|---|
| `src/cyborg_rl/` | Library: environment adapter, features, hand-written and macro policies, parallel rollouts, learners |
| `src/cyborg_rl/agents/` | `bandit.py`, `tabular.py` (DP, MC, SARSA, Q-learning), `dqn.py`, `pg.py` (REINFORCE, PPO, behaviour cloning), `nn.py` |
| `scripts/train.py` | One entry point for every learner |
| `scripts/run_all.sh` | Trains every method in the report (all seeds and ablations) |
| `scripts/evaluate.py` | Held-out evaluation (30 unseen missions) and robustness tests (4 unseen variations) |
| `scripts/analyze_behaviour.py` | Evidence that the learned policy reacts to its observations (P(action \| situation)) |
| `scripts/diagnose_signal.py` | Per-agent signal-to-noise diagnostic of the shared team reward |
| `scripts/smoke_baselines.py`, `scripts/explore_env.py` | Quick checks of the environment and the hand-written baselines |
| `scripts/post_train.sh` | Everything after training: evaluation, robustness, behaviour analysis, traces, signal diagnostic, dashboard data |
| `scripts/record_traces.py` | Records ground-truth missions to JSON for the replays |
| `scripts/watch.py` | **Live 2D viewer** (pygame) for any policy, with optional GIF export |
| `scripts/make_film.py`, `scripts/blender/` | **3D split-screen film** (Blender) of the same recorded mission under two defenders |
| `dashboard/` | **Interactive web replay and results dashboard** (`scripts/build_dashboard.py` fills `dashboard/data/`) |
| `figures/` | Plots of our results (the figures used in the report) |
| `tests/` | Checks that our cached wrapper behaves exactly like CybORG's, plus action-layout and shaping tests |
| `third_party/CybORG/` | CybORG v3.1 at commit `dd586a3` (unmodified, MIT licence), included so that no download is needed |
| `AI_USE_DISCLOSURE.md` | How AI tools were used, with links to the conversations |

Not included here: the technical report (submitted separately), the trained checkpoints and result
files (`results/`), and the demo videos (linked below). Every script creates its output folders itself.

## Demonstration

Recorded demo videos (the same unseen mission, side by side):

* No defence vs. our RL defenders: https://drive.google.com/file/d/1P9nGh_Mj3xxRfp6ahZhiLNpZImlboyT0/view?usp=sharing
* Best hand-written rule vs. our RL defenders: https://drive.google.com/file/d/1npSwZpcrtWFKdy2LwGU9lvSrdbeaWImi/view?usp=sharing


To run the demo live, see **Watch it** below.

## Setup

```bash
uv venv -p python3.10 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e third_party/CybORG --no-deps
python -m pytest -q tests
```

CybORG v3.1 needs Python 3.10, `numpy==1.23.5` (it uses `np.int`) and `gym==0.23.1`. The versions we
tested are pinned in `requirements.txt`.

## Reproduce

```bash
./scripts/run_all.sh       # trains every method (~6-8 h on 4 CPU cores); writes results/train/ and results/logs/
./scripts/post_train.sh    # evaluation, robustness, behaviour analysis, traces, signal diagnostic, dashboard data
```

Results are written to `results/`: checkpoints and training logs in `results/train/<algo>/seed<k>/`
(`config.json`, `log.csv`, `best`/`last` checkpoints), and evaluation episodes in `results/eval/episodes.csv`.
Evaluation always uses the `last` checkpoint, on mission seeds (10,000,000 and up) that training never uses.

Train a single method:

```bash
python scripts/train.py bandit
python scripts/train.py sarsa --iters 40
python scripts/train.py ppo --macro --bc react_retake --lr 3e-4 --ent-coef 0.01 --suffix _bc --seed 0 --iters 80   # main agent
python scripts/train.py ppo --macro --bc react_retake --lr 3e-4 --ent-coef 0.01 --credit 0 0 --suffix _bc_nocredit  # ablation
```

Evaluate:

```bash
python scripts/evaluate.py --n 30                                   # every baseline and finished run, 30 unseen missions
python scripts/evaluate.py --robustness --n 30 --n-robust 16        # + 4 unseen scenario variations
```

## Watch it

The hand-written policies (`sleep`, `react_retake`, ...) run immediately. Learned policies such as
`ppo_macro_bc/seed1` need their trained checkpoint in `results/train/`, so train them first.

```bash
python scripts/watch.py --policy sleep --seed 10000000            # no defence: the worm takes the swarm
python scripts/watch.py --policy react_retake --seed 10000000     # best hand-written rule
python scripts/watch.py --policy ppo_macro_bc/seed1 --seed 10000000  # learned BC+PPO defenders
# space = pause, right arrow = single step, +/- = speed, q = quit; add --gif media/x.gif to save a GIF

python scripts/make_film.py      # 3D split-screen film: no defence vs RL defenders, same mission (Blender + ffmpeg)
python scripts/make_film.py --left react_retake --left-label "HAND-WRITTEN RULE" --out media/film_rule_vs_rl.mp4
python -m http.server -d dashboard 8000                            # then open http://localhost:8000
```

## Method summary

* **Problem:** a cooperative, decentralised POMDP with 18 agents and one shared team reward
  (−1 per failed data transfer per step, plus a large penalty if every defender is evicted).
* **Observation:** each agent's own 108-value CybORG observation, turned into 138 normalised features.
* **Actions:** 56 raw CybORG actions, or 5 macro-actions (Sleep, Remove, RetakeSuspect, BlockSuspect,
  AllowAll) that fix only how an action type chooses its target.
* **Learners:** bandits (strategy selection), DP on a learned model, MC control, SARSA, Q-learning (a 24-state
  abstraction), DQN, REINFORCE and PPO (neural, with one network shared by all 18 agents).
* **Main agent:** behaviour cloning of the best hand-written rule (React+Retake), then PPO fine-tuning with a
  centralised critic (CTDE) and difference-reward credit for successful recaptures and purges. Evaluation
  always uses CybORG's own team return.

## Results (30 unseen missions, identical for every policy)

| Policy | Return (higher is better, 0 = perfect) | Data delivered |
|---|---|---|
| Sleep (no defence) | −8,300 (swarm lost in 77% of missions) | 7.8% |
| React+Retake (best hand-written rule) | −3,346 | 62.8% |
| Value iteration (DP) / MC control | −3,608 / −3,360 | 59.9% / 62.7% |
| SARSA / Q-learning / Double DQN | −4,527 / −3,686 / −7,231 | 49.7% / 59.0% / 19.7% |
| PPO from scratch (macro) | −4,850 | 46.1% |
| Behaviour cloning only (3 seeds) | −3,574 | 60.3% |
| **BC + PPO (3 seeds)** | **−2,956** (seed means −2,854 / −3,224 / −2,790) | **67.2%** |

* PPO fine-tuning improves on its own behaviour-cloned starting point on every seed: +617 ± 279 per
  mission, p < 0.001 (paired permutation test over the 30 missions, seeds averaged per mission).
* BC+PPO beats the best rule on average on all three seeds: +389 ± 386 per mission, p = 0.058
  (borderline significant).
* What it learned: when malicious traffic is seen, it recaptures only 70% of the time instead of always,
  which saves the bandwidth that every recapture costs.

Full results, robustness tests, ablations and failure analysis are in the technical report.
