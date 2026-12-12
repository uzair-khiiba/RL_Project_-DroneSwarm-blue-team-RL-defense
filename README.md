# RL Blue-Team Defence of a Simulated Drone Swarm (CybORG / CAGE Challenge 3)

CSE 482 Reinforcement Learning, IBA Karachi, Fall 2026.
Group: Uzair Ahmed Khuhro (29173), Rashid Hussain (29152).

Eighteen drones relay mission data while a worm hijacks them. Every drone runs a defender agent that sees
only its own local, partial view of the network. We train these defenders with the methods from the
course, from k-armed bandits up to PPO, and compare them with hand-written defence rules on unseen
missions.

Everything runs in CybORG's simulator. No real network or drone is involved.

## Contents

| Path | What it is |
|---|---|
| `src/cyborg_rl/` | Library: environment adapter, features, policies, rollouts, learners |
| `src/cyborg_rl/agents/` | `bandit.py`, `tabular.py` (DP, MC, SARSA, Q-learning), `dqn.py`, `pg.py` (REINFORCE, PPO), `nn.py` |
| `scripts/train.py` | One entry point for every learner |
| `scripts/evaluate.py` | Held-out evaluation and robustness tests, written to `results/eval/episodes.csv` |
| `scripts/analyze_behaviour.py` | Evidence that the learned policy reacts to its observations |
| `scripts/make_figures.py`, `scripts/make_tables.py` | Report figures (`figures/`) and LaTeX tables (`report/`) |
| `scripts/watch.py` | **Live 2D viewer** (pygame) for any policy, with optional GIF export |
| `scripts/record_traces.py` | Records ground-truth missions to JSON for the replays |
| `scripts/make_film.py`, `scripts/blender/film_side.py` | **3D split-screen film** (Blender) of the same recorded mission under two defenders |
| `media/` | Films (`film_*.mp4`) and 2D GIFs (`sleep.gif`, `react.gif`, `ppo.gif`) |
| `dashboard/` | **Interactive web replay and results dashboard** (`scripts/build_dashboard.py` fills `dashboard/data/`) |
| `report/` | Technical report (LaTeX); `report/report.pdf` |
| `tests/` | Checks that our cached wrapper behaves exactly like CybORG's, plus action-layout and shaping tests |
| `third_party/CybORG/` | CybORG v3.1 at commit `dd586a3` (unmodified) |

## Setup

```bash
uv venv -p python3.10 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e third_party/CybORG --no-deps
git clone https://github.com/cage-challenge/CybORG third_party/CybORG && git -C third_party/CybORG checkout dd586a3   # if missing
python -m pytest -q tests
```

CybORG v3.1 needs Python 3.10, `numpy==1.23.5` (it uses `np.int`) and `gym==0.23.1`. The versions we
tested are pinned in `requirements.txt`.

## Reproduce

```bash
./scripts/run_all.sh                               # trains every method (~6-8 h on 4 CPU cores)
./scripts/post_train.sh                            # evaluation, robustness, behaviour, traces, figures, tables, dashboard
cd report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

Train a single method:

```bash
python scripts/train.py bandit
python scripts/train.py sarsa --iters 40
python scripts/train.py ppo --macro --bc react_retake --lr 3e-4 --ent-coef 0.01 --suffix _bc --seed 0 --iters 80   # main agent
python scripts/train.py ppo --macro --bc react_retake --lr 3e-4 --ent-coef 0.01 --credit 0 0 --suffix _bc_nocredit  # ablation
```

## Watch it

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
* **Observation:** each agent's own 108-value CybORG observation, turned into 136 normalised features.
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

* PPO fine-tuning improves on its own behaviour-cloned starting point on every seed: +617 ± 283 per
  mission, p < 0.001 (paired permutation test: 3 seeds × 30 unseen missions).
* BC+PPO beats the best rule on all three seeds: +389 ± 386 per mission, p = 0.058 (borderline significant).
* What it learned: when malicious traffic is seen, it recaptures only 70% of the time instead of always,
  which saves the bandwidth that every recapture costs.

Full results, robustness tests, ablations and failure analysis are in `report/report.pdf` and `figures/`.
