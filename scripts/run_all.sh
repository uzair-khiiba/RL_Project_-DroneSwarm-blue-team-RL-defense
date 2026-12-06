#!/usr/bin/env bash
# Full training pipeline (~6 h on 4 CPU cores). Each step uses all cores via parallel rollouts.
# Ordered by priority: core methods first, extra seeds next, ablations last.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p results/logs
run() {
  local name; name=$(echo "$*" | tr ' ' '_' | tr -d '-')
  echo "=== $(date '+%H:%M') start $*"
  python scripts/train.py "$@" > "results/logs/${name}.log" 2>&1 || echo "!!! FAILED: $*"
  echo "=== $(date '+%H:%M') end   $*"
}
BC="--macro --bc react_retake --lr 3e-4 --ent-coef 0.01 --suffix _bc"

# 1. Course ladder (one seed each)
run bandit
run ppo $BC --seed 0 --iters 80            # main agent: behaviour-cloning warm start + PPO fine-tuning
run dqn --seed 0 --iters 80
run reinforce --macro --seed 0 --iters 60
run dp --iters 40
run mc --iters 40
run sarsa --iters 40
run qlearning --iters 40
# 2. Variability: extra seeds of the main agent
run ppo $BC --seed 1 --iters 80
run ppo $BC --seed 2 --iters 80
# 3. Ablations
run ppo --macro --seed 0 --iters 60                                           # PPO from scratch
run ppo --macro --bc react_retake --lr 3e-4 --ent-coef 0.01 --credit 0 0 --suffix _bc_nocredit --seed 0 --iters 60
run ppo --seed 0 --iters 60                                                    # raw 56 actions, factored head
run ppo --macro --bc react_retake --lr 3e-4 --ent-coef 0.01 --local-critic --suffix _bc_local --seed 0 --iters 60
echo "=== $(date '+%H:%M') ALL DONE"
