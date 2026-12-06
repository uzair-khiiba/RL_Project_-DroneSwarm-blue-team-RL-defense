#!/usr/bin/env bash
# Everything after training: evaluation, robustness, behaviour analysis, traces, figures, tables, dashboard data.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
log() { echo "=== $(date '+%H:%M') $*"; }
log "eval default (all policies, 30 unseen missions)"
python scripts/evaluate.py --n 30
log "eval robustness (key policies, 4 unseen variations x 16 missions)"
python scripts/evaluate.py --robustness --n 30 --n-robust 16 --only sleep/ remove/ patrol/ react_retake/ dp/ mc/ sarsa/ dqn/ bc/ ppo_macro_bc/ ppo_macro/
log "behaviour analysis"
python scripts/analyze_behaviour.py --n 8 --policies react_retake bc/seed0 ppo_macro_bc/seed1 dp/seed0 dqn/seed0
log "record traces"
python scripts/record_traces.py --seeds 10000000 --policies sleep react_retake dp/seed0 dqn/seed0 ppo_macro_bc/seed1
log "signal diagnostic"
mkdir -p results/analysis; python scripts/diagnose_signal.py 8 20 > results/analysis/signal.txt
log "figures + tables + dashboard"
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/build_dashboard.py
log "POST DONE"
