"""Evaluate every baseline and trained policy on held-out seeds and unseen scenario variations.

    python scripts/evaluate.py                 # default scenario, 30 held-out seeds
    python scripts/evaluate.py --robustness    # + 4 unseen scenario variations, 16 seeds each

Writes results/eval/episodes.csv (one row per episode). Rows already present are skipped, so the
script can be re-run as more training runs finish.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from cyborg_rl.policies import BASELINES, make_baseline  # noqa: E402
from cyborg_rl.rollout import run_many  # noqa: E402

EVAL_SEED0 = 10_000_000  # training never uses seeds this large
SCENARIOS = {
    "default": {},
    "attack_x2": {"red_spawn_rate": 0.10},        # twice the trojan activation rate
    "attack_low": {"red_spawn_rate": 0.02},
    "initial_infection": {"starting_num_red": 3},  # 3 drones already compromised at t=0
    "short_range": {"max_length_data_links": 20},  # sparser, more fragile network
}
TRAIN = ROOT / "results" / "train"


def learned_policies():
    """name -> zero-arg factory, for every finished training run."""
    from cyborg_rl.registry import LEARNED, get_policy
    out = {}
    for algo in LEARNED:
        d = TRAIN / {"ppo_greedy": "ppo", "bc": "ppo_macro_bc"}.get(algo, algo)
        for run in sorted(d.glob("seed*")):
            if _finished(run) or (algo == "bc" and (run / "bc.pt").exists()):
                out[f"{algo}/{run.name}"] = lambda n=f"{algo}/{run.name}": get_policy(n)
    return out


def _finished(d):
    try:
        cfg = json.loads((d / "config.json").read_text())
        return len(pd.read_csv(d / "log.csv")) >= cfg["iters"] and any(d.glob("last.*"))
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--n-robust", type=int, default=16)
    p.add_argument("--robustness", action="store_true")
    p.add_argument("--only", nargs="*", help="substring filter on policy names")
    a = p.parse_args()

    out = ROOT / "results" / "eval" / "episodes.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["policy", "scenario", "seed"])
    have = set(zip(done.policy, done.scenario, done.seed))

    factories = {f"{b}/-": (lambda b=b: make_baseline(b)) for b in BASELINES}
    factories.update(learned_policies())
    if a.only:
        factories = {k: v for k, v in factories.items() if any(s in k for s in a.only)}
    scen = SCENARIOS if a.robustness else {"default": {}}
    rows = []
    for sname, skw in scen.items():
        n = a.n if sname == "default" else a.n_robust
        seeds = [EVAL_SEED0 + i for i in range(n)]
        for pname, make in factories.items():
            todo = [s for s in seeds if (pname, sname, s) not in have]
            if not todo:
                continue
            res = run_many(make(), todo, skw)
            for m, _ in res:
                shares = m.pop("action_share")
                rows.append({"policy": pname, "scenario": sname, **m,
                             **{f"share_{k}": v for k, v in shares.items()}})
            R = [m["return"] for m, _ in res]
            print(f"{sname:18s} {pname:22s} n={len(R):3d} return={sum(R) / len(R):8.0f}", flush=True)
            pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
