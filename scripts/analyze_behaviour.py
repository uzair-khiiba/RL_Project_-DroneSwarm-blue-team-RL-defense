"""Evidence that a policy reacts to what it observes (rather than replaying a fixed action sequence).

For each policy, over unseen missions, measure:
  * P(action type | situation), where the situation is read from the agent's own observation:
        "own drone infected"      malicious process flag on its own drone
        "malicious traffic seen"  no process flag, but >= 1 flagged connection from another drone
        "all quiet"               neither
  * how often a RetakeControl is aimed at a drone that is currently sending malicious traffic,
    compared with the rate expected if the target were chosen at random.

    python scripts/analyze_behaviour.py --policies ppo/seed0 react_retake dqn/seed0 --n 8
Output: results/analysis/behaviour.json
"""
import argparse
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from cyborg_rl import features as F  # noqa: E402
from cyborg_rl.registry import get_policy  # noqa: E402
from cyborg_rl.rollout import run_many  # noqa: E402

CONTEXTS = ["own drone infected", "malicious traffic seen", "all quiet"]


def context(p):
    if p.proc:
        return CONTEXTS[0]
    if np.any(np.delete(p.flagged, p.own) > 0):
        return CONTEXTS[1]
    return CONTEXTS[2]


def analyse(name, seeds):
    res = run_many(get_policy(name), seeds, collect=True)
    cond = defaultdict(Counter)
    hit = chance = n_retake = 0
    for _, trans in res:
        for agent, steps in trans.items():
            for s in steps:
                p = F.parse(s["obs"], agent)
                t = F.raw_action_type(s["act"])
                cond[context(p)][t] += 1
                if t == "RetakeControl":
                    others = np.delete(p.flagged, p.own)
                    n_retake += 1
                    hit += p.flagged[s["act"]] > 0 and s["act"] != p.own
                    chance += others.sum() / len(others)
    return {
        "conditional": {c: {k: v / max(sum(cond[c].values()), 1) for k, v in cond[c].items()} for c in CONTEXTS},
        "n": {c: int(sum(cond[c].values())) for c in CONTEXTS},
        "retake_target_is_flagged": hit / max(n_retake, 1),
        "retake_target_chance": chance / max(n_retake, 1),
        "n_retake": n_retake,
        "mean_return": float(np.mean([m["return"] for m, _ in res])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    seeds = [10_000_000 + i for i in range(a.n)]
    out = ROOT / "results" / "analysis" / "behaviour.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out.read_text()) if out.exists() else {}
    for name in a.policies:
        data[name] = analyse(name, seeds)
        d = data[name]
        print(f"{name:18s} return={d['mean_return']:8.0f}  retake->flagged {d['retake_target_is_flagged']:.2f} "
              f"(chance {d['retake_target_chance']:.2f})")
        for c in CONTEXTS:
            top = sorted(d["conditional"][c].items(), key=lambda kv: -kv[1])[:3]
            print(f"   {c:24s} n={d['n'][c]:6d}  " + "  ".join(f"{k}={v:.2f}" for k, v in top))
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
