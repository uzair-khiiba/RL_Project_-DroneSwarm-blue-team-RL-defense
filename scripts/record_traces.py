"""Record full ground-truth episode traces (JSON) for the web replay and the Blender renderer.

    python scripts/record_traces.py --policies sleep react_retake ppo/seed0 --seeds 10000000

Every policy flies the SAME seeds, so replays compare like with like.
Output: results/traces/<policy>__<scenario>__<seed>.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cyborg_rl.registry import get_policy  # noqa: E402
from cyborg_rl.rollout import run_episode  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import SCENARIOS  # noqa: E402


def slim(frame):
    """Round positions to keep traces small."""
    for d in frame["drones"].values():
        d["pos"] = [round(d["pos"][0], 2), round(d["pos"][1], 2)]
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[10_000_000])
    p.add_argument("--scenario", default="default", choices=list(SCENARIOS))
    a = p.parse_args()
    out = ROOT / "results" / "traces"
    out.mkdir(parents=True, exist_ok=True)
    for name in a.policies:
        for seed in a.seeds:
            m, _, frames = run_episode(get_policy(name), seed, SCENARIOS[a.scenario], trace=True)
            m.pop("action_share", None)
            f = out / f"{name.replace('/', '-')}__{a.scenario}__{seed}.json"
            f.write_text(json.dumps({"policy": name, "scenario": a.scenario, "seed": seed, "metrics": m,
                                     "frames": [slim(x) for x in frames]}, separators=(",", ":")))
            print(f"{name:20s} seed={seed} return={m['return']:.0f} steps={m['steps']} -> {f.name}", flush=True)


if __name__ == "__main__":
    main()
