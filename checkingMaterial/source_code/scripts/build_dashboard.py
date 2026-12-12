"""Collect results into compact JSON files for the web dashboard (dashboard/).

    python scripts/build_dashboard.py
Writes dashboard/data/summary.json and dashboard/data/trace_<policy>.json (one recorded mission each).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "dashboard" / "data"
OUT.mkdir(parents=True, exist_ok=True)
N = 18
TYPES = ["RetakeControl", "RemoveOtherSessions", "BlockTraffic", "AllowTraffic", "Sleep"]


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def compact_trace(path):
    d = json.loads(path.read_text())
    frames = []
    for fr in d["frames"]:
        dr = fr["drones"]
        pos, status, blocks, acts = [], [], [], []
        for i in range(N):
            x = dr[f"drone_{i}"]
            pos += [round(x["pos"][0], 1), round(x["pos"][1], 1)]
            status.append(int(x["blue"]) + (2 if x["red"] == "user" else 4 if x["red"] == "root" else 0))
            for t in x["blocked"]:
                if t.startswith("drone_"):
                    blocks.append(i * N + int(t.split("_")[1]))
            a = fr["actions"].get(f"blue_agent_{i}")
            if a is None:
                acts.append(-1)
            else:
                parts = a.split()
                tgt = int(parts[1].split("_")[1]) if len(parts) == 2 and parts[1].startswith("drone_") else 31
                acts.append(TYPES.index(parts[0]) * 32 + tgt)
        links = [int(a.split("_")[1]) * N + int(b.split("_")[1]) for a, b in fr["links"]]
        frames.append({"p": pos, "s": status, "l": links, "b": blocks, "a": acts, "r": fr["reward"]})
    return {"policy": d["policy"], "seed": d["seed"], "metrics": d["metrics"], "frames": frames}


def curves():
    out = {}
    for d in sorted((RES / "train").glob("*/seed*")):
        try:
            df = pd.read_csv(d / "log.csv")
        except Exception:
            continue
        out.setdefault(d.parent.name, []).append({"episodes": df["episodes"].tolist(),
                                                   "ret": [round(v) for v in df["ret_mean"]]})
    return out


def qtables():
    sys.path.insert(0, str(ROOT / "src"))
    from cyborg_rl.features import MACROS, N_TAB_STATES, tab_state_label
    out = {"macros": MACROS, "states": [tab_state_label(s) for s in range(N_TAB_STATES)], "q": {}}
    for algo in ("dp", "mc", "sarsa", "qlearning"):
        f = RES / "train" / algo / "seed0" / "last.npy"
        if f.exists():
            out["q"][algo] = np.round(np.load(f), 3).tolist()
    return out


def main():
    summary = {}
    f = RES / "eval" / "summary_default.csv"
    if f.exists():
        summary["eval"] = pd.read_csv(f).to_dict("records")
    f = RES / "eval" / "summary_robustness.csv"
    if f.exists():
        summary["robust"] = pd.read_csv(f).rename(columns={"family": "policy"}).to_dict("records")
    f = RES / "bandit" / "bandit_results.json"
    if f.exists():
        b = json.loads(f.read_text())
        summary["bandit"] = {"arms": b["arms"], "arm_means": b["arm_means"], "best": b["best_arm"],
                             "curves": {k: {"pct_optimal": v["pct_optimal"][::3], "cum_regret": v["cum_regret"][::3]}
                                        for k, v in b["curves"].items()}}
    f = RES / "analysis" / "behaviour.json"
    if f.exists():
        summary["behaviour"] = json.loads(f.read_text())
    summary["curves"] = curves()
    summary["qtables"] = qtables()

    traces = []
    for p in sorted((RES / "traces").glob("*__default__10000000.json")):
        t = compact_trace(p)
        name = t["policy"].replace("/", "-")
        (OUT / f"trace_{name}.json").write_text(json.dumps(t, separators=(",", ":")))
        traces.append({"file": f"data/trace_{name}.json", "policy": t["policy"],
                       "return": t["metrics"]["return"], "steps": t["metrics"]["steps"]})
    summary["traces"] = traces
    # NaN is not valid JSON (the browser's JSON parser rejects it), so write null instead
    (OUT / "summary.json").write_text(json.dumps(_clean(summary), separators=(",", ":"), allow_nan=False))
    print("wrote", OUT, "traces:", [t["policy"] for t in traces])


if __name__ == "__main__":
    main()
