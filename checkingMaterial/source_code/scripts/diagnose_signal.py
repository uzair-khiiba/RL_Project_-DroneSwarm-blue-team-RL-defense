"""Diagnostic: is there a learnable per-agent signal?

Plays missions with a uniformly random macro-action policy and, for each (situation, macro-action),
averages the discounted return that follows (k-step, team reward / 18, with and without shaping).
If the right action in a situation does not stand out here, no learner can find it from this data.
"""
import sys
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from cyborg_rl import features as F  # noqa: E402
from cyborg_rl.agents.nn import agent_segments, shaped_reward  # noqa: E402
from cyborg_rl.agents.tabular import TabularPolicy  # noqa: E402
from cyborg_rl.rollout import run_many  # noqa: E402

K, GAMMA = int(sys.argv[2]) if len(sys.argv) > 2 else 20, 0.95


def ctx(p):
    if p.proc:
        return "infected"
    return "suspect" if np.any(np.delete(p.flagged, p.own) > 0) else "quiet"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    pol = TabularPolicy(np.zeros((F.N_TAB_STATES, F.N_MACROS)), "random", eps=1.0)
    res = run_many(pol, range(3_000_000, 3_000_000 + n), collect=True)
    for beta in (0.0, "credit"):
        stats = defaultdict(list)
        for _, trans in res:
            for agent, seg in agent_segments(trans):
                r = np.array([shaped_reward(s, GAMMA, 0.0, (2.0, 1.0) if beta == "credit" else (0, 0)) for s in seg])
                for k, s in enumerate(seg):
                    G = sum(GAMMA ** i * r[k + i] for i in range(min(K, len(seg) - k)))
                    stats[(ctx(F.parse(s["obs"], agent)), F.MACROS[s["info"]["m"]])].append(G)
        print(f"\n== beta={beta}  ({K}-step discounted return after the action; mean ± s.e.)")
        for c in ("infected", "suspect", "quiet"):
            row = []
            for m in F.MACROS:
                v = stats.get((c, m), [])
                if v:
                    row.append(f"{m}:{np.mean(v):+.3f}±{np.std(v) / np.sqrt(len(v)):.3f}(n={len(v)})")
            print(f"{c:9s} " + "  ".join(row))
