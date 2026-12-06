import sys, time; sys.path.insert(0, "src")
import numpy as np
from cyborg_rl.policies import make_baseline, BASELINES
from cyborg_rl.rollout import run_many
if __name__ == "__main__":
    for name in BASELINES:
        t0 = time.time()
        res = run_many(make_baseline(name), range(1000, 1008))
        R = [m["return"] for m, _ in res]
        print(f"{name:13s} return {np.mean(R):8.0f} ± {np.std(R):5.0f}  lost {np.mean([m['lost'] for m,_ in res]):.2f}  "
              f"deliv {np.mean([m['delivery_rate'] for m,_ in res]):.3f}  blue {np.mean([m['mean_blue'] for m,_ in res]):5.1f}  "
              f"red {np.mean([m['mean_red_root'] for m,_ in res]):4.1f}  ({time.time()-t0:.0f}s)")
