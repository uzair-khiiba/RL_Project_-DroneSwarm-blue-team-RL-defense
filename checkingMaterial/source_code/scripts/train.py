"""Single entry point for every learner.

    python scripts/train.py bandit
    python scripts/train.py dp|mc|sarsa|qlearning --seed 0 [--iters 60]
    python scripts/train.py dqn --seed 0 [--iters 120]
    python scripts/train.py reinforce|ppo --seed 0 [--iters 120] [--macro]
Results go to results/train/<algo>/seed<k>/ (config.json, log.csv, checkpoints).
"""
import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("algo", choices=["bandit", "dp", "mc", "sarsa", "qlearning", "dqn", "reinforce", "ppo"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int)
    p.add_argument("--macro", action="store_true", help="policy-gradient over the 5 macro-actions")
    p.add_argument("--ent-coef", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--local-critic", action="store_true", help="ablation: critic sees only the local obs")
    p.add_argument("--episodes-per-iter", type=int)
    p.add_argument("--shaping", type=float, help="potential-based shaping weight beta (0 = team reward only)")
    p.add_argument("--credit", type=float, nargs=2, metavar=("RETAKE", "REMOVE"),
                   help="difference-reward credit for a successful recapture / purge (0 0 = team reward only)")
    p.add_argument("--bc", metavar="TEACHER", help="warm-start by behaviour cloning a baseline (e.g. react_retake)")
    p.add_argument("--flat", action="store_true", help="ablation: flat 56-way softmax instead of factored policy")
    p.add_argument("--suffix", default="", help="name suffix for ablation runs")
    a = p.parse_args()

    kw = {k: v for k, v in dict(iters=a.iters, lr=a.lr, ent_coef=a.ent_coef, epochs=a.epochs,
                                episodes_per_iter=a.episodes_per_iter, shaping=a.shaping,
                                credit=tuple(a.credit) if a.credit else None, bc_teacher=a.bc).items() if v is not None}
    if a.suffix:
        kw["suffix"] = a.suffix
    if a.algo == "bandit":
        from cyborg_rl.agents import bandit
        bandit.main()
    elif a.algo in ("dp", "mc", "sarsa", "qlearning"):
        from cyborg_rl.agents import tabular
        tabular.train(a.algo, a.seed, **kw)
    elif a.algo == "dqn":
        from cyborg_rl.agents import dqn
        dqn.train(a.seed, **kw)
    else:
        from cyborg_rl.agents import pg
        pg.train(a.algo, a.seed, macro=a.macro, central=not a.local_critic,
                 factored=not a.flat, **kw)


if __name__ == "__main__":
    main()
