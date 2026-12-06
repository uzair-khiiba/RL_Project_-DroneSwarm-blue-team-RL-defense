"""Generate every report figure from results/ (safe to re-run; skips figures whose data is missing).

    python scripts/make_figures.py
Output: figures/*.png
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ------------------------------------------------------------------ style
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "legend.frameon": False, "legend.fontsize": 8.5,
})
# one colour per method family, consistent across all figures
COL = {
    "sleep": "#9aa0a6", "random": "#c4c7cc", "remove": "#7f8c99", "react_block": "#b39ddb",
    "react_retake": "#5f6b7a", "patrol": "#8d99ae",
    "bandit": "#f4a261",
    "dp": "#e9c46a", "mc": "#e76f51", "sarsa": "#2a9d8f", "qlearning": "#21867a",
    "dqn": "#8e44ad", "reinforce_macro": "#457b9d", "reinforce_macro_lr1e4": "#7fa7c9",
    "ppo": "#94a3b8", "ppo_macro": "#0ea5e9", "bc": "#f59e0b", "ppo_macro_bc": "#1d4ed8",
    "ppo_macro_bc_nocredit": "#db2777", "ppo_macro_bc_local": "#16a34a",
}
LABEL = {
    "sleep": "Sleep (no defence)", "random": "Random", "remove": "Always Remove", "react_block": "React+Block",
    "react_retake": "React+Retake (best rule)", "patrol": "Patrol",
    "dp": "Value Iteration (DP)", "mc": "MC control", "sarsa": "SARSA", "qlearning": "Q-learning",
    "dqn": "Double DQN", "reinforce_macro": "REINFORCE (lr 1e-3)", "reinforce_macro_lr1e4": "REINFORCE (lr 1e-4)",
    "ppo": "PPO scratch (raw 56 actions)", "ppo_macro": "PPO scratch (macro)",
    "bc": "Behaviour cloning only", "ppo_macro_bc": "BC + PPO (main agent)",
    "ppo_macro_bc_nocredit": "BC + PPO, no credit", "ppo_macro_bc_local": "BC + PPO, local critic",
}
ORDER = ["sleep", "random", "remove", "react_block", "patrol", "react_retake", "dp", "mc", "sarsa", "qlearning",
         "dqn", "reinforce_macro", "reinforce_macro_lr1e4", "ppo", "ppo_macro", "bc",
         "ppo_macro_bc_nocredit", "ppo_macro_bc_local", "ppo_macro_bc"]


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


def smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def family(policy):
    return policy.split("/")[0]


# ------------------------------------------------------------------ 1. bandit
def fig_bandit():
    f = RES / "bandit" / "bandit_results.json"
    if not f.exists():
        return
    b = json.loads(f.read_text())
    arms, means = b["arms"], b["arm_means"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    a0 = ax[0, 0]
    order = np.argsort(means)
    a0.barh([LABEL.get(arms[i], arms[i]) for i in order], [means[i] for i in order],
            color=[COL.get(arms[i], "#888") for i in order])
    a0.set_xlabel("mean mission delivery rate (bandit reward)")
    a0.set_title("The arms: fixed defence strategies (real CybORG missions)")
    pal = plt.cm.viridis(np.linspace(0.05, 0.9, len(b["curves"])))
    for (lab, c), col in zip(b["curves"].items(), pal):
        ax[0, 1].plot(smooth(c["pct_optimal"], 9), label=lab, color=col)
        ax[1, 0].plot(smooth(c["avg_reward"], 9), label=lab, color=col)
        ax[1, 1].plot(c["cum_regret"], label=lab, color=col)
    ax[0, 1].set(title="% of pulls choosing the best strategy", xlabel="pull (mission)", ylabel="% optimal")
    ax[1, 0].set(title="Average reward per pull", xlabel="pull (mission)", ylabel="delivery rate")
    ax[1, 1].set(title="Cumulative regret", xlabel="pull (mission)", ylabel="regret")
    ax[0, 1].legend(loc="lower right")
    fig.suptitle(f"k-armed bandit over defence strategies (k={len(arms)}, 2000 runs; best arm = {b['best_arm']})",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig02_bandit.png")


# ------------------------------------------------------------------ 2. learning curves
def load_logs():
    logs = {}
    for d in sorted((RES / "train").glob("*/seed*")):
        try:
            df = pd.read_csv(d / "log.csv")
        except Exception:
            continue
        logs.setdefault(d.parent.name, []).append(df)
    return logs


def baseline_means():
    f = RES / "eval" / "episodes.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    df = df[(df.scenario == "default") & df.policy.str.endswith("/-")]
    return df.groupby(df.policy.str.split("/").str[0])["return"].mean().to_dict()


def fig_learning_curves():
    logs = load_logs()
    if not logs:
        return
    groups = [("Tabular (macro-actions, 24-state abstraction)", ["dp", "mc", "sarsa", "qlearning"]),
              ("Deep RL (shared network, 18 agents)", ["dqn", "reinforce_macro", "reinforce_macro_lr1e4", "ppo_macro", "ppo", "ppo_macro_bc"])]
    base = baseline_means()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, (title, algos) in zip(axes, groups):
        for algo in algos:
            if algo not in logs:
                continue
            runs = logs[algo]
            n = min(len(r) for r in runs)
            Y = np.stack([smooth(r["ret_mean"].values[:n], 7) for r in runs])
            x = runs[0]["episodes"].values[:n]
            m = Y.mean(0)
            ax.plot(x, m, color=COL.get(algo), lw=2, label=f"{LABEL.get(algo, algo)} ({len(runs)} seed{'s' * (len(runs) > 1)})")
            if len(runs) > 1:
                ax.fill_between(x, Y.min(0), Y.max(0), color=COL.get(algo), alpha=0.18)
        for bname in ("sleep", "remove", "react_retake"):
            if bname in base:
                ax.axhline(base[bname], color=COL[bname], ls="--", lw=1)
                ax.text(ax.get_xlim()[1] if ax.lines else 0, base[bname], " " + LABEL[bname], va="center",
                        fontsize=7.5, color=COL[bname])
        ax.set(title=title, xlabel="training episodes (missions)", ylabel="episode return (team)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.suptitle("Learning curves (rolling mean of training batches; shaded = range over seeds; dashed = baselines)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig03_learning_curves.png")


def fig_ppo_diagnostics():
    logs = load_logs()
    keys = [k for k in ("ppo_macro_bc", "ppo_macro", "ppo", "reinforce_macro", "reinforce_macro_lr1e4") if k in logs]
    if not keys:
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.3))
    for k in keys:
        for i, r in enumerate(logs[k]):
            kw = dict(color=COL[k], alpha=0.9 if i == 0 else 0.45, label=LABEL[k] if i == 0 else None)
            ax[0].plot(r["episodes"], r["entropy"], **kw)
            ax[1].plot(r["episodes"], smooth(r["v_loss"], 5), **kw)
            if not k.startswith("reinforce"):
                ax[2].plot(r["episodes"], smooth(r["approx_kl"], 5), **kw)
                ax[3].plot(r["episodes"], smooth(r["clipfrac"], 5), **kw)
    for a, t in zip(ax, ["policy entropy (nats)", "critic loss (Huber)", "approx. KL per update", "clip fraction"]):
        a.set(title=t, xlabel="episodes")
    ax[0].legend()
    fig.tight_layout()
    save(fig, "fig10_pg_diagnostics.png")


def fig_ablation():
    logs = load_logs()
    pairs = [("ppo_macro_bc", "BC + PPO (full)"), ("ppo_macro_bc_nocredit", "no difference-reward credit"),
             ("ppo_macro_bc_local", "local critic (no CTDE)"), ("ppo_macro", "no BC warm start"),
             ("ppo", "no BC, raw 56 actions")]
    pairs = [(k, l) for k, l in pairs if k in logs]
    if len(pairs) < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, lab in pairs:
        runs = logs[k]
        n = min(len(r) for r in runs)
        Y = np.stack([smooth(r["ret_mean"].values[:n], 7) for r in runs])
        x = runs[0]["episodes"].values[:n]
        ax.plot(x, Y.mean(0), color=COL[k], lw=2, label=f"{lab} ({len(runs)} seed{'s' * (len(runs) > 1)})")
        if len(runs) > 1:
            ax.fill_between(x, Y.min(0), Y.max(0), color=COL[k], alpha=0.18)
    ax.set(title="Design ablations", xlabel="training episodes", ylabel="episode return")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    save(fig, "fig11_ablations.png")


# ------------------------------------------------------------------ 3. tabular Q-tables
def fig_qtables():
    from cyborg_rl.features import MACROS, N_TAB_STATES, tab_state_label
    algos = [a for a in ("dp", "mc", "sarsa", "qlearning") if (RES / "train" / a / "seed0" / "last.npy").exists()]
    if not algos:
        return
    fig, axes = plt.subplots(1, len(algos), figsize=(4.2 * len(algos), 7.2), sharey=True)
    axes = np.atleast_1d(axes)
    visits = None
    for ax, algo in zip(axes, algos):
        d = RES / "train" / algo / "seed0"
        Q = np.load(d / "last.npy")
        v = np.load(d / "visits.npy") if (d / "visits.npy").exists() else None
        Qn = Q - Q.max(1, keepdims=True)  # advantage-like: 0 = best action in that state
        im = ax.imshow(Qn, cmap="magma", aspect="auto", vmin=np.percentile(Qn, 5), vmax=0)
        for s in range(N_TAB_STATES):
            ax.text(int(Q[s].argmax()), s, "★", ha="center", va="center", color="#22d3ee", fontsize=9)
            if v is not None and v[s].sum() == 0:
                ax.text(2, s, "never visited", ha="center", va="center", color="#bbb", fontsize=7)
        ax.set_xticks(range(len(MACROS)), MACROS, rotation=35, ha="right")
        ax.set_title(LABEL[algo])
        ax.grid(False)
    axes[0].set_yticks(range(N_TAB_STATES), [tab_state_label(s) for s in range(N_TAB_STATES)], fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Q(s,a) − max_a Q(s,a)")
    fig.suptitle("Learned action values on the 24-state abstraction (★ = greedy action)", fontweight="bold")
    save(fig, "fig04_qtables.png")


# ------------------------------------------------------------------ 4. evaluation
def eval_df():
    f = RES / "eval" / "episodes.csv"
    return pd.read_csv(f) if f.exists() else None


def fig_eval():
    df = eval_df()
    if df is None:
        return
    d = df[df.scenario == "default"].copy()
    d["family"] = d.policy.map(family)
    fams = [f for f in ORDER if f in set(d.family)]
    stats = d.groupby("family").agg(ret=("return", "mean"), sd=("return", "std"), n=("return", "size"),
                                    deliv=("delivery_rate", "mean"), blue=("mean_blue", "mean"),
                                    lost=("lost", "mean")).reindex(fams)
    ci = 1.96 * stats.sd / np.sqrt(stats.n)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    y = np.arange(len(fams))
    ax[0].barh(y, stats.ret, xerr=ci, color=[COL.get(f, "#888") for f in fams], capsize=3)
    ax[0].set_yticks(y, [LABEL.get(f, f) for f in fams])
    ax[0].set(xlabel="mean episode return ± 95% CI (higher is better; 0 = perfect)",
              title=f"Held-out evaluation ({d.seed.nunique()} unseen missions; multi-seed = pooled)")
    for i, (r, l) in enumerate(zip(stats.ret, stats.lost)):
        ax[0].text(-80, i, f"{r:,.0f}" + (f"   lost {l:.0%}" if l > 0 else ""), va="center", ha="right",
                   fontsize=7.5, color="white", fontweight="bold")
    ax[1].barh(y, stats.deliv * 100, color=[COL.get(f, "#888") for f in fams])
    ax[1].set(xlabel="% green transfers delivered", title="Mission data delivered")
    ax[1].set_yticks(y, [])
    ax[2].barh(y, stats.blue, color=[COL.get(f, "#888") for f in fams])
    ax[2].set(xlabel="mean defenders in place (of 18)", title="Swarm kept under blue control")
    ax[2].set_yticks(y, [])
    fig.tight_layout()
    save(fig, "fig06_evaluation.png")
    stats.assign(ci95=ci).to_csv(RES / "eval" / "summary_default.csv")


def fig_robustness():
    df = eval_df()
    if df is None or df.scenario.nunique() < 2:
        return
    df["family"] = df.policy.map(family)
    piv = df.groupby(["family", "scenario"])["delivery_rate"].mean().unstack()
    fams = [f for f in ORDER if f in piv.index]
    cols = [c for c in ["default", "attack_low", "attack_x2", "initial_infection", "short_range"] if c in piv]
    piv = piv.loc[fams, cols] * 100
    piv = piv.dropna(subset=[c for c in cols if c != "default"], how="all")  # only policies tested for robustness
    fams = list(piv.index)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(fams) + 1.5))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols])
    ax.set_yticks(range(len(fams)), [LABEL.get(f, f) for f in fams])
    for i in range(len(fams)):
        for j in range(len(cols)):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v < 60 else "black", fontsize=8)
    ax.grid(False)
    fig.colorbar(im, label="% mission data delivered")
    ax.set_title("Robustness: unseen scenario variations (policies trained on 'default' only)")
    save(fig, "fig07_robustness.png")
    piv.to_csv(RES / "eval" / "summary_robustness.csv")


# ------------------------------------------------------------------ 5. episode timelines from traces
def fig_timelines():
    tr = sorted((RES / "traces").glob("*__default__10000000.json"))
    if not tr:
        return
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for f in tr:
        d = json.loads(f.read_text())
        fam = family(d["policy"])
        if fam not in COL:
            continue
        blue = [sum(x["blue"] for x in fr["drones"].values()) for fr in d["frames"]]
        red = [sum(x["red"] == "root" for x in fr["drones"].values()) for fr in d["frames"]]
        lab = f"{LABEL.get(fam, fam)} (return {d['metrics']['return']:,.0f})"
        ax[0].plot(blue, color=COL[fam], lw=2, label=lab)
        ax[1].plot(red, color=COL[fam], lw=2, label=lab)
    ax[0].set(title="Drones with a blue defender", xlabel="step", ylabel="count (of 18)", ylim=(0, 18.5))
    ax[1].set(title="Drones seized by red (root)", xlabel="step", ylabel="count (of 18)", ylim=(0, 18.5))
    ax[0].legend(loc="lower left")
    fig.suptitle("One unseen mission (seed 10000000), same attacker, different defenders", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig09_timelines.png")


# ------------------------------------------------------------------ 6. learned behaviour
def fig_behaviour():
    f = RES / "analysis" / "behaviour.json"
    if not f.exists():
        return
    b = json.loads(f.read_text())
    pols = list(b)
    ncol = 3
    nrow = int(np.ceil((len(pols) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6 * nrow))
    axes = axes.ravel()
    for extra in axes[len(pols) + 1:]:
        extra.axis("off")
    types = ["RetakeControl", "RemoveOtherSessions", "BlockTraffic", "AllowTraffic", "Sleep"]
    for ax, p in zip(axes, pols):
        ctx = list(b[p]["conditional"])
        M = np.array([[b[p]["conditional"][c].get(t, 0) for t in types] for c in ctx]) * 100
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(len(ctx)):
            for j in range(len(types)):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center",
                        color="white" if M[i, j] > 55 else "black", fontsize=8)
        ax.set_xticks(range(len(types)), ["Retake", "Remove", "Block", "Allow", "Sleep"])
        ax.set_yticks(range(len(ctx)), [f"{c}\n(n={b[p]['n'][c]:,})" for c in ctx], fontsize=8)
        ax.set_title(f"{LABEL.get(family(p), p)}\nP(action | situation), %")
        ax.grid(False)
    ax = axes[len(pols)]
    names = [LABEL.get(family(p), p) for p in pols]
    acc = [b[p]["retake_target_is_flagged"] * 100 for p in pols]
    chance = [b[p]["retake_target_chance"] * 100 for p in pols]
    x = np.arange(len(pols))
    ax.bar(x - 0.2, acc, 0.4, color=[COL.get(family(p), "#888") for p in pols], label="observed")
    ax.bar(x + 0.2, chance, 0.4, color="#ddd", label="if target were random")
    ax.set_xticks(x, [n.replace(" (", "\n(").replace(" only", "\nonly") for n in names], fontsize=7.5, rotation=25, ha="right")
    ax.set(ylabel="%", title="RetakeControl aimed at a drone\nthat is sending malicious traffic")
    ax.legend()
    fig.suptitle("Evidence of state-dependent behaviour (unseen missions)", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig08_behaviour.png")


if __name__ == "__main__":
    for fn in (fig_bandit, fig_learning_curves, fig_ppo_diagnostics, fig_ablation, fig_qtables, fig_eval,
               fig_robustness, fig_timelines, fig_behaviour):
        try:
            fn()
        except Exception as e:  # keep going: figures are independent
            print(f"[skip] {fn.__name__}: {type(e).__name__}: {e}")
