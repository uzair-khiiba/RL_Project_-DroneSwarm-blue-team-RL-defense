"""Write LaTeX tables and number macros for the report from results/eval.

    python scripts/make_tables.py
Output: report/table_eval.tex, report/table_robust.tex, report/numbers_auto.tex
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "results" / "eval" / "episodes.csv"
OUT = ROOT / "report"
LABEL = {
    "sleep": "Sleep (no defence)", "random": "Random (raw)", "remove": "Always Remove", "react_block": "React+Block",
    "patrol": "Patrol", "react_retake": "React+Retake (best rule)", "dp": "Value iteration (DP)",
    "mc": "MC control", "sarsa": "SARSA", "qlearning": "Q-learning", "dqn": "Double DQN",
    "reinforce_macro": "REINFORCE (lr $10^{-3}$)", "reinforce_macro_lr1e4": "REINFORCE (lr $10^{-4}$)",
    "ppo": "PPO scratch (raw)", "ppo_macro": "PPO scratch (macro)", "bc": "Behaviour cloning",
    "ppo_macro_bc_nocredit": "BC+PPO, no credit", "ppo_macro_bc_local": "BC+PPO, local critic",
    "ppo_macro_bc": "\\textbf{BC+PPO (ours)}",
}
ORDER = list(LABEL)


def fam(p):
    return p.split("/")[0]


def paired_tests(d, ref="react_retake/-", n_perm=200_000, seed=0):
    """Each policy vs the best rule on the SAME evaluation missions (paired by mission seed).

    Difference per mission = policy return - rule return. For multi-seed families the per-mission
    difference is averaged over training seeds first. p-value: two-sided sign-flip permutation test.
    """
    rng = np.random.default_rng(seed)
    base = d[d.policy == ref].set_index("seed")["return"]
    rows = []
    for f, g in d[d.policy != ref].groupby("family"):
        diff = (g.pivot_table(index="seed", columns="policy", values="return").mean(axis=1) - base).dropna()
        x = diff.values
        obs = abs(x.mean())
        flips = rng.choice([-1.0, 1.0], size=(n_perm, len(x)))
        p = (np.sum(np.abs((flips * x).mean(axis=1)) >= obs) + 1) / (n_perm + 1)
        per_seed = g.groupby("policy")["return"].mean()
        rows.append({"family": f, "n_missions": len(x), "mean_diff": x.mean(),
                     "ci95": 1.96 * x.std(ddof=1) / np.sqrt(len(x)), "p_value": p,
                     "missions_better": int((x > 0).sum()),
                     "seed_means": "/".join(f"{v:.0f}" for v in per_seed.values)})
    return pd.DataFrame(rows)


def finetune_gain(d, n_perm=200_000, seed=0):
    """BC+PPO seed k vs its own BC initialisation (bc/seed k), paired by mission: what RL adds."""
    xs = []
    for k in range(10):
        a = d[d.policy == f"ppo_macro_bc/seed{k}"].set_index("seed")["return"]
        b = d[d.policy == f"bc/seed{k}"].set_index("seed")["return"]
        if len(a) and len(b):
            xs.append((a - b).dropna().values)
    if not xs:
        return None
    x = np.concatenate(xs)
    flips = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, len(x)))
    p = (np.sum(np.abs((flips * x).mean(axis=1)) >= abs(x.mean())) + 1) / (n_perm + 1)
    return {"ftGain": f"{x.mean():+,.0f}", "ftCI": f"{1.96 * x.std(ddof=1) / np.sqrt(len(x)):,.0f}",
            "ftP": f"={p:.3f}" if p >= 0.001 else "<0.001", "ftBetter": str(int((x > 0).sum())),
            "ftN": str(len(x)), "ftSeeds": "/".join(f"{v.mean():+,.0f}" for v in xs)}


def robust_paired(df, fam_name="ppo_macro_bc", ref="react_retake/-", n_perm=200_000):
    """Main agent vs the rule in each unseen scenario, paired by mission (seed-averaged)."""
    out = {}
    for sc in ["attack_low", "attack_x2", "initial_infection", "short_range"]:
        s = df[df.scenario == sc]
        base = s[s.policy == ref].set_index("seed")["return"]
        g = s[s.family == fam_name]
        if base.empty or g.empty:
            continue
        x = (g.pivot_table(index="seed", columns="policy", values="return").mean(axis=1) - base).dropna().values
        flips = np.random.default_rng(0).choice([-1.0, 1.0], size=(n_perm, len(x)))
        p = (np.sum(np.abs((flips * x).mean(axis=1)) >= abs(x.mean())) + 1) / (n_perm + 1)
        key = "".join(w.capitalize() for w in sc.split("_"))
        key = "".join("ABCDEFGHIJ"[int(c)] if c.isdigit() else c for c in key)
        out[f"rdiff{key}"] = f"{x.mean():+,.0f}"
        out[f"rci{key}"] = f"{1.96 * x.std(ddof=1) / np.sqrt(len(x)):,.0f}"
        out[f"rp{key}"] = f"={p:.3f}" if p >= 0.001 else "<0.001"
        out[f"rbetter{key}"] = str(int((x > 0).sum()))
        out[f"rn{key}"] = str(len(x))
        for f in ("react_retake", "ppo_macro_bc", "bc", "dp", "mc"):
            v = s[s.family == f]["return"].mean()
            fk = "".join(w.capitalize() for w in f.split("_"))
            out[f"rret{fk}{key}"] = f"{v:,.0f}"
    return out


def main():
    df = pd.read_csv(EV)
    df["family"] = df.policy.map(fam)
    d = df[df.scenario == "default"]
    g = d.groupby("family")
    t = pd.DataFrame({
        "ret": g["return"].mean(), "sd": g["return"].std(), "n": g.size(),
        "deliv": g["delivery_rate"].mean() * 100, "blue": g["mean_blue"].mean(),
        "red": g["mean_red_root"].mean(), "lost": g["lost"].mean() * 100,
        "seeds": g["policy"].nunique(),
    })
    t["ci"] = 1.96 * t.sd / np.sqrt(t.n)
    t = t.reindex([f for f in ORDER if f in t.index])
    best = t.ret.idxmax()
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Policy & Return $\pm$ 95\% CI & Deliv.\,\% & Def. & Seized & Lost\,\% \\", r"\midrule"]
    learned_start = "dp"
    for f, r in t.iterrows():
        if f == learned_start:
            lines.append(r"\midrule")
        name = LABEL.get(f, f) + (f" ({int(r.seeds)} seeds)" if r.seeds > 1 else "")
        ret = f"{r.ret:,.0f} $\\pm$ {r.ci:,.0f}"
        if f == best:
            ret = r"\textbf{" + ret + "}"
        lines.append(f"{name} & {ret} & {r.deliv:.1f} & {r.blue:.1f} & {r.red:.1f} & {r.lost:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_eval.tex").write_text("\n".join(lines).replace(",", "{,}").replace("\\{,}", "\\,"))
    paired = paired_tests(d)
    paired.to_csv(ROOT / "results" / "eval" / "paired_vs_rule.csv", index=False)
    print(paired.round(3).to_string())

    if df.scenario.nunique() > 1:
        piv = df.groupby(["family", "scenario"])["delivery_rate"].mean().unstack() * 100
        cols = [c for c in ["default", "attack_low", "attack_x2", "initial_infection", "short_range"] if c in piv]
        piv = piv.reindex([f for f in ORDER if f in piv.index])[cols]
        piv = piv.dropna(subset=[c for c in cols if c != "default"], how="all")  # only policies tested for robustness
        head = " & ".join(["Policy", "Default", "Low atk", r"Atk$\times$2", "Infected", "Short range"][:len(cols) + 1])
        rows = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule", head + r" \\", r"\midrule"]
        for f, r in piv.iterrows():
            if f == learned_start:
                rows.append(r"\midrule")
            vals = []
            for c in cols:
                v = r[c]
                s = "--" if pd.isna(v) else f"{v:.1f}"
                if not pd.isna(v) and v == piv[c].max():
                    s = r"\textbf{" + s + "}"
                vals.append(s)
            rows.append(LABEL.get(f, f) + " & " + " & ".join(vals) + r" \\")
        rows += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "table_robust.tex").write_text("\n".join(rows))

    n_eval = int(d.seed.nunique())  # distinct mission seeds; NOT t.n, which pools training seeds (3 x 30 = 90)
    macros = {
        "numEvalMissions": str(n_eval),
        "bestPolicy": LABEL.get(best, best),
        "bestReturn": f"{t.loc[best, 'ret']:,.0f}",
    }
    macros.update(finetune_gain(d) or {})
    macros.update(robust_paired(df))
    for _, r in paired.iterrows():
        key = "".join(w.capitalize() for w in r.family.replace("_", " ").split())
        key = "".join("ABCDEFGHIJ"[int(c)] if c.isdigit() else c for c in key)
        macros[f"pdiff{key}"] = f"{r.mean_diff:+,.0f}"
        macros[f"pci{key}"] = f"{r.ci95:,.0f}"
        macros[f"pp{key}"] = (f"={r.p_value:.3f}" if r.p_value >= 0.001 else "<0.001")
        macros[f"pbetter{key}"] = f"{r.missions_better}"
        macros[f"seeds{key}"] = r.seed_means.replace("-", "$-$")
    for f, r in t.iterrows():
        key = "".join(w.capitalize() for w in f.replace("_", " ").split())
        key = "".join("ABCDEFGHIJ"[int(c)] if c.isdigit() else c for c in key)  # LaTeX names cannot hold digits
        macros[f"ret{key}"] = f"{r.ret:,.0f}"
        macros[f"deliv{key}"] = f"{r.deliv:.1f}"
        macros[f"blue{key}"] = f"{r.blue:.1f}"
        macros[f"ci{key}"] = f"{r.ci:,.0f}"
    (OUT / "numbers_auto.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v.replace(',', '{,}')}}}" for k, v in macros.items()) + "\n")
    print(t.round(1).to_string())


if __name__ == "__main__":
    main()
