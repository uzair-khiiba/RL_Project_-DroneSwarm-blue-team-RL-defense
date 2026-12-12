"""Policy-gradient learners with a shared policy for all blue agents.

REINFORCE (Williams, 1992) with a learned state-value baseline:
    grad J = E[ grad log pi(a_t|o_t) * (G_t - V(o_t)) ]
    G_t is the Monte Carlo discounted return of the shared team reward from step t to episode end.

PPO (Schulman et al., 2017), an actor-critic method:
    advantages from Generalised Advantage Estimation (GAE, lambda=0.95),
    clipped surrogate objective  min(r A, clip(r, 1-eps, 1+eps) A),  r = pi_new / pi_old,
    several epochs of minibatch SGD per batch of on-policy data.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as Fnn

from .. import features as F
from ..rollout import run_many
from .common import RunLogger, set_seed, summarise
from .nn import ActorCritic, NNPolicy, agent_segments, shaped_reward

DEFAULTS = dict(
    iters=120, episodes_per_iter=4, gamma=0.99, lam=0.95, lr=1e-3, clip=0.2, epochs=6,
    minibatch=2048, ent_coef=0.003, vf_coef=0.5, max_grad_norm=0.5, hidden=(256, 256),
    macro=False, central=True, factored=True, shaping=0.0, credit=(2.0, 1.0), scenario=None,
    bc_teacher=None, bc_episodes=24, bc_epochs=8,
)


def _batch_from_episodes(results, net, cfg, algo):
    X, G, A, LOGP, ADV, RET = [], [], [], [], [], []
    gamma, lam = cfg["gamma"], cfg["lam"]
    for _, trans in results:
        for _agent, seg in agent_segments(trans):
            x = np.stack([s["info"]["x"] for s in seg])
            g = np.stack([s["g"] for s in seg])
            a = np.array([s["info"]["a"] for s in seg])
            logp = np.array([s["info"]["logp"] for s in seg])
            with torch.no_grad():
                v = net.value(torch.as_tensor(x), torch.as_tensor(g)).numpy()
            r = np.array([shaped_reward(s, gamma, cfg["shaping"], cfg["credit"]) for s in seg])
            terminal = seg[-1]["done"]
            # bootstrap value after the segment: 0 at episode end, else V(last obs) (eviction = truncation)
            v_next_end = 0.0 if terminal else v[-1]
            if algo == "reinforce":
                Gt, ret = v_next_end, np.zeros(len(seg))
                for k in reversed(range(len(seg))):
                    Gt = r[k] + gamma * Gt
                    ret[k] = Gt
                adv = ret - v
            else:  # GAE
                adv = np.zeros(len(seg))
                gae = 0.0
                for k in reversed(range(len(seg))):
                    v_next = v[k + 1] if k + 1 < len(seg) else v_next_end
                    delta = r[k] + gamma * v_next - v[k]
                    gae = delta + gamma * lam * gae
                    adv[k] = gae
                ret = adv + v
            X.append(x); G.append(g); A.append(a); LOGP.append(logp); ADV.append(adv); RET.append(ret)
    cat = lambda z: torch.as_tensor(np.concatenate(z), dtype=torch.float32)
    return cat(X), cat(G), torch.as_tensor(np.concatenate(A)), cat(LOGP), cat(ADV), cat(RET)


def update(net, opt, batch, cfg, algo):
    X, G, A, LOGP, ADV, RET = batch
    ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    n = len(X)
    epochs = cfg["epochs"] if algo == "ppo" else 1
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0, "approx_kl": 0.0}
    k = 0
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, cfg["minibatch"]):
            idx = perm[i:i + cfg["minibatch"]]
            d = net.dist(X[idx])
            logp = d.log_prob(A[idx])
            ent = d.entropy().mean()
            if algo == "ppo":
                ratio = torch.exp(logp - LOGP[idx])
                s1 = ratio * ADV[idx]
                s2 = torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ADV[idx]
                pi_loss = -torch.min(s1, s2).mean()
                stats["clipfrac"] += float(((ratio - 1).abs() > cfg["clip"]).float().mean())
                stats["approx_kl"] += float((LOGP[idx] - logp).mean())
            else:
                pi_loss = -(logp * ADV[idx]).mean()
            v_loss = Fnn.smooth_l1_loss(net.value(X[idx], G[idx]), RET[idx])
            loss = pi_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["max_grad_norm"])
            opt.step()
            stats["pi_loss"] += float(pi_loss); stats["v_loss"] += float(v_loss); stats["entropy"] += float(ent)
            k += 1
    return {key: val / max(k, 1) for key, val in stats.items()}


def train(algo: str, seed: int, **overrides):
    assert algo in ("ppo", "reinforce")
    cfg = {**DEFAULTS, **overrides}
    name = algo + ("_macro" if cfg["macro"] else "") + cfg.pop("suffix", "")
    set_seed(seed)
    n_act = F.N_MACROS if cfg["macro"] else F.N_RAW_ACTIONS
    net = ActorCritic(n_act, cfg["hidden"], central=cfg["central"], factored=cfg["factored"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    log = RunLogger(name, seed, {"algo": algo, "seed": seed, **cfg})
    if cfg["bc_teacher"]:
        behaviour_clone(net, cfg, seed, log.dir)
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    best = -1e18
    ep_seed = seed * 100_000  # training seeds never overlap the evaluation seeds (>= 10_000_000)
    for it in range(cfg["iters"]):
        policy = NNPolicy(net, "pg", name, mode="sample", macro=cfg["macro"])
        seeds = list(range(ep_seed, ep_seed + cfg["episodes_per_iter"]))
        ep_seed += cfg["episodes_per_iter"]
        results = run_many(policy, seeds, cfg["scenario"], collect=True)
        batch = _batch_from_episodes(results, net, cfg, algo)
        stats = update(net, opt, batch, cfg, algo)
        s = summarise(results)
        log.log({"iter": it, "episodes": (it + 1) * cfg["episodes_per_iter"], "samples": len(batch[0]), **s, **stats})
        torch.save(net.state_dict(), log.dir / "last.pt")
        if s["ret_mean"] > best:
            best = s["ret_mean"]
            torch.save(net.state_dict(), log.dir / "best.pt")
    return log.dir


def behaviour_clone(net, cfg, seed, out_dir):
    """Warm start: supervised imitation of a rule-based teacher, then PPO improves on it.

    Actor: cross-entropy between pi(.|o) and the teacher's choice (its macro-action, or its raw action).
    Critic: regression onto the teacher's discounted returns (same learning reward as PPO), so the
    first PPO advantages are meaningful. Teacher missions use their own seeds, disjoint from evaluation.
    """
    import json
    from ..policies import make_baseline
    teacher = make_baseline(cfg["bc_teacher"])
    seeds = list(range(seed * 100_000 + 90_000, seed * 100_000 + 90_000 + cfg["bc_episodes"]))
    results = run_many(teacher, seeds, cfg["scenario"], collect=True)
    X, G, Y, R = [], [], [], []
    for _, trans in results:
        last = {}
        for agent, seg in agent_segments(trans):  # segments of one agent come in time order
            r = [shaped_reward(st, cfg["gamma"], cfg["shaping"], cfg["credit"]) for st in seg]
            Gt, ret = 0.0, np.zeros(len(seg), np.float32)
            for k in reversed(range(len(seg))):
                Gt = r[k] + cfg["gamma"] * Gt
                ret[k] = Gt
            for k, st in enumerate(seg):
                X.append(F.nn_features(st["obs"], agent, st["t"], last.get(agent)))
                G.append(st["g"])
                Y.append(st["info"]["m"] if cfg["macro"] else st["act"])
                R.append(ret[k])
                last[agent] = st["act"]
    X = torch.as_tensor(np.array(X)); G = torch.as_tensor(np.array(G)); Y = torch.as_tensor(np.array(Y))
    R = torch.as_tensor(np.array(R, np.float32))
    with torch.no_grad():  # start the critic at the mean return (targets are around -60, init is 0)
        net.critic[-1].bias.fill_(float(R.mean()))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    n, stats = len(X), []
    for ep in range(cfg["bc_epochs"]):
        perm = torch.randperm(n)
        tot_ce = tot_v = acc = 0.0
        for i in range(0, n, 2048):
            idx = perm[i:i + 2048]
            logits = net.logits(X[idx])
            ce = Fnn.cross_entropy(logits, Y[idx])
            v = Fnn.smooth_l1_loss(net.value(X[idx], G[idx]), R[idx])
            opt.zero_grad(); (ce + 0.5 * v).backward(); opt.step()
            tot_ce += float(ce) * len(idx); tot_v += float(v) * len(idx)
            acc += float((logits.argmax(-1) == Y[idx]).float().sum())
        stats.append({"epoch": ep, "cross_entropy": tot_ce / n, "value_loss": tot_v / n, "accuracy": acc / n})
        print(f"[bc] epoch {ep} ce={tot_ce / n:.4f} acc={acc / n:.3f} v_loss={tot_v / n:.3f}", flush=True)
    teacher_ret = float(np.mean([m["return"] for m, _ in results]))
    (out_dir / "bc.json").write_text(json.dumps({"teacher": cfg["bc_teacher"], "episodes": cfg["bc_episodes"],
                                                 "samples": n, "teacher_return": teacher_ret, "epochs": stats}, indent=1))
    torch.save(net.state_dict(), out_dir / "bc.pt")


def load_policy(path, macro=False, mode="sample", name="ppo", hidden=(256, 256), central=True, factored=False):
    net = ActorCritic(F.N_MACROS if macro else F.N_RAW_ACTIONS, hidden, central=central, factored=factored)
    net.load_state_dict(torch.load(path))
    net.eval()
    return NNPolicy(net, "pg", name, mode=mode, macro=macro)
