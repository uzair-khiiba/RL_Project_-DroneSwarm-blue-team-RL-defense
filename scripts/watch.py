"""Watch a defender policy play a DroneSwarm episode.

Examples:
    python scripts/watch.py --policy react_retake --seed 0    # live window
    python scripts/watch.py --policy ppo/seed0 --seed 0       # trained PPO agent
    python scripts/watch.py --policy sleep --gif media/sleep.gif   # save a GIF (no window)

Controls (live): space pause/resume, right arrow single-step, +/- speed, q quit.
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from cyborg_rl.registry import available, get_policy  # noqa: E402
from cyborg_rl.env_utils import make_env, snapshot  # noqa: E402
from cyborg_rl.features import MAX_STEPS  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="react_retake", help="baseline name or trained run, e.g. ppo/seed0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=float, default=10)
    p.add_argument("--gif", help="save a GIF instead of opening a window")
    p.add_argument("--gif-every", type=int, default=2, help="keep every k-th frame in the GIF")
    p.add_argument("--trace", help="also save the episode trace as JSON")
    args = p.parse_args()

    headless = bool(args.gif)
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    from cyborg_rl.render import Renderer

    if args.policy not in available():
        sys.exit(f"unknown policy {args.policy!r}. Available: {', '.join(available())}")
    cyborg, env = make_env(seed=args.seed)
    policy = get_policy(args.policy)
    policy.reset(args.seed)
    obs = env.reset()
    r = Renderer(title="CybORG DroneSwarm", headless=headless)
    clock = pygame.time.Clock()

    snap = snapshot(cyborg, 0, {}, 0.0, False)
    trace, frames = [snap], []
    ret, step, paused, fps, done = 0.0, 0, False, args.fps, False

    def capture():
        if headless and step % args.gif_every == 0 or (headless and done):
            from PIL import Image
            data, size = r.frame_bytes()
            frames.append(Image.frombytes("RGB", size, data).resize((size[0] * 2 // 3, size[1] * 2 // 3)))

    r.draw(snap, args.policy, ret)
    capture()
    while True:
        advance = not paused and not done
        if not headless:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_q, pygame.K_ESCAPE)):
                    pygame.quit()
                    return finish(args, trace, frames, ret, step)
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_SPACE:
                        paused = not paused
                    elif ev.key == pygame.K_RIGHT and not done:
                        advance = True
                    elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        fps = min(fps * 1.5, 120)
                    elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        fps = max(fps / 1.5, 1)
        if advance:
            agents = [a for a in env.agents if a in obs]
            act_idx, _ = policy.act({a: obs[a] for a in agents}, step)
            act_lbl = {a: env.get_action_space(a)[i] for a, i in act_idx.items()}
            obs, rew, dones, _ = env.step(act_idx)
            step += 1
            rstep = float(np.mean(list(rew.values()))) if rew else 0.0
            ret += rstep
            done = (not env.agents) or step >= MAX_STEPS or (dones and all(dones.values()))
            snap = snapshot(cyborg, step, act_lbl, rstep, done)
            trace.append(snap)
            r.draw(snap, args.policy, ret, paused)
            capture()
            if headless and done:
                return finish(args, trace, frames, ret, step)
        elif not headless:
            r.draw(snap, args.policy, ret, paused)
            r.history.pop()  # redraw only, don't extend the sparkline
        if not headless:
            clock.tick(fps)


def finish(args, trace, frames, ret, step):
    print(f"policy={args.policy} seed={args.seed} steps={step} return={ret:.0f}")
    if args.trace:
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        Path(args.trace).write_text(json.dumps(trace))
        print(f"trace saved to {args.trace}")
    if args.gif and frames:
        Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        frames += [frames[-1]] * 15  # hold the final frame
        frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
        print(f"GIF saved to {args.gif} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
