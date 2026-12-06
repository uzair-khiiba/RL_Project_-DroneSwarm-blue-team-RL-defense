"""Split-screen film: the same recorded mission under two defenders, with a title and a results card.

    python scripts/make_film.py                      # no defence vs. learned BC+PPO (default)
    python scripts/make_film.py --left react_retake --left-label "HAND-WRITTEN RULE" --out media/film_rule_vs_rl.mp4

Renders each side with Blender (scripts/blender/film_side.py; cached in media/film/), draws the cards
with Pillow and joins everything with ffmpeg. Every frame shows recorded CybORG ground truth.
"""
import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
TR = ROOT / "results" / "traces"
CACHE = ROOT / "media" / "film"
FONT_B = "/usr/share/fonts/truetype/lato/Lato-Black.ttf"
FONT_T = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"
FONT_L = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
W, H, FPS = 1920, 960, 30
BG, INK, MUTED = (4, 7, 15), (235, 240, 250), (140, 155, 180)
BLUE, RED, GREEN = (90, 170, 255), (255, 80, 70), (60, 230, 120)


def sh(cmd):
    print("$", " ".join(map(str, cmd))[:160], flush=True)
    subprocess.run(cmd, check=True)


def render_side(policy, label, accent, seed, force):
    trace = TR / f"{policy.replace('/', '-')}__default__{seed}.json"
    out = CACHE / f"{policy.replace('/', '-')}__{seed}.mp4"
    if force or not out.exists():
        sh(["blender", "-b", "-P", ROOT / "scripts/blender/film_side.py", "--", "--trace", trace, "--out", out,
            "--label", label, "--accent", accent, "--res", "960", "960"])
    return out, json.loads(trace.read_text())["metrics"]


def font(path, size):
    return ImageFont.truetype(path, size)


def card(path, lines):
    """lines: (text, font_path, size, colour, gap_after)."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    total = sum(font(f, s).getbbox(t)[3] + g for t, f, s, c, g in lines)
    y = (H - total) // 2
    for t, f, s, c, g in lines:
        fo = font(f, s)
        x0, y0, x1, y1 = d.textbbox((0, 0), t, font=fo)
        d.text(((W - (x1 - x0)) // 2, y), t, font=fo, fill=c)
        y += y1 + g
    im.save(path)
    return path


def still_clip(png, seconds, out):
    sh(["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-t", str(seconds), "-i", png,
        "-vf", f"fps={FPS},format=yuv420p,fade=t=in:st=0:d=0.6,fade=t=out:st={seconds - 0.6}:d=0.6",
        "-c:v", "libx264", "-crf", "18", out])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--left", default="sleep")
    p.add_argument("--left-label", default="NO DEFENCE")
    p.add_argument("--right", default="ppo_macro_bc/seed1")
    p.add_argument("--right-label", default="RL DEFENDERS")
    p.add_argument("--seed", type=int, default=10_000_000)
    p.add_argument("--out", default=str(ROOT / "media" / "film_no_defence_vs_rl.mp4"))
    p.add_argument("--force", action="store_true", help="re-render the Blender sides")
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    left, ml = render_side(a.left, a.left_label, "grey" if a.left == "sleep" else "red", a.seed, a.force)
    right, mr = render_side(a.right, a.right_label, "blue", a.seed, a.force)

    tag = Path(a.out).stem
    title = card(CACHE / f"{tag}_title.png", [
        ("Same swarm. Same attack.", FONT_B, 84, INK, 18),
        ("Different defenders.", FONT_B, 84, BLUE, 46),
        ("18 drones relay mission data while a worm hijacks them one by one.", FONT_T, 34, MUTED, 14),
        (f"One recorded CybORG mission (seed {a.seed:,}), replayed under two defence policies.", FONT_T, 34,
         MUTED, 0)])

    def verdict(m):
        d = f"{m['delivery_rate']:.0%} of mission data delivered"
        return f"swarm lost at step {m['steps']}  ·  {d}" if m["lost"] else d

    end = card(CACHE / f"{tag}_end.png", [
        ("On this mission", FONT_T, 34, MUTED, 22),
        (f"{a.left_label.title()}:  {verdict(ml)}", FONT_B, 52, RED, 16),
        (f"{a.right_label.replace('RL', 'RL').title().replace('Rl ', 'RL ')}:  {verdict(mr)}", FONT_B, 52, BLUE, 60),
        ("Across 30 unseen missions (mission data delivered)", FONT_T, 34, MUTED, 22),
        ("RL defenders 67%   ·   best hand-written rule 63%   ·   no defence 8%", FONT_B, 46, INK, 60),
        ("Behaviour cloning + PPO, 18 agents sharing one policy  ·  CybORG CAGE Challenge 3", FONT_L, 28, MUTED, 10),
        ("CSE 482 Reinforcement Learning, IBA Karachi  ·  Uzair Ahmed Khuhro & Rashid Hussain", FONT_L, 28,
         MUTED, 0)])

    t_clip = still_clip(title, 4.0, CACHE / f"{tag}_title.mp4")
    e_clip = still_clip(end, 7.0, CACHE / f"{tag}_end.mp4")

    # main: side by side, the shorter side (e.g. a lost mission) holds its last frame
    main_clip = CACHE / f"{tag}_main.mp4"
    sh(["ffmpeg", "-loglevel", "error", "-y", "-i", left, "-i", right, "-filter_complex",
        "[0:v]tpad=stop_mode=clone:stop_duration=30[l];[1:v]tpad=stop_mode=clone:stop_duration=30[r];"
        "[l][r]hstack=inputs=2,drawbox=x=958:y=0:w=4:h=ih:color=0x0b1220@1:t=fill,"
        f"fps={FPS},format=yuv420p,fade=t=in:st=0:d=0.5[v]",
        "-map", "[v]", "-shortest", "-t", str(max(ml["steps"], mr["steps"]) * 2 / FPS + 2.5),
        "-c:v", "libx264", "-crf", "18", main_clip])

    lst = CACHE / f"{tag}_list.txt"
    lst.write_text("".join(f"file '{c}'\n" for c in (t_clip, main_clip, e_clip)))
    sh(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out])
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
