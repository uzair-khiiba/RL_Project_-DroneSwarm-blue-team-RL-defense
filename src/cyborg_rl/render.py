"""Pygame renderer for DroneSwarm snapshots (see env_utils.snapshot)."""
from __future__ import annotations

import math

import pygame

W, H = 1180, 760
MAP = 720           # square map area in pixels
PAD = 20
WORLD = 100.0       # drone coordinates live roughly in [0, 100]

BG = (16, 20, 28)
PANEL = (24, 30, 41)
GRID = (32, 40, 54)
TEXT = (220, 226, 235)
MUTED = (130, 140, 158)
LINK = (70, 90, 120)
BLUE = (66, 153, 255)
RED = (235, 72, 72)
ORANGE = (245, 166, 35)
GREY = (110, 115, 125)
GREEN = (80, 200, 120)
BLOCK = (200, 120, 255)

ACTION_COLOURS = {
    "RetakeControl": GREEN,
    "RemoveOtherSessions": BLUE,
    "BlockTraffic": BLOCK,
    "AllowTraffic": (120, 200, 200),
    "Sleep": MUTED,
}


class Renderer:
    def __init__(self, title: str = "DroneSwarm", headless: bool = False):
        pygame.init()
        flags = pygame.HIDDEN if headless else 0
        self.screen = pygame.display.set_mode((W, H), flags)
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("dejavusans,arial", 15)
        self.small = pygame.font.SysFont("dejavusans,arial", 12)
        self.big = pygame.font.SysFont("dejavusans,arial", 22, bold=True)
        self.title = title
        self.history: list[float] = []

    def to_px(self, pos):
        x = PAD + max(0.0, min(WORLD, pos[0])) / WORLD * MAP
        y = PAD + max(0.0, min(WORLD, pos[1])) / WORLD * MAP
        return int(x), int(y)

    def _text(self, s, xy, font=None, colour=TEXT):
        self.screen.blit((font or self.font).render(s, True, colour), xy)

    def draw(self, snap: dict, policy_name: str = "", episode_return: float = 0.0, paused=False):
        self.history.append(snap["reward"])
        sc = self.screen
        sc.fill(BG)
        pygame.draw.rect(sc, PANEL, (PAD, PAD, MAP, MAP), border_radius=6)
        for k in range(1, 10):
            g = PAD + k * MAP // 10
            pygame.draw.line(sc, GRID, (g, PAD), (g, PAD + MAP))
            pygame.draw.line(sc, GRID, (PAD, g), (PAD + MAP, g))

        drones = snap["drones"]
        # data links
        for a, b in snap["links"]:
            pygame.draw.line(sc, LINK, self.to_px(drones[a]["pos"]), self.to_px(drones[b]["pos"]), 1)
        # blocked traffic (dashed purple)
        for h, d in drones.items():
            for tgt in d["blocked"]:
                if tgt in drones:
                    self._dashed(self.to_px(d["pos"]), self.to_px(drones[tgt]["pos"]), BLOCK)
        # targeted actions this step (arrows)
        for agent, act in snap["actions"].items():
            parts = act.split()
            if len(parts) == 2 and parts[0] in ("RetakeControl", "BlockTraffic", "AllowTraffic"):
                src = drones.get(f"drone_{agent.split('_')[-1]}")
                dst = drones.get(parts[1])
                if src and dst and src is not dst:
                    self._arrow(self.to_px(src["pos"]), self.to_px(dst["pos"]), ACTION_COLOURS[parts[0]])

        # drones
        for h, d in drones.items():
            x, y = self.to_px(d["pos"])
            if d["red"] == "root":
                fill = RED
            elif d["red"] == "user":
                fill = ORANGE
            else:
                fill = BLUE if d["blue"] else GREY
            pygame.draw.circle(sc, fill, (x, y), 13)
            if d["blue"]:
                pygame.draw.circle(sc, (255, 255, 255), (x, y), 13, 2)
            agent = f"blue_agent_{h.split('_')[-1]}"
            act = snap["actions"].get(agent, "")
            if act.startswith("RemoveOtherSessions"):
                pygame.draw.circle(sc, BLUE, (x, y), 19, 2)
            lab = self.small.render(h.split("_")[-1], True, (10, 10, 10))
            sc.blit(lab, lab.get_rect(center=(x, y)))

        self._panel(snap, policy_name, episode_return, paused)
        pygame.display.flip()

    def _panel(self, snap, policy_name, ret, paused):
        x0 = MAP + 2 * PAD + 10
        drones = snap["drones"].values()
        n = len(snap["drones"])
        blue = sum(d["blue"] for d in drones)
        red_root = sum(d["red"] == "root" for d in drones)
        red_user = sum(d["red"] == "user" for d in drones)
        y = PAD
        self._text(self.title, (x0, y), self.big); y += 34
        self._text(f"Defender policy: {policy_name}", (x0, y)); y += 22
        self._text(f"Step {snap['step']} / 500" + ("   [PAUSED]" if paused else ""), (x0, y)); y += 22
        self._text(f"Step reward: {snap['reward']:.0f}", (x0, y)); y += 22
        self._text(f"Episode return: {ret:.0f}", (x0, y)); y += 30

        for colour, label, val in [(BLUE, "Blue defender present", blue),
                                   (ORANGE, "Red foothold (user)", red_user),
                                   (RED, "Red controls (root)", red_root)]:
            pygame.draw.circle(self.screen, colour, (x0 + 8, y + 9), 7)
            self._text(f"{label}: {val}/{n}", (x0 + 22, y)); y += 22
        pygame.draw.circle(self.screen, GREY, (x0 + 8, y + 9), 7)
        self._text("No defender, no red", (x0 + 22, y)); y += 22
        self._dashed((x0, y + 9), (x0 + 16, y + 9), BLOCK)
        self._text("Blocked traffic", (x0 + 22, y)); y += 30

        # reward sparkline
        self._text("Reward per step (failed transfers)", (x0, y), self.small, MUTED); y += 18
        w, h = W - x0 - PAD, 70
        pygame.draw.rect(self.screen, PANEL, (x0, y, w, h), border_radius=4)
        hist = [max(r, -18.0) for r in self.history[-w:]]  # clip terminal penalty; 18 = max failed transfers
        if len(hist) > 1:
            lo = -18.0
            pts = [(x0 + i * w / max(len(hist) - 1, 1), y + h * (r / lo)) for i, r in enumerate(hist)]
            pygame.draw.lines(self.screen, RED, False, pts, 2)
        y += h + 16

        # action counts this step
        self._text("Defender actions this step", (x0, y), self.small, MUTED); y += 18
        counts = {}
        for a in snap["actions"].values():
            counts[a.split()[0]] = counts.get(a.split()[0], 0) + 1
        for k, colour in ACTION_COLOURS.items():
            c = counts.get(k, 0)
            pygame.draw.rect(self.screen, colour, (x0, y + 3, max(2, c * 12), 12))
            self._text(f"{k}: {c}", (x0 + max(2, c * 12) + 8, y)); y += 20
        y += 10
        if snap["done"]:
            msg = "MISSION LOST" if blue == 0 else "MISSION COMPLETE"
            self._text(msg, (x0, y), self.big, RED if blue == 0 else GREEN); y += 30
            if blue == 0:
                self._text("all defenders evicted - terminal penalty", (x0, y), self.small, RED); y += 20
        self._text("space: pause   right: step   +/-: speed   q: quit", (x0, H - 30), self.small, MUTED)

    def _dashed(self, a, b, colour, dash=6):
        dx, dy = b[0] - a[0], b[1] - a[1]
        dist = math.hypot(dx, dy)
        if dist < 1:
            return
        for i in range(0, int(dist), dash * 2):
            s, e = i / dist, min(i + dash, dist) / dist
            pygame.draw.line(self.screen, colour, (a[0] + dx * s, a[1] + dy * s), (a[0] + dx * e, a[1] + dy * e), 2)

    def _arrow(self, a, b, colour):
        pygame.draw.line(self.screen, colour, a, b, 2)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        tip = (b[0] - 15 * math.cos(ang), b[1] - 15 * math.sin(ang))
        for d in (2.6, -2.6):
            pygame.draw.line(self.screen, colour, tip, (tip[0] + 9 * math.cos(ang + d), tip[1] + 9 * math.sin(ang + d)), 2)

    def frame_bytes(self):
        return pygame.image.tostring(self.screen, "RGB"), self.screen.get_size()
