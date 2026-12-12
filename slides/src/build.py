"""Build slides/index.html from slides/src/deck.src.html.

    cd slides/src && npm install && python build.py

Markers in the source:
  <!--CODE path a-b-->   exact lines a..b of a repository file, with their real line numbers
  <!--STRIP name-->      a cell strip diagram (obs108, feat136, act56)
  \\( ... \\)  \\[ ... \\]  inline / display TeX, pre-rendered with KaTeX (offline-safe)
"""
import html
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # repository root
SRC, OUT = HERE / "deck.src.html", HERE.parent / "index.html"

KW = ("def return if elif else for in not and or with import from lambda class None True False is while "
      "break continue raise try except assert").split()
TOK = re.compile(
    r'(?P<str>[rbuf]?"[^"\n]*"|[rbuf]?\'[^\'\n]*\')'
    r"|(?P<com>#.*$)"
    r"|(?P<kw>\b(?:" + "|".join(KW) + r")\b)"
    r"|(?P<num>\b\d[\d_]*(?:\.\d+)?(?:e-?\d+)?\b)"
    r"|(?P<fn>\b[A-Za-z_]\w*(?=\())"
)


def highlight(line: str) -> str:
    out, pos = [], 0
    for m in TOK.finditer(line):
        out.append(html.escape(line[pos:m.start()]))
        out.append(f'<span class="t-{m.lastgroup}">{html.escape(m.group())}</span>')
        pos = m.end()
    out.append(html.escape(line[pos:]))
    return "".join(out)


def code_block(path: str, a: int, b: int) -> str:
    lines = (ROOT / path).read_text().split("\n")
    assert 1 <= a <= b <= len(lines), (path, a, b, len(lines))
    rows, in_doc = [], False
    for n in range(a, b + 1):
        text = lines[n - 1]
        if in_doc or '"""' in text:
            body = f'<span class="t-str">{html.escape(text)}</span>'
            if text.count('"""') % 2 == 1:
                in_doc = not in_doc
        else:
            body = highlight(text)
        rows.append(f'<span class="ln">{n}</span><span class="lc">{body or " "}</span>')
    rng = f"line {a}" if a == b else f"lines {a}–{b}"
    return (f'<figure class="code"><figcaption><span class="path">{html.escape(path)}</span>'
            f'<span class="rng">{rng}</span></figcaption><pre>{"".join(rows)}</pre></figure>')


# ---- strip diagrams: one cell per number, coloured by segment ----
STRIPS = {
    # name: (cell width px incl. gap, [(label, count, css colour var, sub-pattern or None)])
    "obs108": (13, [("success", 1, "--violet", None), ("blocked", 18, "--grey", None),
                    ("process", 1, "--red", None), ("flagged", 18, "--amber", None),
                    ("own x,y", 2, "--green", None),
                    ("17 × (id, x, y, session)", 68, None, ["--blue", "--green", "--green", "--grey"])]),
    "feat136": (10, [("success 1-hot", 3, "--violet", None), ("blocked", 18, "--grey", None),
                     ("proc", 1, "--red", None), ("flagged", 18, "--amber", None),
                     ("positions ÷100", 36, "--green", None), ("distances ÷100", 18, "--teal", None),
                     ("session", 18, "--grey", None), ("agent id 1-hot", 18, "--blue", None),
                     ("t/500", 1, "--violet", None), ("last action", 5, "--pink", None)]),
    "act56": (24, [("Retake ×18", 18, "--blue", None), ("Remove", 1, "--green", None),
                   ("Block ×18", 18, "--red", None), ("Allow ×18", 18, "--amber", None),
                   ("Sleep", 1, "--grey", None)]),
}


def strip(name: str) -> str:
    w, segs = STRIPS[name]
    cells, labels, k, start = [], [], 0, 0
    for si, (label, count, col, pattern) in enumerate(segs):
        for j in range(count):
            c = pattern[j % len(pattern)] if pattern else col
            cells.append(f'<i style="--c:var({c});--k:{k}"></i>')
            k += 1
        end = start + count - 1
        idx = f"[{start}]" if count == 1 else f"[{start}–{end}]"
        labels.append(f'<span class="seg s{si % 2}" style="left:{start * w}px;width:{count * w - 2}px">'
                      f'<b>{idx}</b><em>{html.escape(label)}</em></span>')
        start += count
    return (f'<div class="strip" style="--w:{w}px;width:{start * w}px"><div class="cells">{"".join(cells)}</div>'
            f'<div class="segs">{"".join(labels)}</div></div>')


# ---- illustrative swarm for the problem-statement slide ----
# (x, y) in a 100 x 100 drawing; drones closer than LINK are linked (the drawing's stand-in for 30 sim units)
DRONES = [(20, 30), (32, 22), (45, 28), (38, 40), (25, 48), (52, 45), (60, 30), (70, 40), (63, 55),
          (48, 60), (35, 62), (75, 58), (82, 45), (58, 70), (42, 76), (70, 72), (28, 68), (85, 62)]
LINK, SC, OX, OY = 18.0, 7.4, -120, -120   # link threshold, px per unit, offsets
SEIZED, FOOTHOLD = {7, 11}, {12}


def _p(j):
    x, y = DRONES[j]
    return x * SC + OX, y * SC + OY


def swarm() -> str:
    out = []
    n = len(DRONES)
    for i in range(n):
        for j in range(i + 1, n):
            (x1, y1), (x2, y2) = DRONES[i], DRONES[j]
            if ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 < LINK:
                (a, b), (c, d) = _p(i), _p(j)
                out.append(f'<line class="lk" x1="{a:.0f}" y1="{b:.0f}" x2="{c:.0f}" y2="{d:.0f}"/>')
    # radio range around drone 5
    cx, cy = _p(5)
    out.append(f'<circle class="range" cx="{cx:.0f}" cy="{cy:.0f}" r="{LINK * SC:.0f}"/>'
               f'<text class="lbl mut" x="{cx - 60:.0f}" y="{cy - LINK * SC - 10:.0f}">radio range</text>')

    def path(js):
        return "M" + " L".join(f"{_p(j)[0]:.0f},{_p(j)[1]:.0f}" for j in js)

    # attack / defence arrows
    for cls, a, b in (("exploit", 11, 12), ("retake", 8, 7)):
        (x1, y1), (x2, y2) = _p(a), _p(b)
        dx, dy = x2 - x1, y2 - y1
        L = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / L, dy / L
        out.append(f'<line class="{cls}" x1="{x1 + ux * 20:.0f}" y1="{y1 + uy * 20:.0f}" '
                   f'x2="{x2 - ux * 24:.0f}" y2="{y2 - uy * 24:.0f}" marker-end="url(#ar-{cls})"/>')
    # drones
    for j in range(n):
        x, y = _p(j)
        st = "seized" if j in SEIZED else "foot" if j in FOOTHOLD else "ok"
        out.append(f'<g class="dr {st}"><circle cx="{x:.0f}" cy="{y:.0f}" r="17"/>'
                   f'<text x="{x:.0f}" y="{y + 6:.0f}">{j}</text></g>')
    # packets: one delivered (4 -> 3 -> 2 -> 6), one intercepted at seized drone 7 (9 -> 8 -> 7)
    out.append(f'<circle class="pkt" r="7"><animateMotion dur="3.2s" repeatCount="indefinite" '
               f'path="{path([4, 3, 2, 6])}"/></circle>')
    out.append(f'<circle class="pkt" r="7"><animateMotion dur="2.4s" repeatCount="indefinite" keyPoints="0;1;1" '
               f'keyTimes="0;0.8;1" calcMode="linear" path="{path([9, 8, 7])}"/>'
               f'<animate attributeName="opacity" values="1;1;0;0" keyTimes="0;0.78;0.82;1" dur="2.4s" '
               f'repeatCount="indefinite"/></circle>')
    # callouts
    x7, y7 = _p(7); x12, y12 = _p(12); x8, y8 = _p(8); x6, y6 = _p(6); x4, y4 = _p(4)
    out.append(f'<g class="chip red"><rect x="{x7 - 52:.0f}" y="{y7 - 62:.0f}" width="104" height="28" rx="14"/>'
               f'<text x="{x7:.0f}" y="{y7 - 42:.0f}">⚡ Trojan</text></g>')
    x11, y11 = _p(11)
    out.append(f'<text class="lbl red" x="{x12 + 20:.0f}" y="{y12 + 36:.0f}">exploit</text>'
               f'<text class="lbl red mid" x="{x12:.0f}" y="{y12 - 28:.0f}">foothold</text>')
    out.append(f'<text class="lbl blue end" x="{(x8 + x7) / 2 - 12:.0f}" y="{(y8 + y7) / 2 + 8:.0f}">Retake</text>')
    out.append(f'<text class="lbl red end" x="{x7 - 26:.0f}" y="{y7 + 6:.0f}">✕ intercepted</text>')
    out.append(f'<text class="lbl green" x="{x4 - 40:.0f}" y="{y4 + 40:.0f}">data delivered</text>')
    defs = ('<defs>'
            '<marker id="ar-exploit" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" class="mk-red"/></marker>'
            '<marker id="ar-retake" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" class="mk-blue"/></marker></defs>')
    return f'<svg class="swarm" viewBox="0 20 560 450" width="560" height="450">{defs}{"".join(out)}</svg>'


def main():
    src = SRC.read_text()
    src = re.sub(r"<!--INCLUDE (\S+)-->", lambda m: (HERE / m[1]).read_text(), src)
    src = re.sub(r"<!--CODE (\S+) (\d+)-(\d+)-->", lambda m: code_block(m[1], int(m[2]), int(m[3])), src)
    src = re.sub(r"<!--STRIP (\w+)-->", lambda m: strip(m[1]), src)
    src = src.replace("<!--SWARM-->", swarm())

    pat = re.compile(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)
    items = [{"tex": (m[1] if m[1] is not None else m[2]).strip(), "display": m[1] is not None} for m in pat.finditer(src)]
    rendered = json.loads(subprocess.run(["node", str(HERE / "render_tex.js")], input=json.dumps(items),
                                         capture_output=True, text=True, check=True, cwd=HERE).stdout)
    it = iter(rendered)
    src = pat.sub(lambda m: next(it), src)
    OUT.write_text(src)
    n_code, n_slides = src.count('<figure class="code"'), src.count('<section class="slide')
    print(f"wrote {OUT} ({len(items)} equations, {n_code} code blocks, {n_slides} slides)")


if __name__ == "__main__":
    main()
