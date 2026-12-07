"""Compare the geometry of the Streamlit and NiceGUI dashboards.

Both pages are loaded in headless Chrome at the same window size and the
bounding box of every Streamlit layout node is read through the DevTools
protocol. The NiceGUI page reproduces Streamlit's block structure (same
``data-testid`` values, same ``st-key-<key>`` classes), so a node is identified
the same way on both sides: ``<nearest key>/<testid>#<n-th in that key>``.

    python docs/nicegui-parity/measure.py \
        --streamlit http://127.0.0.1:8503 --nicegui http://127.0.0.1:8502 \
        --sizes 1920x1080,1440x900 --out docs/nicegui-parity --name viewing

Writes ``<name>-<size>.md`` (the table) and ``<name>-<size>.jpg`` (Streamlit
left, NiceGUI right); ``--raw`` also keeps the boxes and both PNGs. Needs ``google-chrome``
and the ``websockets`` package. Read-only: it only loads the pages, optionally
clicking a workspace tab (``--tab``), the Run/Calibrate switch (``--mode``) or
picking a select option (``--select``). ``--click`` presses a keyed button, which
can start or stop a run: use it only against a simulated session.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdp import Browser  # noqa: E402

TESTIDS = [
    "stMainBlockContainer", "stVerticalBlock", "stHorizontalBlock", "stColumn",
    "stLayoutWrapper", "stElementContainer", "stButton", "stBaseButton-secondary",
    "stBaseButton-primary", "stBaseButton-segmented_control",
    "stBaseButton-segmented_controlActive", "stButtonGroup", "stMarkdownContainer",
    "stCaptionContainer", "stSelectbox", "stTextInput", "stCheckbox", "stAlert",
    "stAlertContainer",
    "stIFrame", "stExpander", "stCode", "stImage", "stPopover",
    "stRadio", "stText", "stNumberInput", "stTextArea", "stMultiSelect", "stSlider",
    "stToggle", "stProgress", "stMetric", "stTabs", "stTable", "stDataFrame", "stVideo",
    "stDownloadButton", "stFormSubmitButton", "stForm", "stHeading", "stJson", "stSpinner",
    "stDateInput", "stLinkButton", "stPills", "stFileUploader", "stDialog",
]

GEOMETRY_JS = """
(() => {
  const wanted = new Set(%s);
  const keyOf = (e) => {
    for (let n = e; n; n = n.parentElement) {
      const m = [...n.classList].find((c) => c.startsWith('st-key-'));
      if (m) return m.slice(7);
    }
    return '';
  };
  const counters = {};
  const out = [];
  for (const e of document.querySelectorAll('[data-testid]')) {
    let t = e.getAttribute('data-testid');
    if (!wanted.has(t)) continue;
    if (e.closest('[data-testid="stDialog"], .q-menu, .q-dialog')) continue;
    if (t.startsWith('stBaseButton-segmented_control')) t = 'stBaseButton-segmented';
    const base = keyOf(e) + '/' + t;
    const r = e.getBoundingClientRect();
    // Zero-area nodes are not laid out: Streamlit's hidden tooltip twins,
    // collapsed labels and closed popover bodies. Their flex gaps still show
    // up in the positions of the nodes around them.
    if (r.width === 0 && r.height === 0) continue;
    counters[base] = (counters[base] || 0) + 1;
    const cs = getComputedStyle(e);
    out.push({
      id: base + '#' + counters[base],
      x: +r.x.toFixed(1), y: +r.y.toFixed(1), w: +r.width.toFixed(1), h: +r.height.toFixed(1),
      font: cs.fontSize + '/' + cs.fontWeight + ' ' + cs.lineHeight + ' ' + cs.fontFamily.split(',')[0],
      color: cs.color, bg: cs.backgroundColor, opacity: cs.opacity, padding: cs.padding,
      border: cs.borderTopWidth + ' ' + cs.borderTopStyle + ' ' + cs.borderTopColor,
      radius: cs.borderTopLeftRadius,
      text: (e.children.length ? '' : (e.innerText || '')).slice(0, 24),
    });
  }
  return out;
})()
""" % json.dumps(TESTIDS)

CLICK_JS = """
((scope, label) => {
  const b = [...document.querySelectorAll('.st-key-' + scope + ' button')]
    .find((e) => e.innerText.trim() === label);
  if (!b) return false;
  b.click();
  return true;
})(%s, %s)
"""


async def capture(url, width, height, wait, tab, mode, selects, clicks, steps, expand, shot: Path):
    browser = await Browser(width, height).start()
    try:
        await browser.goto(url, wait)
        for item in selects:
            key, _, value = item.partition("=")
            for attempt in range(4):
                await browser.click(f".st-key-{key} [data-baseweb='select']")
                await browser.sleep(1.0 + attempt)
                try:
                    await browser.click_text(value, "[role='option']")
                    break
                except RuntimeError:
                    if attempt == 3:
                        raise
            await browser.sleep(max(2.0, wait / 3))
        for key in clicks:
            await browser.click(f".st-key-{key} button")
            await browser.sleep(max(2.0, wait / 3))
        # Park the pointer so no hover state or tooltip is part of the picture.
        await browser.send("Input.dispatchMouseEvent", type="mouseMoved", x=3, y=3)
        await browser.eval("document.activeElement && document.activeElement.blur()")
        # Selecting scrolls its widget into view; measure both pages from the top.
        await browser.eval(
            "document.querySelectorAll('[data-testid=\"stMain\"]').forEach((e) => { e.scrollTop = 0; })"
        )
        await browser.sleep(0.5)
        for scope, label in (("control_workspace", mode), ("content_workspace", tab)):
            if label:
                if not await browser.eval(CLICK_JS % (json.dumps(scope), json.dumps(label))):
                    raise RuntimeError(f"{url}: no {label!r} button in {scope}")
                await browser.sleep(max(2.0, wait / 2))
        for step in steps:
            kind, _, arg = step.partition(":")
            if kind == "click":
                await browser.click(f".st-key-{arg} button")
            elif kind == "pick":
                done = await browser.eval(
                    "(() => { const o = [...document.querySelectorAll("
                    "'label[data-baseweb=\"radio\"], label[data-baseweb=\"checkbox\"]')]"
                    ".find((e) => e.innerText.includes(%s)); if (!o) return false;"
                    " o.click(); return true; })()" % json.dumps(arg)
                )
                if not done:
                    raise RuntimeError(f"{url}: no radio or checkbox labelled {arg!r}")
            elif kind == "select":
                key, _, value = arg.partition("=")
                await browser.click(f".st-key-{key} [data-baseweb='select']")
                await browser.sleep(1.5)
                await browser.click_text(value, "[role='option']")
            elif kind == "css":
                await browser.click(arg)
            elif kind == "seg":
                key, _, value = arg.partition("=")
                if not await browser.eval(CLICK_JS % (json.dumps(key), json.dumps(value))):
                    raise RuntimeError(f"{url}: no {value!r} button in {key}")
            elif kind == "wait":
                await browser.sleep(float(arg))
            else:
                raise ValueError(f"unknown step {step!r}")
            await browser.sleep(max(2.0, wait / 4))
        for label in expand:
            opened = await browser.eval(
                "(() => { const s = [...document.querySelectorAll('summary')]"
                ".find((e) => e.innerText.includes(%s)); if (!s) return false;"
                " s.click(); return true; })()" % json.dumps(label)
            )
            if not opened:
                raise RuntimeError(f"{url}: no expander labelled {label!r}")
            await browser.sleep(1.5)
        if steps or expand:
            await browser.send("Input.dispatchMouseEvent", type="mouseMoved", x=3, y=3)
            await browser.eval(
                "document.querySelectorAll('[data-testid=\"stMain\"]')"
                ".forEach((e) => { e.scrollTop = 0; })"
            )
            await browser.sleep(0.5)
        # A late web font re-wraps labels; measure only once they are all in.
        await browser.eval("document.fonts.ready.then(() => true)", await_promise=True)
        await browser.sleep(0.3)
        boxes = await browser.eval(GEOMETRY_JS)
        await browser.shot(str(shot))
        return boxes
    finally:
        await browser.close()


def compare(streamlit: list[dict], nicegui: list[dict], tolerance: float):
    left = {b["id"]: b for b in streamlit}
    right = {b["id"]: b for b in nicegui}
    rows = []
    for key, a in left.items():
        b = right.get(key)
        if b is None:
            continue
        delta = [round(b[f] - a[f], 1) for f in ("x", "y", "w", "h")]
        rows.append((key, a, b, delta))
    off = [r for r in rows if max(abs(d) for d in r[3]) > tolerance]
    style = [
        (key, field, a[field], b[field])
        for key, a, b, _ in rows
        for field in ("font", "color", "bg", "opacity", "padding", "border", "radius")
        if a[field] != b[field]
    ]
    return rows, off, style, [k for k in left if k not in right], [k for k in right if k not in left]


def box(b: dict) -> str:
    return f"{b['x']:g},{b['y']:g} {b['w']:g}×{b['h']:g}"


def report(name, size, rows, off, style, only_st, only_ng, tolerance) -> str:
    worst = max((max(abs(d) for d in r[3]) for r in rows), default=0.0)
    lines = [
        f"# {name} @ {size}",
        "",
        f"- layout nodes compared: **{len(rows)}**",
        f"- within {tolerance:g}px on x, y, width and height: **{len(rows) - len(off)}**",
        f"- largest difference: **{worst:g}px**",
        f"- computed font, colour, background, opacity, padding, border and radius differences: **{len(style)}**",
        f"- nodes only in Streamlit: **{len(only_st)}**, only in NiceGUI: **{len(only_ng)}**",
        "",
    ]
    if off:
        lines += [
            f"## Nodes off by more than {tolerance:g}px",
            "",
            "| node | Streamlit (x,y w×h) | NiceGUI (x,y w×h) | Δx | Δy | Δw | Δh |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        lines += [
            f"| `{key}` | {box(a)} | {box(b)} | {d[0]:g} | {d[1]:g} | {d[2]:g} | {d[3]:g} |"
            for key, a, b, d in off
        ]
        lines.append("")
    if style:
        lines += ["## Style differences", "", "| node | property | Streamlit | NiceGUI |",
                  "|---|---|---|---|"]
        lines += [f"| `{k}` | {f} | {a} | {b} |" for k, f, a, b in style]
        lines.append("")
    for title, keys in (("Only in Streamlit", only_st), ("Only in NiceGUI", only_ng)):
        if keys:
            lines += [f"## {title}", ""] + [f"- `{k}`" for k in keys] + [""]
    regions = [r for r in rows if r[0].split("/")[0] and r[0].endswith("#1")
               and r[0].split("/")[1].split("#")[0] in ("stVerticalBlock", "stHorizontalBlock",
                                                         "stElementContainer")]
    lines += ["## Keyed regions", "",
              "| region | Streamlit (x,y w×h) | NiceGUI (x,y w×h) | Δx | Δy | Δw | Δh |",
              "|---|---|---|---:|---:|---:|---:|"]
    lines += [
        f"| `{key.split('/')[0]}` | {box(a)} | {box(b)} | {d[0]:g} | {d[1]:g} | {d[2]:g} | {d[3]:g} |"
        for key, a, b, d in regions
    ]
    return "\n".join(lines) + "\n"


def side_by_side(left: Path, right: Path, out: Path, scale: float) -> None:
    from PIL import Image

    a, b = Image.open(left).convert("RGB"), Image.open(right).convert("RGB")
    w, h = int(a.width * scale), int(a.height * scale)
    canvas = Image.new("RGB", (w * 2 + 8, h), (255, 255, 255))
    canvas.paste(a.resize((w, h), Image.LANCZOS), (0, 0))
    canvas.paste(b.resize((w, h), Image.LANCZOS), (w + 8, 0))
    canvas.save(out, quality=82)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--streamlit", required=True)
    parser.add_argument("--nicegui", required=True)
    parser.add_argument("--sizes", default="1920x1080,1440x900")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--name", default="viewing")
    parser.add_argument("--tab", default=None, help="workspace tab to open first, e.g. Logs")
    parser.add_argument("--mode", default=None, help="control mode to open first, e.g. Calibrate")
    parser.add_argument("--select", action="append", default=[], metavar="KEY=OPTION",
                        help="pick OPTION in the select box with widget key KEY (repeatable)")
    parser.add_argument("--click", action="append", default=[], metavar="KEY",
                        help="click the button with widget key KEY (repeatable; changes run state)")
    parser.add_argument("--do", action="append", default=[], metavar="STEP",
                        help="ordered steps after --tab/--mode: click:KEY, pick:LABEL (radio or "
                        "checkbox), select:KEY=OPTION, seg:KEY=LABEL (segmented control), "
                        "css:SELECTOR (click the first match), wait:SECONDS")
    parser.add_argument("--expand", action="append", default=[], metavar="LABEL",
                        help="open the expander whose label contains LABEL")
    parser.add_argument("--wait", type=float, default=8.0)
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--raw", action="store_true",
                        help="also keep the raw boxes (.json) and both full-size PNGs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    worst = 0
    for size in args.sizes.split(","):
        width, height = (int(v) for v in size.split("x"))
        stem = f"{args.name}-{size}"
        shots = [out / f".{stem}-{side}.png" for side in ("streamlit", "nicegui")]
        boxes = [
            await capture(
                url, width, height, args.wait, args.tab, args.mode, args.select, args.click,
                args.do, args.expand, shot,
            )
            for url, shot in zip((args.streamlit, args.nicegui), shots, strict=True)
        ]
        rows, off, style, only_st, only_ng = compare(*boxes, args.tolerance)
        if args.raw:
            (out / f"{stem}.json").write_text(
                json.dumps({"streamlit": boxes[0], "nicegui": boxes[1]})
            )
        (out / f"{stem}.md").write_text(
            report(args.name, size, rows, off, style, only_st, only_ng, args.tolerance)
        )
        side_by_side(shots[0], shots[1], out / f"{stem}.jpg", args.scale)
        for shot in shots:
            if args.raw:
                shot.rename(out / shot.name.lstrip("."))
            else:
                shot.unlink()
        print(f"{stem}: {len(rows)} nodes, {len(off)} off by >{args.tolerance:g}px, "
              f"{len(style)} style diffs, {len(only_st)} only-Streamlit, {len(only_ng)} only-NiceGUI")
        worst = max(worst, len(off) + len(only_st) + len(only_ng))
    return 0 if worst == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
