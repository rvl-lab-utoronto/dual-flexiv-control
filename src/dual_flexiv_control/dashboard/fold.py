"""Side panels that fold away behind a vertical bar.

The controls column on the left and the plots column on the right each get a
thin bar on their inner edge. Clicking a bar hides its panel and gives the room
to the 3D view; clicking again brings it back. The choice is kept per browser
(``localStorage``), so it survives a reload and never touches the server.
"""

from __future__ import annotations

from nicegui.element import Element

from . import stx

SIDES = ("left", "right")

HEAD = """
<style>
.dfc-rail {
    --dfc-rail-w: 40px;
    flex: 0 0 var(--dfc-rail-w);
    width: var(--dfc-rail-w);
    align-self: stretch;
    /* Replace the columns' own gap with 6px on either side of the bar. */
    margin: 0 calc(6px - var(--dfc-rail-gap, 1rem));
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    border-radius: 10px;
    cursor: pointer;
    user-select: none;
    color: rgb(112, 118, 134);
    background: rgba(128, 132, 149, 0.16);
    font-size: 24px;
    font-weight: 600;
    letter-spacing: 0.14em;
    line-height: 1;
    z-index: 2;
}
/* The bar takes its room from its neighbours instead of wrapping the row. */
[data-testid="stHorizontalBlock"]:has(> .dfc-rail) { flex-wrap: nowrap !important; }
[data-testid="stHorizontalBlock"]:has(> .dfc-rail) > [data-testid="stColumn"] { min-width: 0; }
/* The panel's name, written sideways along the bar. */
.dfc-rail::before {
    content: attr(data-label);
    writing-mode: vertical-rl;
    text-transform: uppercase;
}
.dfc-rail-left::before { transform: rotate(180deg); }
.dfc-rail::after { font-size: 28px; letter-spacing: 0; }
.dfc-rail:hover, .dfc-rail:focus-visible {
    background: rgba(80, 160, 255, 0.35);
    color: inherit;
    outline: none;
}
.dfc-rail-left::after { content: "\\2039"; }
.dfc-rail-right::after { content: "\\203A"; }
html.dfc-hide-left .dfc-rail-left::after { content: "\\203A"; }
html.dfc-hide-right .dfc-rail-right::after { content: "\\2039"; }
html.dfc-hide-left .dfc-fold-left,
html.dfc-hide-right .dfc-fold-right { display: none !important; }
/* With its panel gone the bar is the outermost item: keep it on screen. */
html.dfc-hide-left .dfc-rail-left { margin-left: 0; }
html.dfc-hide-right .dfc-rail-right { margin-right: 0; }
</style>
<style>
/* The Layers menu floats on the 3D view's top-left corner, taking no room. */
.st-key-viser_outer_column { position: relative; }
[data-testid="stLayoutWrapper"]:has(> .st-key-viser_layers) {
    position: absolute !important;
    top: 10px;
    left: 10px;
    z-index: 5;
    width: auto !important;
    height: auto !important;
    min-height: 0 !important;
    flex: none !important;
}
.st-key-viser_layers { width: auto !important; height: auto !important; min-height: 0 !important; }
.st-key-viser_layers [data-testid="stPopoverButton"] { opacity: 0.85; }
</style>
<script>
(() => {
  const key = (side) => "dfc.fold." + side;
  const root = document.documentElement;
  for (const side of ["left", "right"]) {
    try {
      if (localStorage.getItem(key(side)) === "1") root.classList.add("dfc-hide-" + side);
    } catch (_) {}
  }
  window.dfcFold = (side) => {
    const hidden = root.classList.toggle("dfc-hide-" + side);
    try { localStorage.setItem(key(side), hidden ? "1" : "0"); } catch (_) {}
    // Embedded viewers size themselves from window resize events.
    window.dispatchEvent(new Event("resize"));
  };
})();
</script>
"""


def side_rail(side: str, panel: Element, label: str, *, text: str = "", gap: str = "small") -> Element:
    """Add the fold bar for ``panel``, a column block returned by ``stx.columns``.

    ``side`` says which edge of the page the panel is on: the bar goes on the
    panel's other, inner edge. ``text`` is written sideways along the bar;
    ``gap`` is the gap the columns were built with.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    column = panel.parent_slot.parent
    row = column.parent_slot.parent
    column.classes(f"dfc-fold-{side}")
    with row:
        rail = stx.el(
            "div", f"dfc-rail dfc-rail-{side}",
            role="button", tabindex="0", title=f"Show or hide {label}", aria_label=f"Show or hide {label}",
        ).style(f"--dfc-rail-gap:{stx._GAPS[gap]}")
    index = list(row.default_slot.children).index(column)
    rail._props["data-label"] = text or label
    rail.move(row, index + 1 if side == "left" else index)
    toggle = f"() => window.dfcFold('{side}')"
    rail.on("click", js_handler=toggle)
    rail.on("keydown.enter", js_handler=toggle)
    return rail
