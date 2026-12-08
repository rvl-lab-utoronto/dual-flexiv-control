"""Streamlit-shaped layout and widget primitives for NiceGUI.

The NiceGUI dashboard has to lay out *identically* to the Streamlit one, and
Streamlit's spacing is a property of its DOM: nested flex blocks with a 1 rem
gap, columns sized ``calc(share% - gap)``, element containers with a 1 rem
minimum width, and so on. Rather than approximating that with Quasar rows and
cards, these helpers emit the same block structure Streamlit does (the same
``data-testid`` attributes and ``st-key-<key>`` classes), styled by
``static/stx.css`` whose values were transcribed from Streamlit's own rules.
The dashboard's page CSS (``dashboard/app.py::_PAGE_CSS``) therefore applies to
both front ends unchanged.

Every helper is a thin wrapper over ``ui.element`` / ``ui.html``; nothing here
knows about the robot.
"""

from __future__ import annotations

import functools
import html as _html
import itertools
import re
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nicegui import ui
from nicegui.element import Element

_HELP_IDS = itertools.count(1)
_GAPS = {"small": "1rem", "medium": "2rem", "large": "4rem"}
_HELP_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round" class="icon" aria-hidden="true" focusable="false">'
    '<circle cx="12" cy="12" r="10"></circle><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3">'
    '</path><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>'
)
_CHEVRON_SVG = (
    '<svg data-baseweb="icon" viewBox="0 0 24 24"><path transform="rotate(270, 12, 12)" '
    'fill-rule="evenodd" clip-rule="evenodd" d="M9 12C9 12.2652 9.10536 12.5196 9.29289 '
    "12.7071L13.2929 16.7071C13.6834 17.0976 14.3166 17.0976 14.7071 16.7071C15.0976 16.3166 "
    "15.0976 15.6834 14.7071 15.2929L11.4142 12L14.7071 8.70711C15.0976 8.31658 15.0976 "
    '7.68342 14.7071 7.29289C14.3166 6.90237 13.6834 6.90237 13.2929 7.29289L9.29289 '
    '11.2929C9.10536 11.4804 9 11.7348 9 12Z"></path></svg>'
)
_CLEAR_SVG = (
    '<svg data-baseweb="icon" title="Clear value" viewBox="0 0 24 24" aria-label="Clear value">'
    '<path fill-rule="evenodd" clip-rule="evenodd" d="M12 20C16.4183 20 20 16.4183 20 12C20 '
    "7.58173 16.4183 4 12 4C7.58173 4 4 7.58173 4 12C4 16.4183 7.58173 20 12 20ZM10.0303 "
    "8.96967C9.73743 8.67679 9.26257 8.67679 8.96967 8.96967C8.67676 9.26257 8.67676 9.73743 "
    "8.96967 10.0303L10.9393 12L8.96967 13.9697C8.67676 14.2626 8.67676 14.7374 8.96967 "
    "15.0303C9.26257 15.3232 9.73743 15.3232 10.0303 15.0303L12 13.0607L13.9697 15.0303C14.2626 "
    "15.3232 14.7374 15.3232 15.0303 15.0303C15.3232 14.7374 15.3232 14.2626 15.0303 "
    "13.9697L13.0607 12L15.0303 10.0303C15.3232 9.73743 15.3232 9.26257 15.0303 8.96967C14.7374 "
    '8.67679 14.2626 8.67679 13.9697 8.96967L12 10.9393L10.0303 8.96967Z"></path></svg>'
)
_EXPANDER_ARROW_SVG = (
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true">'
    '<path d="M9.3 17.3a1 1 0 0 1 0-1.4L13.2 12 9.3 8.1a1 1 0 0 1 1.4-1.4l4.6 4.6a1 1 0 0 1 0 1.4'
    'l-4.6 4.6a1 1 0 0 1-1.4 0z"></path></svg>'
)
_EXPAND_SVG = (
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor">'
    '<path d="M12 15.4 6.6 10 8 8.6l4 4 4-4 1.4 1.4z"></path></svg>'
)
_MATERIAL_SVG = {
    "open_in_new": (
        '<span class="stx-icon-material"><span data-testid="stIconMaterial" aria-hidden="true">'
        '<svg viewBox="0 -960 960 960" width="16" height="16" fill="currentColor">'
        '<path d="M200-120q-33 0-56.500-23.500T120-200v-560q0-33 23.500-56.500T200-840h280v80H200v560'
        "h560v-280h80v280q0 33-23.500 56.500T760-120H200Zm188-212-56-56 372-372H560v-80h280v280h-80"
        'v-144L388-332Z"></path></svg></span></span>'
    ),
}
_HEADING_ACTIONS = (
    '<span data-testid="stHeaderActionElements" class="stx-hact"><a class="stx-hanchor">'
    '<svg width="16" height="16" viewBox="0 0 24 24"></svg></a></span>'
)


# ---------------------------------------------------------------------------
# Markdown (the subset the dashboard uses)
# ---------------------------------------------------------------------------

_COLOR_RE = re.compile(r":(green|red|orange|gray|grey|blue|violet)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]")
_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.S)
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_RAW_HEADING_RE = re.compile(r"^<(h[1-6])\b([^>]*)>(.*)</\1>\s*$", re.S)


def inline_md(text: str) -> str:
    """Inline markdown → HTML. Raw HTML passes through (the app emits its own)."""
    stash: list[str] = []

    def _code(match: re.Match[str]) -> str:
        stash.append(f"<code>{_html.escape(match.group(1), quote=False)}</code>")
        return f"\x00{len(stash) - 1}\x00"

    text = _CODE_RE.sub(_code, text)
    for _ in range(3):  # colour spans may nest one level
        text, count = _COLOR_RE.subn(
            lambda m: (
                f'<span class="stMarkdownColoredText stx-c-'
                f'{"gray" if m.group(1) == "grey" else m.group(1)}">{m.group(2)}</span>'
            ),
            text,
        )
        if not count:
            break
    text = _BOLD_RE.sub(r"<strong>\1</strong>", text)
    text = _LINK_RE.sub(r'<a href="\2" target="_blank" rel="noopener">\1</a>', text)
    text = text.replace("  \n", "<br>\n")
    return re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], text)


def md(text: str) -> str:
    """Block markdown → HTML: paragraphs, ``#`` headings, fenced code, raw HTML."""
    out: list[str] = []
    text = text.strip("\n")
    parts = re.split(r"(```[^\n]*\n.*?\n```)", text, flags=re.S)
    for part in parts:
        if part.startswith("```"):
            body = part.split("\n", 1)[1].rsplit("\n", 1)[0]
            out.append(
                '<div class="stx-codeblock"><pre class="stx-wrap"><code>'
                f"{_html.escape(body, quote=False)}</code></pre></div>"
            )
            continue
        for block in re.split(r"\n\s*\n", part):
            block = block.strip()
            if not block:
                continue
            heading = _HEADING_RE.match(block)
            raw_heading = _RAW_HEADING_RE.match(block)
            if heading:
                tag = f"h{len(heading.group(1))}"
                out.append(
                    '<div data-testid="stHeadingWithActionElements" class="stx-heading">'
                    f"<{tag}><span>{inline_md(heading.group(2))}</span>{_HEADING_ACTIONS}"
                    f"</{tag}></div>"
                )
            elif raw_heading:
                tag, attrs, body = raw_heading.groups()
                out.append(
                    '<div data-testid="stHeadingWithActionElements" class="stx-heading">'
                    f"<{tag}{attrs}><span>{body}</span>{_HEADING_ACTIONS}</{tag}></div>"
                )
            elif block.startswith(("<div", "<style", "<pre", "<table", "<hr")):
                out.append(block)
            elif block == "---":
                out.append("<hr>")
            else:
                out.append(f"<p>{inline_md(block)}</p>")
    return "".join(out)


def safe(text: object) -> str:
    """Markdown-preserving escape for text this process did not author.

    Daemon messages, exception strings and log excerpts may hold ``<...>``; the
    markdown here passes raw HTML through (the app emits its own), so those must
    be neutralised before they reach :func:`md`.
    """
    return str(text).replace("&", "&amp;").replace("<", "&lt;")


def esc(text: object) -> str:
    return _html.escape(str(text), quote=False)


# ---------------------------------------------------------------------------
# Elements
# ---------------------------------------------------------------------------


def el(tag: str = "div", cls: str = "", **attrs: Any) -> Element:
    """A bare element. ``testid`` → ``data-testid``; other kwargs are attributes."""
    element = ui.element(tag)
    if cls:
        element.classes(cls)
    for name, value in attrs.items():
        if value is None or value is False:
            continue
        key = "data-testid" if name == "testid" else name.replace("_", "-")
        element._props[key] = value
    return element


def raw(content: str, cls: str = "", tag: str = "div", **attrs: Any) -> ui.html:
    """An element whose inner HTML is ``content`` (trusted, server-authored)."""
    element = ui.html(content, sanitize=False, tag=tag)
    if cls:
        element.classes(cls)
    for name, value in attrs.items():
        if value is None or value is False:
            continue
        key = "data-testid" if name == "testid" else name.replace("_", "-")
        element._props[key] = value
    return element


def _key_class(key: str | None) -> str:
    # Streamlit turns characters outside [A-Za-z0-9_-] into "-" in st-key-*.
    return f"st-key-{re.sub(r'[^A-Za-z0-9_-]', '-', key)}" if key else ""


def page(app_classes: str = "") -> Element:
    """The Streamlit page shell; returns the root vertical block (enter it)."""
    with el("div", f"stApp {app_classes}".strip(), testid="stApp"):
        with el("div", "stx-view", testid="stAppViewContainer"):
            with el("div", "stx-view-inner"):
                el("header", "stx-header", testid="stHeader")
                with el("section", "stx-main", testid="stMain"):
                    with el(
                        "div", "stx-block-container block-container",
                        testid="stMainBlockContainer",
                    ):
                        return el("div", "stx-vb", testid="stVerticalBlock")


def container(
    key: str | None = None,
    *,
    border: bool = False,
    height: str | int | None = None,
    horizontal: bool = False,
    align: str = "top",
    justify: str = "start",
    width: str = "stretch",
) -> Element:
    """``st.container(...)``: a layout wrapper plus its (keyed) block."""
    wrapper_cls = "stx-lw"
    wrapper_style = ""
    if height == "stretch":
        wrapper_cls += " stx-lw-stretch"
    elif isinstance(height, int):
        wrapper_style = f"height:{height}px;flex:0 0 {height}px;"
    if width == "content":
        wrapper_cls += " stx-lw-content"
    wrapper = el("div", wrapper_cls, testid="stLayoutWrapper")
    if wrapper_style:
        wrapper.style(wrapper_style)
    with wrapper:
        if horizontal:
            cls = "stx-hb"
            if align == "center":
                cls += " stx-hb-center"
            if justify == "distribute":
                cls += " stx-hb-between"
            elif justify in ("end", "right"):
                cls += " stx-hb-end"
            block = el("div", f"{cls} {_key_class(key)}".strip(), testid="stHorizontalBlock")
        else:
            cls = "stx-vb stx-vb-stretch" if height == "stretch" else "stx-vb stx-vb-box"
            if border:
                cls += " stx-vb-border"
            block = el("div", f"{cls} {_key_class(key)}".strip(), testid="stVerticalBlock")
            if isinstance(height, int):
                block.classes("stx-vb-scroll").style(f"height:{height}px;")
    return block


def columns(
    weights: int | Sequence[float],
    *,
    gap: str = "small",
    valign: str = "top",
) -> list[Element]:
    """``st.columns(...)``: returns each column's inner vertical block."""
    if isinstance(weights, int):
        weights = [1.0] * weights
    total = float(sum(weights))
    gap_css = _GAPS[gap]
    blocks: list[Element] = []
    with el("div", "stx-lw", testid="stLayoutWrapper"):
        with el(
            "div", "stx-hb stx-hb-large" if gap == "large" else "stx-hb",
            testid="stHorizontalBlock",
        ):
            for weight in weights:
                share = f"{weight / total * 100:.6g}"
                size = f"calc({share}% - {gap_css})"
                column = el(
                    "div",
                    "stx-col stColumn"
                    + {"center": " stx-col-vcenter", "bottom": " stx-col-vbottom"}.get(valign, ""),
                    testid="stColumn",
                ).style(f"width:{size};flex:1 1 {size};")
                with column:
                    blocks.append(el("div", "stx-vb stx-vb-col", testid="stVerticalBlock"))
    return blocks


def element_container(
    key: str | None = None,
    *,
    left: bool = False,
    width: str | int = "stretch",
    flex0: bool = False,
    stretch: bool = False,
) -> Element:
    cls = "stx-ec"
    style = ""
    if left:
        cls += " stx-ec-left"
    if width == "content":
        cls += " stx-ec-content"
        if flex0:
            cls += " stx-ec-flex0"
    elif isinstance(width, int):
        style = f"width:{width}px;flex:0 0 {width}px;"
    if stretch:
        cls += " stx-ec-stretch"
    container_el = el("div", f"{cls} {_key_class(key)}".strip(), testid="stElementContainer")
    if style:
        container_el.style(style)
    return container_el


def tooltip(text: str | None, *, wide: bool = False) -> None:
    """Attach a Streamlit-styled hover tooltip to the element being built."""
    if not text:
        return
    with ui.tooltip().classes("stx-tooltip" + (" stx-tooltip-wide" if wide else "")).props(
        'anchor="top middle" self="bottom middle" :offset="[0, 10]" :delay="300"'
    ):
        raw(md(text))


def _help_icon(text: str, *, wide: bool = False) -> None:
    with el("span", "stx-tti", testid="stTooltipIcon"):
        with el("span", "stx-tth", testid="stTooltipHoverTarget"):
            with raw(_HELP_SVG, "stx-help-btn", tag="button", type="button", aria_label="Help"):
                tooltip(text, wide=wide)


class Markdown:
    """Handle for an ``st.markdown`` / ``st.caption`` element; ``set`` updates it."""

    def __init__(self, content: ui.html, *, is_html: bool) -> None:
        self._content = content
        self._is_html = is_html
        self._last: str | None = None

    def set(self, text: str) -> None:
        if text == self._last:
            return
        self._last = text
        self._content.set_content(text if self._is_html else md(text))


def markdown(
    text: str,
    *,
    caption: bool = False,
    key: str | None = None,
    width: str = "stretch",
    flex0: bool = False,
    help: str | None = None,  # noqa: A002 - mirrors st.markdown
    wide_help: bool = False,
    is_html: bool = False,
) -> Markdown:
    """``st.markdown`` / ``st.caption`` (``unsafe_allow_html`` is always on)."""
    body = text if is_html else md(text)
    help_id = None
    if help:
        # Streamlit renders the help icon inline, at the end of the last paragraph.
        help_id = f"stx-help-{next(_HELP_IDS)}"
        icon = (
            ' <span class="stx-help-inline"><label class="stx-help">'
            '<span class="stx-tti" data-testid="stTooltipIcon">'
            '<span class="stx-tth" data-testid="stTooltipHoverTarget">'
            f'<button class="stx-help-btn" type="button" aria-label="Help" id="{help_id}">'
            f"{_HELP_SVG}</button></span></span></label></span>"
        )
        cut = body.rfind("</p>") if body.rstrip().endswith("</p>") else -1
        cut = body.rfind("</div>") if cut < 0 and body.rstrip().endswith("</div>") else cut
        body = body + icon if cut < 0 else body[:cut] + icon + body[cut:]
    with element_container(key, left=True, width=width, flex0=flex0):
        with el("div", "stMarkdown", testid="stMarkdown"):
            with el("div", "stx-md-row"):
                content = raw(
                    body,
                    "stx-caption" if caption else "stx-md",
                    testid="stCaptionContainer" if caption else "stMarkdownContainer",
                )
                if help_id:
                    with ui.tooltip().classes(
                        "stx-tooltip" + (" stx-tooltip-wide" if wide_help else "")
                    ).props(f'target="#{help_id}" anchor="top middle" self="bottom middle" :offset="[0, 10]"'):
                        raw(md(help))
    handle = Markdown(content, is_html=is_html)
    handle._last = text
    return handle


def caption(text: str, **kwargs: Any) -> Markdown:
    return markdown(text, caption=True, **kwargs)


def divider() -> None:
    with element_container():
        with el("div", "stMarkdown", testid="stMarkdown"):
            with el("div", "stx-md-row"):
                raw("<hr>", "stx-md", testid="stMarkdownContainer")


class Button:
    """Handle for an ``st.button``."""

    def __init__(self, ec: Element, button: Element, label: ui.html) -> None:
        self.ec = ec
        self.element = button
        self._label = label
        self._text: str | None = None

    @staticmethod
    def _label_html(label: str, icon: str | None = None) -> str:
        return (
            '<span class="stx-btn-label" data-has-shortcut="false">'
            + (_MATERIAL_SVG[icon] if icon else "")
            + '<div data-testid="stMarkdownContainer" class="stx-md-small">'
            f"<p>{inline_md(esc(label))}</p></div></span>"
        )

    def set_label(self, label: str) -> None:
        if label != self._text:
            self._text = label
            self._label.set_content(self._label_html(label))

    def set_disabled(self, disabled: bool) -> None:
        if bool(self.element._props.get("disabled", False)) != bool(disabled):
            self.element._props["disabled"] = bool(disabled)
            self.element.update()

    def set_kind(self, kind: str) -> None:
        if self.element._props.get("kind") != kind:
            self.element._props["kind"] = kind
            self.element._props["data-testid"] = f"stBaseButton-{kind}"
            self.element.classes(
                add="stx-btn-primary" if kind == "primary" else "",
                remove="" if kind == "primary" else "stx-btn-primary",
            )
            self.element.update()


def button(
    label: str,
    *,
    key: str | None = None,
    on_click: Callable[..., Any] | None = None,
    kind: str = "secondary",
    disabled: bool = False,
    help: str | None = None,  # noqa: A002 - mirrors st.button
    width: str = "stretch",
    flex0: bool = False,
) -> Button:
    """``st.button``. ``width="stretch"`` is ``use_container_width=True``."""
    with element_container(key, width=width, flex0=flex0) as ec:
        with el("div", "stButton stx-w100", testid="stButton"):
            with el("div", "stx-btn-wrap"):
                with el("span", "stx-tti", testid="stTooltipIcon"):
                    with el("span", "stx-tth", testid="stTooltipHoverTarget"):
                        cls = "stx-btn" + (" stx-btn-primary" if kind == "primary" else "")
                        btn = el(
                            "button", cls, kind=kind, testid=f"stBaseButton-{kind}",
                            type="button",
                        )
                        if disabled:
                            btn._props["disabled"] = True
                        with btn:
                            content = raw(Button._label_html(label), "stx-btn-inner")
                            tooltip(help)
    if on_click is not None:
        btn.on("click", on_click)
    handle = Button(ec, btn, content)
    handle._text = label
    return handle


def segmented(
    options: Sequence[str],
    value: str | None,
    *,
    key: str,
    on_change: Callable[[Any], Any],
    required: bool = True,
    disabled: bool = False,
) -> None:
    """``st.segmented_control(..., selection_mode="single")``.

    With ``required=False`` clicking the active option clears the selection
    (``on_change(None)``), as Streamlit does.
    """
    buttons: dict[str, Element] = {}
    state = {"value": value}

    def select(option: str | None) -> None:
        if option == state["value"]:
            if required:
                return on_change(option)
            option = None
        state["value"] = option
        for name, btn in buttons.items():
            kind = "segmented_controlActive" if name == option else "segmented_control"
            if btn._props.get("kind") != kind:
                btn._props["kind"] = kind
                btn._props["data-testid"] = f"stBaseButton-{kind}"
                btn._props["aria-checked"] = "true" if name == option else "false"
                btn.update()
        on_change(option)

    with element_container(key):
        with el("div", "stx-w100", testid="stButtonGroup"):
            with el(
                "div", "stx-seg-group", data_baseweb="button-group", role="radiogroup",
                aria_label="button group",
            ):
                for option in options:
                    kind = "segmented_controlActive" if option == value else "segmented_control"
                    btn = el(
                        "button", "stx-seg", kind=kind, testid=f"stBaseButton-{kind}",
                        type="button", role="radio",
                        aria_checked="true" if option == value else "false",
                    )
                    if disabled:
                        btn._props["disabled"] = True
                    with btn:
                        raw(
                            '<span class="stx-btn-label" data-has-shortcut="false">'
                            '<div data-testid="stMarkdownContainer" class="stx-md-small">'
                            f"<p>{esc(option)}</p></div></span>",
                            "stx-btn-inner",
                        )
                    if not disabled:
                        btn.on("click", lambda _e, option=option: select(option))
                    buttons[option] = btn


def _widget_label(label: str, help: str | None = None) -> None:  # noqa: A002
    """The label above a widget; inline markdown (a sweep count is ``code``)."""
    with el("label", "stx-label", testid="stWidgetLabel"):
        raw(f"<p>{inline_md(esc(label))}</p>", "stx-md-small", testid="stMarkdownContainer")
        if help:
            with el("div").style("display:flex;flex:1 1 0%;justify-content:flex-end"):
                _help_icon(help)


_TAG_X_SVG = (
    '<svg data-baseweb="icon" viewBox="0 0 8 8" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M1 1l6 6M7 1L1 7" stroke="currentColor" stroke-width="1.4" '
    'stroke-linecap="round"></path></svg>'
)


def multiselect(
    options: Iterable[Any],
    values: Iterable[Any] = (),
    *,
    key: str | None = None,
    label: str,
    on_change: Callable[[tuple], Any],
    placeholder: str = "Choose options",
    help: str | None = None,  # noqa: A002 - mirrors st.multiselect
    format_func: Callable[[Any], str] = str,
    disabled: bool = False,
) -> None:
    """``st.multiselect``. Stateless: ``on_change(new_values)`` should rebuild the form."""
    options = list(options)
    chosen = [value for value in values if value in options]

    def without(value: Any) -> tuple:
        return tuple(item for item in chosen if item != value)

    with element_container(key):
        with el("div", "stMultiSelect", testid="stMultiSelect"):
            _widget_label(label, help)
            with el("div"):
                root = el(
                    "div", "stx-select" + (" stx-select-disabled" if disabled else ""),
                    data_baseweb="select",
                )
                with root, el("div", "stx-select-box stx-ms-box"):
                    with el("div", "stx-ms-values"):
                        for value in chosen:
                            with el("span", "stx-ms-tag", data_baseweb="tag", role="button"):
                                raw(esc(format_func(value)), "stx-ms-tag-text", tag="span")
                                remove = raw(
                                    _TAG_X_SVG, "stx-ms-tag-x", tag="span", role="presentation"
                                )
                                if not disabled:
                                    remove.on(
                                        "click.stop",
                                        lambda _e, value=value: on_change(without(value)),
                                    )
                        if not chosen:
                            raw(esc(placeholder), "stx-ms-placeholder")
                    with el("div", "stx-select-arrow"):
                        if chosen and not disabled:
                            clear = raw(_CLEAR_SVG, "stx-ms-clear", role="button")
                            clear.on("click.stop", lambda _e: on_change(()))
                        raw(_CHEVRON_SVG, "stx-select-chevron")
                    remaining = [option for option in options if option not in chosen]
                    if not disabled:
                        with ui.menu().classes("stx-menu").props(
                            'fit auto-close :offset="[0, 4]"'
                        ) as menu:
                            for option in remaining:
                                with el("div", "stx-option", role="option") as item:
                                    raw(esc(format_func(option)), "stx-option-text")
                                item.on(
                                    "click",
                                    lambda _e, option=option: on_change((*chosen, option)),
                                )
                            if not remaining:
                                raw("No results", "stx-option stx-option-empty")
                        menu.on("show", lambda: root.classes(add="stx-select-open"))
                        menu.on("hide", lambda: root.classes(remove="stx-select-open"))


# Streamlit's own minus / plus glyphs for the number input's step buttons.
_STEP_SVG = (
    '<svg viewBox="0 0 8 8" aria-hidden="true" focusable="false" fill="currentColor" '
    'width="8" height="8"><path d="%s"></path></svg>'
)


def number_input(
    value: int,
    *,
    key: str | None = None,
    label: str,
    on_change: Callable[[int], Any],
    min_value: int = 0,
    max_value: int | None = None,
    step: int = 1,
    disabled: bool = False,
) -> None:
    """``st.number_input`` for whole numbers, with its −/+ step buttons."""
    state = {"value": int(value)}

    def apply(new: Any) -> None:
        try:
            number = max(int(min_value), int(float(new)))
        except (TypeError, ValueError):
            number = state["value"]
        if max_value is not None:
            number = min(int(max_value), number)
        state["value"] = number
        field._props["value"] = number
        field.update()
        on_change(number)

    with element_container(key):
        with el("div", "stNumberInput", testid="stNumberInput"):
            _widget_label(label)
            with el("div", "stx-number", testid="stNumberInputContainer"):
                with el("div", "stx-number-base", data_baseweb="input"):
                    with el("div", "stx-input-base", data_baseweb="base-input"):
                        field = el(
                            "input", "stx-input", type="number", value=state["value"],
                            min=min_value, step=step, testid="stNumberInputField",
                        )
                        if disabled:
                            field._props["disabled"] = True
                with el("div", "stx-number-steps"):
                    minus = raw(_STEP_SVG % "M0 3v2h8V3H0z", "stx-number-step", tag="button",
                                type="button", tabindex="-1", testid="stNumberInputStepDown")
                    plus = raw(_STEP_SVG % "M3 0v3H0v2h3v3h2V5h3V3H5V0H3z", "stx-number-step",
                               tag="button", type="button", tabindex="-1",
                               testid="stNumberInputStepUp")
    if disabled:
        minus._props["disabled"] = True
        plus._props["disabled"] = True
        return
    field.on(
        "change", lambda e: apply(e.args), js_handler="(event) => emit(event.target.value)"
    )
    minus.on("click", lambda _e: apply(state["value"] - step))
    plus.on("click", lambda _e: apply(state["value"] + step))


def subheader(text: str) -> None:
    """``st.subheader``."""
    with element_container():
        with el("div", "stHeading stx-subheader", testid="stHeading"):
            raw(md(f"### {text}"), "stx-md", testid="stMarkdownContainer")


class Select:
    """Handle for an ``st.selectbox`` (closed state mirrors baseweb's DOM)."""

    def __init__(self) -> None:
        self.value: Any = None


def selectbox(
    options: Iterable[Any],
    value: Any = None,
    *,
    key: str | None = None,
    on_change: Callable[[Any], Any] | None = None,
    placeholder: str = "Choose an option",
    disabled: bool = False,
    help: str | None = None,  # noqa: A002 - mirrors st.selectbox
    label: str | None = None,
    format_func: Callable[[Any], str] = str,
    width: str | int = "stretch",
    clearable: bool = False,
) -> Select:
    """``st.selectbox``. ``label=None`` is ``label_visibility="collapsed"``."""
    options = list(options)
    handle = Select()
    handle.value = value if value in options else None
    with element_container(key, width=width):
        with el("div", "stSelectbox", testid="stSelectbox"):
            if label:
                _widget_label(label, help)
            root = el(
                "div", "stx-select" + (" stx-select-disabled" if disabled else ""),
                data_baseweb="select",
            )
            with root:
                with el("div", "stx-select-box"):
                    def value_html(option: Any) -> str:
                        if option is None:
                            return (
                                '<div class="stx-select-caret"></div>'
                                f'<div class="stx-select-placeholder">{esc(placeholder)}</div>'
                            )
                        return (
                            f'<div class="stx-select-text">{esc(format_func(option))}</div>'
                            '<div class="stx-select-caret"></div>'
                        )

                    text = raw(value_html(handle.value), "stx-select-value")
                    with el("div", "stx-select-arrow"):
                        # baseweb shows a clear button once a clearable select has a value.
                        clear = raw(_CLEAR_SVG, "stx-select-clear", role="button")
                        clear.set_visibility(clearable and handle.value is not None)
                        raw(_CHEVRON_SVG, "stx-select-chevron")
                    if not label:
                        tooltip(help)
                    options_by_value: dict[int, ui.html] = {}

                    def choose(option: Any) -> Any:
                        handle.value = option
                        text.set_content(value_html(option))
                        clear.set_visibility(clearable and option is not None)
                        for index, item in options_by_value.items():
                            if options[index] == option:
                                item.classes(add="stx-option-selected")
                            else:
                                item.classes(remove="stx-option-selected")
                        return on_change(option) if on_change is not None else None

                    if not disabled:
                        clear.on("click.stop", lambda _e: choose(None))
                        with ui.menu().classes("stx-menu").props(
                            'fit auto-close :offset="[0, 4]"'
                        ) as menu:
                            for index, option in enumerate(options):
                                with el(
                                    "div",
                                    "stx-option"
                                    + (" stx-option-selected" if option == handle.value else ""),
                                    role="option",
                                ) as item:
                                    raw(esc(format_func(option)), "stx-option-text")
                                options_by_value[index] = item
                                item.on("click", lambda _e, option=option: choose(option))
                        menu.on("show", lambda: root.classes(add="stx-select-open"))
                        menu.on("hide", lambda: root.classes(remove="stx-select-open"))
    return handle


def text_input(
    value: str = "",
    *,
    key: str | None = None,
    on_change: Callable[[str], Any] | None = None,
    placeholder: str = "",
    disabled: bool = False,
    help: str | None = None,  # noqa: A002 - mirrors st.text_input
    label: str | None = None,
    commit: bool = False,
) -> Element:
    """``st.text_input``. ``label=None`` collapses the label.

    ``on_change`` fires per keystroke, or with ``commit`` on Enter/blur as
    Streamlit applies a text input (use it when the change rebuilds the form).
    """
    with element_container(key):
        with el("div", "stTextInput", testid="stTextInput").style("position:relative"):
            if label:
                _widget_label(label, help)
            with el(
                "div", "stx-input-root", data_baseweb="input",
                testid="stTextInputRootElement",
            ):
                with el("div", "stx-input-base", data_baseweb="base-input"):
                    field = el(
                        "input", "stx-input", type="text", placeholder=placeholder,
                        value=value or None, autocomplete="off",
                    )
                    if disabled:
                        field._props["disabled"] = True
                if not label:
                    tooltip(help)
    if on_change is not None:
        field.on(
            "change" if commit else "input",
            lambda e: on_change(str(e.args or "")),
            js_handler="(event) => emit(event.target.value)",
        )
    return field


#: A click on a label also clicks its first button (here the help icon), and that
#: second click bubbles back to the label: count only the click on the label itself.
_LABEL_CLICK_JS = "(event) => { if (!event.target.closest('button')) emit(); }"


def checkbox(
    label: str,
    value: bool = False,
    *,
    key: str | None = None,
    on_change: Callable[[bool], Any] | None = None,
    help: str | None = None,  # noqa: A002 - mirrors st.checkbox
    collapsed: bool = False,
    disabled: bool = False,
) -> None:
    """``st.checkbox``. ``collapsed`` is ``label_visibility="collapsed"``."""
    state = {"value": bool(value)}
    with element_container(key, width="content"):
        root = el(
            "div",
            "stx-checkbox" + (" stx-check-on" if value else "")
            + (" stx-check-collapsed" if collapsed else "")
            + (" stx-check-disabled" if disabled else ""),
            testid="stCheckbox",
        )
        with root:
            with el("label", data_baseweb="checkbox") as lab:
                el("span", "stx-check-box")
                with el("div", "stx-check-label"):
                    with el("div", "stx-check-label-inner", testid="stWidgetLabel"):
                        raw(
                            f"<p>{inline_md(esc(label))}</p>", "stx-md-small",
                            testid="stMarkdownContainer",
                        )
                        if help:
                            with el("span", "stx-help"):
                                _help_icon(help)

    def toggle() -> None:
        state["value"] = not state["value"]
        root.classes(
            add="stx-check-on" if state["value"] else "",
            remove="" if state["value"] else "stx-check-on",
        )
        if on_change is not None:
            on_change(state["value"])

    if not disabled:
        lab.on("click", toggle, js_handler=_LABEL_CLICK_JS)


def radio(
    options: Iterable[Any],
    value: Any = None,
    *,
    key: str | None = None,
    label: str | None = None,
    on_change: Callable[[Any], Any] | None = None,
    format_func: Callable[[Any], str] = str,
    horizontal: bool = False,
    label_visible: bool = False,
) -> None:
    """``st.radio`` (``label_visibility="collapsed"`` unless ``label_visible``)."""
    options = list(options)
    with element_container(key, width="content"):
        with el("div", "stx-radio", testid="stRadio"):
            if label and label_visible:
                with el("label", "stx-widget-label", testid="stWidgetLabel"):
                    raw(
                        f"<p>{inline_md(esc(label))}</p>", "stx-md-small",
                        testid="stMarkdownContainer",
                    )
            group = el(
                "div", "stx-radio-group" + (" stx-radio-row" if horizontal else ""),
                role="radiogroup", aria_label=label or "",
            )
            with group:
                for option in options:
                    on = option == value
                    with el(
                        "label", "stx-radio-option" + (" stx-radio-on" if on else ""),
                        data_baseweb="radio",
                    ) as lab:
                        with el("div", "stx-radio-mark"):
                            el("div", "stx-radio-dot")
                        with el("div", "stx-radio-label"):
                            raw(
                                f"<p>{inline_md(esc(format_func(option)))}</p>", "stx-md-small",
                                testid="stMarkdownContainer",
                            )
                    if on_change is not None and not on:
                        lab.on("click", lambda _e, option=option: on_change(option))


_ALERT_TESTID = {
    "info": "stAlertContentInfo",
    "warning": "stAlertContentWarning",
    "error": "stAlertContentError",
    "success": "stAlertContentSuccess",
}


def alert(kind: str, text: str, icon: str | None = None) -> None:
    """``st.info`` / ``st.warning`` / ``st.error`` / ``st.success``."""
    with element_container():
        with el("div", "stAlert", testid="stAlert"):
            with el("div", f"stx-alert stx-alert-{kind}", testid="stAlertContainer", role="alert"):
                with el("div", testid=_ALERT_TESTID[kind]):
                    with el("div", "stx-alert-row"):
                        if icon:
                            raw(
                                '<span><span data-testid="stAlertDynamicIcon" aria-hidden="true">'
                                f"{esc(icon)}</span></span>",
                                "stx-alert-icon",
                            )
                        raw(md(text), "stx-md", testid="stMarkdownContainer")


def _code_html(text: str) -> str:
    # An HTML parser turns a bare carriage return into a line break; Streamlit
    # sets the text directly, so progress-bar output stays on one line there.
    return f"<div><code>{esc(text).replace(chr(13), '&#13;')}</code></div>"


class Code:
    """Handle for an ``st.code`` block."""

    def __init__(self, pre: ui.html) -> None:
        self._pre = pre
        self._last: str | None = None

    def set(self, text: str, *, stick_to_bottom: bool = False) -> None:
        if text == self._last:
            return
        self._last = text
        self._pre.set_content(_code_html(text))
        if stick_to_bottom:
            ui.run_javascript(
                f"const e = getHtmlElement({self._pre.id}); if (e) e.scrollTop = e.scrollHeight;"
            )


def code(
    text: str,
    *,
    height: int | None = None,
    wrap: bool = False,
    language: str | None = None,
) -> Code:
    """``st.code(language="text")``; with ``height`` the block scrolls inside it."""
    with element_container() as ec:
        if height:
            ec.style(f"height:{height}px;overflow:auto;")
        with el(
            "div", "stx-codeblock stCode" + (" stx-codeblock-fixed" if height else ""),
            testid="stCode",
        ):
            pre = raw(_code_html(text), "stx-wrap" if wrap else "", tag="pre")
    handle = Code(pre)
    handle._last = text
    return handle


def dialog(title: str, icon: str, on_close: Callable[..., Any], *, large: bool = False) -> Element:
    """The card of an ``st.dialog``; build it inside ``ui.dialog()``. Returns the body block."""
    with el(
        "div", "stx-dialog stApp" + (" stx-dialog-large" if large else ""), role="dialog",
        testid="stDialog",
    ):
        raw(
            '<div class="stx-dialog-title"><div class="stx-dialog-icon" data-testid="stDialogIcon">'
            f"<span>{esc(icon)}</span></div>"
            f'<div data-testid="stMarkdownContainer"><p>{esc(title)}</p></div></div>',
            "stx-dialog-header",
        )
        close = raw(
            '<svg viewBox="0 0 10 10" width="10" height="10" aria-hidden="true">'
            '<path d="M1 1l8 8M9 1l-8 8" stroke="currentColor" stroke-width="1.4" '
            'stroke-linecap="round" fill="none"></path></svg>',
            "stx-dialog-close", tag="button", type="button", aria_label="Close",
        )
        close.on("click", on_close)
        with el("div", "stx-dialog-body"):
            with el("div", "stx-vb", testid="stVerticalBlock"):
                with el("div", "stx-lw", testid="stLayoutWrapper"):
                    return el("div", "stx-vb", testid="stVerticalBlock")


def expander(
    label: str,
    *,
    expanded: bool = False,
    on_toggle: Callable[[bool], Any] | None = None,
) -> Element:
    """``st.expander``: returns the body block (enter it).

    A rebuilt region would close an open expander; pass ``expanded`` back from
    ``on_toggle`` to keep it as the browser left it, as Streamlit does.
    """
    with el("div", "stx-lw", testid="stLayoutWrapper"):
        with el("div", "stExpander", testid="stExpander"):
            details = el("details", "stx-expander")
            if expanded:
                details._props["open"] = True
            if on_toggle is not None:
                details.on(
                    "toggle", lambda e: on_toggle(bool(e.args)),
                    js_handler="(e) => emit(e.target.open)",
                )
            with details:
                raw(
                    '<span class="stx-expander-head"><span class="stx-expander-icon">'
                    f"{_EXPANDER_ARROW_SVG}</span><div class=\"stx-expander-label\">"
                    '<div data-testid="stMarkdownContainer" class="stx-md-small">'
                    f"<p>{inline_md(label)}</p></div></div></span>",
                    tag="summary",
                )
                with el("div", "stx-expander-body", testid="stExpanderDetails"):
                    return el("div", "stx-vb", testid="stVerticalBlock")


def popover(label: str, *, key: str | None = None, stretch: bool = False) -> Element:
    """``st.popover``: content width, or ``stretch`` for ``use_container_width``."""
    wrapper_cls = "stx-lw" if stretch else "stx-lw stx-lw-content"
    with el("div", f"{wrapper_cls} {_key_class(key)}".strip(), testid="stLayoutWrapper"):
        with el("div", "stx-w100", testid="stPopover"):
            with el("div"):
                with el(
                    "button", "stx-btn", kind="secondary", testid="stPopoverButton",
                    type="button",
                ):
                    raw(
                        '<div class="stx-btn-inner"><span class="stx-btn-label">'
                        '<div data-testid="stMarkdownContainer" class="stx-md-small">'
                        f"<p>{esc(label)}</p></div></span></div>"
                        f'<div class="stx-pop-chev" aria-hidden="true">{_EXPAND_SVG}</div>',
                        "stx-pop-inner",
                    )
                    menu_cls = "stx-menu stx-popover" + (" stx-popover-stretch" if stretch else "")
                    with ui.menu().classes(menu_cls):
                        return el("div", "stx-vb", testid="stVerticalBlock")


def iframe(url: str, *, height: int | None = None) -> Element:
    """``st.iframe(url, height="stretch")``, or a fixed ``height`` in pixels."""
    if height is not None:
        with element_container():
            return el(
                "iframe", "stx-iframe stx-iframe-fixed", src=url, testid="stIFrame",
                allowfullscreen=True,
            ).style(f"height:{height}px")
    with element_container(stretch=True):
        return el("iframe", "stx-iframe", src=url, testid="stIFrame", allowfullscreen=True)


def link_button(
    label: str,
    url: str,
    *,
    key: str | None = None,
    width: str = "stretch",
    disabled: bool = False,
    help: str | None = None,  # noqa: A002 - mirrors st.link_button
    icon: str | None = None,
) -> None:
    """``st.link_button``: a button-styled link that opens in a new tab.

    ``icon`` names a Material symbol drawn before the label (``open_in_new``).
    """
    with element_container(key, width=width):
        with el("div", "stx-w100", testid="stLinkButton"):
            attrs = {} if disabled else {"href": url, "target": "_blank", "rel": "noreferrer"}
            link = el(
                "a", "stx-btn stx-link-btn" + (" stx-link-btn-disabled" if disabled else ""),
                kind="secondary", testid="stBaseLinkButton-secondary", **attrs,
            )
            if disabled:
                link._props["disabled"] = True
                link._props["aria-disabled"] = "true"
            with link:
                raw(Button._label_html(label, icon), "stx-btn-inner")
                tooltip(help)


def toggle(
    label: str,
    value: bool = False,
    *,
    key: str | None = None,
    on_change: Callable[[bool], Any] | None = None,
    help: str | None = None,  # noqa: A002 - mirrors st.toggle
) -> None:
    """``st.toggle``: a checkbox drawn as a switch."""
    state = {"value": bool(value)}
    with element_container(key, width="content"):
        root = el(
            "div", "stx-checkbox stx-toggle" + (" stx-check-on" if value else ""),
            testid="stCheckbox",
        )
        with root:
            with el("label", data_baseweb="checkbox") as lab:
                with el("div", "stx-toggle-track"):
                    el("div", "stx-toggle-knob")
                with el("div", "stx-check-label"):
                    with el("div", "stx-check-label-inner", testid="stWidgetLabel"):
                        raw(
                            f"<p>{inline_md(esc(label))}</p>", "stx-md-small",
                            testid="stMarkdownContainer",
                        )
                        if help:
                            with el("span", "stx-help"):
                                _help_icon(help)

    def flip() -> None:
        state["value"] = not state["value"]
        root.classes(
            add="stx-check-on" if state["value"] else "",
            remove="" if state["value"] else "stx-check-on",
        )
        if on_change is not None:
            on_change(state["value"])

    lab.on("click", flip, js_handler=_LABEL_CLICK_JS)


def download_button(label: str, path: Any, *, key: str | None = None) -> None:
    """``st.download_button`` for a file on this machine (content width)."""
    with element_container(key, width="content"):
        with el("div", "stDownloadButton stx-w100", testid="stDownloadButton"):
            with el("div", "stx-btn-wrap"):
                btn = el(
                    "button", "stx-btn", kind="secondary", testid="stBaseButton-secondary",
                    type="button",
                )
                with btn:
                    raw(Button._label_html(label), "stx-btn-inner")
    btn.on("click", lambda _e: ui.download.file(path))


# ``st.json`` is react-json-view with the monokai theme; these are its inline styles.
_JSON_TEXT = "rgb(249, 248, 245)"
_JSON_BRACE = f"display: inline-block; cursor: pointer; font-weight: bold; color: {_JSON_TEXT};"
_JSON_ROW = "padding: 3px 5px 3px 20px; border-left: 1px solid rgb(73, 72, 62);"
_JSON_TOGGLE = "this.closest('.object-key-val').classList.toggle('stx-json-collapsed')"
_JSON_ICON = (
    '<svg viewBox="0 0 15 15" fill="currentColor" style="vertical-align: top; '
    'color: %s; height: 1em; width: 1em; padding-left: 2px;"><path d="%s"></path></svg>'
)


def _json_key(key: Any, *, container: bool) -> str:
    quote = '<span style="vertical-align: top;">"</span>'
    inline = "" if container else ' style="display: inline-block;"'
    name = f"<span{inline}>{esc(str(key))}</span>"
    label = (
        f'display: inline-block; color: {_JSON_TEXT}; letter-spacing: 0.5px; '
        "vertical-align: top; opacity: 0.85;"
    )
    colon = (
        f'<span style="display: inline-block; margin: 0px 5px; color: {_JSON_TEXT}; '
        'vertical-align: top;">:</span>'
    )
    if container:
        return (
            f'<span style="{label}"><span class="object-key">{quote}{name}{quote}</span>'
            f"{colon}</span>"
        )
    return f'<span class="object-key" style="{label}">{quote}{name}{quote}</span>{colon}'


def _json_scalar(value: Any) -> str:
    import json as _json

    if isinstance(value, str):
        colour, body = "rgb(253, 151, 31)", (
            '<span class="string-value" style="cursor: default; word-break: break-all;">'
            f"{esc(_json.dumps(value, ensure_ascii=False))}</span>"
        )
    elif isinstance(value, bool):
        colour, body = "rgb(174, 129, 255)", "true" if value else "false"
    elif value is None:
        colour, body = "rgb(244, 191, 117)", "NULL"
    elif isinstance(value, int):
        colour, body = "rgb(204, 102, 51)", str(value)
    elif isinstance(value, float):
        colour, body = "rgb(166, 226, 46)", esc(_json.dumps(value))
    else:
        return _json_scalar(str(value))
    return (
        '<div class="variable-value" style="display: inline-block; padding-right: 6px; '
        f'position: relative;"><div style="display: inline-block; color: {colour};">{body}'
        "</div></div>"
    )


def _json_node(key: Any, value: Any) -> str:
    """One react-json-view row; ``key`` is None for the root."""
    if not isinstance(value, (dict, list, tuple)):
        return (
            f'<div class="variable-row" style="{_JSON_ROW}"><span>'
            f"{_json_key(key, container=False)}</span>{_json_scalar(value)}</div>"
        )
    is_map = isinstance(value, dict)
    items = list(value.items()) if is_map else list(enumerate(value))
    opening, closing = ("{", "}") if is_map else ("[", "]")
    icons = (
        '<span class="expanded-icon">'
        + _JSON_ICON % ("rgb(102, 217, 239)", "M0 5l6 6 6-6z")
        + '</span><span class="collapsed-icon">'
        + _JSON_ICON % ("rgb(174, 129, 255)", "M0 14l6-6-6-6z")
        + "</span>"
    )
    label = "<span></span>" if key is None else _json_key(key, container=True)
    head = (
        f'<span><span style="display: inline-block; cursor: pointer;" onclick="{_JSON_TOGGLE}">'
        f'<div class="icon-container" style="display: inline-block; width: 17px;">{icons}</div>'
        f'{label}<span style="{_JSON_BRACE}">{opening}</span></span></span>'
    )
    body = ""
    if items:
        rows = "".join(_json_node(name, item) for name, item in items)
        body = (
            '<div class="pushed-content object-container"><div class="object-content" '
            f'style="margin-left: 6px;">{rows}</div></div>'
            '<div class="node-ellipsis" style="display: inline-block; color: rgb(253, 151, 31); '
            f'font-size: 18px; line-height: 10px; cursor: pointer;" onclick="{_JSON_TOGGLE}">'
            "...</div>"
        )
    brace = (
        f'<span class="brace-row"><span style="{_JSON_BRACE}" onclick="{_JSON_TOGGLE}">'
        f"{closing}</span></span>"
    )
    classes = "object-key-val" if items else "object-key-val stx-json-collapsed"
    style = "" if key is None else f' style="{_JSON_ROW}"'
    return f'<div class="{classes}"{style}>{head}{body}{brace}</div>'


def json_block(value: Any) -> None:
    """``st.json(value, expanded=True)``: the collapsible tree, without its copy buttons."""
    with element_container():
        with el("div", "stJson", testid="stJson"):
            raw(
                '<div class="pretty-json-container object-container"><div class="object-content">'
                f"{_json_node(None, value)}</div></div>",
                "react-json-view stx-json",
            )


@functools.lru_cache(maxsize=1)
def _plotly_template() -> dict:
    """The Plotly template Streamlit's dark theme applies, read off a live Streamlit chart."""
    import json as _json

    path = Path(__file__).parent / "static" / "plotly_theme.json"
    return _json.loads(path.read_text(encoding="utf-8"))


def plotly_chart(figure: Any, *, key: str | None = None, mode_bar: bool = True) -> None:
    """``st.plotly_chart(figure, use_container_width=True)`` at the figure's own height."""
    spec = figure.to_plotly_json()
    layout = spec.setdefault("layout", {})
    height = int(layout.get("height") or 450)
    # Streamlit swaps the figure's template for its own theme.
    layout["template"] = _plotly_template()
    spec["config"] = {"displayModeBar": bool(mode_bar), "responsive": True}
    with element_container(key):
        with el("div", "stPlotlyChart", testid="stPlotlyChart").style(
            f"width:100%;height:{height}px"
        ):
            ui.plotly(spec).style("width:100%;height:100%")


def text(value: str) -> None:
    """``st.text``: body font, whitespace preserved, content width."""
    with element_container(left=True, width="content"):
        raw(f"<span>{esc(value)}</span>", "stx-text", testid="stText")


def toast(message: str, icon: str | None = None, *, long: bool = False) -> None:
    ui.notify(
        f"{icon} {message}" if icon else message,
        position="top-right",
        classes="stx-toast",
        timeout=10000 if long else 4000,
        html=False,
    )
