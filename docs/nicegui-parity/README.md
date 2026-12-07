# NiceGUI dashboard vs Streamlit dashboard: layout comparison

`dfc-dashboard-ng` (`src/dual_flexiv_control/nicegui_dashboard/`) is meant to
look exactly like the Streamlit dashboard (`dashboard/app.py`). This folder
holds the tool that checks that and its results.

## How it is measured

`measure.py` loads both pages in headless Chrome at the same window size and
reads, through the DevTools protocol, the bounding box and computed style
(font, colour, background, opacity, padding, border, radius) of every Streamlit
layout node. The NiceGUI page reproduces Streamlit's block structure (same
`data-testid` values and `st-key-<key>` classes), so a node has the same
identity on both sides: `<nearest key>/<testid>#<n>`. Zero-area nodes are
skipped. A node is "off" when x, y, width or height differs by more than 2 px.

Both dashboards were attached to the same simulated session daemon
(`rig=right_wrist runtime.sim=true`; `bimanual` used a second one), dark theme,
Streamlit 1.58, NiceGUI 4.1.

```
python docs/nicegui-parity/measure.py \
    --streamlit http://127.0.0.1:8503 --nicegui http://127.0.0.1:8502 \
    --sizes 1920x1080,1440x900 --out docs/nicegui-parity/results --name viewing
```

`--tab`, `--mode`, `--select KEY=OPTION` and `--expand LABEL` put both pages in
the same state first. `--click KEY` presses a button and can start or stop a
run: sim only.

## Results

`results/<state>-<size>.md` has the full table, `results/<state>-<size>.jpg`
the screenshots (Streamlit left, NiceGUI right, half scale).

| state | window | nodes | off by >2 px | largest (px) | style differences | only in Streamlit | only in NiceGUI |
|---|---|---:|---:|---:|---:|---:|---:|
| viewing | 1920x1080 | 341 | 0 | 0 | 0 | 0 | 0 |
| viewing | 1440x900 | 341 | 0 | 0 | 0 | 0 | 0 |
| task-selected | 1920x1080 | 341 | 0 | 0 | 0 | 0 | 0 |
| task-selected | 1440x900 | 341 | 0 | 0 | 0 | 0 | 0 |
| collecting (active collection) | 1920x1080 | 351 | 0 | 0 | 0 | 0 | 0 |
| collecting | 1440x900 | 351 | 0 | 0 | 0 | 0 | 0 |
| eval (active eval) | 1920x1080 | 370 | 0 | 0 | 0 | 0 | 0 |
| eval | 1440x900 | 370 | 0 | 0 | 0 | 0 | 0 |
| history (expander open) | 1920x1080 | 338 | 0 | 0 | 0 | 0 | 0 |
| history | 1440x900 | 338 | 0 | 0 | 0 | 0 | 0 |
| logs tab | 1920x1080 | 347 | 0 | 0 | 0 | 0 | 0 |
| logs tab | 1440x900 | 347 | 0 | 0 | 0 | 0 | 0 |
| cameras tab | 1920x1080 | 330 | 6 | 940.4 | 0 | 0 | 0 |
| cameras tab | 1440x900 | 330 | 6 | 670.4 | 0 | 0 | 0 |
| bimanual rig, viewing | 1920x1080 | 387 | 0 | 0 | 0 | 0 | 0 |
| bimanual rig, viewing | 1440x900 | 387 | 0 | 0 | 0 | 0 | 0 |
| calibrate (placeholder) | 1920x1080 | 185 | 148 | 1014.9 | 17 | 212 | 0 |
| calibrate (placeholder) | 1440x900 | 185 | 148 | 1388 | 17 | 212 | 0 |
| storage tab (placeholder) | 1920x1080 | 321 | 0 | 0 | 0 | 150 | 1 |
| policy learning tab (placeholder) | 1920x1080 | 322 | 1 | 84 | 0 | 85 | 0 |

Also compared by hand, outside the tables: the run-failure dialog (card
position and size, header, error alert, caption, 520 px log box, Close button:
identical boxes and colours) and the button tooltip (padding, colours, radius,
shadow and maximum width copied from Streamlit's).

## Differences that remain

- **Cameras tab.** Structure and styles match. The six nodes that differ are
  the image and what sits under it: Streamlit's `st.image` does not load in
  headless Chrome (its media URL is replaced every refresh, so the test browser
  shows a broken 25.6 px image), while the NiceGUI MJPEG stream does load. Both
  images are `width: 100%; height: auto`, so a loaded Streamlit frame has the
  same box. This was not measured with a loaded Streamlit frame.
- **Calibrate, Storage, Policy Learning.** Not ported. Each shows a labelled
  "not ported yet. Use the Streamlit dashboard for this panel." box in the
  panel's slot. In Calibrate mode the rest of the left column sits higher than
  in Streamlit because the placeholder is shorter than the calibration panel.
- **History list.** It is kept per dashboard process (as in Streamlit), so two
  dashboards started at different times list different runs.
- **Overlays.** Dropdown menus, tooltips, toasts and the dialog are Quasar
  overlays restyled to Streamlit's measured values, not baseweb. Select menus
  have no type-to-filter. Tooltip placement and toast styling were not measured
  against Streamlit.
- **Icons.** The expander arrow is an inline SVG, not the Material Symbols
  glyph.
- **Not measured.** The `down` / `starting` session states, FACTR leader cards
  (the sim rigs have none), the skill row with real skills, and hover/focus
  states.
