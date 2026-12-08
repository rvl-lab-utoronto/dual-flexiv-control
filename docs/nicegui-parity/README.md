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
| calibrate (`calibrate`) | 1920x1080 | 393 | 0 | 0 | 0 | 0 | 0 |
| calibrate (`calibrate`) | 1440x900 | 393 | 0 | 0 | 0 | 0 | 0 |
| calibrate, expanders open (`calibrate-expanded`) | 1920x1080 | 393 | 0 | 0 | 0 | 0 | 0 |
| calibrate, expanders open (`calibrate-expanded`) | 1440x900 | 393 | 0 | 0 | 0 | 0 | 0 |
| calibrate, other pose (`calibrate-pose`) | 1920x1080 | 393 | 0 | 0 | 0 | 0 | 0 |
| calibrate, other pose (`calibrate-pose`) | 1440x900 | 393 | 0 | 0 | 0 | 0 | 0 |
| storage tab (`storage`) | 1920x1080 | 494 | 0 | 0 | 0 | 0 | 0 |
| storage tab (`storage`) | 1440x900 | 494 | 0 | 0 | 0 | 0 | 0 |
| storage, rollouts selected (`storage-selected`) | 1920x1080 | 507 | 0 | 0 | 0 | 0 | 0 |
| storage, rollouts selected (`storage-selected`) | 1440x900 | 507 | 0 | 0 | 0 | 0 | 0 |
| storage, delete pending (`storage-delete-pending`) | 1920x1080 | 512 | 0 | 0 | 0 | 0 | 0 |
| storage, delete pending (`storage-delete-pending`) | 1440x900 | 512 | 0 | 0 | 0 | 0 | 0 |
| storage, empty recording (`storage-empty-recording`) | 1920x1080 | 380 | 0 | 0 | 0 | 0 | 0 |
| storage, empty recording (`storage-empty-recording`) | 1440x900 | 380 | 0 | 0 | 0 | 0 | 0 |
| storage, eval task (`storage-eval-task`) | 1920x1080 | 502 | 0 | 0 | 0 | 0 | 0 |
| storage, eval task (`storage-eval-task`) | 1440x900 | 502 | 0 | 0 | 0 | 0 | 0 |
| policy learning tab (`policy-learning`) | 1920x1080 | 702 | 0 | 0 | 0 | 0 | 0 |
| policy learning tab (`policy-learning`) | 1440x900 | 702 | 0 | 0 | 0 | 0 | 0 |
| policy learning, launcher form (dataset picked, two base models, registration open) (`policy-learning-form`) | 1920x1080 | 824 | 0 | 0 | 0 | 0 | 0 |
| policy learning, launcher form (dataset picked, two base models, registration open) (`policy-learning-form`) | 1440x900 | 824 | 0 | 0 | 0 | 0 | 0 |
| policy learning, chart open, delete pending, job artifacts open (`policy-learning-history`) | 1920x1080 | 723 | 0 | 0 | 0 | 0 | 0 |
| policy learning, chart open, delete pending, job artifacts open (`policy-learning-history`) | 1440x900 | 723 | 0 | 0 | 0 | 0 | 0 |

The outcome chart on the Policy Learning tab uses the Plotly theme read off the
live Streamlit chart (`static/plotly_theme.json`); a 596 x 330 px crop of the
chart is pixel-identical on both pages.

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
- **Policy Learning data.** The three Policy Learning states were measured against
  synthetic job and policy records (`policy_fixture.py`, loaded through
  `DFC_TRAIN_OUTPUT_ROOT`) and three sim eval rollouts tagged with the fixture
  policy. Not measured: a running local policy server, a checkpoint download in
  progress and a remote (cluster) job card.
- **Policy Learning actions.** Launch, Resume, Register and the local server's
  Launch / Stop were clicked on the NiceGUI page with the training backend's
  submit calls replaced by stubs, once succeeding and once raising: each reached
  the backend with the form's values and showed the same toast or error text as
  the Streamlit code. They were not run against a real training host, and the
  30 s remote job poll was not exercised.
- **View config.** The popover (704 x 646 px) and its JSON tree (rows, colours,
  collapse arrows) match Streamlit's by hand measurement. The tree has no
  per-row copy button.
- **History list.** It is kept per dashboard process (as in Streamlit), so two
  dashboards started at different times list different runs.
- **Overlays.** Dropdown menus, tooltips, toasts and the dialog are Quasar
  overlays restyled to Streamlit's measured values, not baseweb. Select menus
  have no type-to-filter. Tooltip placement and toast styling were not measured
  against Streamlit.
- **Icons.** The expander arrow and the "Open in W&B" icon are inline SVGs, not
  Material Symbols glyphs.
- **Not measured.** The `down` / `starting` session states, FACTR leader cards
  (the sim rigs have none), the skill row with real skills, and hover/focus
  states.
