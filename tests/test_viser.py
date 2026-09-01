"""Stream-boundary and backend-neutral checks for the primary Viser viewer."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np


def test_primary_visualization_rates():
    from dual_flexiv_control.plotly_dash.consumer import DEFAULT_PLOT_RATE_HZ
    from dual_flexiv_control.viser.consumer import DEFAULT_VIEWER_RATE_HZ

    assert DEFAULT_VIEWER_RATE_HZ == 3.0
    assert DEFAULT_PLOT_RATE_HZ == 3.0


def test_viewer_metadata_prefers_active_dfc_factr_urdf(tmp_path, monkeypatch):
    from dual_flexiv_control.viser import service

    package = tmp_path / "src" / "factr_teleop" / "factr_teleop"
    (package / "urdf").mkdir(parents=True)
    selected = package / "urdf" / "partial-left.urdf"
    selected.write_text("<robot name='partial'/>")
    cfg = SimpleNamespace(
        cameras={},
        factr=SimpleNamespace(
            launch=SimpleNamespace(workdir=str(tmp_path)),
            servers={"left": SimpleNamespace()},
            leaders={
                "left": SimpleNamespace(leader_urdf="partial-left.urdf")
            },
        ),
    )
    monkeypatch.setattr(service, "compose_config", lambda _overrides: cfg)

    actual_cfg, cameras, urdfs = service._viewer_metadata()

    assert actual_cfg is cfg
    assert cameras == {}
    assert urdfs == {"left": selected.resolve()}


def test_live_viser_client_hides_only_the_control_panel(tmp_path):
    from dual_flexiv_control.viser.client import BACKGROUND_LABEL_PREFIX
    from dual_flexiv_control.viser.client import HIDDEN_PANEL_LABEL
    from dual_flexiv_control.viser.client import _hidden_client_root

    source = tmp_path / "source"
    source.mkdir()
    (source / "index.html").write_text(
        "<html><head></head><body><div id='root'></div></body></html>"
    )
    (source / "future-asset.js").write_text("export {};")

    root = _hidden_client_root(source, tmp_path / "cache")
    html = (root / "index.html").read_text()
    assert HIDDEN_PANEL_LABEL in html
    assert BACKGROUND_LABEL_PREFIX in html
    assert "MutationObserver" in html
    assert "dfc-viser-scene-canvas" in html
    assert "--dfc-viser-background" in html
    assert 'element.style.touchAction !== "none"' in html
    assert ".getContext(" not in html
    assert 'setProperty("display", "none", "important")' in html
    assert (root / "future-asset.js").read_text() == "export {};"


def test_visualizer_backgrounds_match_dashboard_session_colors():
    from dual_flexiv_control.visualization.theme import session_background

    assert session_background("viewing") == "#0e1117"
    assert session_background("collection") == "#181d27"
    assert session_background("eval") == "#211627"
    assert session_background("skill") == "#16271d"
    assert session_background("saving", "eval") == "#211627"


def test_visualization_contract_covers_all_follower_and_factr_telemetry():
    from dual_flexiv_control.interfaces.factr.interface import TELEMETRY_SCALAR_FIELDS
    from dual_flexiv_control.interfaces.factr.interface import TELEMETRY_VECTOR_FIELDS
    from dual_flexiv_control.proprio import GRIPPER_STATE_SIGNAL
    from dual_flexiv_control.proprio import PROPRIO_SIGNALS
    from dual_flexiv_control.visualization.schema import default_stream_names

    names = set(default_stream_names())
    for side in ("left", "right"):
        assert {f"{side}/{signal}" for signal in PROPRIO_SIGNALS} <= names
        assert f"{side}/{GRIPPER_STATE_SIGNAL}" in names
        assert f"factr/{side}" in names
        assert {
            f"factr/telemetry/{side}/{field}"
            for field in TELEMETRY_VECTOR_FIELDS + TELEMETRY_SCALAR_FIELDS
        } <= names
        assert f"eval/{side}/raw_prediction" in names
        assert f"eval/{side}/q_horizon" in names
        assert f"eval/{side}/eef_horizon" in names
    assert "eval/policy_comm" in names


def test_scene_and_plot_consumers_subscribe_only_to_their_inputs():
    from dual_flexiv_control.visualization.schema import plot_stream_names
    from dual_flexiv_control.visualization.schema import scene_stream_names

    scene = set(scene_stream_names(camera_names=("static",)))
    plots = set(plot_stream_names())
    assert "left/q" in scene & plots
    assert "left/dq" in plots - scene
    assert "eval/policy_comm" in plots - scene
    assert "eval/left/raw_prediction" in plots - scene
    assert "eval/left/q_horizon" in scene & plots
    assert "eval/left/eef_horizon" in scene & plots
    assert "cam/static/depth" in scene - plots


def test_dashboard_import_keeps_rerun_sdk_lazy():
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import dual_flexiv_control.dashboard.app; "
            "raise SystemExit(int('rerun' in sys.modules))",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr


def test_run_registry_does_not_own_a_telemetry_mirror():
    from dual_flexiv_control.dashboard.runner import RunRegistry

    class Manager:
        pass

    registry = RunRegistry(manager=Manager())
    assert not hasattr(registry, "_mirror")


def test_neutral_fk_and_mount_are_finite_and_mirrored():
    from dual_flexiv_control.visualization import geometry

    q = np.zeros(7)
    left = geometry.fk_world_eef("left", q)
    right = geometry.fk_world_eef("right", q)
    assert np.isfinite(left).all() and np.isfinite(right).all()
    assert right[0] - left[0] > geometry.MOUNT_SEP_M + 0.5
    np.testing.assert_allclose(
        geometry.mount_world_point("left", np.zeros(3)),
        geometry.MOUNTS["left"]["translation"],
    )


def test_calibration_target_survives_policy_target_clear():
    """The 3 Hz non-eval tick must not erase the selected calibration pose."""
    from dual_flexiv_control.viser.scene import RobotScene

    class Model:
        def __init__(self):
            self.visible = False
            self.q = None

        def update(self, q):
            self.q = np.asarray(q)

    scene = object.__new__(RobotScene)
    scene.target = {"left": Model(), "right": Model()}
    scene.calibration = {"left": Model(), "right": Model()}
    scene._tips = {}
    scene._traces = {}

    target = np.arange(7, dtype=float)
    scene.show_calibration("left", target)
    assert scene.calibration["left"].visible
    assert not scene.calibration["right"].visible
    np.testing.assert_array_equal(scene.calibration["left"].q, target)

    scene.clear_targets()
    assert scene.calibration["left"].visible

    scene.clear_calibration()
    assert not scene.calibration["left"].visible


def test_collection_phase_renders_start_qpos_as_target():
    """Collection's start-qpos stream drives the same purple target ghost."""
    from dual_flexiv_control.viser.consumer import ViserConsumer

    class Scene:
        def __init__(self):
            self.targets = None
            self.cleared = False

        def update_followers(self, values):
            pass

        def update_commands(self, values):
            pass

        def update_factr(self, values):
            pass

        def update_targets(self, targets, followers, **kwargs):
            self.targets = targets

        def clear_targets(self):
            self.cleared = True

        def update_depth(self, points, colors):
            pass

    target = np.linspace(-0.3, 0.3, 7)
    view = SimpleNamespace(scene=Scene())
    consumer = object.__new__(ViserConsumer)
    consumer.factr_max_age_s = 0.5
    consumer.cameras = {}
    consumer._render_scene(
        view,
        {"eval/left/q_horizon": (target, 1, SimpleNamespace())},
        {},
        {"phase": "collection"},
    )

    np.testing.assert_allclose(view.scene.targets["left"], target)
    assert not view.scene.cleared


def test_viser_model_scale_is_applied_to_meshes_and_kinematics(monkeypatch):
    """Viser frame scale is cosmetic, so model scaling must be explicit."""
    from dual_flexiv_control.visualization import geometry
    from dual_flexiv_control.viser import scene as scene_module

    class Handle:
        def __init__(self, name, **kwargs):
            self.name = name
            self.position = kwargs.get("position", (0.0, 0.0, 0.0))
            self.wxyz = kwargs.get("wxyz", (1.0, 0.0, 0.0, 0.0))
            self.visible = kwargs.get("visible", True)

    class FakeScene:
        def __init__(self):
            self.frames = {}
            self.mesh_scales = {}

        def add_frame(self, name, *args, **kwargs):
            assert "scale" not in kwargs
            handle = Handle(name, **kwargs)
            self.frames[name] = handle
            return handle

        def add_mesh_trimesh(self, name, mesh, *, scale=1.0, **kwargs):
            self.mesh_scales[name] = scale
            return Handle(name, **kwargs)

        def add_mesh_simple(self, name, vertices, faces, *, scale=1.0, **kwargs):
            self.mesh_scales[name] = scale
            return Handle(name, **kwargs)

    fake_mesh = SimpleNamespace(
        vertices=np.zeros((3, 3)),
        faces=np.asarray(((0, 1, 2),)),
        copy=lambda: None,
    )
    fake_mesh.copy = lambda: fake_mesh
    monkeypatch.setattr(
        scene_module, "_load_mesh", lambda _path, _decimation=1: fake_mesh
    )

    visual = geometry.Visual(
        "ring",
        geometry.URDF_PATH.parent.parent / "meshes/Rizon4s/visual/ring.obj",
        (0.0, 0.0, -0.0025),
        (0.0, 0.0, 0.0),
        (0.062, 0.062, 0.002),
    )
    chain = (
        geometry.Link(
            "flange",
            (0.1, 0.2, 0.3),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            None,
            (visual,),
        ),
    )
    fake_scene = FakeScene()
    model = scene_module.RobotModel(
        SimpleNamespace(scene=fake_scene),
        "/robot/test",
        chain,
        {
            "translation": (1.0, 2.0, 3.0),
            "quat_xyzw": (0.0, 0.0, 0.0, 1.0),
        },
        scale=2.0,
        follower_gripper=True,
    )

    np.testing.assert_allclose(model.frames[0].position, (0.2, 0.4, 0.6))
    np.testing.assert_allclose(
        fake_scene.frames["/robot/test/flange/visual/ring"].position,
        (0.0, 0.0, -0.005),
    )
    assert fake_scene.mesh_scales["/robot/test/flange/visual/ring/mesh"] == (
        0.124,
        0.124,
        0.004,
    )
    assert fake_scene.mesh_scales[
        "/robot/test/flange/visual/grav_gripper/mesh"
    ] == (0.002, 0.002, 0.002)


def test_factr_mesh_repair_preserves_bounds_and_is_disk_cached(
    tmp_path, monkeypatch
):
    import trimesh

    from dual_flexiv_control.viser import scene as scene_module

    source = tmp_path / "factr.stl"
    # Dense coplanar tessellation resembles the redundant faces in exported
    # CAD while retaining a known box silhouette for bounds validation.
    dense = trimesh.creation.box()
    for _ in range(5):
        dense = dense.subdivide()
    dense.export(source)
    monkeypatch.setenv("DFC_VISER_MESH_CACHE", str(tmp_path / "cache"))
    scene_module._load_mesh.cache_clear()

    original = trimesh.load(source, force="mesh", process=False)
    simplified = scene_module._load_mesh(
        source, scene_module.FACTR_MESH_DECIMATION_FACTOR
    )
    assert (
        len(original.faces) / len(simplified.faces)
        >= scene_module.FACTR_MESH_DECIMATION_FACTOR
    )
    np.testing.assert_allclose(simplified.extents, original.extents, rtol=0.03)
    assert list((tmp_path / "cache").glob("factr-*.npz"))

    # Clear only the in-memory cache; the second load must use the persistent
    # result rather than invoking the decimator again.
    scene_module._load_mesh.cache_clear()
    monkeypatch.setattr(
        trimesh.convex,
        "convex_hull",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("disk cache was not used")
        ),
    )
    cached = scene_module._load_mesh(
        source, scene_module.FACTR_MESH_DECIMATION_FACTOR
    )
    assert len(cached.faces) == len(simplified.faces)


def test_factr_mesh_repair_retains_high_resolution_detail():
    import trimesh

    from dual_flexiv_control.viser import scene as scene_module

    body = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    # Its 8e-6 volume fraction is representative of the smaller FACTR CAD
    # shells retained by the ~50k-triangle leader setting.
    detail = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    combined = trimesh.util.concatenate((body, detail))

    repaired = scene_module._repair_for_viewer(combined)

    assert len(repaired.split(only_watertight=False)) == 2


def test_live_factr_model_uses_original_high_fidelity_cad(monkeypatch):
    from dual_flexiv_control.visualization import geometry
    from dual_flexiv_control.viser import scene as scene_module

    models = {}

    class Model:
        def __init__(self, _server, root, _chain, _mount, *, visible=True, **kwargs):
            self.visible = visible
            models[root] = kwargs

        def update(self, _q):
            pass

    class Scene:
        def set_up_direction(self, *_args, **_kwargs):
            pass

        def add_grid(self, *_args, **_kwargs):
            pass

        def add_glb(self, *_args, **_kwargs):
            pass

        def add_label(self, *_args, **kwargs):
            return SimpleNamespace(visible=kwargs.get("visible", True))

    monkeypatch.setattr(scene_module, "RobotModel", Model)
    monkeypatch.setattr(geometry, "parse_chain", lambda *_args: ())
    monkeypatch.setattr(geometry, "localize_factr_base_meshes", lambda chain: chain)

    scene_module.RobotScene(
        SimpleNamespace(scene=Scene()),
        {"left": SimpleNamespace(), "right": SimpleNamespace()},
    )

    assert scene_module.FACTR_LIVE_MESH_DECIMATION_FACTOR == 1
    for side in ("left", "right"):
        assert models[f"/robot/{side}/factr"]["mesh_decimation"] == 1


def test_plot_grid_restores_left_right_columns_and_policy_row():
    from dual_flexiv_control.visualization.schema import StreamRoute
    from dual_flexiv_control.plotly_dash.view import plot_grid_order

    assert plot_grid_order(StreamRoute("proprio", "left", "eef"), "eef") == 0
    assert plot_grid_order(StreamRoute("proprio", "right", "eef"), "eef") == 1
    assert plot_grid_order(StreamRoute("proprio", "left", "q"), "q") == 2
    assert plot_grid_order(StreamRoute("proprio", "right", "q"), "q") == 3
    assert plot_grid_order(StreamRoute("factr", "left", "leader"), "q") == 0
    assert plot_grid_order(StreamRoute("factr", "right", "leader"), "q") == 1
    assert plot_grid_order(StreamRoute("policy", None, "packets"), "packets") == 0
    assert plot_grid_order(
        StreamRoute("policy", None, "latency_ms"), "latency_ms"
    ) == 1


def test_plot_cards_are_responsive_without_capturing_page_scroll():
    from dual_flexiv_control.plotly_dash.view import PLOT_HEIGHT_PX
    from dual_flexiv_control.plotly_dash.view import PLOT_SPECS
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.plotly_dash.view import create_dash_app

    app = create_dash_app(PlotStore(), 3.0)
    graphs = []

    def visit(component):
        if getattr(component, "id", None) in {spec.graph_id for spec in PLOT_SPECS}:
            graphs.append(component)
        children = getattr(component, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                visit(child)
        elif children is not None:
            visit(children)

    visit(app.layout)
    assert len(graphs) == len(PLOT_SPECS)
    assert all(graph.style == {"height": f"{PLOT_HEIGHT_PX}px"} for graph in graphs)
    assert all(graph.config["scrollZoom"] is False for graph in graphs)


def test_plot_properties_are_grouped_in_collapsible_hamburger_sections():
    from dual_flexiv_control.plotly_dash.view import PLOT_SECTIONS
    from dual_flexiv_control.plotly_dash.view import PLOT_SPECS
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.plotly_dash.view import create_dash_app

    app = create_dash_app(PlotStore(), 20.0)
    details = []

    def visit(component):
        if getattr(component, "className", None) == "plot-section":
            details.append(component)
        children = getattr(component, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                visit(child)
        elif children is not None:
            visit(children)

    visit(app.layout)
    assert len(details) == sum(len(sections) for sections in PLOT_SECTIONS.values())
    assert sum(bool(section.open) for section in details) == len(PLOT_SECTIONS)
    assert {section.id for section in details} >= {
        "follower-section-joint-readings",
        "leader-section-joint-readings",
        "leader-section-torque-current",
        "leader-section-gains-state",
        "policy-section-predictions",
        "policy-section-communications",
    }
    section_signals = {
        tab: [signal for _, _, signals in sections for signal in signals]
        for tab, sections in PLOT_SECTIONS.items()
    }
    for tab, signals in section_signals.items():
        assert len(signals) == len(set(signals))
        assert set(signals) == {
            spec.route.signal for spec in PLOT_SPECS if spec.tab == tab
        }


def test_plot_section_asset_resizes_graphs_when_a_group_opens():
    from pathlib import Path

    script = (
        Path(__file__).parents[1]
        / "src/dual_flexiv_control/plotly_dash/assets/sections.js"
    ).read_text()

    assert 'addEventListener("toggle"' in script
    assert "window.Plotly.Plots.resize" in script
    assert "MutationObserver" in script


def test_plot_view_has_a_live_following_time_scrubber():
    from dual_flexiv_control.plotly_dash.view import PLOT_CARD_HEIGHT_PX
    from dual_flexiv_control.plotly_dash.view import PLOT_SPECS
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.plotly_dash.view import create_dash_app

    app = create_dash_app(PlotStore(), 20.0)
    components = {}

    def visit(component):
        component_id = getattr(component, "id", None)
        if component_id:
            components[component_id] = component
        children = getattr(component, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                visit(child)
        elif children is not None:
            visit(children)

    visit(app.layout)
    assert components["scrub-live"].value == ["live"]
    assert components["time-scrubber"].disabled is True
    assert components["time-scrubber"].updatemode == "mouseup"
    assert "drag_value" in components["time-scrubber"].available_properties
    assert components["time-scrubber"].step == 0.001
    assert components["scrub-time-label"].children == "0.000 s"

    cards = []
    readouts = []

    def find_readouts(component):
        if getattr(component, "className", None) == "plot-card":
            cards.append(component)
        if getattr(component, "className", None) == "plot-current-value":
            readouts.append(component)
        children = getattr(component, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                find_readouts(child)
        elif children is not None:
            find_readouts(children)

    find_readouts(app.layout)
    assert len(cards) == len(PLOT_SPECS)
    assert len(readouts) == len(PLOT_SPECS)
    assert all(card.style == {"height": f"{PLOT_CARD_HEIGHT_PX}px"} for card in cards)
    assert all(readout.children == "waiting for samples" for readout in readouts)


def test_plot_scrubber_text_is_white_in_every_slider_state():
    from pathlib import Path

    styles = (
        Path(__file__).parents[1]
        / "src/dual_flexiv_control/plotly_dash/assets/style.css"
    ).read_text()

    assert ".scrub-slider .dash-slider-mark" in styles
    assert ".dash-slider-root[data-disabled] .dash-slider-mark" in styles
    assert ".scrub-slider .dash-slider-tooltip" in styles
    assert ".scrub-slider .dash-range-slider-input" in styles
    assert "-webkit-text-fill-color: #ffffff !important;" in styles
    assert ".scrub-time-label {\n  color: #ffffff;" in styles
    assert ".dash-slider-root[data-disabled] .dash-slider-range" in styles
    assert "background-color: #78c7ff !important;" in styles


def test_plot_double_click_asset_supports_fullscreen_and_escape():
    from pathlib import Path

    assets = (
        Path(__file__).parents[1]
        / "src/dual_flexiv_control/plotly_dash/assets"
    )
    script = (assets / "fullscreen.js").read_text()
    styles = (assets / "style.css").read_text()

    assert 'plot.on("plotly_doubleclick"' in script
    assert 'event.key === "Escape"' in script
    assert "card.requestFullscreen()" in script
    assert 'addEventListener("fullscreenchange"' in script
    assert "Plotly.relayout" in script
    assert ".plot-card.plot-card-fullscreen" in styles
    assert "height: 100vh !important" in styles


def test_plot_scrubber_asset_synchronizes_the_playhead_across_mounted_plots():
    from pathlib import Path

    assets = (
        Path(__file__).parents[1]
        / "src/dual_flexiv_control/plotly_dash/assets"
    )
    script = (assets / "scrubber.js").read_text()

    assert "window.dfcSetScrubTime" in script
    assert "window.Plotly.relayout" in script
    assert "scrub-playhead" in script
    assert "MutationObserver" in script
    assert "sampleIndexAtOrBefore" in script
    assert "Number(xValues[0]) > time" in script
    assert 'querySelector(".plot-current-value")' in script
    assert 'values.join("  ·  ")' in script


def test_plot_store_returns_only_incremental_samples_and_resets_per_run():
    from dual_flexiv_control.plotly_dash.view import PlotStore

    store = PlotStore()
    store.attach("run-a")
    assert store.append("follower/left/q", np.arange(7), 1_000_000_000)
    first = store.snapshot()
    point = first["series"]["follower/left/q"]
    assert point["version"] == 1
    assert "follower/left/q" in first["available"]
    np.testing.assert_array_equal(point["y"], np.arange(7)[None, :])
    assert "follower/left/q" not in store.snapshot({"follower/left/q": 1})["series"]

    store.attach("run-b")
    reset = store.snapshot()
    assert reset["epoch"] != first["epoch"]
    assert reset["run_id"] == "run-b"
    assert reset["available"] == []
    assert reset["series"] == {}


def test_plot_store_returns_every_pending_stream_sample():
    from dual_flexiv_control.plotly_dash.view import PlotStore

    store = PlotStore()
    store.attach("run")
    sample_count = 8
    for index in range(sample_count):
        assert store.append(
            "leader/left/q", np.full(7, index), 1_000_000_000 + index
        )

    series = store.snapshot()["series"]["leader/left/q"]
    assert len(series["x"]) == sample_count
    assert series["version"] == sample_count
    np.testing.assert_array_equal(
        series["y"][:, 0],
        np.arange(sample_count),
    )


def test_plot_consumer_drains_every_fresh_ring_sample_once():
    from dual_flexiv_control.plotly_dash.consumer import PlotlyDashConsumer
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.streams.ring import Samples

    class Reader:
        capacity = 8

        def __init__(self, samples):
            self.samples = samples

        def last(self, count):
            assert count == self.capacity
            return self.samples

    def batch(start, stop):
        seq = np.arange(start, stop, dtype=np.int64)
        return Samples(
            data=np.repeat(seq[:, None], 7, axis=1).astype(float),
            t_ns=1_000_000_000 + seq,
            seq=seq,
        )

    store = PlotStore()
    store.attach("run")
    reader = Reader(batch(10, 15))
    last_seq = {}

    PlotlyDashConsumer._consume_stream("left/q", reader, store, last_seq)
    first = store.snapshot()["series"]["follower/left/q"]
    np.testing.assert_array_equal(first["y"][:, 0], np.arange(10, 15))
    assert last_seq == {"left/q": 14}

    # The overlapping ring snapshot repeats old rows, but only the new suffix
    # is published on the next consumer tick.
    reader.samples = batch(12, 17)
    PlotlyDashConsumer._consume_stream("left/q", reader, store, last_seq)
    fresh = store.snapshot({"follower/left/q": first["version"]})["series"]
    np.testing.assert_array_equal(fresh["follower/left/q"]["y"][:, 0], [15, 16])
    assert last_seq == {"left/q": 16}


def test_plot_store_exposes_the_retained_time_range_for_scrubbing():
    from dual_flexiv_control.plotly_dash.view import PlotStore

    store = PlotStore()
    store.attach("run")
    assert store.append("leader/left/q", np.arange(7), 1_000_000_000)
    assert store.append("leader/left/q", np.arange(7), 1_250_000_000)
    assert store.append("follower/left/q", np.arange(7), 1_500_000_000)

    assert store.snapshot(keys={"leader/left/q"})["time_range"] == {
        "min": 0.0,
        "max": 0.25,
    }
    assert store.snapshot(keys={"follower/left/q"})["time_range"] == {
        "min": 0.5,
        "max": 0.5,
    }


def test_plot_store_streams_evicted_samples_to_disk_and_resumes(tmp_path):
    from dual_flexiv_control.plotly_dash.view import HISTORY_LENGTH
    from dual_flexiv_control.plotly_dash.view import PlotStore

    root = tmp_path / "plot-history"
    key = "leader/left/q"
    start_ns = 10_000_000_000
    period_ns = 50_000_000
    sample_count = HISTORY_LENGTH + 5

    store = PlotStore(root)
    store.attach("run-with-history")
    for index in range(sample_count):
        assert store.append(
            key,
            np.full(7, index, dtype=float),
            start_ns + index * period_ns,
        )
    store.flush()

    # The live deque has evicted five samples, while the slider range and old
    # history remain available from the archive.
    live = store.snapshot(keys={key})
    assert live["series"][key]["x"][0] == 5 * period_ns / 1e9
    assert live["time_range"] == {
        "min": 0.0,
        "max": (sample_count - 1) * period_ns / 1e9,
    }
    old = store.history_snapshot(0.0, span_s=1.0, keys={key})
    assert old["series"][key]["x"][0] == 0.0
    np.testing.assert_array_equal(old["series"][key]["y"][0], np.zeros(7))
    store.close()

    assert len(list(root.glob("*.sqlite3"))) == 1
    resumed = PlotStore(root)
    resumed.attach("run-with-history")
    recovered = resumed.history_snapshot(0.0, span_s=1.0, keys={key})
    assert recovered["time_range"] == live["time_range"]
    np.testing.assert_array_equal(recovered["series"][key]["y"][0], np.zeros(7))

    # Both the elapsed-time origin and series version continue across a clean
    # consumer restart for the same shared-memory run.
    assert resumed.append(
        key,
        np.full(7, sample_count, dtype=float),
        start_ns + sample_count * period_ns,
    )
    newest = resumed.snapshot(keys={key})["series"][key]
    assert newest["version"] == sample_count + 1
    assert newest["x"] == [sample_count * period_ns / 1e9]
    resumed.close()


def test_plot_tab_switch_rebuilds_all_retained_follower_history():
    from dash import no_update

    from dual_flexiv_control.plotly_dash.view import PLOT_SPECS
    from dual_flexiv_control.plotly_dash.view import TAB_EMPTY_MESSAGES
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.plotly_dash.view import create_dash_app

    store = PlotStore()
    store.attach("run")
    history_length = 8
    for index in range(history_length):
        t_ns = 1_000_000_000 + index
        assert store.append("leader/left/q", np.full(7, index), t_ns)
        assert store.append("follower/left/q", np.full(7, index), t_ns)

    app = create_dash_app(store, 20.0)
    callback = next(
        entry["callback"].__wrapped__
        for entry in app.callback_map.values()
        if entry["callback"].__wrapped__.__name__ == "update_plots"
    )
    output_count = len(PLOT_SPECS)
    cursor_index = 2 * output_count + len(TAB_EMPTY_MESSAGES)
    follower_index = next(
        index
        for index, spec in enumerate(PLOT_SPECS)
        if spec.key == "follower/left/q"
    )

    leader_result = callback(0, "leader", None)
    cursor = leader_result[cursor_index]
    assert "follower/left/q" not in cursor["versions"]
    assert leader_result[follower_index] is no_update

    # More follower samples arrive while its graph is unmounted on the Leader tab.
    for index in range(history_length, history_length + 4):
        assert store.append(
            "follower/left/q", np.full(7, index), 1_000_000_000 + index
        )
    leader_result = callback(1, "leader", cursor)
    cursor = leader_result[cursor_index]
    assert "follower/left/q" not in cursor["versions"]

    follower_result = callback(1, "follower", cursor)
    follower_figure = follower_result[follower_index]
    assert len(follower_figure["data"][0]["x"]) == history_length + 4
    np.testing.assert_array_equal(
        follower_figure["data"][0]["y"], np.arange(history_length + 4)
    )

    # A new run has versions starting back at one; its history must replace the
    # mounted figure even though the browser cursor from the previous run is higher.
    cursor = follower_result[cursor_index]
    store.attach("next-run")
    assert store.append("follower/left/q", np.full(7, 99.0), 2_000_000_000)
    next_run_result = callback(2, "follower", cursor)
    next_run_figure = next_run_result[follower_index]
    np.testing.assert_array_equal(next_run_figure["data"][0]["y"], [99.0])


def test_plot_pause_stops_live_extensions_and_scrubs_a_bounded_window():
    from dash import no_update

    from dual_flexiv_control.plotly_dash.view import PLOT_SPECS
    from dual_flexiv_control.plotly_dash.view import TAB_EMPTY_MESSAGES
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.plotly_dash.view import create_dash_app

    store = PlotStore()
    store.attach("run")
    key = "leader/left/q"
    for index in range(10):
        assert store.append(
            key,
            np.full(7, index, dtype=float),
            1_000_000_000 + index * 1_000_000_000,
        )

    app = create_dash_app(store, 20.0)
    callbacks = {
        entry["callback"].__wrapped__.__name__: entry["callback"].__wrapped__
        for entry in app.callback_map.values()
        if hasattr(entry.get("callback"), "__wrapped__")
    }
    update = callbacks["update_plots"]
    scrub = callbacks["scrub_plots"]
    output_count = len(PLOT_SPECS)
    cursor_index = 2 * output_count + len(TAB_EMPTY_MESSAGES)
    plot_index = next(index for index, spec in enumerate(PLOT_SPECS) if spec.key == key)

    live_result = update(0, "leader", None)
    cursor = live_result[cursor_index]
    assert store.append(key, np.full(7, 10.0), 11_000_000_000)

    scrubbed = scrub(2.0, "leader", [], cursor)
    figure = scrubbed[plot_index]
    assert figure is not no_update
    assert figure["layout"]["xaxis"]["range"] == [0.0, 10.0]
    np.testing.assert_array_equal(figure["data"][0]["y"], np.arange(11))
    assert scrubbed[-2] is no_update
    assert scrubbed[-1] is True

    assert store.append(key, np.full(7, 11.0), 12_000_000_000)
    resumed_result = scrub(10.0, "leader", ["live"], cursor)
    resumed = resumed_result[plot_index]
    np.testing.assert_array_equal(resumed["data"][0]["y"], np.arange(12))
    assert resumed_result[-2]["versions"][key] == 12
    assert resumed_result[-1] is False


def test_one_factr_ring_feeds_leader_q_and_gripper_plots():
    from dual_flexiv_control.plotly_dash.consumer import PlotlyDashConsumer
    from dual_flexiv_control.plotly_dash.view import PlotStore

    store = PlotStore()
    store.attach("run")
    PlotlyDashConsumer._append_stream(
        "factr/left", np.arange(8, dtype=float), 10, store
    )
    series = store.snapshot()["series"]
    np.testing.assert_array_equal(
        series["leader/left/q"]["y"], np.arange(7, dtype=float)[None, :]
    )
    np.testing.assert_array_equal(series["leader/left/grip"]["y"], [[7.0]])


def test_measured_follower_gripper_state_feeds_separate_unit_plots():
    from dual_flexiv_control.plotly_dash.consumer import PlotlyDashConsumer
    from dual_flexiv_control.plotly_dash.view import PlotStore

    store = PlotStore()
    store.attach("run")
    PlotlyDashConsumer._append_stream(
        "left/gripper", np.array([0.043, 12.5, 1.0]), 10, store
    )
    series = store.snapshot()["series"]
    np.testing.assert_array_equal(series["follower/left/gripper_width"]["y"], [[0.043]])
    np.testing.assert_array_equal(series["follower/left/gripper_force"]["y"], [[12.5]])
    np.testing.assert_array_equal(series["follower/left/gripper_moving"]["y"], [[1.0]])


def test_policy_horizon_streams_feed_prediction_plots():
    from dual_flexiv_control.plotly_dash.consumer import PlotlyDashConsumer
    from dual_flexiv_control.plotly_dash.view import PlotStore

    store = PlotStore()
    store.attach("eval-run")
    PlotlyDashConsumer._append_stream(
        "eval/left/q_horizon", np.arange(7, dtype=float), 10, store
    )
    PlotlyDashConsumer._append_stream(
        "eval/right/eef_horizon", np.array([0.4, -0.1, 0.7]), 20, store
    )
    PlotlyDashConsumer._append_stream(
        "eval/left/raw_prediction", np.arange(8, dtype=float), 30, store
    )

    series = store.snapshot()["series"]
    np.testing.assert_array_equal(
        series["policy/left/q_horizon"]["y"], np.arange(7, dtype=float)[None, :]
    )
    np.testing.assert_array_equal(
        series["policy/right/eef_horizon"]["y"], [[0.4, -0.1, 0.7]]
    )
    np.testing.assert_array_equal(
        series["policy/left/raw_prediction"]["y"], np.arange(8)[None, :]
    )
