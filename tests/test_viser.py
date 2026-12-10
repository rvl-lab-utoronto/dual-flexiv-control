"""Stream-boundary and backend-neutral checks for the primary Viser viewer."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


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
    pytest.importorskip("nicegui")
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import dual_flexiv_control.dashboard.page; "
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

        def update_gripper_widths(self, widths):
            self.gripper_widths = dict(widths)

        def update_commands(self, values):
            pass

        def update_wrench(self, eef, wrench):
            self.wrench = dict(wrench)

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
    # The gripper is Flexiv's articulated model (millimetre meshes), scaled with the arm.
    gripper = "/robot/test/flange/gripper/grav_base_link"
    assert fake_scene.mesh_scales[f"{gripper}/visual/visual_0/mesh"] == (0.002, 0.002, 0.002)
    np.testing.assert_allclose(
        fake_scene.frames[f"{gripper}/left_outer_bar"].position, (0.0, -0.065, 0.165))
    assert model.gripper_width is None       # drawn open until a width is measured


def test_the_follower_gripper_is_drawn_at_its_measured_width(monkeypatch):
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

        def add_frame(self, name, *args, **kwargs):
            self.frames[name] = Handle(name, **kwargs)
            return self.frames[name]

        def add_mesh_trimesh(self, name, mesh, **kwargs):
            return Handle(name)

        add_mesh_simple = lambda self, name, vertices, faces, **kwargs: Handle(name)  # noqa: E731

    fake_mesh = SimpleNamespace(vertices=np.zeros((3, 3)), faces=np.asarray(((0, 1, 2),)))
    fake_mesh.copy = lambda: fake_mesh
    monkeypatch.setattr(scene_module, "_load_mesh", lambda _path, _decimation=1: fake_mesh)

    # The model itself: the pads are the measured width apart over the whole range,
    # which the vendor's straight-line mimic law alone does not give in mid-travel.
    tree = geometry.driven_tree()
    def gap(value):
        poses = geometry.driven_poses(tree, value)
        # A distance: the gripper is mounted turned half a turn, so the pads' y order is not fixed.
        return float(np.linalg.norm(poses["right_finger_tcp"][:3, 3] - poses["left_finger_tcp"][:3, 3]))
    assert abs(gap(0.05) - 0.05) > 0.003
    for width in (0.0, 0.016, 0.05, 0.08, 0.1):
        assert abs(gap(geometry.gripper_driver_value(tree, width)) - width) < 2e-4
    assert abs(gap(geometry.gripper_driver_value(tree, 0.3)) - 0.1) < 2e-4      # clamped
    # The fingers stay parallel: only the bars turn.
    poses = geometry.driven_poses(tree, 0.03)
    base = poses["grav_base_link"][:3, :3]                     # the gripper as mounted (turned)
    np.testing.assert_allclose(poses["left_finger_tip"][:3, :3], base, atol=1e-9)
    assert not np.allclose(poses["left_outer_bar"][:3, :3], base)

    fake_scene = FakeScene()
    chain = (geometry.Link("flange", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, ()),)
    model = scene_module.RobotModel(
        SimpleNamespace(scene=fake_scene), "/robot/test", chain,
        {"translation": (0.0, 0.0, 0.0), "quat_xyzw": (0.0, 0.0, 0.0, 1.0)},
        follower_gripper=True,
    )
    bar = fake_scene.frames["/robot/test/flange/gripper/grav_base_link/left_outer_bar"]
    open_wxyz = tuple(bar.wxyz)
    model.set_gripper_width(0.0)
    assert model.gripper_width == 0.0 and tuple(bar.wxyz) != open_wxyz
    closed = tuple(bar.wxyz)
    model.set_gripper_width(float("nan"))                      # an unusable reading changes nothing
    assert model.gripper_width == 0.0 and tuple(bar.wxyz) == closed

    # The scene sets only the measured arms, and says what it drew.
    scene = object.__new__(scene_module.RobotScene)
    scene.real = {"right": model}
    assert scene.gripper_summary() == "right 0.0 mm"
    scene.update_gripper_widths({"right": 0.0421, "left": 0.01})
    assert scene.gripper_summary() == "right 42.1 mm"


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

        def add_mesh_simple(self, *_args, **kwargs):      # the mount collision boxes
            return SimpleNamespace(visible=kwargs.get("visible", True))

        add_line_segments = add_mesh_simple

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


def test_plot_view_is_always_live_without_a_time_scrubber():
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
    for removed in ("scrub-live", "time-scrubber", "scrub-time-label", "scrub-range"):
        assert removed not in components
    assert "export-plots" not in components
    assert {"live-window", "live-window-sink", "plot-tick"} <= set(components)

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


def test_plot_live_window_asset_pins_every_mounted_plot_to_the_window():
    from pathlib import Path

    assets = (
        Path(__file__).parents[1]
        / "src/dual_flexiv_control/plotly_dash/assets"
    )
    assert not (assets / "scrubber.js").exists()
    script = (assets / "live_window.js").read_text()

    assert "window.dfcSetLiveWindow" in script
    assert '"xaxis.range": [liveWindow.min, liveWindow.max]' in script
    assert "MutationObserver" in script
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


def test_plot_store_window_is_the_newest_thirty_seconds_of_any_series():
    from dual_flexiv_control.plotly_dash.view import LIVE_WINDOW_S
    from dual_flexiv_control.plotly_dash.view import PlotStore

    store = PlotStore()
    store.attach("run")
    assert store.snapshot()["window"] is None
    assert store.append("leader/left/q", np.arange(7), 1_000_000_000)
    assert store.append("leader/left/q", np.arange(7), 1_250_000_000)
    assert store.append("follower/left/q", np.arange(7), 1_500_000_000)

    # One shared window for every plot, ending at the newest sample overall.
    for keys in ({"leader/left/q"}, {"follower/left/q"}):
        assert store.snapshot(keys=keys)["window"] == {
            "min": 0.5 - LIVE_WINDOW_S,
            "max": 0.5,
        }

    # A series that went quiet drops out of the snapshot once it is older
    # than the window, even though nothing new was appended to it.
    assert store.append("follower/left/q", np.arange(7), 41_000_000_000)
    assert "leader/left/q" not in store.snapshot()["series"]


def test_plot_store_keeps_only_the_newest_thirty_seconds():
    from dual_flexiv_control.plotly_dash.view import LIVE_WINDOW_S
    from dual_flexiv_control.plotly_dash.view import PlotStore

    key = "leader/left/q"
    start_ns = 10_000_000_000
    period_ns = 50_000_000
    sample_count = 1000  # 50 s at 20 Hz

    store = PlotStore()
    store.attach("run-live-only")
    for index in range(sample_count):
        assert store.append(
            key,
            np.full(7, index, dtype=float),
            start_ns + index * period_ns,
        )
    store.flush()

    snapshot = store.snapshot(keys={key})
    live = snapshot["series"][key]["x"]
    newest = (sample_count - 1) * period_ns / 1e9
    assert live[-1] == newest
    assert live[0] >= newest - LIVE_WINDOW_S
    assert live[0] - (newest - LIVE_WINDOW_S) < period_ns / 1e9
    assert snapshot["window"] == {"min": newest - LIVE_WINDOW_S, "max": newest}
    # Nothing older is kept anywhere: the dashboard's store has no disk archive.
    assert store.history_root is None
    store.close()


def test_plot_consumer_keeps_no_disk_history():
    import inspect

    from dual_flexiv_control.plotly_dash import consumer

    assert "plot-history" not in inspect.getsource(consumer)


def test_plot_tab_switch_rebuilds_all_retained_follower_history():
    from dash import no_update

    from dual_flexiv_control.plotly_dash.view import PLOT_SPECS
    from dual_flexiv_control.plotly_dash.view import TAB_EMPTY_MESSAGES
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.plotly_dash.view import create_dash_app

    store = PlotStore()
    store.attach("run")
    history_length = 8
    period_ns = 100_000_000  # slower than the display rate, so nothing is thinned
    for index in range(history_length):
        t_ns = 1_000_000_000 + index * period_ns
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
            "follower/left/q", np.full(7, index), 1_000_000_000 + index * period_ns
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


def test_plot_live_view_thins_to_the_display_rate_and_publishes_the_window():
    from dash import no_update

    from dual_flexiv_control.plotly_dash.view import LIVE_DISPLAY_HZ
    from dual_flexiv_control.plotly_dash.view import LIVE_MAX_POINTS
    from dual_flexiv_control.plotly_dash.view import LIVE_WINDOW_S
    from dual_flexiv_control.plotly_dash.view import PLOT_SPECS
    from dual_flexiv_control.plotly_dash.view import TAB_EMPTY_MESSAGES
    from dual_flexiv_control.plotly_dash.view import PlotStore
    from dual_flexiv_control.plotly_dash.view import create_dash_app

    store = PlotStore()
    store.attach("run")
    key = "follower/left/q"
    period_ns = 5_000_000  # a 200 Hz arm stream
    seconds = 40

    def append_until(stop_s, start_index=0):
        index = start_index
        while index * period_ns < stop_s * 1_000_000_000:
            assert store.append(key, np.full(7, float(index)), index * period_ns)
            index += 1
        return index

    next_index = append_until(seconds)
    app = create_dash_app(store, 3.0)
    callbacks = {
        entry["callback"].__wrapped__.__name__: entry["callback"].__wrapped__
        for entry in app.callback_map.values()
        if hasattr(entry.get("callback"), "__wrapped__")
    }
    assert set(callbacks) == {"update_plots"}
    update = callbacks["update_plots"]
    output_count = len(PLOT_SPECS)
    cursor_index = 2 * output_count + len(TAB_EMPTY_MESSAGES)
    plot_index = next(index for index, spec in enumerate(PLOT_SPECS) if spec.key == key)

    first = update(0, "follower", None)
    newest = (next_index - 1) * period_ns / 1e9
    assert first[-1] == {"min": newest - LIVE_WINDOW_S, "max": newest}
    figure = first[plot_index]
    assert figure["layout"]["xaxis"]["range"] == [newest - LIVE_WINDOW_S, newest]
    x_values = np.asarray(figure["data"][0]["x"])
    # Only the last 30 s, one point per display bin rather than 200 Hz.
    assert x_values[0] >= newest - LIVE_WINDOW_S
    assert abs(len(x_values) - LIVE_WINDOW_S * LIVE_DISPLAY_HZ) <= 1
    assert np.all(np.diff(np.floor(x_values * LIVE_DISPLAY_HZ)) == 1)

    # Increments continue the same bin grid without redrawing a drawn bin.
    cursor = first[cursor_index]
    next_index = append_until(seconds + 1, next_index)
    second = update(1, "follower", cursor)
    assert second[plot_index] is no_update
    extension, traces, max_points = second[output_count + plot_index]
    assert traces == list(range(7)) and max_points == LIVE_MAX_POINTS
    extended = np.asarray(extension["x"][0])
    assert abs(len(extended) - LIVE_DISPLAY_HZ) <= 1
    assert np.floor(extended[0] * LIVE_DISPLAY_HZ) == np.floor(x_values[-1] * LIVE_DISPLAY_HZ) + 1
    assert second[-1]["max"] == (next_index - 1) * period_ns / 1e9

    # A tick with samples only inside the bin already drawn sends nothing.
    cursor = second[cursor_index]
    assert store.append(key, np.zeros(7), (next_index - 1) * period_ns + 1_000_000)
    third = update(2, "follower", cursor)
    assert third[output_count + plot_index] is no_update
    assert third[cursor_index]["versions"][key] == next_index + 1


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


def _scene_cloud_calibration(tmp_path, **changes):
    import json
    from types import SimpleNamespace

    data = {
        "side": "right", "left_camera": "static_left", "right_camera": "static_right",
        "image_size": [8, 6], "K": [[10.0, 0, 4.0], [0, 10.0, 3.0], [0, 0, 1]],
        "baseline_m": 0.1,
        "T_base_camera": [[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        **changes,
    }
    path = tmp_path / "cal.parameters.json"
    path.write_text(json.dumps(data))
    cameras = {
        "wrist_right": SimpleNamespace(views=["color", "depth"]),
        "static": SimpleNamespace(views=["left", "right"]),
    }
    return path, cameras


def test_scene_cloud_places_stereo_points_through_the_calibrated_arm_base(tmp_path):
    from dual_flexiv_control import scene_depth as scene_cloud
    from dual_flexiv_control.visualization import geometry

    path, cameras = _scene_cloud_calibration(tmp_path)
    cal = scene_cloud.load_calibration(path, cameras)
    assert cal.stream_names == ("cam/static/left", "cam/static/right")
    # disparity 1 px -> depth fx * B / d = 1 m; zero disparity is dropped.
    disparity = np.ones((6, 8), np.float32)
    disparity[0, :] = 0.0
    left = np.full((6, 8, 3), 7, np.uint8)
    depth = scene_cloud.depth_from_disparity(cal, disparity)
    assert np.isnan(depth[0]).all() and np.isnan(depth[:, 0]).all() and depth[3, 4] == 1.0
    points, colors = scene_cloud.back_project(cal, left, depth, stride=1)
    assert len(points) == len(colors) == 35  # row 0 has no depth; column 0 has no right match
    centre = points[np.argmin(np.linalg.norm(
        points - geometry.mount_world_point("right", (0.5, 0.0, 1.0)), axis=1
    ))]
    np.testing.assert_allclose(
        centre, geometry.mount_world_point("right", (0.5, 0.0, 1.0)), atol=1e-5
    )


def test_scene_depth_calibration_comes_from_the_rig_config(tmp_path):
    from types import SimpleNamespace

    from dual_flexiv_control import scene_depth

    path, cameras = _scene_cloud_calibration(tmp_path)
    cfg = SimpleNamespace(enabled=True, calibration_file="cal.parameters.json")
    found, note = scene_depth.configured_calibration(cfg, str(tmp_path), cameras)
    assert found is not None and "cal.parameters.json" in note  # relative to the runtime dir
    cfg.calibration_file = str(path)
    assert scene_depth.configured_calibration(cfg, "/nowhere", cameras)[0] is not None
    cfg.calibration_file = ""
    assert "calibration_file" in scene_depth.configured_calibration(cfg, str(tmp_path), cameras)[1]
    cfg.enabled, cfg.calibration_file = False, str(path)
    assert scene_depth.configured_calibration(cfg, str(tmp_path), cameras)[0] is None
    bad, _ = _scene_cloud_calibration(tmp_path, left_camera="overhead")
    cfg.enabled, cfg.calibration_file = True, str(bad)
    found, note = scene_depth.configured_calibration(cfg, str(tmp_path), cameras)
    assert found is None and "overhead" in note


def test_scene_depth_producer_publishes_depth_stamped_with_the_source_frames(tmp_path):
    import threading
    import time

    from dual_flexiv_control.streams import StreamReader
    from dual_flexiv_control.streams import StreamRegistry
    from dual_flexiv_control.streams import StreamSpec
    from dual_flexiv_control.streams import StreamWriter
    from dual_flexiv_control import scene_depth as scene_cloud

    path, cameras = _scene_cloud_calibration(tmp_path)
    cal = scene_cloud.load_calibration(path, cameras)
    assert cal.depth_stream == "cam/static/depth"
    run_id = f"scenedepth{int(time.time() * 1000) % 100000}"
    registry = StreamRegistry(tmp_path, run_id)
    writers = [
        StreamWriter.create(
            StreamSpec(name=name, dim=6 * 8 * 3, capacity=4, dtype="uint8",
                       rate_hz=30.0, sample_shape=(6, 8, 3)),
            run_id, registry,
        )
        for name in cal.stream_names
    ]
    calls = []

    def disparity(url, tool, left, right):
        calls.append(tool)
        if left[0, 0, 0] == 9:
            raise ConnectionRefusedError("refused")
        return np.full(left.shape[:2], 2.0, np.float32)

    from types import SimpleNamespace

    cfg = SimpleNamespace(
        enabled=True, calibration_file=str(path), stereo_url="http://x", stereo_tool="fake",
        rate_hz=200.0,
    )
    producer = scene_cloud.SceneDepthProducer(
        cfg, cameras, str(tmp_path), run_id, disparity=disparity,
    )
    assert [spec.name for spec in producer.declare_streams()] == ["cam/static/depth"]
    stop = threading.Event()
    thread = threading.Thread(target=producer.run, args=(stop,), daemon=True)
    reader = None
    try:
        frame = np.zeros(6 * 8 * 3, np.uint8)
        for writer in writers:
            writer.write(frame, 1234)
        thread.start()
        entry = registry.wait_for([cal.depth_stream], timeout_s=3.0)[cal.depth_stream]
        assert entry.dtype == "float32" and tuple(entry.sample_shape) == (6, 8)
        reader = StreamReader.attach(entry)
        deadline = time.monotonic() + 3.0
        while reader.latest().n == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        sample = reader.latest()
        assert sample.newest_t_ns == 1234  # the frames' time, not the time depth finished
        depth = np.asarray(sample.newest).reshape(6, 8)
        assert depth[3, 4] == np.float32(0.5) and np.isnan(depth[3, 0])
        # A failing stereo server publishes nothing new and does not kill the producer.
        for writer in writers:
            writer.write(frame + 9, 5678)
        deadline = time.monotonic() + 1.0
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        assert len(calls) == 2 and reader.latest().newest_t_ns == 1234 and thread.is_alive()
    finally:
        stop.set()
        thread.join(timeout=3.0)
        if reader is not None:
            reader.close()
        for writer in writers:
            writer.close()
            writer.unlink()
    assert registry.get(cal.depth_stream) is None  # withdrawn on shutdown


def test_editing_the_calibration_file_keeps_the_static_cloud(tmp_path):
    """The reload on a file change reads the rig's camera views, not the viewer's display metadata.

    2026-12-10: adding a wrist camera entry to the file dropped the static cloud until a restart.
    """
    import os
    from types import SimpleNamespace

    from dual_flexiv_control import scene_depth
    from dual_flexiv_control.viser.consumer import ViserConsumer

    path, cameras = _scene_cloud_calibration(tmp_path)
    consumer = ViserConsumer(
        str(tmp_path), [], "127.0.0.1", 0, None, None, None,
        cameras={"static": {"label": "Static"}},                 # display metadata only
        scene_cloud=scene_depth.load_calibration(path, cameras), scene_cloud_note="x",
        scene_geometry_file=str(path),
        scene_camera_views={name: cam.views for name, cam in cameras.items()},
    )
    cleared = []

    class Scene:
        def update_scene_cloud(self, points, colors):
            cleared.append(points)

    view = SimpleNamespace(scene=Scene(), follow_geometry=lambda path: None, scene_cloud_status="")
    consumer._follow_workspace(view, {"workspace_file": str(path)})
    text = path.read_text().replace('"baseline_m": 0.1', '"baseline_m": 0.1, "wrist_cameras": {}')
    path.write_text(text)
    os.utime(path, ns=(1, 1))                                     # a different revision for sure
    consumer._follow_workspace(view, {"workspace_file": str(path)})
    assert consumer.scene_cloud is not None, view.scene_cloud_status
    assert consumer.scene_cloud.depth_stream == "cam/static/depth" and not cleared
