"""The Agent Manager's Fidelity tab reads measured rollouts from the runtime folder and changes nothing."""
import asyncio
import json
import os

import pytest

from dual_flexiv_control.real2sim import fidelity_reports

A, B = "a" * 32, "b" * 32


def grasp(index, real, sim, t0):
    jaw = {name: {"close_s": .6 if name == "real" else .05, "open_s": .6, "width_mm": 45. if kept != "nothing" else 0.,
                  "force_n": 25., "gripped": kept, "kept": kept} for name, kept in (("real", real), ("sim", sim))}
    return {"index": index, "kind": "grasp", "side": "right", "open_ended": False, "t0": t0, "t1": t0 + 8., "jaw": jaw,
            "same_outcome": real == sim, "arm": arms(), "looks": {"before": index, "after": index + 1},
            "table": {"apart_before_blocks": .1, "apart_after_blocks": .6, "added_blocks": .5,
                      "drifted": {"blocks": 2, "furthest_mm": 41.2, "under_arm": 1}}}


def move(index, t0):
    return {"index": index, "kind": "move", "t0": t0, "t1": t0 + 20., "arm": arms(), "looks": {"before": index, "after": index + 1},
            "table": {"apart_before_blocks": .1, "apart_after_blocks": .1, "added_blocks": 0., "drifted": None}}


def arms():
    return {"left": {"tool_apart_mm": {"rms": .4, "max": .5}, "behind_targets_ms": {"real": None, "sim": None}},
            "right": {"tool_apart_mm": {"rms": 9.5, "max": 80.}, "behind_targets_ms": {"real": 160., "sim": 78.}}}


def write(runtime, launch, outcomes, *, started, moved=0, profile="tower <task>"):
    spans, t = [], 0.
    for real, sim in outcomes:
        spans.append(move(len(spans), t))
        spans.append(grasp(len(spans), real, sim, t + 20.))
        t += 28.
    grasps = [row for row in spans if row["kind"] == "grasp"]
    report = {
        "launch": launch, "profile": profile, "measured_at": started + 5000., "blocks_put_right": "at every look",
        "recording": {"started": started, "seconds": t}, "sim": {"physics_replaced": {}},
        "start": {"blocks": 8, "of": 9, "wood_accounted_for": .97},
        "summary": {
            "spans": len(spans), "grasps": len(grasps), "grasps_same_outcome": sum(row["same_outcome"] for row in grasps),
            "start_at_rest": {"blocks_moved": moved, "furthest_mm": 12.3 * moved, "after_s": 30.},
            "arm": {"left": {"tool_apart_rms_mm": .4, "tool_apart_max_mm": .5, "behind_targets_ms": {"real": None, "sim": None}},
                    "right": {"tool_apart_rms_mm": 9.5, "tool_apart_max_mm": 80., "behind_targets_ms": {"real": 160., "sim": 78.}}},
            "jaw": {key: {"real": real, "sim": sim} for key, real, sim in
                    (("close_s", .6, .05), ("open_s", .6, .13), ("width_mm", 45., 46.1), ("force_n", 25., 25.))},
            "table_apart_blocks": {"start": .1, "after_a_span": .4, "worst_after_a_span": 2.},
            "blocks_drifted": {"spans_with_any": len(grasps), "blocks": 2 * len(grasps), "furthest_mm": 41.2}},
        "spans": spans, "looks": [{"t": row["t0"]} for row in spans]}
    folder = fidelity_reports.folder(runtime) / launch
    (folder / "looks").mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report))
    for name in ("start.png", "looks/00.png", "looks/01.png", "looks/01_put_right.png", "looks/02.png"):
        (folder / name).write_bytes(b"png")
    return report


def test_the_store_reads_only_whole_reports_and_only_the_pictures_a_measurement_writes(tmp_path):
    assert fidelity_reports.index(tmp_path) == [] and fidelity_reports.read(tmp_path, A) is None
    report = write(tmp_path, A, [("width", "width")], started=100.)
    broken = fidelity_reports.folder(tmp_path) / B
    broken.mkdir()
    (broken / "report.json").write_text('{"launch": "half written"')
    assert [launch for launch, _ in fidelity_reports.index(tmp_path)] == [A, B]
    assert fidelity_reports.read(tmp_path, A)["launch"] == A and fidelity_reports.read(tmp_path, B) is None
    assert fidelity_reports.picture(tmp_path, A, "start.png").name == "start.png"
    (tmp_path / "secret.png").write_bytes(b"no")
    for launch, name in ((A, "report.json"), (A, "../../../../secret.png"), (A, "looks/../start.png"),
                         ("..", "start.png"), (A, "looks/99.png")):
        assert fidelity_reports.picture(tmp_path, launch, name) is None
    # A span began with the blocks put right where any were, and ended as the simulation left them.
    assert fidelity_reports.span_pictures(tmp_path, report, report["spans"][1]) == {
        "before": "looks/01_put_right.png", "after": "looks/02.png"}
    assert fidelity_reports.span_pictures(tmp_path, report, report["spans"][0]) == {
        "before": "looks/00.png", "after": "looks/01.png"}
    assert fidelity_reports.span_pictures(tmp_path, report, {"index": 9}) == {}


def test_totals_count_grasps_of_a_block_apart_from_empty_ones(tmp_path):
    first = write(tmp_path, A, [("width", "width"), ("thickness", "nothing"), ("nothing", "nothing")], started=100.)
    second = write(tmp_path, B, [("width", "width")], started=200., moved=2)
    totals = fidelity_reports.totals([first, second])
    assert totals["grasps"] == {"same": 3, "of": 4} and totals["grasps_that_held"] == {"same": 2, "of": 3}
    assert totals["start_blocks"] == {"placed": 16, "of": 18} and totals["starts_at_rest"] == {"rested": 1, "of": 2}
    assert totals["arm"]["right"]["behind_targets_ms"] == {"real": 160., "sim": 78.}
    assert totals["arm"]["left"]["behind_targets_ms"] == {"real": None, "sim": None}       # an arm that never moved
    assert totals["jaw"]["close_s"] == {"real": .6, "sim": .05} and totals["blocks_drifted"] == {"blocks": 8, "spans": 8}


def test_fidelity_tab_shows_totals_rollouts_and_one_span_at_a_time(tmp_path, monkeypatch):
    nicegui = pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard import cap_fidelity, cap_library

    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    base = "http://localhost:28100"
    status = {"serving_backend": "dfc-skill-server", "runtime_dir": str(tmp_path)}
    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    monkeypatch.setattr(cap_fidelity, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(cap_library, "_runtime_dir", lambda: str(tmp_path))
    client = nicegui.Client(nicegui.ui.page("/cap"))
    try:
        with client:
            view = cap_fidelity.FidelityView(base)

            def text():
                return " ".join(getattr(e, "content", "") or "" for e in client.elements.values())

            def spans():
                return [e for e in client.elements.values() if e.tag == "button" and "aria-pressed" in e._props]

            asyncio.run(view.update({**status, "runtime_dir": "/somewhere/else"}))
            assert "local DFC server" in view.note.text and not view.body.visible
            asyncio.run(view.update(status))
            assert "No real rollout has been measured" in view.note.text and not view.body.visible

            write(tmp_path, A, [("width", "width"), ("thickness", "nothing"), ("nothing", "nothing")], started=100.)
            write(tmp_path, B, [("width", "width")], started=200., moved=2)
            asyncio.run(view.update(status))
            shown = text()
            assert view.body.visible and "tower &lt;task&gt;" in shown and "2 real rollouts measured" in shown
            assert "<strong>2 of 3</strong>" in shown and "All grasps, empty ones too: 3 of 4." in shown
            assert "<strong>1 of 2</strong>" in shown                         # starts at rest
            assert "Right arm runs behind its targets by</th><td>160 ms</td><td>78 ms</td><td>-82 ms</td>" in shown
            # The newest rollout is open, on its first grasp: it has none that differs.
            assert view.launch == B and view.span == 1 and "did not rest" in shown and "2 blocks moved" in shown
            assert "<b>The same outcome.</b>" in shown and f"{cap_fidelity.PICTURES}/{B}/start.png" in shown
            assert f"{B}/looks/01_put_right.png" in shown and f"{B}/looks/02.png" in shown

            view._choose(A)
            shown = text()
            # A rollout with a grasp that differs opens on it.
            assert view.span == 3 and "<b>The outcome differs.</b>" in shown
            assert "a block by its thickness between its pads in the recording and nothing in the simulator" in shown
            assert "2 simulated blocks had to be put right, the furthest 41 mm off; 1 could not be judged under an arm" in shown
            assert [("is-differs" in e.classes, e._props["aria-pressed"]) for e in spans()] == [
                (False, "false"), (False, "false"), (False, "false"), (True, "true"), (False, "false"), (False, "false")]
            view._pick(0)
            assert "Span 0 · move" in text() and "No look during this span put blocks right" in text()

            # Nothing is rebuilt until a report changes; a new measurement shows at the next poll.
            before = set(client.elements)
            asyncio.run(view.update(status))
            assert set(client.elements) == before and view.span == 0
            path = fidelity_reports.folder(tmp_path) / A / "report.json"
            report = json.loads(path.read_text())
            report["start"]["blocks"] = 9
            path.write_text(json.dumps(report))
            os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10 ** 9))
            asyncio.run(view.update(status))
            assert "<b>9 of 9</b> blocks placed" in text() and view.launch == A and view.span == 0
    finally:
        client.delete()


def test_pictures_are_served_by_name_only(tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from dual_flexiv_control.dashboard import cap_fidelity

    write(tmp_path, A, [("width", "width")], started=100.)
    (tmp_path / "secret.png").write_bytes(b"no")
    monkeypatch.setattr(cap_fidelity, "_runtime_dir", lambda: str(tmp_path))
    app = FastAPI()
    cap_fidelity.serve_pictures(app)
    with TestClient(app) as client:
        assert client.get(f"{cap_fidelity.PICTURES}/{A}/looks/01_put_right.png").content == b"png"
        for name in ("report.json", "table.log", "looks/77.png", "looks/..%2F..%2F..%2F..%2F..%2Fsecret.png"):
            assert client.get(f"{cap_fidelity.PICTURES}/{A}/{name}").status_code == 404
