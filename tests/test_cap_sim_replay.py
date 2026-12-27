"""The Sim tab's player reads measured rollouts from the runtime folder and tells the simulator's viewer what moment to show."""
import asyncio
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.real2sim import fidelity_reports, tower_world

A, B = "a" * 32, "b" * 32
TASK = "tower <task>"


def grasp(index, real, sim, t0):
    jaw = {name: {"close_s": .6, "open_s": .6, "width_mm": 45., "force_n": 25., "gripped": kept, "kept": kept}
           for name, kept in (("real", real), ("sim", sim))}
    return {"index": index, "kind": "grasp", "side": "right", "open_ended": False, "t0": t0, "t1": t0 + 8., "jaw": jaw,
            "same_outcome": real == sim, "arm": {}, "looks": {"before": index, "after": index + 1},
            "table": {"apart_before_blocks": .1, "apart_after_blocks": .6, "added_blocks": .5,
                      "drifted": {"blocks": 2, "furthest_mm": 41.2, "under_arm": 1}}}


def move(index, t0):
    return {"index": index, "kind": "move", "t0": t0, "t1": t0 + 20., "arm": {}, "looks": {"before": index, "after": index + 1},
            "table": {"apart_before_blocks": .1, "apart_after_blocks": .1, "added_blocks": 0., "drifted": None}}


def write(runtime, launch, outcomes, *, started, moved=0, bodies=True, video=True, iou=None, dists=None):
    spans, t = [], 0.
    for real, sim in outcomes:
        spans.append(move(len(spans), t))
        spans.append(grasp(len(spans), real, sim, t + 20.))
        t += 28.
    grasps = [row for row in spans if row["kind"] == "grasp"]
    dataset = runtime / "datasets" / "tower"
    clip = dataset / "videos" / "static_left" / f"{launch[:4]}.mp4"
    report = {
        "launch": launch, "profile": TASK, "measured_at": started + 5000., "blocks_put_right": "at every look",
        "recording": {"started": started, "seconds": t, "dataset": str(dataset),
                      "video": {"path": str(clip), "at_trace_start_s": 12.5,
                                "offsets": [[12., 12.5], [40., 12.28]]} if video else None},
        "start": {"blocks": 8, "of": 9, "wood_accounted_for": .97},
        "summary": {
            "spans": len(spans), "grasps": len(grasps), "grasps_same_outcome": sum(row["same_outcome"] for row in grasps),
            "start_at_rest": {"blocks_moved": moved, "furthest_mm": 12.3 * moved, "after_s": 30.},
            "arm": {"right": {"tool_apart_rms_mm": 9.5, "tool_apart_max_mm": 80., "behind_targets_ms": {"real": 160., "sim": 78.}}},
            "jaw": {key: {"real": real, "sim": sim} for key, real, sim in
                    (("close_s", .6, .05), ("open_s", .6, .13), ("width_mm", 45., 46.1), ("force_n", 25., 25.))},
            "table_apart_blocks": {"start": .1, "after_a_span": .4, "worst_after_a_span": 2.},
            "blocks_drifted": {"spans_with_any": len(grasps), "blocks": 2 * len(grasps), "furthest_mm": 41.2}},
        "spans": spans}
    folder = fidelity_reports.folder(runtime) / launch
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report))
    if bodies:
        (folder / "bodies.npz").write_bytes(b"recorded")
    if iou is not None:
        np.savez(folder / "iou.npz", t=np.arange(len(iou)) / 15., iou=np.array(iou, dtype=np.float32),
                 **({} if dists is None else {"dists": np.array(dists, dtype=np.float32)}))
    if video:
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"0123456789")
    return report


def test_the_store_reads_only_whole_reports_and_only_a_video_of_the_dataset_measured(tmp_path):
    assert fidelity_reports.index(tmp_path) == [] and fidelity_reports.read(tmp_path, A) is None
    report = write(tmp_path, A, [("width", "width")], started=100.)
    broken = fidelity_reports.folder(tmp_path) / B
    broken.mkdir()
    (broken / "report.json").write_text('{"launch": "half written"')
    assert [launch for launch, _ in fidelity_reports.index(tmp_path)] == [A, B]
    assert fidelity_reports.read(tmp_path, A)["launch"] == A and fidelity_reports.read(tmp_path, B) is None
    assert fidelity_reports.bodies(tmp_path, A).name == "bodies.npz"
    assert fidelity_reports.bodies(tmp_path, B) is None and fidelity_reports.bodies(tmp_path, "../" + A) is None
    clip = tmp_path / "datasets/tower/videos/static_left/aaaa.mp4"
    assert fidelity_reports.video(report) == {"path": clip, "offsets": [[12., 12.5], [40., 12.28]]}
    # A report from before the recorder's stalls were noted has the one offset; steps out of order are not played.
    before = {"recording": {**report["recording"], "video": {"path": str(clip), "at_trace_start_s": 3.}}}
    assert fidelity_reports.video(before) == {"path": clip, "offsets": [[0., 3.]]}
    before["recording"]["video"]["offsets"] = [[40., 3.], [12., 2.8]]
    assert fidelity_reports.video(before) is None
    (tmp_path / "secret.mp4").write_bytes(b"no")
    for path in (tmp_path / "secret.mp4", tmp_path / "datasets/tower/videos/../../../secret.mp4",
                 tmp_path / "datasets/tower/videos/static_left/gone.mp4", tmp_path / "datasets/tower/meta.json"):
        named = {"recording": {**report["recording"], "video": {"path": str(path), "at_trace_start_s": 0.}}}
        assert fidelity_reports.video(named) is None
    assert fidelity_reports.video({"recording": {"seconds": 1.}}) is None


def test_totals_count_grasps_of_a_block_apart_from_empty_ones(tmp_path):
    first = write(tmp_path, A, [("width", "width"), ("thickness", "nothing"), ("nothing", "nothing")], started=100.)
    second = write(tmp_path, B, [("width", "width")], started=200., moved=2)
    totals = fidelity_reports.totals([first, second])
    assert totals["grasps"] == {"same": 3, "of": 4} and totals["grasps_that_held"] == {"same": 2, "of": 3}
    assert totals["start_blocks"] == {"placed": 16, "of": 18} and totals["starts_at_rest"] == {"rested": 1, "of": 2}
    assert totals["arm"]["right"]["behind_targets_ms"] == {"real": 160., "sim": 78.}
    assert totals["jaw"]["close_s"] == {"real": .6, "sim": .05} and totals["blocks_drifted"] == {"blocks": 8, "spans": 8}


def test_a_chunk_says_in_a_few_words_what_happened_in_it():
    from dual_flexiv_control.dashboard import cap_sim

    same, differs, between = (cap_sim.chunk(row) for row in (
        grasp(1, "width", "width", 20.), grasp(3, "thickness", "nothing", 48.), move(0, 0.)))
    assert same["kind"] == "is-grasp" and same["label"] == "Chunk 2: grasp, right hand"
    assert same["note"].startswith("Both jaws close on a block by its width and have a block by its width when they open.")
    assert differs["kind"] == "is-grasp" and (differs["t0"], differs["t1"]) == (48., 56.)
    assert "The real jaw closes on a block by its thickness" in differs["note"]
    assert "the simulated one closes on nothing and has nothing" in differs["note"]
    assert differs["note"].endswith("2 simulated blocks had to be put right after it.")
    assert between == {"t0": 0., "t1": 20., "kind": "is-move", "label": "Chunk 1: move",
                       "note": "The arms move between two grasps."}


def shown_overlap(data):
    return data["overlap"]


def test_the_overlap_over_a_rollout_is_read_and_served_until_the_launch_is_measured_again(tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from dual_flexiv_control.dashboard import cap_sim

    monkeypatch.setattr(cap_sim, "_runtime_dir", lambda: str(tmp_path))
    write(tmp_path, A, [("width", "width")], started=100.)
    cache = {}
    (report,) = cap_sim._replays(tmp_path, cache)
    assert "mean_iou" not in report and "not scored" in cap_sim.rollout_label(report)
    (tmp_path / "agent").chmod(0o700)
    (tmp_path / "agent" / "sim").chmod(0o700)
    before = cap_sim._snapshot(tmp_path, None, cache)["replay_signature"]
    write(tmp_path, A, [("width", "width")], started=100., iou=[.3, .4, .5])
    (report,) = cap_sim._replays(tmp_path, {})
    assert "mean IoU 0.40" in cap_sim.rollout_label(report) and "DISTS" not in cap_sim.rollout_label(report)
    assert "dists" not in fidelity_reports.overlap(tmp_path, A)
    write(tmp_path, A, [("width", "width")], started=100., iou=[.3, .4, .5], dists=[.1, .2, .3])
    (report,) = cap_sim._replays(tmp_path, cache)
    assert cap_sim.rollout_label(report).endswith("mean IoU 0.40 · DISTS 0.20")
    assert cap_sim._snapshot(tmp_path, None, cache)["replay_signature"] != before       # the page picks it up
    app = FastAPI()
    cap_sim.serve_media(app)
    with TestClient(app) as client:
        reply = client.get(cap_sim.player_data(tmp_path, report)["overlap"]).json()
        assert reply["t"] == [0., .0667, .1333] and reply["iou"] == [.3, .4, .5]
        assert reply["dists"] == [.1, .2, .3]
        assert client.get(f"{cap_sim.MEDIA}/{B}/overlap.json").status_code == 404
        # Measured again: the scores are of the replay before, and are not shown for this one.
        replay = fidelity_reports.bodies(tmp_path, A)
        later = replay.with_name("iou.npz").stat().st_mtime_ns + 10 ** 9
        os.utime(replay, ns=(later, later))
        assert client.get(f"{cap_sim.MEDIA}/{A}/overlap.json").status_code == 404
    assert "not scored" in cap_sim.rollout_label(cap_sim._replays(tmp_path, cache)[0])


def test_sim_tab_plays_measured_rollouts_and_asks_the_viewer_for_the_moment_shown(tmp_path, monkeypatch):
    nicegui = pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard import cap_library, cap_sim

    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    base = "http://localhost:28100"
    status = {"serving_backend": "dfc-skill-server", "runtime_dir": str(tmp_path)}
    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    monkeypatch.setattr(cap_sim, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(cap_library, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(cap_sim, "_studio_up", lambda: True)
    client = nicegui.Client(nicegui.ui.page("/cap"))
    try:
        with client:
            view = cap_sim.SimView(base)

            def data():
                import html

                return json.loads(html.unescape(view.data.content)) if view.data.content else None

            asyncio.run(view.update(status))
            # Nothing measured: the simulated table alone, as before, and how to measure a rollout.
            assert view.player.visible and view.studio.visible and not view.real.visible and not view.rollout.visible
            assert data() is None and "No real rollout of this task has been measured" in view.replay_note.text

            write(tmp_path, A, [("width", "width"), ("thickness", "nothing")], started=100., bodies=False, video=False)
            write(tmp_path, B, [("width", "width")], started=200.)
            asyncio.run(view.update(status))
            assert view.real.visible and view.rollout.visible and view.transport.visible
            # The newest rollout is chosen: there is none after it, and one before.
            assert list(view.rollout.options) == [B, A] and view.launch == view.rollout.value == B
            assert "bbbbbbbb · 0.5 min · not scored" in view.rollout.options[B] and shown_overlap(data()) is None
            assert view.older.enabled and not view.newer.enabled and view.replay_note.text == ""
            shown = data()
            assert shown["launch"] == B and shown["seconds"] == 28. and shown["sim"] is True
            assert shown["video"]["src"].startswith(f"{cap_sim.MEDIA}/{B}/real.mp4?v=") and shown["video"]["offsets"] == [[12., 12.5], [40., 12.28]]
            assert [span["kind"] for span in shown["spans"]] == ["is-move", "is-grasp"]

            # The player tells of the moment it shows; the viewer's side reads which recording and when.
            link = tower_world.link().Replay(tower_world.replay_folder(tmp_path), create=True)
            assert link.read() is None
            view._ask(SimpleNamespace(args={"launch": B, "t": 21.5}))
            serial, t = view._link.read()
            assert t == 21.5 and view._link.path() == str(fidelity_reports.bodies(tmp_path, B))
            view._ask(SimpleNamespace(args={"launch": B, "t": 22.}))
            assert view._link.read() == (serial, 22.)                    # the same recording, another moment
            for stale in ({"launch": A, "t": 3.}, {"launch": B, "t": "soon"}, {"launch": B, "t": -1.}, None):
                view._ask(SimpleNamespace(args=stale))
            assert view._link.read() == (serial, 22.)
            assert view._link.read(max_age_s=-1.) is None                # a page that stopped asking gives the table back

            # A second open page: while this one has the table, the other's asks are left out, paused
            # or moving; once this one has been still for a while, a move on the other takes the table,
            # and this one's once-a-second asks no longer reach it.
            other = cap_sim.SimView(base)
            asyncio.run(other.update(status))
            assert other.launch == B
            other._ask(SimpleNamespace(args={"launch": B, "t": 5.}))
            other._ask(SimpleNamespace(args={"launch": B, "t": 6.}))
            assert view._link.read() == (serial, 22.)
            cap_sim._HOLDER["moved"] -= cap_sim.STILL_S + .1
            other._ask(SimpleNamespace(args={"launch": B, "t": 6.}))      # asking the same again is not a move
            assert view._link.read() == (serial, 22.)
            other._ask(SimpleNamespace(args={"launch": B, "t": 7.}))
            assert view._link.read() == (serial, 7.)
            view._ask(SimpleNamespace(args={"launch": B, "t": 22.}))
            assert view._link.read() == (serial, 7.)
            cap_sim._HOLDER["asked"] -= cap_sim.HOLD_S + .1               # the other page has gone
            view._ask(SimpleNamespace(args={"launch": B, "t": 22.}))
            assert view._link.read() == (serial, 22.)

            # Whoever asked last, an ask names its own recording: after another page has had the table for
            # another rollout, this page's next ask brings its own back, and a rollout measured again is new.
            write(tmp_path, "d" * 32, [("width", "width")], started=50.)
            asyncio.run(other.update(status))
            other._choose("d" * 32)
            cap_sim._HOLDER["asked"] -= cap_sim.HOLD_S + .1
            other._ask(SimpleNamespace(args={"launch": "d" * 32, "t": 1.}))
            theirs = view._link.read()
            assert theirs[1] == 1. and theirs[0] != serial and view._link.path().endswith("d" * 32 + "/bodies.npz")
            cap_sim._HOLDER["asked"] -= cap_sim.HOLD_S + .1
            view._ask(SimpleNamespace(args={"launch": B, "t": 22.}))
            assert view._link.read() == (serial, 22.) and view._link.path() == str(fidelity_reports.bodies(tmp_path, B))
            again = fidelity_reports.bodies(tmp_path, B)
            os.utime(again, ns=(again.stat().st_atime_ns, again.stat().st_mtime_ns + 10 ** 9))
            view._ask(SimpleNamespace(args={"launch": B, "t": 22.}))
            assert view._link.read()[0] != serial
            serial = view._link.read()[0]

            view._neighbour(1)
            shown = data()
            assert view.launch == view.rollout.value == A and not view.older.enabled and view.newer.enabled
            assert shown["video"] is None and shown["sim"] is False and "measured before replays were recorded" in view.replay_note.text
            assert [span["kind"] for span in shown["spans"]] == ["is-move", "is-grasp", "is-move", "is-grasp"]
            view._ask(SimpleNamespace(args={"launch": A, "t": 1.}))       # nothing recorded to show
            assert view._link.read() == (serial, 22.)
            view._neighbour(1)
            assert view.launch == A                                       # there is none before the oldest
            view.rollout.set_value(B)
            assert view.launch == B and data()["launch"] == B

            # A new measurement shows at the next poll and the chosen rollout stays chosen.
            view._choose(A)
            write(tmp_path, "c" * 32, [("width", "width")], started=300.)
            asyncio.run(view.update(status))
            assert list(view.rollout.options) == ["c" * 32, B, A, "d" * 32] and view.launch == A and view.newer.enabled
    finally:
        client.delete()


def test_the_recording_video_is_served_by_launch_only_and_in_parts(tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from dual_flexiv_control.dashboard import cap_sim

    write(tmp_path, A, [("width", "width")], started=100.)
    write(tmp_path, B, [("width", "width")], started=100., video=False)
    monkeypatch.setattr(cap_sim, "_runtime_dir", lambda: str(tmp_path))
    app = FastAPI()
    cap_sim.serve_media(app)
    with TestClient(app) as client:
        assert client.get(f"{cap_sim.MEDIA}/{A}/real.mp4").content == b"0123456789"
        part = client.get(f"{cap_sim.MEDIA}/{A}/real.mp4", headers={"Range": "bytes=2-5"})
        assert part.status_code == 206 and part.content == b"2345"      # a browser seeks by asking for parts
        for url in (f"{cap_sim.MEDIA}/{B}/real.mp4", f"{cap_sim.MEDIA}/{'c' * 32}/real.mp4",
                    f"{cap_sim.MEDIA}/{A}/report.json", f"{cap_sim.MEDIA}/{A}/bodies.npz"):
            assert client.get(url).status_code == 404


def test_a_recorded_run_is_matched_to_a_scene_by_body_name(tmp_path):
    """The viewer's side: bodies the scene lacks are left out, and a moment is the newest frame up to it."""
    link = tower_world.link()
    import importlib

    server = importlib.import_module("dfc_sim_world.server")
    assert link.__name__ == "dfc_sim_world.link"
    poses = np.zeros((3, 3, 7), dtype=np.float32)
    poses[:, :, 0] = [[0., 10., 20.], [1., 11., 21.], [2., 12., 22.]]
    np.savez_compressed(tmp_path / "bodies.npz", t=np.array([0., .04, .07]), bodies=poses,
                        labels=np.array(["arm", "tip", "block0"]), hz=30.)
    recording = server.Recording(str(tmp_path / "bodies.npz"), ["block0", "arm", "table"])
    assert recording.into.tolist() == [1, 0] and recording.unmatched == 2      # tip there, table here
    assert recording.at(-1.)[:, 0].tolist() == [0., 20.] and recording.at(.05)[:, 0].tolist() == [1., 21.]
    assert recording.at(99.)[:, 0].tolist() == [2., 22.]
    np.savez_compressed(tmp_path / "empty.npz", t=np.zeros(0), bodies=poses[:0], labels=np.array(["arm"]), hz=30.)
    with pytest.raises(ValueError, match="empty"):
        server.Recording(str(tmp_path / "empty.npz"), ["arm"])


def test_a_shared_file_is_cleared_without_ever_being_shorter_than_the_other_side_has_it_mapped(tmp_path):
    link = tower_world.link()
    first = link._array(tmp_path / "replay.f64", np.float64, (3,), True)
    first[:] = [1., 2., 3.]
    node = (tmp_path / "replay.f64").stat().st_ino
    again = link._array(tmp_path / "replay.f64", np.float64, (3,), True)
    assert (tmp_path / "replay.f64").stat().st_ino == node and first.tolist() == again.tolist() == [0., 0., 0.]
    other = link._array(tmp_path / "replay.f64", np.float64, (5,), True)     # another shape: a file of its own
    assert other.shape == (5,) and first.tolist() == [0., 0., 0.] and len(list(tmp_path.iterdir())) == 1


def test_the_film_of_a_replay_is_lined_up_with_the_recordings_video_and_never_of_an_earlier_replay(tmp_path):
    report = write(tmp_path, A, [("width", "width")], started=100.)
    replay = fidelity_reports.bodies(tmp_path, A)
    # 30 s of the file from its 10th second on; the rollout starts 2.5 s into that, and the recorder stalled once.
    report["recording"]["video"].update(fps=10., begins_s=10., seconds=30., offsets=[[10., 12.5], [20., 12.3]])
    first, t = fidelity_reports.video_frames(report)
    assert first == 125 and t[0] == 0. and t[1] == pytest.approx(.1) and t[75] == pytest.approx(7.7)
    assert fidelity_reports.film(tmp_path, report) is None
    replay.with_name("sim.mp4").write_bytes(b"film")
    assert fidelity_reports.film(tmp_path, report) == {"path": replay.with_name("sim.mp4"), "behind": 12.5}
    later = replay.with_name("sim.mp4").stat().st_mtime_ns + 10 ** 9
    os.utime(replay, ns=(later, later))
    assert fidelity_reports.film(tmp_path, report) is None
