"""Tests for LeRobotRecorder resume/create handling.

``_resumable`` and ``_schema_mismatches`` are pure (file/dict checks, no
lerobot). The recreate-on-corrupt and resume-and-append round-trip build a real
dataset, so they are gated on lerobot.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.collection.recorder import _resumable
from dual_flexiv_control.collection.recorder import _schema_mismatches


# --------------------------------------------------------------------------- #
# _resumable (pure)
# --------------------------------------------------------------------------- #


def _make_meta(tmp_path, *, episodes, with_tasks=True):
    d = tmp_path / "ds"
    (d / "meta").mkdir(parents=True, exist_ok=True)
    (d / "meta" / "info.json").write_text(json.dumps({"total_episodes": episodes}))
    if with_tasks:
        (d / "meta" / "tasks.parquet").write_bytes(b"\0")
    return str(d)


def test_resumable_true_only_for_complete_nonempty_dataset(tmp_path):
    assert _resumable(_make_meta(tmp_path, episodes=3)) is True


def test_resumable_false_for_zero_episode_leftover(tmp_path):
    # a crashed create: meta present, tasks present, but nothing committed
    assert _resumable(_make_meta(tmp_path, episodes=0)) is False


def test_resumable_false_when_tasks_parquet_missing(tmp_path):
    # exactly the corrupt state that made collection 401 on the Hub
    assert _resumable(_make_meta(tmp_path, episodes=2, with_tasks=False)) is False


def test_resumable_false_when_absent(tmp_path):
    assert _resumable(str(tmp_path / "nope")) is False


# --------------------------------------------------------------------------- #
# _schema_mismatches (pure)
# --------------------------------------------------------------------------- #

_STATE_14 = {
    "observation.state": {"dtype": "float32", "shape": (14,),
                          "names": [f"{s}.q.{i}" for s in ("left", "right") for i in range(7)]},
    "action": {"dtype": "float32", "shape": (16,), "names": ["..."] * 16},
}


def test_schema_match_ignores_bookkeeping_features():
    disk = {k: {**v, "shape": list(v["shape"])} for k, v in _STATE_14.items()}
    disk["timestamp"] = {"dtype": "float32", "shape": [1]}
    disk["episode_index"] = {"dtype": "int64", "shape": [1]}
    assert _schema_mismatches(disk, _STATE_14) == []


def test_schema_mismatch_on_shape():
    # the field failure: a single-arm dataset (state 7) resumed by a bimanual run
    disk = {"observation.state": {"dtype": "float32", "shape": [7],
                                  "names": [f"left.q.{i}" for i in range(7)]},
            "action": {"dtype": "float32", "shape": [8], "names": ["..."] * 8}}
    diffs = _schema_mismatches(disk, _STATE_14)
    assert any("observation.state" in d and "[7]" in d and "[14]" in d for d in diffs)
    assert any("action" in d for d in diffs)


def test_schema_mismatch_on_dtype():
    disk = {k: {**v, "shape": list(v["shape"])} for k, v in _STATE_14.items()}
    disk["observation.state"]["dtype"] = "float64"

    assert any(
        "observation.state" in diff and "dtype" in diff
        for diff in _schema_mismatches(disk, _STATE_14)
    )


def test_schema_mismatch_on_names_at_same_shape():
    disk = {k: {**v, "shape": list(v["shape"])} for k, v in _STATE_14.items()}
    disk["observation.state"]["names"] = [f"{s}.dq.{i}" for s in ("left", "right") for i in range(7)]
    assert any("layout" in d for d in _schema_mismatches(disk, _STATE_14))


def test_schema_mismatch_on_camera_missing_from_run():
    disk = {k: {**v, "shape": list(v["shape"])} for k, v in _STATE_14.items()}
    disk["observation.images.static"] = {"dtype": "video", "shape": [720, 1280, 3]}
    assert any("observation.images.static" in d for d in _schema_mismatches(disk, _STATE_14))


def test_schema_mismatch_on_feature_missing_from_disk():
    assert any("not in the existing dataset" in d for d in _schema_mismatches({}, _STATE_14))


def test_schema_mismatch_on_live_visualization_feature_removed_from_run():
    disk = {k: {**v, "shape": list(v["shape"])} for k, v in _STATE_14.items()}
    disk["viz.factr.left"] = {"dtype": "float64", "shape": [8]}
    disk["viz_meta.factr.left.valid"] = {"dtype": "float32", "shape": [1]}

    diffs = _schema_mismatches(disk, _STATE_14)

    assert any("viz.factr.left" in diff for diff in diffs)
    assert any("viz_meta.factr.left.valid" in diff for diff in diffs)


def test_schema_mismatch_on_skill_feature_removed_from_run():
    disk = {k: {**v, "shape": list(v["shape"])} for k, v in _STATE_14.items()}
    disk["skill.source_index"] = {"dtype": "int64", "shape": [1]}

    assert any(
        "skill.source_index" in diff
        for diff in _schema_mismatches(disk, _STATE_14)
    )


def test_projected_episode_loader_skips_feature_statistics(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dual_flexiv_control.lerobot_local import load_projected_episodes

    path = tmp_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": [0],
                "dataset_from_index": [0],
                "dataset_to_index": [12],
                "data/chunk_index": [0],
                "data/file_index": [0],
                "meta/episodes/chunk_index": [0],
                "meta/episodes/file_index": [0],
                "stats/observation.state/mean": [[1.0, 2.0]],
                "stats/action/q99": [[3.0, 4.0]],
            }
        ),
        path,
    )

    episodes = load_projected_episodes(tmp_path)

    assert len(episodes) == 1
    assert episodes[0]["dataset_to_index"] == 12
    assert episodes[0]["meta/episodes/file_index"] == 0
    assert all(not name.startswith("stats/") for name in episodes.column_names)


def embed_images(rows):
    """Stand in for the module-level helper used by older LeRobot writers."""
    return f"embedded {rows}"


def test_image_map_bypass_is_local_and_restored_on_failure():
    from dual_flexiv_control.collection.recorder import _skip_lerobot_image_embedding

    class Dataset:
        def __init__(self, **meta):
            self.meta = SimpleNamespace(**meta)

        def save_episode(self, *, rows="frames"):
            return embed_images(rows)

    video = Dataset(image_keys=[])
    image = Dataset(image_keys=["camera"])
    with pytest.raises(OSError, match="save failed"), _skip_lerobot_image_embedding(video):
        assert video.save_episode() == "frames"
        assert image.save_episode() == "embedded frames"
        raise OSError("save failed")
    assert video.save_episode() == "embedded frames"
    for dataset in (image, Dataset()):
        with _skip_lerobot_image_embedding(dataset) as skipped:
            assert not skipped
            assert dataset.save_episode() == "embedded frames"


def test_shared_episode_recorder_enriches_and_commits_depth(tmp_path):
    from dual_flexiv_control.recording import EpisodeRecorder
    from dual_flexiv_control.recording import LiveVisualizationSchema
    from dual_flexiv_control.streams.ring import Samples

    class Sink:
        def __init__(self):
            self.dataset_dir = str(tmp_path)
            self.dataset = SimpleNamespace(
                meta=SimpleNamespace(total_episodes=0)
            )
            self.frames = []
            self.episodes = []
            self.finalized = False

        @property
        def episodes_saved(self):
            return len(self.episodes)

        def add_frame(self, frame):
            self.frames.append(frame)

        def save_episode(self, metadata):
            self.episodes.append(metadata)
            self.dataset.meta.total_episodes += 1

        def discard_episode(self):
            self.frames.clear()

        def finalize(self):
            self.finalized = True

    def samples(value, dtype, timestamp):
        data = np.asarray(value, dtype=dtype).reshape(1, -1)
        return Samples(
            data,
            np.array([timestamp], dtype=np.int64),
            np.array([0], dtype=np.int64),
        )

    base = {
        "action": {"dtype": "float32", "shape": (1,), "names": ["a"]},
    }
    inline = {
        "left/dq": SimpleNamespace(sample_shape=(2,), dtype="float64"),
    }
    depth = {
        "cam/static/depth": SimpleNamespace(
            sample_shape=(2, 2), dtype="float32"
        ),
    }
    schema = LiveVisualizationSchema(
        base,
        live_stream_metadata=inline,
        derived_stream_shapes={"eval/left/q_horizon": (2,)},
    )
    sink = Sink()
    recorder = EpisodeRecorder(
        sink,
        schema,
        depth_stream_metadata=depth,
        run_id="shared",
    )
    snapshot = {
        "left/dq": samples([1.0, 2.0], np.float64, 7),
        "cam/static/depth": samples(np.arange(4), np.float32, 8),
    }
    recorder.add_frame(
        {"action": np.ones(1, dtype=np.float32), "task": "test"},
        live_snapshot=snapshot,
        live_values={"eval/left/q_horizon": (np.array([3.0, 4.0]), 9)},
        tick_timestamp_ns=10,
    )
    recorder.save_episode({"mode": "test"})
    recorder.finalize()

    frame = sink.frames[0]
    np.testing.assert_array_equal(frame["viz.left.dq"], [1.0, 2.0])
    np.testing.assert_array_equal(frame["viz.eval.left.q_horizon"], [3.0, 4.0])
    assert frame["viz_meta.left.dq.timestamp_ns"][0] == 7
    assert frame["viz.tick_timestamp_ns"][0] == 10
    episode = sink.episodes[0]
    assert episode["live_visualization"]["frames"] == 1
    sidecar = tmp_path / episode["live_visualization"]["path"]
    manifest = json.loads((sidecar / "manifest.json").read_text())
    assert manifest["streams"]["cam/static/depth"]["timestamps_ns"] == [8]
    assert sink.finalized is True


# --------------------------------------------------------------------------- #
# create / resume round-trip (needs lerobot)
# --------------------------------------------------------------------------- #


def test_evaluation_metadata_keeps_operator_result_in_dfc_metrics():
    from types import SimpleNamespace

    from dual_flexiv_control.policy import evaluation_metadata

    task = SimpleNamespace(
        language_instruction="pick",
        collection=SimpleNamespace(repo_id="dfc/pick"),
        eval=SimpleNamespace(
            frequency_hz=10,
            num_timesteps=100,
            home_tolerance=0.1,
            home_timeout_s=5,
            home_settle_s=0.2,
        ),
    )
    policy_cfg = SimpleNamespace(
        name="pi",
        kind="openpi",
        adapter="openpi",
        transport="websocket",
        host="localhost",
        port=8000,
        control=SimpleNamespace(kind="qpos"),
        replan_steps=5,
    )
    common = dict(
        task=task,
        policy_cfg=policy_cfg,
        policy=SimpleNamespace(server_metadata={}),
        run_id="run",
        control_sides=["left"],
        timesteps=3,
        inferences=1,
        completed=False,
        error=None,
    )

    assert evaluation_metadata(**common, success=True)["metrics"] == {
        "success": True
    }
    assert evaluation_metadata(**common, success=False)["metrics"] == {
        "success": False
    }
    assert evaluation_metadata(**common, success=False, success_source="policy")["metrics"] == {
        "success": False, "success_source": "policy"
    }
    assert evaluation_metadata(**common)["metrics"] == {}


def test_a_failed_rollouts_episode_is_marked_with_the_reason():
    from types import SimpleNamespace

    from dual_flexiv_control.policy import evaluation_metadata

    task = SimpleNamespace(
        language_instruction="take a block",
        collection=SimpleNamespace(repo_id="dfc/jenga"),
        eval=SimpleNamespace(frequency_hz=15, num_timesteps=100, home_tolerance=0.1,
                             home_timeout_s=5, home_settle_s=0.2),
    )
    policy_cfg = SimpleNamespace(
        name="skills", kind="skills", adapter="openpi", transport="websocket",
        host="127.0.0.1", port=28100, control=SimpleNamespace(kind="qpos"), replan_steps=1,
    )
    common = dict(task=task, policy_cfg=policy_cfg, policy=SimpleNamespace(server_metadata={}),
                  run_id="run", control_sides=["right"], timesteps=19, inferences=3,
                  completed=False, error=None)
    error = "ValueError: push_m 0.050 m is more than the slender fingertips can enter"
    marked = evaluation_metadata(**common, failure=error, stop_reason=f"policy_error: {error}")
    assert marked["rollout"]["failed"] is True and marked["rollout"]["failure"] == error
    assert marked["rollout"]["error"] is None  # the eval process itself did not raise
    assert marked["metrics"] == {}  # not a trial: nobody but a person labels it
    plain = evaluation_metadata(**common)
    assert plain["rollout"]["failed"] is False and plain["rollout"]["failure"] is None
    assert plain["rollout"]["target_timesteps"] == 100
    policy_cfg.skill = SimpleNamespace(continuous=True)
    continuous = evaluation_metadata(**{**common, "timesteps": 200, "completed": True})
    assert continuous["rollout"]["target_timesteps"] is None
    assert continuous["rollout"]["recorded_timesteps"] == 200
    assert continuous["rollout"]["completed"] is False

pytest.importorskip("lerobot")


@pytest.mark.parametrize("empty_root", [False, True])
def test_eval_episode_metadata_roundtrip(tmp_path, empty_root):
    from types import SimpleNamespace

    from dual_flexiv_control.collection import LeRobotRecorder
    from dual_flexiv_control.collection import read_dataset_metadata
    from dual_flexiv_control.dashboard import storage

    cfg = SimpleNamespace(repo_id="dfc/eval", frequency_hz=15)
    if empty_root:
        # A stale reader recreated the source directory after Storage moved it.
        (tmp_path / cfg.repo_id).mkdir(parents=True)
    recording = SimpleNamespace(
        root=str(tmp_path),
        image_writer_processes=0,
        image_writer_threads=1,
        streaming_encoding=False,
        resume=True,
        video=False,
        push_to_hub=False,
    )
    features = {
        "observation.state": {
            "dtype": "float32", "shape": (1,), "names": ["q"],
        },
        "action": {"dtype": "float32", "shape": (1,), "names": ["a"]},
        "eval.raw_prediction": {
            "dtype": "float32", "shape": (1,), "names": ["raw_a"],
        },
    }
    recorder = LeRobotRecorder(
        cfg, recording, features, dataset_kind="eval",
        dataset_metadata={"task": {"instruction": "test"}},
    )
    recorder.add_frame({
        "observation.state": np.zeros(1, dtype=np.float32),
        "action": np.ones(1, dtype=np.float32),
        "eval.raw_prediction": np.full(1, 2, dtype=np.float32),
        "task": "test",
    })
    recorder.save_episode({
        "policy": {"name": "openpi"}, "metrics": {"success": False},
    })
    recorder.finalize()

    metadata = read_dataset_metadata(tmp_path / "dfc" / "eval")
    assert metadata["kind"] == "eval"
    assert metadata["episodes"]["0"]["policy"]["name"] == "openpi"
    assert metadata["episodes"]["0"]["metrics"]["success"] is False
    assert metadata["episodes"]["0"]["recorded_at"]
    dataset = storage.discover_datasets(str(tmp_path))[0]
    assert dataset.kind == "eval"
    stored_episode = storage.list_episodes(dataset)[0]
    assert stored_episode.metadata["policy"]["name"] == "openpi"
    assert stored_episode.metadata["metrics"]["success"] is False
    assert stored_episode.recorded_at


def test_recorder_refuses_nonempty_root_without_meta(tmp_path):
    from dual_flexiv_control.collection import LeRobotRecorder, RecorderUnavailable
    from dual_flexiv_control.configs import RecordingCfg

    cfg = SimpleNamespace(repo_id="dfc/eval", frequency_hz=15)
    root = tmp_path / cfg.repo_id
    root.mkdir(parents=True)
    marker = root / ".keep"
    marker.write_text("preserve me")
    with pytest.raises(RecorderUnavailable, match="leaving it untouched"):
        LeRobotRecorder(cfg, RecordingCfg(root=str(tmp_path)), {}, dataset_kind="eval")
    assert marker.read_text() == "preserve me"


def _cfg_and_features(root, repo_id):
    from hydra import compose, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    from dual_flexiv_control.collection import FrameBuilder
    from dual_flexiv_control.cameras import view_shape
    from dual_flexiv_control.configs import register_configs

    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = OmegaConf.to_object(compose(config_name="config", overrides=[
            "rig=bimanual",
            # the test brings its own tiny camera so it doesn't depend on which
            # cameras the rig currently enables
            "+camera@cameras.testcam=zedx_wrist",
            "cameras.testcam.placement=static",
            "cameras.testcam.width=32", "cameras.testcam.height=24",
            f"recording.root={root}", f"task.collection.repo_id={repo_id}",
        ]))
    cfg.cameras = {"testcam": cfg.cameras["testcam"]}
    b = FrameBuilder(cfg.arms, list(cfg.arms), cfg.cameras, cfg.task.language_instruction,
                     cfg.task.state_signals, video=True)
    metadata = {}
    for name in b.stream_names:
        parts = name.split("/")
        if parts[0] == "factr":
            side = parts[-1]
            dim = int(cfg.factr.servers[side].dof)
            shape, dtype = (dim,), "float64"
        elif parts[0] == "cam":
            shape = view_shape(cfg.cameras[parts[1]], parts[2])
            dim, dtype = int(np.prod(shape)), "uint8"
        else:
            stream = cfg.arms[parts[0]].streams[parts[1]]
            dim, dtype = int(stream.dim), stream.dtype
            shape = (dim,)
        metadata[name] = SimpleNamespace(
            dim=dim, dtype=dtype, sample_shape=shape
        )
    b.bind_stream_metadata(metadata)
    return cfg, b


def _record_episode(rec, builder, cfg, ep):
    from dual_flexiv_control.streams.ring import Samples

    def smp(v, dt=np.float64):
        return Samples(np.asarray(v, dt).reshape(1, -1), np.array([1], np.int64), np.array([0], np.int64))

    cam = cfg.cameras["testcam"]
    for i in range(5):
        obs = {"left/q": smp(np.zeros(7)), "right/q": smp(np.ones(7)),
               "factr/left": smp(np.zeros(8)),
               "factr/raw/left": smp(np.zeros(8)),
               "factr/right": smp(np.ones(8)),
               "factr/raw/right": smp(np.ones(8)),
               "cam/testcam/left": smp((np.arange(cam.height * cam.width * 3) % 256).astype(np.uint8), np.uint8)}
        rec.add_frame(builder.build(obs, {"left": 0.01 * ep * np.ones(7), "right": 0.02 * ep * np.ones(7)},
                                    {"left": 0.1 * ep, "right": 0.2 * ep}))
    rec.save_episode()


def _seed_complete_dataset(root, repo_id, features, episodes=5):
    """A minimal on-disk dataset that passes _resumable: meta/info.json with
    committed episodes + the given features, and a tasks.parquet stub."""
    dd = os.path.join(root, repo_id, "meta")
    os.makedirs(dd, exist_ok=True)
    feats = {k: {**v, "shape": list(v["shape"])} for k, v in features.items()}
    with open(os.path.join(dd, "info.json"), "w") as f:
        json.dump({"total_episodes": episodes, "fps": 15, "features": feats}, f)
    with open(os.path.join(dd, "tasks.parquet"), "wb") as f:
        f.write(b"\0")
    return os.path.join(root, repo_id)


def test_recorder_refuses_resume_onto_mismatched_schema(tmp_path):
    from dual_flexiv_control.collection import LeRobotRecorder
    from dual_flexiv_control.collection.recorder import RecorderUnavailable

    root = str(tmp_path)
    cfg, builder = _cfg_and_features(root, "dual_flexiv/mismatched")
    feats = builder.features()

    # the field failure: the dataset on disk was recorded single-arm (state 7)
    old = dict(feats)
    old["observation.state"] = {"dtype": "float32", "shape": (7,),
                                "names": [f"left.q.{i}" for i in range(7)]}
    old["action"] = {"dtype": "float32", "shape": (8,),
                     "names": [f"left.q_d.{j}" for j in range(7)] + ["left.gripper"]}
    dataset_dir = _seed_complete_dataset(root, "dual_flexiv/mismatched", old)

    with pytest.raises(RecorderUnavailable, match="different schema"):
        LeRobotRecorder(cfg.task.collection, cfg.recording, feats)
    # the mismatched dataset is left untouched, never recreated
    assert os.path.isfile(os.path.join(dataset_dir, "meta", "info.json"))


def test_recorder_never_deletes_complete_dataset_when_resume_off(tmp_path):
    from dual_flexiv_control.collection import LeRobotRecorder
    from dual_flexiv_control.collection.recorder import RecorderUnavailable

    root = str(tmp_path)
    cfg, builder = _cfg_and_features(root, "dual_flexiv/noresume")
    feats = builder.features()
    dataset_dir = _seed_complete_dataset(root, "dual_flexiv/noresume", feats)

    cfg.recording.resume = False
    with pytest.raises(RecorderUnavailable, match="refusing to delete"):
        LeRobotRecorder(cfg.task.collection, cfg.recording, feats)
    assert os.path.isfile(os.path.join(dataset_dir, "meta", "info.json"))


def test_image_recording_embeds_png_bytes_in_parquet(tmp_path):
    import pyarrow.parquet as pq

    from dual_flexiv_control.collection import LeRobotRecorder

    cfg, builder = _cfg_and_features(str(tmp_path), "dual_flexiv/stills")
    cfg.recording.video = builder.video = False
    rec = LeRobotRecorder(cfg.task.collection, cfg.recording, builder.features())
    try:
        _record_episode(rec, builder, cfg, ep=0)
    finally:
        rec.finalize()

    table = pq.read_table(tmp_path / "dual_flexiv/stills/data")
    images = table[builder.image_keys[0]].to_pylist()
    assert len(images) == 5
    assert all(image["bytes"].startswith(b"\x89PNG") for image in images)


def test_recorder_recreates_corrupt_leftover_then_resumes(tmp_path, monkeypatch):
    from dual_flexiv_control.collection import LeRobotRecorder

    def unexpected_image_map(*args, **kwargs):
        pytest.fail("video-only saves should never map image embedding over frame rows")

    def unexpected_full_load(root):
        pytest.fail(f"recorder loaded all episode statistics at {root}")

    monkeypatch.setattr("lerobot.datasets.io_utils.embed_table_storage", unexpected_image_map)
    monkeypatch.setattr("lerobot.datasets.dataset_metadata.load_episodes", unexpected_full_load)
    monkeypatch.setattr("lerobot.datasets.dataset_writer.load_episodes", unexpected_full_load)

    root = str(tmp_path)
    cfg, builder = _cfg_and_features(root, "dual_flexiv/collected")
    coll = cfg.task.collection
    feats = builder.features()

    # Seed exactly the corrupt state from the field: meta/info.json (0 episodes),
    # no tasks.parquet — this previously 401'd against the Hub on resume.
    dd = os.path.join(root, "dual_flexiv", "collected", "meta")
    os.makedirs(dd, exist_ok=True)
    with open(os.path.join(dd, "info.json"), "w") as f:
        json.dump({"total_episodes": 0, "total_frames": 0, "fps": 15, "video_keys": []}, f)

    # create over the corrupt leftover (must not touch the Hub), record one episode
    rec = LeRobotRecorder(coll, cfg.recording, feats)
    _record_episode(rec, builder, cfg, ep=0)
    rec.finalize()
    assert rec.dataset.meta.total_episodes == 1

    # resume the now-valid dataset and append a second episode (the path that used
    # to crash on the missing start_image_writer)
    rec2 = LeRobotRecorder(coll, cfg.recording, feats)
    assert rec2.dataset.meta.total_episodes == 1
    _record_episode(rec2, builder, cfg, ep=1)
    rec2.finalize()
    assert rec2.dataset.meta.total_episodes == 2
