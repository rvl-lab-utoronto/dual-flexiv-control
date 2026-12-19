"""Task prompt persistence, independent of the dashboard and hardware."""

import pytest
from omegaconf import OmegaConf

from dual_flexiv_control.dashboard import tasks


@pytest.fixture
def task(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "TASK_GROUP_DIR", tmp_path)
    path = tmp_path / "reset.yaml"
    path.write_text('# Goal\nlanguage_instruction: "Original"  # keep\ncollection:\n  start_qpos:\n    left: [0, 0]\n')
    return path


def test_prompt_roundtrip_preserves_task_and_independent_pose_edits(task):
    initial = tasks.read_task_prompt("reset")
    tasks.save_start_qpos(task, {"left": [1, 2]})
    before = task.read_text()
    prompt = 'Line "one" # blocks 🧱\ncollection: null\n  - keep this as text'
    tasks.save_task_prompt("reset", prompt, expected=initial)
    assert OmegaConf.load(task).language_instruction == tasks.read_task_prompt("reset") == prompt
    assert task.read_text().splitlines()[0] == "# Goal"
    assert task.read_text().split("  # keep")[1] == before.split("  # keep")[1]
    with pytest.raises(ValueError, match="changed elsewhere"):
        tasks.save_task_prompt("reset", "Stale", expected=initial)
    assert tasks.read_task_prompt("reset") == prompt


def test_replace_block_scalar_keeps_next_setting(task):
    task.write_bytes(b"language_instruction: |-\r\n  Old\r\neval: {}\r\n")
    tasks.save_task_prompt("reset", "New", expected="Old")
    assert task.read_bytes() == b'language_instruction: "New"\r\neval: {}\r\n'


@pytest.mark.parametrize("prompt", ["", "   \n", "???", "${oc.env:HOME}", "a\x00b"])
def test_invalid_prompt_leaves_file_intact(task, prompt):
    before = task.read_bytes()
    with pytest.raises(ValueError):
        tasks.save_task_prompt("reset", prompt, expected="Original")
    assert task.read_bytes() == before


def test_reject_symlinks_paths_and_ambiguous_fields(task):
    task.with_name("link.yaml").symlink_to(task)
    for name in ["link", "../reset", str(task.with_suffix(""))]:
        with pytest.raises(ValueError):
            tasks.save_task_prompt(name, "Edited", expected="Original")
    for source in ["collection: {}", "language_instruction: [bad]",
                   "language_instruction: first\nlanguage_instruction: second"]:
        task.write_text(source)
        with pytest.raises(ValueError):
            tasks.read_task_prompt("reset")


def test_bimanual_layer_has_its_own_dataset_and_two_hand_goal():
    from dual_flexiv_control.session import compose_config

    name = "jenga_layer_bimanual"
    task = compose_config(["rig=bimanual", f"task={name}"]).task
    assert task.collection.repo_id == "dfc/" + name
    assert set(task.collection.start_qpos) == {"left", "right"}
    assert task.language_instruction == tasks.read_task_prompt(name)
    assert all(word in task.language_instruction for word in ("both hands", "one Jenga layer", "three loose"))


def test_bimanual_tower_is_a_separate_nine_block_task():
    from dual_flexiv_control.session import compose_config

    name = "jenga_tower_bimanual"
    assert name in {entry.name for entry in tasks.discover_tasks()}
    task = compose_config(["rig=bimanual", f"task={name}", "policy=skills"]).task
    assert task.collection.repo_id == "dfc/" + name
    assert set(task.collection.start_qpos) == {"left", "right"}
    assert task.eval.num_timesteps == 21600
    assert task.language_instruction == tasks.read_task_prompt(name)
    for phrase in ("both hands", "three-layer", "nine loose wooden blocks", "90 degrees"):
        assert phrase in task.language_instruction
