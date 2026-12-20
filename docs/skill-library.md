# The skill library

`run(robot)` programs cannot import, so before this library each program carried
its own copy of the same helpers. The skill library is one shared, reviewed copy.
It is not part of this repository: it is its own git repository, `~/cijntje-skills` (github.com/rvl-lab-utoronto/cijntje-skills)
(files in `skills/`), versioned apart from the platform and the agent layer.
Every program sees it as `skills`:

```python
def run(robot):
    left, right = skills.stereo_pair(robot, robot.parameters)
    mask = skills.segment_one(robot, left, "green block")
    ...
    yield from skills.follow(robot, side, approach)
```

These are not the dashboard's teach-and-repeat skills (`dual_flexiv_control/skills.py`,
recorded joint trajectories). The two share a word and nothing else.

## What is in it

| File | Skills |
|---|---|
| `geometry.py` | `rigid_transform` (check a calibrated 4x4), `top_face` (fit an object's top face: centre, normal, short axis, size) |
| `perception.py` | `stereo_pair`, `stereo_depth`, `pixels_to_base`, `mask_points` (mask + depth -> base-frame points), `segment_one` (exactly one SAM3 mask, optionally colour-checked), `touches_border` |
| `grasp.py` | `top_down_grasp` (pose and gripper command across the short side), `plan_pick` (approach, straight descent, straight lift; tries both 180-degree turns of the grasp) |
| `motion.py` | `follow_bimanual` moves both arms together. `hold`, `follow` and `ramp_gripper` hold the other driven arm still. |
| `wood_scene.py`, `wood_motion.py` | Calibrated block observations, guarded pushes and transfers |
| `wood_reset.py`, `wood_policy.py` | [General reset and one turn of wooden Jenga](wooden-jenga.md) |

`dfc-agent-skills list` prints the local functions with their first docstring line.
Agent Manager is its own web service on port 8505 of the rig machine
(`python -m dual_flexiv_control.dashboard.agent_manager --server http://127.0.0.1:28100`,
user unit `deploy/dfc-agent-manager.service`). It shows the skill server named on its
command line and keeps its address when the dashboard restarts. In the dashboard,
**Agent Manager** beside the skill or profile selector opens it in a separate tab. **Skill library** searches launchable skills,
helper functions and filenames. Select a function to jump to its definition or
a filename to read from the top. The viewer shows the full Python file from the
commit loaded by that server. Local edits appear only after the server loads a
new commit.

**Active run** follows the skill, task, arguments, results and agent decisions
for that launch. Expand **Context** to inspect an individual decision. During a
continuous rollout, the profile stays fixed while the active skill can change.
The view distinguishes waiting for a choice from running a skill. **View source**
jumps to the running skill's definition when the library still has
the same commit as the run. When idle, the
server keeps its last run visible until another run starts or the server restarts.

The first four files were taken from code that `pick_orange_sponge`, `pick_orange_sponge_to_box`
and `jenga_stack` each defined for themselves, keeping its arithmetic and its
checks and moving task constants (prompts, colours, thresholds) into parameters.
`tests/test_skill_library.py` checks `top_face` against `jenga_stack`'s own copy,
and runs a pick written only with skills against the Jenga test's simulated
table, camera and gripper. The built-in programs themselves are unchanged: they
still use their own copies.

## Timing a Cartesian move

For a plan from `robot.planning.cartesian_path`, `plan.sample(robot.dt)`
times the full path in one pass. The intermediate IK waypoints describe the
path, so the arm can move through them without stopping. To request a stop
at a specific pose, end one plan there and start the next from that pose.

For collision-checked plans, the sampler checks the smoothed commands and
the moves between them against the original obstacles and stationary arm
pose. If smoothing fails, it tries the original straight joint segments
with a stop at each corner. If those commands fail the collision check too,
sampling raises `PlanningError`. Plan again if the scene has changed.
Joint-space detours keep their checked corners.

## Planning a move with both arms

Declare `"sides": ["left", "right"]` in the skill's `LAUNCH` entry. Pass the
full robot and a goal of seven joint angles in radians for each side.

```python
def move_pair(robot, q_left, q_right, boxes, grippers):
    """Move both arms to their joint goals. Boxes are in the right base frame."""
    plan = robot.planning.bimanual_path(
        goals={"left": q_left, "right": q_right},
        obstacles=boxes, obstacle_frame="right",
    )
    yield from skills.follow_bimanual(robot, plan, gripper=grippers)
```

Set `grippers` to a dict such as `{"left": 1.0, "right": 0.0}` or one value
for both. The targets stay fixed during the move and default to open.
`yield from plan.actions(robot, gripper=grippers)` produces the same rows
without depending on the skill library helper.

The planner starts at both measured joint positions. For offline planning
or a later phase, `start` accepts the same two keys as `goals`. Ensure the
arms are at that start before following the plan. Each phase ends at rest.

- Share one list of task boxes. The default frame is `"mount"`, the common
  frame used by `robot.base_pose`. Set `obstacle_frame` to `"left"` or
  `"right"` for boxes already in an arm's base frame. Both arms are checked
  against every box and the calibrated rig.
- The planner checks the direct segment first. If blocked, RRT-Connect
  searches all 14 joints together. Every segment is checked with both
  arms moving. Use `allow_detour=False` to refuse a blocked direct move.
  A detour can move an arm even when its goal matches its start. Use the
  single-arm planner when the other arm must stay still.
- `plan.sample(robot.dt)` returns an N × 14 array with the left joints first.
  TOPP-RA times both arms together under the same `max_velocity` (rad/s) and
  `max_acceleration` (rad/s²) limits. The helper packs these samples and
  gripper targets into 16-value action rows.

This plans joint motion to paired goals. It does not constrain the relative
pose of the grippers or model a shared object during a two-handed carry.

## Launching skills on the arms

List public generator functions taking `robot` first in the file's `LAUNCH` dict.
The [skill server](../clients/dfc_skill_server/README.md) loads one committed
library per rollout. The dashboard uses those entries as resource profiles.
**Run** starts holding. An [agent](agentic-policies.md) selects the first skill
and can switch at a return or `yield from robot.handoff(reason)`. The wooden
tower entries are `jenga_reset` and `wooden_jenga_handoff`.

## Rules for a skill file

- Restricted code like a program: no imports; `np`, `cv2`, `math` and `skills`
  are supplied, with the same small set of builtins.
- Every function without a leading underscore is a skill and must have a
  docstring; underscore helpers stay private to the file.
- Two files may not define the same skill, and a file may not define `run`.
- A skill may call another as `skills.<name>`.
- Raise `ValueError` with a reason when an input does not fit.

`compile_program(source, filename, skills=None)` loads the library from
`~/cijntje-skills/skills` (or the directory `DFC_SKILLS_DIR` names) fresh for each
program, and fails if that directory is missing; pass a `SkillLibrary` to use another. A program saved by
the agent therefore runs with whatever the library is when it runs; the agent
records the library's digest in each session's `outcome.json`.

## Growing it

`dfc-agent-skills` (in `clients/dfc_agent`) follows CaP-X's recipe, taking
programs that succeeded and having a model pull out recurring, task-agnostic
logic, with a person between the model and the library:

```bash
dfc-agent-skills propose --builtins      # successful agent sessions (+ built-ins) -> candidates
dfc-agent-skills check ~/dfc-agent/skill_candidates/<time>/<file>.py
dfc-agent-skills accept ~/dfc-agent/skill_candidates/<time>/<file>.py
```

`propose` writes candidate files and a `report.md` (why each was proposed, and
whether it loads next to the library) under `~/dfc-agent/skill_candidates/`; it
never writes to the library. `accept` re-checks a candidate and copies it into
`~/cijntje-skills/skills/`, refusing to overwrite a file unless `--replace`, and refusing a
replacement that drops a skill the library or a built-in program still calls.
What it leaves is an uncommitted change in the cijntje-skills repository: read it,
add a test here, run the suite, commit there. Loading is all the check proves.
