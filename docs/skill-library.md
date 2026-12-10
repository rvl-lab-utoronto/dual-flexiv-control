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
| `motion.py` | `hold`, `follow` (a JointPlan), `ramp_gripper`; other driven arms hold still |
| `jenga.py` | One round of Jenga with one arm: `jenga_tower` (measure the tower), `jenga_candidates`, `jenga_plan`, `jenga_probe` (poke a block and feel whether it is loose), `jenga_pull`, `jenga_compare`, and `jenga_round`, which does all of it. See [jenga-take-block.md](jenga-take-block.md) |

`dfc-agent-skills list` prints them with their first docstring line. The dashboard's
**Skills** view (next to Policy Learning) shows the same list, read from the
files on disk without loading them, with the repository commit it is at.

The first four files were taken from code that `pick_orange_sponge`, `pick_orange_sponge_to_box`
and `jenga_stack` each defined for themselves, keeping its arithmetic and its
checks and moving task constants (prompts, colours, thresholds) into parameters.
`tests/test_skill_library.py` checks `top_face` against `jenga_stack`'s own copy,
and runs a pick written only with skills against the Jenga test's simulated
table, camera and gripper. The built-in programs themselves are unchanged: they
still use their own copies.

`jenga.py` was written for the task (2026-12-08), not mined: it went in through
`dfc-agent-skills check` and `accept` like any candidate, with its own tests
(`tests/test_jenga_round.py`).

## Launching skills on the arms

A skill that takes `robot` first and yields joint targets (a *behaviour*) can be
launched from the dashboard when its file lists it in a `LAUNCH` dict. The
[skill server](../clients/dfc_skill_server/README.md) (`dfc-skill-server`, port 28100)
reads the library at its HEAD commit, offers those behaviours in the dashboard's
**Skill** row (Run row policy `skills`), and runs the chosen one when a person presses
▶ Run. Uncommitted edits are not run. `skills/jenga_rounds.py` holds the four Jenga
behaviours that used to be the platform programs `jenga_take_block`, `wooden_jenga`,
`wooden_jenga_right` and `wooden_jenga_sweep`.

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
