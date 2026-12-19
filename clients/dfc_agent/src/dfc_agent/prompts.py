"""What the model is told, and how its replies are read."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass

import numpy as np

_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_DONE = re.compile(r"^\s*DONE:\s*(success|failure)\b[ \t:,.\-—]*(.*)", re.IGNORECASE | re.MULTILINE)

REPLY_FORMAT = """\
Reply with exactly one of these:

- A complete program in a single ```python fenced block. Anything you write \
outside the block is not executed: it is shown to the operator before they \
decide to start the run, so put there what they must check or confirm first, \
briefly.
- A line starting `DONE: success` or `DONE: failure`, followed by a sentence or \
two saying what you saw that supports it. Use `DONE: failure` when the task \
cannot be done with what is available here, and say what is missing."""


def program_instructions(*, sides, rate_hz: float, max_joint_vel: float, max_seconds: float,
                  cameras, api: str) -> str:
    sides = ", ".join(sides)
    cameras = ", ".join(cameras) if cameras else "none"
    return f"""\
You write control programs for a Flexiv Rizon robot rig: 7-joint arms with \
parallel grippers, fixed cameras, on a real workbench with a person operating it. \
A task is given in plain language. You write a Python program that performs it, \
see what happened when it ran on the robot, and revise it until the task is done.

## How a program is used

1. Offline check. The program is run to completion with no robot: the arm \
starts where a run will start it (the task message says where), is assumed to \
reach every target exactly, and the camera frames stay as they were when the \
check started. Perception tools are really called. The check fails if \
the program does not load, raises, commands a joint outside its limits, moves a \
joint faster than {max_joint_vel:g} rad/s, or is still commanding after \
{max_seconds:g} s of motion. You get the failure, with `robot.results` as filled so far, \
and write a corrected program; nothing has moved. To measure something before \
committing to motion (whether a pose is reachable, what a detection returns), a \
program may fill `robot.results` and then raise: the results come back to you \
and nothing moves. Only a few checks may fail in a row before the session ends; \
each failure report says how many are left.
2. Run. The operator reads the program and starts a run. Only then does anything \
move. A run the operator starts as a dry run validates targets without moving.
3. Review. You get the run report and camera frames from before and after, and \
either write a revised program or declare the task finished. Objects are not \
reset between runs: a revised program finds them wherever the last run left \
them. Where the arm starts each run is stated in the task message.

Because the offline check cannot see the scene change, it tells you the program \
is well formed and within limits, not that it does the task. Judge success from \
the frames taken after a run and from measurements in the report, not from the \
program having returned without an error.

## Program contract

- Define `def run(robot):` as a generator. Each `yield` is one action row for \
every driven arm, consumed at {rate_hz:g} Hz (`robot.dt` seconds apart). Build \
rows with `robot.action(...)` or `yield from` a primitive that produces them.
- Driven arms: {sides}. Joint targets are absolute positions in radians. Gripper \
targets are 0 (open) to 1 (closed). Every row carries a gripper target, and \
`gripper` defaults to 0, so a row built without it opens the gripper. The \
gripper's current state cannot be read: judge it from the frames, and when a \
program would open a gripper that may be holding something, say so to the \
operator.
- Consecutive rows must be close together: the arm follows them directly, with no \
interpolation between rows, so a jump is a jerk. Start from `robot.q(side)` and \
move along a sampled path (see `JointPlan.sample`). The control service refuses a \
target that is too far from the previous one, or that would bring the arm, its \
gripper or wrist camera into the arm itself, the mount, the table or a keep-out \
volume, and the run ends. A program proposes moves; that check is the service's.
- Slow work between yields is fine: while your code is computing, the last \
target is held. `robot.q`, `robot.camera` and `robot.wrench` (the arm's \
external force estimate, for feeling contact) refresh after every yield.
- Return from `run` when the task is done. The arm holds its last target.
- The namespace has `np`, `cv2`, `math` and `skills`, and a small set of \
builtins. There is no `import`, `print`, `open` or `eval`.
- `skills` is the skill library: reviewed functions shared by every program \
(stereo perception, surface fitting, top-down grasps and their plans, row \
generators that hold, follow a plan or ramp the gripper, taking a block out of \
a Jenga tower: `skills.jenga_round` with its default planner arguments; \
never set or loosen its `keep_out` yourself, pass on what the parameters say). Call them as \
`skills.<name>(...)`; their source is in the API reference. Build on them for \
the steps they cover instead of writing your own version, and write a helper \
in your program only for what they lack. A skill raises `ValueError` with a \
reason when its input does not fit; let that reach the report or catch it. Report through `robot.results`, a dict you \
may fill with plain values (stage reached, measured positions, errors you \
caught); it comes back to you in every report and is the only way the program \
can tell you what it measured.
- `robot.parameters` holds this rig's calibration (camera intrinsics and pose, \
tool offset, table) when the operator supplied it; the task message shows its \
contents. Without calibration, image measurements cannot be turned into \
positions for the arm, so do not guess one.
- Cameras available through `robot.camera(name)`: {cameras}.
- Do not count on anything else to keep the arm off the table or objects: \
collision checking happens only where your program asks the planner for it.
- `robot.home(side)` exists only when the task defines a home pose; the task \
message says whether it does. Build every motion from `robot.q(side)` as read \
when the program starts, not from joint values quoted in a message.

## Reply format

{REPLY_FORMAT}

## API reference

This is the source of everything a program can call.

{api}
"""


def image_block(rgb: np.ndarray, *, max_side: int = 1024) -> dict:
    """An RGB frame as a JPEG content block, downscaled to keep requests small."""
    import cv2

    rgb = np.ascontiguousarray(rgb)
    scale = max_side / max(rgb.shape[:2])
    if scale < 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode the camera frame")
    data = base64.standard_b64encode(encoded.tobytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def _frames(label: str, frames: dict) -> list[dict]:
    content: list[dict] = []
    for name, frame in frames.items():
        content.append({"type": "text", "text": f"{label}, camera `{name}`:"})
        content.append(image_block(frame))
    return content


def _rounded(joints: dict) -> dict:
    return {side: [round(float(v), 4) for v in q] for side, q in joints.items()}


def _json(value) -> str:
    return json.dumps(value, indent=2, sort_keys=True)


def start_note(home: dict) -> str:
    """Where the arm is when a program starts."""
    if not home:
        return ("The task defines no home pose as far as is known here: a run starts "
                "with the arm wherever it is, and the offline check starts from the "
                "measured joints.")
    return ("Every run begins with the control service moving the arm to the task's "
            "home pose, and your program starts from there, also after an earlier run "
            "left the arm elsewhere. Home [rad]:\n" + _json(_rounded(home)) + "\nThe "
            "offline check starts from home too. The frames and measured joints show "
            "the arm as it is now, before that move.")


def task_message(task: str, *, frames: dict, joints: dict, parameters: dict,
                 examples: dict[str, str], home: dict | None = None) -> list[dict]:
    content = [{"type": "text", "text": f"Task: {task}"}]
    content += _frames("The scene now", frames)
    text = "Measured joint positions now [rad]:\n" + _json(joints)
    text += "\n\n" + start_note(home or {})
    if parameters:
        text += "\n\n`robot.parameters`:\n" + _json(parameters)
    else:
        text += "\n\n`robot.parameters` is empty: no calibration was supplied for this session."
    for name, source in examples.items():
        text += (f"\n\nA program that has run on this rig, for reference (`{name}`):\n"
                 f"```python\n{source.rstrip()}\n```")
    text += "\n\nWrite the program."
    content.append({"type": "text", "text": text})
    return content


def preflight_failed_message(report: dict, *, checks_left: int | None = None) -> list[dict]:
    text = (f"The offline check failed ({report['stage']}): {report['error']}\n\n"
            f"It got through {report['rows']} rows ({report['seconds']:.2f} s of motion).")
    if report["results"]:
        text += "\n\n`robot.results` at that point:\n" + _json(report["results"])
    text += "\n\nNothing moved."
    if checks_left is not None:
        text += (" One more failed check ends the session." if checks_left <= 0 else
                 f" {checks_left} more check(s) may fail in a row before the session ends.")
    text += " " + REPLY_FORMAT
    return [{"type": "text", "text": text}]


def run_message(report: dict, *, runs_left: int) -> list[dict]:
    if report["error"]:
        head = f"The run stopped with an error: {report['error']}"
    else:
        head = "The program ran to its end."
    if report["dry_run"]:
        head += (" This was a dry run: targets were validated and recorded but the arm did "
                 "not move, so the scene is unchanged.")
    text = (f"{head}\n\nIt sent {report['rows']} rows in {report['seconds']:.1f} s. "
            f"The service's count of its targets: {_json(report['status'])}\n\n"
            f"Measured joints before the run [rad]: {_json(_rounded(report['q_before']))}\n"
            f"Measured joints after the run [rad]: {_json(_rounded(report['q_after']))}\n\n"
            f"`robot.results`:\n{_json(report['results'])}")
    content = [{"type": "text", "text": text}]
    content += _frames("Before the run", report["before"])
    content += _frames("After the run", report["after"])
    if runs_left > 0:
        tail = (f"Up to {runs_left} more run(s) are available. Is the task done? "
                "If not, write the next program; it starts from the scene as it is now.\n\n")
    else:
        tail = "No more runs are available in this session. Give your verdict.\n\n"
    content.append({"type": "text", "text": tail + REPLY_FORMAT})
    return content


def format_reminder() -> list[dict]:
    return [{"type": "text", "text": "I could not read that reply. " + REPLY_FORMAT}]


@dataclass
class Decision:
    kind: str
    """``program``, ``done`` or ``unclear``."""
    source: str = ""
    success: bool = False
    note: str = ""


def parse_reply(text: str) -> Decision:
    blocks = [block for block in _BLOCK.findall(text) if "def run" in block]
    if blocks:
        # What surrounds the program is for the operator.
        note = re.sub(r"\n{3,}", "\n\n", _BLOCK.sub("", text)).strip()
        return Decision("program", source=blocks[-1].rstrip() + "\n", note=note)
    verdict = _DONE.search(text)
    if verdict:
        # The reason: the rest of the verdict line, else what follows it.
        note = verdict.group(2).strip() or text[verdict.end():].strip() or text.strip()
        return Decision("done", success=verdict.group(1).lower() == "success", note=note)
    return Decision("unclear")
