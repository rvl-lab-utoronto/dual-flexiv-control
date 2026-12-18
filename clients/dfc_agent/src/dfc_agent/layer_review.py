"""Shared grading rules for the single-layer CaP task and its two offline reviewers."""

from bisect import bisect_left
import math
import re

TASK = "jenga_layer_bimanual"
# Inclusive upper bounds for 5, 4, 3 and 2 points. Verified completion earns at least 1.
TIME_S = (60, 120, 240, 360)
FIELD_BYTES = 600
HANDS = ("both", "left", "right", "neither", "unknown")
SCORES = ("0", "1", "2", "3", "4", "5", "unknown")
PRIORITY = ("correctness", "generality", "efficiency", "smoothness")
_GRADE_HEADER = re.compile(r"\(" + ", ".join(rf"{axis} ([0-5]/5|unknown)" for axis in PRIORITY) + r"\)$")


def first_unresolved(scores):
    """The first non-maximal grade, including missing or unknown grades."""
    return next((axis for axis in PRIORITY if scores.get(axis) != 5), None)


def planning_priority(review):
    """Only the worker's first-line score block counts. Ignore examples and advice in the body."""
    header = review.partition("\n")[0].strip() if isinstance(review, str) else ""
    match = _GRADE_HEADER.search(header)
    if not match:
        return "correctness"
    scores = {axis: int(mark[0]) for axis, mark in zip(PRIORITY, match.groups()) if mark != "unknown"}
    return first_unresolved(scores) or "maintain"


_SCORE = "Integer 0 through 5, or unknown."
FIELDS = {
    "hands": "Which hands physically helped assemble the layer? both, left, right, neither or unknown.",
    "offset_mm": "Final group center error in mm, incomplete or unknown.",
    "correctness": _SCORE,
    "correctness_evidence": "Which requirement did the result meet or miss, and what explains the gap?",
    "generality": _SCORE,
    "generality_evidence": "Name a decision and its assumption. Give a concrete layout change that challenges "
                           "it and explain the likely consequence. Distinguish observed and hypothetical failures.",
    "completion_s": "Seconds to verified bimanual completion, incomplete or unknown.",
    "efficiency_evidence": "How quickly did both hands finish the task, and what delayed completion?",
    "smoothness": _SCORE,
    "smoothness_evidence": "How well did both hands move together? Mention any noticeable hesitation.",
    "recommendation_axis": "First score below 5 or unknown in priority order. Use none only for four 5s.",
    "recommendation": "Explain the limiting behavior, a concrete example and the goal for the next experiment "
                      "on this axis only. Leave the method open. Use an empty string for none.",
}


class ReviewInputError(ValueError):
    """A diagnostic safe for the review timeline. Never include submitted text."""


def field_schemas():
    fields = {}
    for key, description in FIELDS.items():
        field = {"type": "string", "description": description}
        if key == "recommendation_axis":
            field["enum"] = [*PRIORITY, "none"]
        elif key == "recommendation" or key.endswith("_evidence"):
            focus = ("Use up to three short sentences." if key == "recommendation"
                     else "Explain the score in one or two short sentences without giving advice.")
            field.update(minLength=0 if key == "recommendation" else 1, maxLength=FIELD_BYTES,
                         description=f"{description} {focus} Maximum {FIELD_BYTES} UTF-8 bytes.")
        elif key == "hands":
            field["enum"] = list(HANDS)
        elif key in ("correctness", "generality", "smoothness"):
            field["enum"] = list(SCORES)
        fields[key] = field
    return fields


RUBRIC = f"""
Grade the executed one-layer rollout on four axes in finish_review. Check each grade against
the recording and other available evidence. The detailed criteria below are for scoring only.
Keep all evidence fields and the summary factual. Give exactly one recommendation for the
first grade below 5 or unknown in this order: {", ".join(PRIORITY)}. Set recommendation_axis
to that grade. Efficiency reaches 5 at verified completion in {TIME_S[0]} seconds or less.
If all four grades are 5, set recommendation_axis to "none" and recommendation to "".
For the priority grade alone, explain the limiting decision, give a concrete example and set
a goal for the next experiment across similar cases. Preserve earlier gains. Leave the choice
of strategy open. For an unknown priority, identify what outcome needs confirmation.
Use 'unknown' for missing or inconclusive evidence and 'incomplete' for observed
noncompletion. Never invent measurements or assume a cause. Each evidence and recommendation
field has a hard limit of {FIELD_BYTES} UTF-8 bytes.
Keep the summary brief. Supply scores as single digits or unknown and numeric measurements
as plain decimal strings without units. The host derives efficiency from completion_s.

Correctness
Was the task completed precisely as stated in report.instruction and the recorded arguments?
Check every requirement. Verify exactly one stable, unsupported layer after release, three flat,
parallel, tightly packed blocks, aligned short ends facing the static camera, and the target center.
Identify the left hand's push, alignment or brace and the right hand's pick and placement.
Mere movement or holding a home pose does not count. Check that the agent verified the final state.
Estimate the planar distance in mm from the mean of the three final block centers to the target.
Use measured positions or calibrated images and account for uncertainty. Never use commanded poses as final
positions. layer_reference, when available, gives static left pixels at block-top height including
two points 50 mm from the target for scale. Account for resizing and perspective. A scattered or
stacked group is incomplete even if its centroid is on target.
For 4 or 5 require both hands and a measured offset. 5 requires every task requirement verified
and center error at most 5 mm. 4 means a verified bimanual layer with only minor imperfections
and center error at most 10 mm. 3 means a layer with a clear requirement missed,
2 partial assembly, 1 little progress, 0 no progress. A known violation still counts if other
details are obscured. Use unknown when the outcome cannot be judged.

Generality
Would the executed strategy work across different starting positions, orientations, spacing and
block order? Inspect how it senses the layout, chooses hands and grasps, checks results and adapts
after displacement or failure. Look for a decision that depends on a particular layout.
Explain that assumption with a plausible counterexample drawn from the executed skill.
Never infer a fixed pick location from a fixed task target.
When no fragile assumption is supported, explain the demonstrated range and what remains
uncertain. Distinguish observed robustness from inference about code. Replaying the same frozen input, one
successful layout or a proposed post-run fix cannot demonstrate transfer.
5 means demonstrated robustness across materially different configurations, 4 observed adaptation
to meaningful variation with some limits, 3 a plausible state-dependent strategy with limited
testing, 2 substantial layout assumptions, 1 a scripted sequence tied to this scene, 0 a strategy
shown to fail under even small changes. Use unknown if the strategy cannot be assessed.

Efficiency
Time from episode start including planning and retries to the first verified stable, released
completion that persists at the end. Require both hands to have physically helped and correctness
of 4 or 5. Exclude subsequent idle time. Report incomplete for a failed or one-handed task and
unknown for unverifiable timing. Never substitute episode duration, an early abort or a skill return.

Smoothness
Judge the coordination of both hands, including transitions, hesitations and unnecessary stops.
5 is fluid coordinated motion with no avoidable stops, 4 an isolated hesitation, 3 several pauses
or corrections, 2 frequent stop-start motion, 1 mostly abrupt or jerky motion, 0 no meaningful
motion. Count unnecessary stops where possible. Distinguish deliberate bracing, grasps, releases
and safety holds from hesitation. Exclude initial and terminal idle. Host command gaps alone are
not evidence of a physical stop. Each eef_vel motion summary counts internal pauses of at least
0.5 s per hand using 100 ms mean velocities below 5 mm/s and 0.05 rad/s. Check those pauses and
velocity changes against the action.
"""


def applies(evidence):
    return evidence.get("report", {}).get("task") == TASK


def _score(review, axis):
    value = review[axis]
    if value == "unknown":
        return None
    if value not in SCORES:
        raise ReviewInputError(f"Expected {axis} from 0 to 5 or unknown")
    return int(value)


def _measurement(value, unit):
    if value in ("unknown", "incomplete"):
        return None, value.title()
    try:
        number = float(value)
    except ValueError:
        raise ReviewInputError(f"Expected a number without units for {unit}, incomplete or unknown") from None
    if not math.isfinite(number) or number < 0 or (unit == "s" and number == 0):
        raise ReviewInputError(f"Invalid measurement in {unit}")
    return number, f"{number:g} {unit}"


def grades(review, evidence):
    """Validate the four assessments independently of the operator label."""
    issues = []
    for key in FIELDS:
        value = review.get(key)
        if key == "recommendation" and value == "" and review.get("recommendation_axis") == "none":
            continue
        if not isinstance(value, str) or not value.strip():
            issues.append(f"{key} is required")
        elif (size := len(value.encode())) > FIELD_BYTES:
            issues.append(f"{key} uses {size} UTF-8 bytes (maximum {FIELD_BYTES})")
    if issues:
        raise ReviewInputError(". ".join(issues))
    hands = review["hands"]
    if hands not in HANDS:
        raise ReviewInputError("Invalid hand participation")
    correctness = _score(review, "correctness")
    offset, placement = _measurement(review["offset_mm"], "mm")
    seconds, elapsed = _measurement(review["completion_s"], "s")
    incomplete = (hands in ("left", "right", "neither") or review["offset_mm"] == "incomplete"
                  or (correctness is not None and correctness < 4))
    if correctness in (4, 5) and (hands != "both" or offset is None):
        raise ReviewInputError("Verified completion requires both hands and measured placement")
    if correctness in (4, 5) and offset > (5 if correctness == 5 else 10):
        raise ReviewInputError("Correctness 5 requires at most 5 mm error and 4 requires at most 10 mm")
    if seconds is not None:
        if correctness not in (4, 5):
            raise ReviewInputError("Completion time requires verified bimanual completion")
        duration = evidence["report"].get("seconds")
        if isinstance(duration, (float, int)) and seconds > duration + 1:
            raise ReviewInputError("Completion time exceeds the recorded run")
        efficiency = 5 - bisect_left(TIME_S, seconds)
    elif incomplete or review["completion_s"] == "incomplete":
        if correctness in (4, 5):
            raise ReviewInputError("Use unknown for missing timing of a completed task")
        efficiency, elapsed = 0, "Incomplete"
    else:
        efficiency = None
    scores = {
        "correctness": {"score": correctness, "detail": placement, "evidence": review["correctness_evidence"]},
        "generality": {"score": _score(review, "generality"), "evidence": review["generality_evidence"]},
        "efficiency": {"score": efficiency, "detail": elapsed, "evidence": review["efficiency_evidence"]},
        "smoothness": {"score": _score(review, "smoothness"), "evidence": review["smoothness_evidence"]},
    }
    priority = first_unresolved({axis: row["score"] for axis, row in scores.items()}) or "none"
    if review["recommendation_axis"] != priority:
        raise ReviewInputError(f"Expected recommendation_axis={priority} in grade priority order")
    if priority == "none":
        if review["recommendation"]:
            raise ReviewInputError("Use an empty recommendation when all scores are 5")
    else:
        scores[priority]["recommendation"] = review["recommendation"].strip()
    return scores
