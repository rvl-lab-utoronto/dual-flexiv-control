"""Optional composition example for review in a separate skill checkout.

Both arms remain in the handoff task's starting poses during inspection. The
existing handoff owns all motion and remeasures the scene before acting.
"""

LAUNCH = {
    "jenga_directed": {
        "summary": "Inspect the tower and optionally perform one complete handoff",
        "task": "wooden_jenga_handoff",
        "sides": ["left", "right"],
        "parameters_file": "wooden_jenga_right",
        "success_status": ["placed"],
        "cameras": ["static/left", "static/right", "static/depth", "wrist_right/depth"],
        "rate_hz": {"static/depth": 10.0, "wrist_right/depth": 10.0},
        "arguments": {"calibration": {"from": "parameters", "key": "*"}},
    },
}


def jenga_directed(robot, calibration):
    """Offer reinspection or one handoff. The agent cannot choose joint or force targets."""
    state = {"inspected": False, "ended": False}

    def inspect_tower():
        state["inspected"] = False
        try:
            tower = skills.wood_observe(robot, calibration, "play", (-0.011, 0.529), 0.0, 0.002)
        except ValueError as exc:
            return {"error": str(exc)}
        plan = skills.wood_play_plan(tower, calibration["block_size_m"])
        state["inspected"] = plan["status"] in ("push", "take")
        yield from ()  # no commanded motion during inspection
        return {"layers": tower["layers"], "plan": plan["status"]}

    def handoff():
        state["ended"] = True
        yield from skills.wooden_jenga_handoff(robot, calibration)
        return robot.results["jenga"]["status"]

    def available():
        if state["ended"]:
            return {}
        options = {"inspect_tower": inspect_tower}
        if state["inspected"]:
            age = robot.stream_age("static_depth")
            if age is not None and age <= 0.4:
                options["wooden_jenga_handoff"] = handoff
        return options

    turns = yield from robot.agent.compose(
        available, max_steps=4, images=lambda: {"tower": robot.camera("static_left")})
    robot.results.setdefault("jenga", {"status": "no_handoff"})["decisions"] = turns
