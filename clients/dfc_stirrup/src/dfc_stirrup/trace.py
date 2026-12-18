"""Optional ATIF v2 summary of stock Stirrup turns. Never serialize raw model history."""

import json
import os
from importlib.metadata import version

from stirrup import tool_call_blocks


class Trace:
    def __init__(self, path, launch, model):
        self.path = path
        self.launch = launch
        self.model = model
        self.count = 0

    def _emit(self, kind, data, **ids):
        row = {"type": kind, **ids, kind: data}
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")

    def __enter__(self):
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.stream = os.fdopen(fd, "w")
        try:
            self._emit("meta", {"schema_version": "ATIF-v2.0", "document_type": "trajectories"})
            self._emit("session", {}, session_id=self.launch)
            self._emit(
                "trajectory",
                {
                    "agent": {
                        "name": "dfc-stirrup",
                        "version": version("stirrup"),
                        "model": {"name": self.model},
                    }
                },
                session_id=self.launch,
                trajectory_id=self.launch,
            )
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *_):
        self.stream.close()

    def _step(self, decision, **fields):
        self.count += 1
        self._emit(
            "step",
            {"step_id": self.count, **fields, "extensions": {"org.dfc.robotics": {"decision": decision}}},
            session_id=self.launch,
            trajectory_id=self.launch,
        )

    def record(self, decision, history, submitted):
        self._step(decision, source="user", content=[{"type": "text", "text": "DFC checkpoint"}])
        seen = set()
        for messages in history:
            results = {m.tool_call_id: m for m in messages if m.role == "tool"}
            for msg in messages:
                if msg.role != "assistant" or msg.id in seen:
                    continue
                seen.add(msg.id)
                actions = []
                for call in tool_call_blocks(msg.blocks):
                    action = {"action_id": call.tool_call_id, "name": call.name}
                    result = results.get(call.tool_call_id)
                    if result is not None:
                        action["errored"] = not result.success
                        if submitted and call.name == "choose" and result.success:
                            action["arguments"] = {"choice": submitted}
                    actions.append(action)
                parts = [{"type": "action", "action_id": a["action_id"]} for a in actions]
                self._step(
                    decision,
                    source="agent",
                    content=parts or [{"type": "text", "text": "[text omitted]"}],
                    actions=actions,
                    metrics={"input_tokens": msg.token_usage.input, "output_tokens": msg.token_usage.output},
                )
        self.stream.flush()
