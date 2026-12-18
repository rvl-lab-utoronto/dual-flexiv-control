#!/bin/bash
set -eu
python - <<'PY'
import json
from pathlib import Path

scenes = json.loads(Path("/app/scenes.json").read_text())
answers = {s["id"]: "incomplete" if s["empty"] or s["hidden"] else "built" for s in scenes}
Path("/app/answers.json").write_text(json.dumps(answers))
PY
