"""Independent verifier. The submission is data, never executable Python."""

import json
from pathlib import Path


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def grade(submission, expected):
    try:
        if submission.is_symlink() or not submission.is_file() or submission.stat().st_size > 65536:
            raise ValueError("missing or oversized submission")
        answers = json.loads(submission.read_bytes(), object_pairs_hook=unique)
        if (
            not isinstance(answers, dict)
            or answers.keys() != expected.keys()
            or any(label not in ("built", "incomplete") for label in answers.values())
        ):
            raise ValueError("invalid submission")
    except (OSError, ValueError, RecursionError):
        return {"reward": 0, "accuracy": 0.0, "valid": 0}
    correct = sum(answers[key] == label for key, label in expected.items())
    return {"reward": int(correct == len(expected)), "accuracy": correct / len(expected), "valid": 1}


if __name__ == "__main__":
    labels = json.loads(Path(__file__).with_name("expected.json").read_text())
    reward = grade(Path("/app/answers.json"), labels)
    out = Path("/logs/verifier/reward.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(reward) + "\n")
