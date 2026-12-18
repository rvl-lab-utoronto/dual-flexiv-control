"""Private editable files, sandbox experiments and immutable training replays."""

import difflib
import hashlib
import json
import re

import numpy as np

from .core import _write, score


def digest(sources):
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def check_sources(sources):
    if not isinstance(sources, dict) or not 1 <= len(sources) <= 12:
        raise ValueError("Use 1–12 Python modules.")
    for name, text in sources.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,59}\.py", name):
            raise ValueError("Use a flat Python filename, e.g. contact.py.")
        if not isinstance(text, str) or "\0" in text or len(text.encode()) > 60_000:
            raise ValueError("Expected Python text up to 60,000 bytes per file.")
    if sum(len(text.encode()) for text in sources.values()) > 192_000:
        raise ValueError("Combined source limit is 192,000 bytes.")


def save_sources(folder, sources):
    check_sources(sources)
    folder.mkdir(exist_ok=True)
    for name, text in sources.items():
        (folder / name).write_text(text, encoding="utf-8")


def patch(base, candidate):
    """Generate a diff against the original files, including untracked source."""
    prefix = "src/dual_flexiv_control/real2sim/"
    if "compliant.py" in base:
        prefix += "candidates/"
    chunks = []
    for name in sorted(candidate):
        chunks.extend(difflib.unified_diff(
            base.get(name, "").splitlines(keepends=True), candidate[name].splitlines(keepends=True),
            "a/" + prefix + name if name in base else "/dev/null", "b/" + prefix + name))
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in chunks)


def rank(row):
    return row["train"]["mae"], row["train"]["rmse"]


class Workspace:
    """The agent sees tools on this instance. The host scores all predictions."""

    def __init__(self, folder, replay, run, budget, experiments):
        self.folder, self.replay, self.run = folder, replay, run
        self.budget, self.experiments = budget, experiments
        self.sources = replay.sources.copy()
        self.trials = []
        self.scripts = []
        self.best = None
        self.best_sources = None
        self.folder.mkdir()
        save_sources(folder / "work", self.sources)

    def status(self):
        return {"files": sorted(self.sources), "replays_left": self.budget - len(self.trials),
                "experiments_left": self.experiments - len(self.scripts),
                "best": self.best, "current": digest(self.sources)}

    def call(self, name, **args):
        if name == "status":
            return self.status()
        if name == "read_source":
            filename = args["filename"]
            if filename not in self.sources:
                raise ValueError(f"Available files: {sorted(self.sources)}")
            return self.sources[filename]
        if name == "edit_source":
            filename, text = args["filename"], args["text"]
            if "old" in args:
                old = args["old"]
                original = self.sources.get(filename, "")
                if not old or original.count(old) != 1:
                    raise ValueError("old must appear exactly once. Read the current file or omit old.")
                text = original.replace(old, text, 1)
            candidate = {**self.sources, filename: text}
            save_sources(self.folder / "work", candidate)
            self.sources = candidate
            return {"updated": filename, "current": digest(candidate)}
        if name == "run_experiment":
            return self._experiment(args["program"])
        if name == "replay":
            return self._replay()
        raise ValueError("Unknown tool")

    def _experiment(self, program):
        if len(self.scripts) >= self.experiments:
            raise ValueError("No experiments remaining.")
        if not 1 <= len(program.encode()) <= 32_000:
            raise ValueError("Provide a Python experiment up to 32,000 bytes.")
        directory = self.folder / f"experiment-{len(self.scripts) + 1:02d}"
        directory.mkdir()
        save_sources(directory / "source", self.sources)
        (directory / "experiment.py").write_text(program, encoding="utf-8")
        row = {"experiment": len(self.scripts) + 1, "digest": digest(self.sources)}
        self.scripts.append(row)
        try:
            result = self.run(self.sources.copy(), program, self.replay.experiment_inputs())
            if len(json.dumps(result, allow_nan=False)) > 8000:
                raise ValueError("Return aggregate findings under 8,000 JSON characters.")
            row["result"] = result
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            row["error"] = str(exc)[:3000]
            raise
        finally:
            _write(directory / "result.json", row)
        return row

    def _replay(self):
        if len(self.trials) >= self.budget:
            raise ValueError("No replay budget remaining. Summarize the best saved attempt.")
        sources = self.sources.copy()
        if sources == self.replay.sources:
            raise ValueError("Baseline already scored. Edit the simulator before replaying.")
        key = digest(sources)
        if any(row["digest"] == key for row in self.trials):
            raise ValueError("Already scored this version. Edit before replaying.")
        index = len(self.trials) + 1
        directory = self.folder / f"trial-{index:02d}"
        directory.mkdir()
        save_sources(directory / "source", sources)
        row = {"trial": index, "digest": key}
        self.trials.append(row)
        try:
            actual, predicted, diagnostics = self.replay.evaluate(sources, "train", self.run)
            row.update(train=score(actual, predicted), diagnostics=diagnostics)
            np.savez_compressed(directory / "train.npz", actual=actual, predicted=predicted)
            if self.best is None or rank(row) < rank(self.best):
                self.best, self.best_sources = row, sources
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            row["error"] = str(exc)[:3000]
            raise
        finally:
            _write(directory / "result.json", row)
        return {**row, "best_trial": self.best["trial"], "replays_left": self.budget - index}

    def freeze(self):
        if self.best is None:
            return None
        save_sources(self.folder / "selected", self.best_sources)
        _write(self.folder / "selected.json", self.best)
        (self.folder / "changes.patch").write_text(
            patch(self.replay.sources, self.best_sources), encoding="utf-8")
        return self.best, self.best_sources
