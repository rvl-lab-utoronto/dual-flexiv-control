"""Detached policy-training runner that durably records terminal state."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _update(path: Path, **values: object) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(values)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--working-directory", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        parser.error("a training command is required after --")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    _update(
        args.record_path,
        pid=os.getpid(),
        state="running",
        returncode=None,
        detail="",
    )
    try:
        args.log_path.parent.mkdir(parents=True, exist_ok=True)
        with args.log_path.open("ab") as log_file:
            process = subprocess.run(
                args.command,
                cwd=args.working_directory,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        returncode = int(process.returncode)
        _update(
            args.record_path,
            state="succeeded" if returncode == 0 else "failed",
            returncode=returncode,
            finished_at=_now(),
        )
        return returncode
    except BaseException as exc:  # persist runner failures before propagating
        _update(
            args.record_path,
            state="failed",
            returncode=1,
            finished_at=_now(),
            detail=f"{type(exc).__name__}: {exc}",
        )
        raise


if __name__ == "__main__":
    sys.exit(main())
