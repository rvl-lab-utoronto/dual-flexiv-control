#!/usr/bin/env python3
"""Tiny, dependency-free runner for DFC jobs on non-scheduler GPU hosts.

DFC stages this file with every immutable job snapshot.  ``submit`` detaches a
runner and returns immediately; the runner owns advisory GPU locks, appends the
training log, and atomically records terminal status.  ``status`` emits that
durable record as JSON for the dashboard's normal remote polling loop.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write(path: Path, **values: object) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        payload = {}
    payload.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return payload


def _process_start_ticks(pid: int) -> int | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
        return int(fields[21])
    except (IndexError, OSError, ValueError):
        return None


def _alive(payload: dict[str, object]) -> bool:
    try:
        pid = int(payload.get("pid") or 0)
        expected = int(payload.get("process_start_ticks") or 0)
    except (TypeError, ValueError):
        return False
    actual = _process_start_ticks(pid)
    return pid > 0 and actual is not None and (not expected or actual == expected)


def _command(args: argparse.Namespace) -> list[str]:
    command = list(args.command)
    return command[1:] if command[:1] == ["--"] else command


def _environment(values: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    for value in values:
        key, separator, item = value.partition("=")
        if not separator or not key:
            raise ValueError(f"invalid environment assignment: {value!r}")
        env[key] = item
    return env


def _visible_gpus() -> tuple[tuple[int, str], ...]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "nvidia-smi failed")
    devices = []
    for line in result.stdout.splitlines():
        index, separator, uuid = line.partition(",")
        if separator:
            devices.append((int(index.strip()), uuid.strip()))
    return tuple(devices)


def _busy_gpu_uuids() -> set[str]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "could not inspect GPU processes")
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _acquire_gpus(
    count: int,
    devices: tuple[tuple[int, str], ...],
    lock_root: Path,
    state_path: Path,
) -> tuple[list[int], list[object]]:
    """Wait for GPUs unused by both DFC locks and existing compute processes."""
    while True:
        busy = _busy_gpu_uuids()
        selected: list[int] = []
        locks = []
        for index, uuid in devices:
            if uuid in busy:
                continue
            handle = (lock_root / f"gpu-{index}.lock").open("a+")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            selected.append(index)
            locks.append(handle)
            if len(selected) == count:
                return selected, locks
        for handle in reversed(locks):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()
        _write(
            state_path,
            state="queued",
            detail=(
                f"Waiting for {count} idle GPU(s); "
                f"{len(selected)} currently available."
            ),
        )
        time.sleep(10)


def _run(args: argparse.Namespace) -> int:
    command = _command(args)
    if not command:
        raise ValueError("a training command is required")
    pid = os.getpid()
    common = {
        "pid": pid,
        "process_start_ticks": _process_start_ticks(pid),
        "returncode": None,
        "finished_at": None,
    }
    _write(
        args.state_path,
        **common,
        state="queued",
        detail=f"Waiting for {args.gpu_count} local GPU allocation(s).",
    )
    lock_root = args.lock_root
    lock_root.mkdir(parents=True, exist_ok=True)
    locks = []
    try:
        devices = _visible_gpus()
        if args.gpu_count < 1 or args.gpu_count > len(devices):
            raise ValueError(
                f"requested {args.gpu_count} GPU(s), but the host exposes "
                f"{len(devices)}"
            )
        selected_gpus, locks = _acquire_gpus(
            args.gpu_count,
            devices,
            lock_root,
            args.state_path,
        )
        env = _environment(args.env)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(
            str(index) for index in selected_gpus
        )
        _write(
            args.state_path,
            **common,
            state="running",
            started_at=_now(),
            detail=(
                "Running on local GPU(s) " + env["CUDA_VISIBLE_DEVICES"] + "."
            ),
        )
        args.log_path.parent.mkdir(parents=True, exist_ok=True)
        with args.log_path.open("ab", buffering=0) as log:
            result = subprocess.run(
                command,
                cwd=args.working_directory,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        returncode = int(result.returncode)
        _write(
            args.state_path,
            state="succeeded" if returncode == 0 else "failed",
            returncode=returncode,
            finished_at=_now(),
            detail=f"Training process exited with status {returncode}.",
        )
        return returncode
    except BaseException as exc:
        _write(
            args.state_path,
            state="failed",
            returncode=1,
            finished_at=_now(),
            detail=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def _submit(args: argparse.Namespace) -> int:
    command = _command(args)
    if not command:
        raise ValueError("a training command is required")
    _write(
        args.state_path,
        version=1,
        state="queued",
        pid=0,
        process_start_ticks=None,
        returncode=None,
        submitted_at=_now(),
        started_at=None,
        finished_at=None,
        detail="Detached runner is starting.",
    )
    child_command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run",
        "--state-path",
        str(args.state_path),
        "--log-path",
        str(args.log_path),
        "--working-directory",
        str(args.working_directory),
        "--lock-root",
        str(args.lock_root),
        "--gpu-count",
        str(args.gpu_count),
    ]
    for value in args.env:
        child_command.extend(["--env", value])
    child_command.extend(["--", *command])
    child = subprocess.Popen(
        child_command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    print(json.dumps({"job_id": str(child.pid), "pid": child.pid}))
    return 0


def _status(args: argparse.Namespace) -> int:
    try:
        payload = json.loads(args.state_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        print(json.dumps({"state": "unknown", "detail": str(exc)}))
        return 0
    if (
        payload.get("state") in {"queued", "running"}
        and int(payload.get("pid") or 0) > 0
        and not _alive(payload)
    ):
        payload = {
            **payload,
            "state": "failed",
            "returncode": 1,
            "finished_at": payload.get("finished_at") or _now(),
            "detail": "The detached training runner is no longer active.",
        }
    print(json.dumps(payload, sort_keys=True))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="operation", required=True)

    def runner(name: str) -> argparse.ArgumentParser:
        child = commands.add_parser(name)
        child.add_argument("--state-path", type=Path, required=True)
        child.add_argument("--log-path", type=Path, required=True)
        child.add_argument("--working-directory", type=Path, required=True)
        child.add_argument("--lock-root", type=Path, required=True)
        child.add_argument("--gpu-count", type=int, required=True)
        child.add_argument("--env", action="append", default=[])
        child.add_argument("command", nargs=argparse.REMAINDER)
        return child

    runner("submit")
    runner("run")
    status = commands.add_parser("status")
    status.add_argument("--state-path", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.operation == "submit":
        return _submit(args)
    if args.operation == "run":
        return _run(args)
    return _status(args)


if __name__ == "__main__":
    raise SystemExit(main())
