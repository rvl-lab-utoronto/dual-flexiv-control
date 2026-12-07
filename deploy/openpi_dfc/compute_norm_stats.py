#!/usr/bin/env python3
"""Compute OpenPI quantile stats for a selected DFC policy output space."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet

from dual_flexiv_control.policy_artifact import policy_action_source
from dual_flexiv_control.policy_artifact import policy_output_space

if __package__:
    from .dfc_policy import STATE_DIM
else:
    from dfc_policy import STATE_DIM


def _vectors(column) -> np.ndarray:
    return np.asarray(column.to_pylist(), dtype=np.float64)


def _load_dataset(
    root: Path, *, output_space: str = "qpos"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Path]]:
    output = policy_output_space(output_space)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    action_source = policy_action_source(info.get("features"), output.key)
    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet episodes below {root / 'data'}")
    states, actions, episodes = [], [], []
    for path in files:
        columns = ["observation.state", "action", "episode_index"]
        columns.extend(action_source.primary_keys)
        columns.extend(action_source.validity_keys)
        table = parquet.read_table(path, columns=columns)
        states.append(_vectors(table["observation.state"]))
        recorded_action = _vectors(table["action"])
        if action_source.direct:
            selected_action = recorded_action
        else:
            for validity_key in action_source.validity_keys:
                validity = _vectors(table[validity_key]).reshape(-1)
                if not np.all(validity > 0.5):
                    invalid = int(np.count_nonzero(validity <= 0.5))
                    raise ValueError(
                        f"{path} has {invalid} invalid rows for {validity_key}"
                    )
            left = _vectors(table[action_source.primary_keys[0]])
            right = _vectors(table[action_source.primary_keys[1]])
            selected_action = np.concatenate(
                (
                    left,
                    recorded_action[:, action_source.gripper_indices[0], None],
                    right,
                    recorded_action[:, action_source.gripper_indices[1], None],
                ),
                axis=-1,
            )
        actions.append(selected_action)
        episodes.append(np.asarray(table["episode_index"], dtype=np.int64))
    state = np.concatenate(states)
    action = np.concatenate(actions)
    episode = np.concatenate(episodes)
    if state.shape != (episode.size, STATE_DIM):
        raise ValueError(f"expected state shape (*, {STATE_DIM}), got {state.shape}")
    if action.shape != (episode.size, output.action_dim):
        raise ValueError(
            f"expected action shape (*, {output.action_dim}), got {action.shape}"
        )
    return state, action, episode, files


def _action_chunks(
    state: np.ndarray,
    action: np.ndarray,
    episode: np.ndarray,
    horizon: int,
    output_space: str,
) -> np.ndarray:
    chunks = []
    for episode_id in np.unique(episode):
        indices = np.flatnonzero(episode == episode_id)
        if not np.array_equal(indices, np.arange(indices[0], indices[-1] + 1)):
            raise ValueError(f"episode {episode_id} is not contiguous")
        local_actions = action[indices]
        future = np.minimum(
            np.arange(indices.size)[:, None] + np.arange(horizon)[None, :],
            indices.size - 1,
        )
        chunk = local_actions[future].copy()
        if output_space == "qpos":
            current_state = state[indices]
            chunk[..., 0:7] -= current_state[:, None, 0:7]
            chunk[..., 8:15] -= current_state[:, None, 7:14]
        elif output_space == "delta_qpos":
            current_state = state[indices]
            for action_slice, state_slice in (
                (slice(0, 7), slice(0, 7)),
                (slice(8, 15), slice(7, 14)),
            ):
                commanded_q = chunk[..., action_slice].copy()
                chunk[:, 0, action_slice] = (
                    commanded_q[:, 0] - current_state[:, state_slice]
                )
                chunk[:, 1:, action_slice] = (
                    commanded_q[:, 1:] - commanded_q[:, :-1]
                )
        chunks.append(chunk)
    return np.concatenate(chunks)


def _stats(values: np.ndarray) -> dict[str, list[float]]:
    flat = values.reshape(-1, values.shape[-1])
    return {
        "mean": np.mean(flat, axis=0).tolist(),
        "std": np.std(flat, axis=0).tolist(),
        "q01": np.quantile(flat, 0.01, axis=0).tolist(),
        "q99": np.quantile(flat, 0.99, axis=0).tolist(),
    }


def _digest(files: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def compute_norm_stats(
    dataset: Path,
    output: Path,
    *,
    horizon: int = 50,
    output_space: str = "qpos",
) -> None:
    """Write OpenPI-compatible DFC normalization stats for one local dataset."""
    dataset = dataset.expanduser().resolve(strict=True)
    output = output.expanduser().resolve()
    if horizon < 1:
        raise ValueError("horizon must be positive")

    output_spec = policy_output_space(output_space)
    dataset_info = json.loads(
        (dataset / "meta" / "info.json").read_text(encoding="utf-8")
    )
    action_source = policy_action_source(
        dataset_info.get("features"), output_spec.key
    )
    state, action, episode, files = _load_dataset(
        dataset, output_space=output_spec.key
    )
    action_chunks = _action_chunks(
        state, action, episode, horizon, output_spec.key
    )
    payload = {
        "norm_stats": {
            "state": _stats(state),
            "actions": _stats(action_chunks),
        }
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "dataset": str(dataset),
        "parquet_sha256": _digest(files, dataset),
        "episodes": int(np.unique(episode).size),
        "frames": int(episode.size),
        "action_horizon": horizon,
        "state_layout": "left.q[7], right.q[7]",
        "output_space": output_spec.key,
        "action_layout": list(output_spec.action_names),
        "model_action_representation": output_spec.model_representation,
        "wire_action_representation": output_spec.wire_representation,
        "action_source": {
            "direct": action_source.direct,
            "primary_keys": list(action_source.primary_keys),
            "gripper_indices": list(action_source.gripper_indices),
            "validity_keys": list(action_source.validity_keys),
        },
        "gripper_action_space": "absolute",
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument(
        "--output-space",
        choices=("qpos", "delta_qpos", "end_effector", "eef_vel", "force"),
        default="qpos",
    )
    args = parser.parse_args()
    try:
        compute_norm_stats(
            args.dataset,
            args.output,
            horizon=args.horizon,
            output_space=args.output_space,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
