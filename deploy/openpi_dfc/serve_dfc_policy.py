#!/usr/bin/env python3
"""Serve π0.5 base with the Dual-Flexiv observation/action contract."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path
import socket
import time

import numpy as np

from openpi import transforms
from openpi.models import pi0_config
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import normalize
from openpi.training import config as training_config

from dual_flexiv_control.policy_artifact import POLICY_ARTIFACT_SCHEMA
from dual_flexiv_control.policy_artifact import POLICY_ARTIFACT_SCHEMA_VERSION
from dual_flexiv_control.policy_artifact import PolicyArtifactMetadata
from dual_flexiv_control.policy_artifact import canonical_dfc_policy_contract

if __package__:
    from .dfc_policy import ACTION_DIM
    from .dfc_policy import CAMERA_KEYS
    from .dfc_policy import OpenPIActionDeltas
    from .dfc_policy import OpenPIInputs
    from .dfc_policy import OpenPIOutputs
    from .dfc_policy import OpenPIProprioMask
    from .dfc_policy import PROPRIO_ARMS
    from .dfc_policy import STATE_DIM
    from .dfc_policy import parse_camera_keys
    from .dfc_policy import parse_proprio_arms
    from .dfc_policy import policy_warmup_observation
    from .dfc_policy import restore_masked_proprio_action_offsets
else:
    from dfc_policy import ACTION_DIM
    from dfc_policy import CAMERA_KEYS
    from dfc_policy import OpenPIActionDeltas
    from dfc_policy import OpenPIInputs
    from dfc_policy import OpenPIOutputs
    from dfc_policy import OpenPIProprioMask
    from dfc_policy import PROPRIO_ARMS
    from dfc_policy import STATE_DIM
    from dfc_policy import parse_camera_keys
    from dfc_policy import parse_proprio_arms
    from dfc_policy import policy_warmup_observation
    from dfc_policy import restore_masked_proprio_action_offsets


@dataclasses.dataclass(frozen=True)
class DFCDataConfig(training_config.DataConfigFactory):
    """OpenPI data pipeline for 14 joint observations and 16 DFC actions."""

    repo_id: str = "dfc/handover_bimanual_v2"
    camera_keys: tuple[str, ...] = ("static_left",)
    masked_proprio: tuple[str, ...] = ()
    assets: training_config.AssetsConfig = dataclasses.field(
        default_factory=lambda: training_config.AssetsConfig(asset_id="dual_flexiv")
    )

    def create(self, assets_dirs: Path, model_config) -> training_config.DataConfig:
        base = self.create_base_config(assets_dirs, model_config)
        unknown = set(self.camera_keys) - set(CAMERA_KEYS)
        if unknown:
            raise ValueError(f"unsupported DFC training cameras: {sorted(unknown)}")
        if not self.camera_keys:
            raise ValueError("at least one DFC training camera must be enabled")
        masked_proprio = parse_proprio_arms(",".join(self.masked_proprio))
        repack = {
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        }
        for camera in self.camera_keys:
            repack[f"observation/images/{camera}"] = f"observation.images.{camera}"
        model_transforms = training_config.ModelTransformFactory()(model_config)
        if masked_proprio:
            model_transforms = dataclasses.replace(
                model_transforms,
                inputs=(
                    OpenPIProprioMask(masked_proprio),
                    *model_transforms.inputs,
                ),
            )
        return dataclasses.replace(
            base,
            repack_transforms=transforms.Group(
                inputs=[
                    transforms.RepackTransform(repack)
                ]
            ),
            data_transforms=transforms.Group(
                inputs=[OpenPIInputs(), OpenPIActionDeltas()],
                outputs=[
                    OpenPIActionDeltas(
                        inverse=True,
                        masked_arms=masked_proprio,
                    ),
                    OpenPIOutputs(),
                ],
            ),
            model_transforms=model_transforms,
            use_quantile_norm=True,
            action_sequence_keys=("action",),
            prompt_from_task=True,
        )


def _load_stats(path: Path) -> dict:
    directory = path if path.is_dir() else path.parent
    stats = normalize.load(directory)
    expected = {"state": STATE_DIM, "actions": ACTION_DIM}
    for key, dim in expected.items():
        if key not in stats:
            raise ValueError(f"normalization stats have no {key!r} entry")
        if stats[key].mean.shape != (dim,):
            raise ValueError(
                f"normalization stats {key!r} has shape "
                f"{stats[key].mean.shape}; expected ({dim},)"
            )
    return stats


def _load_artifact_metadata(path: Path | None) -> dict[str, object] | None:
    """Load and validate a DFC policy-shelf record for server advertisement."""
    if path is None:
        return None
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    artifact = payload.get("artifact") if isinstance(payload, dict) else None
    return PolicyArtifactMetadata.from_dict(artifact).to_dict()


def _policy(args: argparse.Namespace):
    camera_keys = _camera_keys(args.camera_keys)
    masked_proprio = parse_proprio_arms(args.masked_proprio)
    model_kwargs = {"pi05": args.model_type == "pi05"}
    if args.finetune_mode == "lora":
        model_kwargs.update(
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        )
    model_config = pi0_config.Pi0Config(**model_kwargs)
    artifact_metadata = _load_artifact_metadata(
        getattr(args, "artifact_metadata", None)
    )
    config = training_config.TrainConfig(
        name=f"{args.model_type}_dfc_{args.finetune_mode}_server",
        model=model_config,
        data=DFCDataConfig(
            camera_keys=camera_keys,
            masked_proprio=masked_proprio,
        ),
        policy_metadata={
            "policy_artifact_schema": POLICY_ARTIFACT_SCHEMA,
            "policy_artifact_schema_version": POLICY_ARTIFACT_SCHEMA_VERSION,
            "policy_contract": canonical_dfc_policy_contract(
                action_horizon=model_config.action_horizon
            ).to_dict(),
            **(
                {"policy_artifact": artifact_metadata}
                if artifact_metadata is not None else {}
            ),
            "checkpoint": args.checkpoint,
            "model_type": f"{args.model_type}_dfc_{args.finetune_mode}",
            "robot": "dual_flexiv",
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
            "camera_keys": list(camera_keys),
            "masked_proprio": list(masked_proprio),
            "camera_mapping": {
                "base_0_rgb": (
                    "observation/images/static_left"
                    if "static_left" in camera_keys
                    else None
                ),
                "left_wrist_0_rgb": (
                    "observation/images/wrist_left"
                    if "wrist_left" in camera_keys
                    else None
                ),
                "right_wrist_0_rgb": (
                    "observation/images/wrist_right"
                    if "wrist_right" in camera_keys
                    else None
                ),
            },
            "normalization": str(args.norm_stats),
            "base_model_warning": (
                "Base weights are not DFC-fine-tuned; validate predictions in "
                "dry-run before enabling follower control."
            ),
        },
    )
    policy = policy_config.create_trained_policy(
        config,
        args.checkpoint,
        default_prompt=args.default_prompt,
        norm_stats=_load_stats(args.norm_stats),
    )
    return _ProprioMaskedPolicy(policy, masked_proprio)


@dataclasses.dataclass
class _ProprioMaskedPolicy:
    """Restore absolute targets after inference masked selected model state."""

    policy: object
    masked_proprio: tuple[str, ...]

    @property
    def metadata(self) -> dict:
        return self.policy.metadata

    def infer(self, obs: dict) -> dict:
        result = dict(self.policy.infer(obs))
        if self.masked_proprio:
            result["actions"] = restore_masked_proprio_action_offsets(
                result["actions"],
                obs["observation/state"],
                self.masked_proprio,
            )
        return result

    def reset(self) -> None:
        self.policy.reset()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="gs://openpi-assets/checkpoints/pi05_base",
        help="π0.5 checkpoint directory (the public base checkpoint by default)",
    )
    parser.add_argument(
        "--norm-stats",
        type=Path,
        default=Path(__file__).with_name("norm_stats.json"),
        help="DFC norm_stats.json file or its containing directory",
    )
    parser.add_argument(
        "--artifact-metadata",
        type=Path,
        help="Versioned DFC policy-artifact sidecar to advertise to clients.",
    )
    parser.add_argument("--model-type", choices=("pi0", "pi05"), default="pi05")
    parser.add_argument(
        "--finetune-mode", choices=("lora", "full"), default="full"
    )
    parser.add_argument(
        "--camera-keys",
        default="static_left",
        help="Comma-separated DFC cameras enabled when this checkpoint was trained.",
    )
    parser.add_argument(
        "--masked-proprio",
        default="",
        help=(
            "Comma-separated arm proprioception blocks to mask: "
            f"{','.join(PROPRIO_ARMS)}"
        ),
    )
    parser.add_argument("--default-prompt")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--record", action="store_true")
    return parser.parse_args()


def _camera_keys(value: str) -> tuple[str, ...]:
    return parse_camera_keys(value)


def _warm_up_policy(policy, camera_keys: tuple[str, ...], prompt: str | None) -> None:
    """Compile and validate inference before the WebSocket becomes reachable."""
    logging.info("Warming policy inference before accepting eval connections...")
    started = time.monotonic()
    result = policy.infer(policy_warmup_observation(camera_keys, prompt))
    actions = (
        np.asarray(result.get("actions"))
        if isinstance(result, dict)
        else np.asarray([])
    )
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != ACTION_DIM:
        raise RuntimeError(
            "policy warm-up returned actions with shape "
            f"{actions.shape}; expected (horizon, {ACTION_DIM})"
        )
    policy.reset()
    logging.info(
        "Policy inference warm-up complete in %.2fs; server is inference-ready",
        time.monotonic() - started,
    )


def main() -> None:
    args = _parse_args()
    policy = _policy(args)
    metadata = policy.metadata
    _warm_up_policy(policy, _camera_keys(args.camera_keys), args.default_prompt)
    if args.record:
        from openpi.policies import policy as policy_module

        policy = policy_module.PolicyRecorder(policy, "policy_records")
    hostname = socket.gethostname()
    logging.info("Serving π0.5 DFC policy from %s on %s:%d", args.checkpoint, hostname, args.port)
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=metadata,
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
