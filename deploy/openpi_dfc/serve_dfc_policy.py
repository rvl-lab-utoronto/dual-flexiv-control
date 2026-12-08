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
from dual_flexiv_control.policy_artifact import policy_output_space

if __package__:
    from .dfc_policy import ACTION_DIM
    from .dfc_policy import CAMERA_KEYS
    from .dfc_policy import DFCOutputSpaceActions
    from .dfc_policy import OpenPIActionDeltas
    from .dfc_policy import OpenPIDeltaQpos
    from .dfc_policy import OpenPIInputs
    from .dfc_policy import OpenPIOutputs
    from .dfc_policy import OpenPIProprioMask
    from .dfc_policy import PROPRIO_ARMS
    from .dfc_policy import STATE_DIM
    from .dfc_policy import parse_camera_keys
    from .dfc_policy import parse_proprio_arms
    from .dfc_policy import policy_warmup_observation
    from .dfc_policy import restore_masked_proprio_action_offsets
    from .dfc_policy import training_action_sequence_keys
    from .force_conditioning import ForceVAEContract
    from .force_conditioning import ForceVAEEncode
    from .force_conditioning import RawForceFeatures
    from .force_conditioning import load_force_vae_contract
    from .rtc_policy import OpenPITestTimeRTCPolicy
else:
    from dfc_policy import ACTION_DIM
    from dfc_policy import CAMERA_KEYS
    from dfc_policy import DFCOutputSpaceActions
    from dfc_policy import OpenPIActionDeltas
    from dfc_policy import OpenPIDeltaQpos
    from dfc_policy import OpenPIInputs
    from dfc_policy import OpenPIOutputs
    from dfc_policy import OpenPIProprioMask
    from dfc_policy import PROPRIO_ARMS
    from dfc_policy import STATE_DIM
    from dfc_policy import parse_camera_keys
    from dfc_policy import parse_proprio_arms
    from dfc_policy import policy_warmup_observation
    from dfc_policy import restore_masked_proprio_action_offsets
    from dfc_policy import training_action_sequence_keys
    from force_conditioning import ForceVAEContract
    from force_conditioning import ForceVAEEncode
    from force_conditioning import RawForceFeatures
    from force_conditioning import load_force_vae_contract
    from rtc_policy import OpenPITestTimeRTCPolicy


@dataclasses.dataclass(frozen=True)
class DFCDataConfig(training_config.DataConfigFactory):
    """OpenPI data pipeline for 14 joint observations and 16 DFC actions."""

    repo_id: str = "dfc/handover_bimanual_v2"
    camera_keys: tuple[str, ...] = ("static_left",)
    masked_proprio: tuple[str, ...] = ()
    output_space: str = "qpos"
    action_source_direct: bool = True
    action_gripper_indices: tuple[int, int] = ()
    action_primary_keys: tuple[str, str] = ()
    force_vae_checkpoint: str | None = None
    force_conditioning: str = "none"
    force_wrench_key: str = ""
    force_valid_key: str = ""
    force_window_frames: int = 0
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
        output = policy_output_space(self.output_space)
        repack = {
            "observation/state": "observation.state",
            "prompt": "prompt",
        }
        if self.action_source_direct:
            repack["actions"] = "action"
        else:
            if (
                len(self.action_gripper_indices) != 2
                or len(self.action_primary_keys) != 2
            ):
                raise ValueError(
                    "derived policy actions need two arm and gripper sources"
                )
            repack.update(
                {
                    "recorded_action": "action",
                    "output/left": self.action_primary_keys[0],
                    "output/right": self.action_primary_keys[1],
                }
            )
        for camera in self.camera_keys:
            repack[f"observation/images/{camera}"] = f"observation.images.{camera}"
        model_transforms = training_config.ModelTransformFactory()(model_config)
        if self.force_conditioning not in {"none", "vae_adaln", "raw_adaln"}:
            raise ValueError(f"unknown force conditioning mode {self.force_conditioning!r}")
        force_enabled = self.force_conditioning != "none"
        if force_enabled:
            if (
                not self.force_vae_checkpoint
                or not self.force_wrench_key
                or not self.force_valid_key
                or self.force_window_frames <= 0
            ):
                raise ValueError(
                    "force conditioning requires wrench/valid keys and a positive window size"
                )
            repack["observation/force_history"] = self.force_wrench_key
            repack["observation/force_history_valid"] = self.force_valid_key
            model_transforms = dataclasses.replace(
                model_transforms,
                inputs=(
                    (ForceVAEEncode if self.force_conditioning == "vae_adaln" else RawForceFeatures)(
                        self.force_vae_checkpoint,
                        window_frames=self.force_window_frames,
                    ),
                    *model_transforms.inputs,
                ),
            )
        if masked_proprio:
            model_transforms = dataclasses.replace(
                model_transforms,
                inputs=(
                    OpenPIProprioMask(masked_proprio),
                    *model_transforms.inputs,
                ),
            )
        input_transforms = []
        if not self.action_source_direct:
            input_transforms.append(
                DFCOutputSpaceActions(
                    output_space=output.key,
                    gripper_indices=self.action_gripper_indices,
                )
            )
        input_transforms.append(OpenPIInputs(action_dim=output.action_dim))
        output_transforms = [OpenPIOutputs(action_dim=output.action_dim)]
        if output.key == "qpos":
            input_transforms.append(OpenPIActionDeltas())
            output_transforms.insert(
                0,
                OpenPIActionDeltas(
                    inverse=True,
                    masked_arms=masked_proprio,
                ),
            )
        elif output.key == "delta_qpos":
            input_transforms.append(OpenPIDeltaQpos())
        return dataclasses.replace(
            base,
            repack_transforms=transforms.Group(
                inputs=[
                    transforms.RepackTransform(repack)
                ]
            ),
            data_transforms=transforms.Group(
                inputs=input_transforms,
                outputs=output_transforms,
            ),
            model_transforms=model_transforms,
            use_quantile_norm=True,
            action_sequence_keys=training_action_sequence_keys(
                action_source_direct=self.action_source_direct,
                action_primary_keys=self.action_primary_keys,
            ),
            history_sequence_keys=(
                {
                    self.force_wrench_key: self.force_window_frames,
                    self.force_valid_key: self.force_window_frames,
                }
                if force_enabled
                else {}
            ),
            prompt_from_task=True,
        )


def _load_stats(path: Path, *, action_dim: int = ACTION_DIM) -> dict:
    directory = path if path.is_dir() else path.parent
    stats = normalize.load(directory)
    expected = {"state": STATE_DIM, "actions": int(action_dim)}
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
    output = policy_output_space(args.output_space)
    if args.rtc and output.key != "qpos":
        raise ValueError(
            "test-time RTC currently requires --output-space qpos so the "
            "committed prefix can be re-anchored safely"
        )
    force_mode = args.force_conditioning
    force_contract = (
        load_force_vae_contract(
            args.force_vae_checkpoint,
            dataset_fps=args.force_history_fps,
            compute_sha256=True,
        )
        if force_mode != "none" and args.force_vae_checkpoint
        else None
    )
    if force_mode != "none" and force_contract is None:
        raise ValueError("force conditioning requires --force-vae-checkpoint")
    if force_mode == "none" and args.force_vae_checkpoint:
        raise ValueError("select --force-conditioning when passing a Force-VAE checkpoint")
    if force_contract is not None and args.model_type != "pi05":
        raise ValueError("force conditioning requires --model-type pi05")
    model_kwargs = {"pi05": args.model_type == "pi05"}
    if force_contract is not None:
        feature_shape = (
            (force_contract.num_tokens, force_contract.latent_dim)
            if force_mode == "vae_adaln"
            else (force_contract.window_frames, force_contract.wrench_dim)
        )
        model_kwargs.update(
            force_feature_tokens=feature_shape[0],
            force_feature_dim=feature_shape[1],
        )
    if args.finetune_mode == "lora":
        model_kwargs.update(
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        )
    model_config = pi0_config.Pi0Config(**model_kwargs)
    artifact_metadata = _load_artifact_metadata(
        getattr(args, "artifact_metadata", None)
    )
    if artifact_metadata is not None:
        artifact_contract = artifact_metadata.get("policy_contract")
        if not isinstance(artifact_contract, dict):
            raise ValueError("policy artifact has no policy contract")
        artifact_output = str(artifact_contract.get("control_kind") or "")
        if artifact_output != output.key:
            raise ValueError(
                f"policy artifact uses output space {artifact_output!r}, "
                f"not {output.key!r}"
            )
    config = training_config.TrainConfig(
        name=f"{args.model_type}_dfc_{args.finetune_mode}_server",
        model=model_config,
        data=DFCDataConfig(
            camera_keys=camera_keys,
            masked_proprio=masked_proprio,
            output_space=output.key,
            force_vae_checkpoint=(
                force_contract.checkpoint_path if force_contract else None
            ),
            force_conditioning=force_mode,
            force_wrench_key=(force_contract.wrench_key if force_contract else ""),
            force_valid_key=(force_contract.valid_key if force_contract else ""),
            force_window_frames=(force_contract.window_frames if force_contract else 0),
        ),
        policy_metadata={
            "serving_backend": "openpi",
            "policy_artifact_schema": POLICY_ARTIFACT_SCHEMA,
            "policy_artifact_schema_version": POLICY_ARTIFACT_SCHEMA_VERSION,
            "policy_contract": canonical_dfc_policy_contract(
                output_space=output.key,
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
            "action_dim": output.action_dim,
            "output_space": output.key,
            "camera_keys": list(camera_keys),
            "masked_proprio": list(masked_proprio),
            **(
                {
                    "force_conditioning": force_mode,
                    "force_encoder": force_contract.to_dict(),
                }
                if force_contract is not None
                else {}
            ),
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
        norm_stats=_load_stats(args.norm_stats, action_dim=output.action_dim),
    )
    if args.rtc:
        policy = OpenPITestTimeRTCPolicy(
            policy,
            execution_horizon=args.rtc_execution_horizon,
            max_guidance_weight=args.rtc_max_guidance_weight,
            prefix_attention_schedule=args.rtc_prefix_attention_schedule,
        )
    return _ProprioMaskedPolicy(policy, masked_proprio, output.key, force_contract)


@dataclasses.dataclass
class _ProprioMaskedPolicy:
    """Restore absolute targets after inference masked selected model state."""

    policy: object
    masked_proprio: tuple[str, ...]
    output_space: str
    force_contract: ForceVAEContract | None = None

    @property
    def metadata(self) -> dict:
        return self.policy.metadata

    def infer(self, obs: dict) -> dict:
        result = dict(self.policy.infer(obs))
        if self.masked_proprio and self.output_space == "qpos":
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
        "--force-vae-checkpoint",
        help="Checkpoint supplying the VAE or raw-history preprocessing contract.",
    )
    parser.add_argument(
        "--force-conditioning",
        choices=("none", "vae_adaln", "raw_adaln"),
        default="none",
        help="Inject no force, VAE features, or raw history through adaptive RMSNorm only.",
    )
    parser.add_argument(
        "--force-history-fps",
        type=float,
        default=15.0,
        help="Rate of the incoming historical wrench window (default: 15 Hz).",
    )
    parser.add_argument(
        "--output-space",
        choices=("qpos", "delta_qpos", "end_effector", "eef_vel", "force"),
        default="qpos",
    )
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
    parser.add_argument(
        "--rtc",
        action="store_true",
        help="Enable the JAX test-time Real-Time Chunking sampler.",
    )
    parser.add_argument("--rtc-execution-horizon", type=int, default=10)
    parser.add_argument("--rtc-max-guidance-weight", type=float, default=10.0)
    parser.add_argument(
        "--rtc-prefix-attention-schedule",
        choices=("exp", "linear", "ones", "zeros"),
        default="exp",
    )
    parser.add_argument("--record", action="store_true")
    return parser.parse_args()


def _camera_keys(value: str) -> tuple[str, ...]:
    return parse_camera_keys(value)


def _warm_up_policy(policy, camera_keys: tuple[str, ...], prompt: str | None) -> None:
    """Compile and validate inference before the WebSocket becomes reachable."""
    logging.info("Warming policy inference before accepting eval connections...")
    started = time.monotonic()
    force_contract = getattr(policy, "force_contract", None)
    observation = policy_warmup_observation(
        camera_keys,
        prompt,
        force_window_frames=(force_contract.window_frames if force_contract else 0),
        force_wrench_dim=(force_contract.wrench_dim if force_contract else 6),
    )
    result = policy.infer(observation)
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
    rtc = policy.metadata.get("rtc", {})
    if rtc.get("enabled"):
        guided = policy.infer(
            {
                **observation,
                "_rtc": {
                    "protocol_version": rtc["protocol_version"],
                    "previous_actions": actions,
                    "inference_delay": 1,
                    "execution_horizon": rtc["execution_horizon"],
                    "max_guidance_weight": rtc["max_guidance_weight"],
                    "prefix_attention_schedule": rtc[
                        "prefix_attention_schedule"
                    ],
                },
            }
        )
        guided_actions = np.asarray(guided.get("actions"))
        if guided_actions.shape != actions.shape:
            raise RuntimeError(
                "RTC policy warm-up returned actions with shape "
                f"{guided_actions.shape}; expected {actions.shape}"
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
    server_name = "OpenPI RTC" if args.rtc else "OpenPI"
    logging.info(
        "Serving %s DFC policy from %s on %s:%d",
        server_name,
        args.checkpoint,
        hostname,
        args.port,
    )
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=metadata,
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
