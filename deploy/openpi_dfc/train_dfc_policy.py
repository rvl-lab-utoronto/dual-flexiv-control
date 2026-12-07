#!/usr/bin/env python3
"""Fine-tune an OpenPI π0 or π0.5 base on one local DFC dataset."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from dual_flexiv_control.policy_artifact import POLICY_ARTIFACT_SCHEMA
from dual_flexiv_control.policy_artifact import POLICY_ARTIFACT_SCHEMA_VERSION
from dual_flexiv_control.policy_artifact import canonical_dfc_policy_contract
from dual_flexiv_control.policy_artifact import policy_action_source
from dual_flexiv_control.policy_artifact import policy_output_space

if __package__:
    from .dfc_policy import CAMERA_KEYS
    from .dfc_policy import PROPRIO_ARMS
    from .dfc_policy import parse_proprio_arms
else:
    from dfc_policy import CAMERA_KEYS
    from dfc_policy import PROPRIO_ARMS
    from dfc_policy import parse_proprio_arms


def _install_lerobot_v3_compat(
    video_keys: tuple[str, ...] = ("observation.images.static_left",),
) -> None:
    """Teach OpenPI's pinned LeRobot reader about DFC's newer v3 metadata."""
    import datasets
    import pyarrow as pa
    import pyarrow.parquet as parquet
    from lerobot.common.datasets import lerobot_dataset
    from lerobot.common.datasets.utils import load_info
    from lerobot.common.datasets.utils import load_stats

    if getattr(lerobot_dataset, "_dfc_v3_compat_installed", False):
        return

    original_load_metadata = lerobot_dataset.LeRobotDatasetMetadata.load_metadata
    original_data_path = lerobot_dataset.LeRobotDatasetMetadata.get_data_file_path
    original_video_path = lerobot_dataset.LeRobotDatasetMetadata.get_video_file_path
    original_load_hf_dataset = lerobot_dataset.LeRobotDataset.load_hf_dataset
    enabled_video_keys = set(video_keys)

    # This cluster image has PyAV and FFmpeg bundled together, while its
    # optional TorchCodec package resolves host/container FFmpeg libraries that
    # are ABI-incompatible. LeRobot otherwise prefers TorchCodec merely because
    # the Python package is importable. Select the proven PyAV backend before
    # OpenPI constructs the dataset; the resulting ``video_backend`` is then
    # explicit on every frame query.
    lerobot_dataset.get_safe_default_codec = lambda: "pyav"

    def is_v3(info: dict) -> bool:
        return str(info.get("codebase_version", "")).startswith("v3.")

    def rows(root: Path, pattern: str) -> list[dict]:
        result: list[dict] = []
        for path in sorted(root.glob(pattern)):
            result.extend(parquet.read_table(path).to_pylist())
        return result

    def load_metadata(self) -> None:
        self.info = load_info(self.root)
        if not is_v3(self.info):
            original_load_metadata(self)
            return
        # Hiding masked/unused camera features prevents LeRobot from decoding
        # videos that the repack transform would immediately discard.
        self.info["features"] = {
            key: feature
            for key, feature in self.info["features"].items()
            if feature.get("dtype") not in {"image", "video"}
            or key in enabled_video_keys
        }
        task_rows = rows(self.root, "meta/tasks.parquet")
        self.tasks = {
            int(row["task_index"]): str(row["task"]) for row in task_rows
        }
        self.task_to_task_index = {
            task: index for index, task in self.tasks.items()
        }
        episode_rows = rows(self.root, "meta/episodes/chunk-*/*.parquet")
        self.episodes = {
            int(row["episode_index"]): row for row in episode_rows
        }
        self.stats = load_stats(self.root)
        # OpenPI normalizes with the separately generated DFC stats. The pinned
        # reader nevertheless requires this compatibility attribute at startup.
        self.episodes_stats = {
            index: self.stats for index in self.episodes
        }

    def data_path(self, episode_index: int) -> Path:
        if not is_v3(self.info):
            return original_data_path(self, episode_index)
        episode = self.episodes[episode_index]
        return Path(
            self.data_path.format(
                chunk_index=episode["data/chunk_index"],
                file_index=episode["data/file_index"],
            )
        )

    def video_path(self, episode_index: int, video_key: str) -> Path:
        if not is_v3(self.info):
            return original_video_path(self, episode_index, video_key)
        episode = self.episodes[episode_index]
        return Path(
            self.video_path.format(
                video_key=video_key,
                chunk_index=episode[f"videos/{video_key}/chunk_index"],
                file_index=episode[f"videos/{video_key}/file_index"],
            )
        )

    def load_hf_dataset(self):
        if not is_v3(self.meta.info):
            return original_load_hf_dataset(self)
        if self.episodes is None:
            paths = sorted((self.root / "data").glob("chunk-*/*.parquet"))
        else:
            paths = [
                self.root / self.meta.get_data_file_path(index)
                for index in self.episodes
            ]
        tables = [
            parquet.read_table(path).replace_schema_metadata(None)
            for path in paths
        ]
        if not tables:
            raise FileNotFoundError(f"no episode parquet files below {self.root}")
        dataset = datasets.Dataset(pa.concat_tables(tables))
        dataset.set_transform(lerobot_dataset.hf_transform_to_torch)
        return dataset

    metadata = lerobot_dataset.LeRobotDatasetMetadata
    metadata.load_metadata = load_metadata
    metadata.get_data_file_path = data_path
    metadata.get_video_file_path = video_path
    lerobot_dataset.LeRobotDataset.load_hf_dataset = load_hf_dataset
    lerobot_dataset._dfc_v3_compat_installed = True


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-home", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-type", choices=("pi0", "pi05"), default="pi05")
    parser.add_argument(
        "--output-space",
        choices=("qpos", "delta_qpos", "end_effector", "eef_vel", "force"),
        default="qpos",
    )
    parser.add_argument(
        "--base-checkpoint",
        help="Checkpoint directory (defaults to the selected model's public base)",
    )
    parser.add_argument(
        "--force-vae-checkpoint",
        type=Path,
        help="Checkpoint supplying the VAE or raw-history preprocessing contract.",
    )
    parser.add_argument(
        "--force-conditioning",
        choices=("none", "vae_adaln", "raw_adaln"),
        default="none",
        help="Inject no force, VAE features, or raw history through adaptive RMSNorm only.",
    )
    parser.add_argument("--num-train-steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument(
        "--finetune-mode",
        choices=("lora", "full"),
        default="lora",
        help="LoRA low-memory fine-tuning or full-parameter fine-tuning",
    )
    parser.add_argument(
        "--gpu-devices",
        type=int,
        default=1,
        help="Number of visible GPUs to use; also sets the OpenPI FSDP device count",
    )
    parser.add_argument(
        "--masked-cameras",
        default="",
        help="Comma-separated model cameras to omit: static_left,wrist_left,wrist_right",
    )
    parser.add_argument(
        "--masked-proprio",
        default="",
        help=(
            "Comma-separated arm proprioception blocks to mask after "
            f"normalization: {','.join(PROPRIO_ARMS)}"
        ),
    )
    parser.add_argument(
        "--freeze-paligemma-backbone",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Freeze PaliGemma's vision and language backbone while leaving "
            "the action expert and policy heads trainable"
        ),
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Weights & Biases logging (default: enabled)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resume from the newest checkpoint in the existing output directory",
    )
    return parser.parse_args()


def _masked_cameras(value: str) -> tuple[str, ...]:
    requested = {camera.strip() for camera in value.split(",") if camera.strip()}
    invalid = sorted(requested - set(CAMERA_KEYS))
    if invalid:
        raise ValueError(f"unknown masked camera(s): {', '.join(invalid)}")
    result = tuple(camera for camera in CAMERA_KEYS if camera in requested)
    if len(result) == len(CAMERA_KEYS):
        raise ValueError("at least one training camera must remain unmasked")
    return result


def _active_camera_keys(
    dataset_root: Path,
    masked_cameras: tuple[str, ...],
) -> tuple[str, ...]:
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    features = info.get("features") or {}
    active = tuple(
        camera
        for camera in CAMERA_KEYS
        if camera not in masked_cameras
        and (features.get(f"observation.images.{camera}") or {}).get("dtype")
        in {"image", "video"}
    )
    requested = set(CAMERA_KEYS) - set(masked_cameras)
    missing = sorted(requested - set(active))
    if missing:
        raise ValueError(
            f"dataset has no enabled training camera(s): {', '.join(missing)}"
        )
    if not active:
        raise ValueError("at least one available training camera must remain unmasked")
    return active


def _request_gpus(count: int) -> None:
    if count < 1:
        raise ValueError("--gpu-devices must be positive")
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured is None:
        devices = [str(index) for index in range(count)]
    else:
        devices = [device.strip() for device in configured.split(",") if device.strip()]
        if configured.strip() == "-1" or len(devices) < count:
            raise ValueError(
                f"requested {count} GPU(s), but CUDA_VISIBLE_DEVICES exposes "
                f"{0 if configured.strip() == '-1' else len(devices)}"
            )
        devices = devices[:count]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)


def _package_force_vae_checkpoints(checkpoints_base: Path, source: Path) -> None:
    """Add the frozen Force-VAE to every committed checkpoint in this run."""
    for metadata in checkpoints_base.rglob("_CHECKPOINT_METADATA"):
        checkpoint = metadata.parent
        if not checkpoint.name.isdigit():
            continue
        params = checkpoint / "params"
        if not (params / "_METADATA").is_file():
            continue
        target = checkpoint / "assets" / "dual_flexiv" / "force_vae.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _model_freeze_filter(model_config, *, freeze_paligemma_backbone: bool):
    """Combine the fine-tuning mode's filter with optional VLM freezing."""
    import flax.nnx as nnx

    from openpi.shared import nnx_utils

    freeze_filter = model_config.get_freeze_filter()
    if not freeze_paligemma_backbone:
        return freeze_filter
    # PaliGemma's image encoder and unsuffixed LLM parameters form the
    # pretrained VLM backbone. OpenPI stores the action expert in the same LLM
    # tree with ``_1``-suffixed parameter groups, so exclude those from this
    # additional filter and keep the expert trainable.
    paligemma_backbone_filter = nnx.All(
        nnx_utils.PathRegex(r"PaliGemma/.*"),
        nnx.Not(nnx_utils.PathRegex(r"PaliGemma/llm/.*_1.*")),
    )
    return nnx.Any(freeze_filter, paligemma_backbone_filter)


def main() -> None:
    args = _parse_args()
    if args.num_train_steps < 1:
        raise ValueError("--num-train-steps must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.log_interval < 1:
        raise ValueError("--log-interval must be positive")
    if args.gpu_devices < 1:
        raise ValueError("--gpu-devices must be positive")
    if args.batch_size % args.gpu_devices:
        raise ValueError("--batch-size must be divisible by --gpu-devices")
    dataset_root = args.dataset_root.expanduser().resolve(strict=True)
    dataset_home = args.dataset_home.expanduser().resolve(strict=True)
    expected = dataset_home.joinpath(*args.dataset_repo_id.split("/")).resolve()
    if expected != dataset_root:
        raise ValueError(
            f"dataset repo id resolves to {expected}, not {dataset_root}"
        )
    masked_cameras = _masked_cameras(args.masked_cameras)
    masked_proprio = parse_proprio_arms(args.masked_proprio)
    output = policy_output_space(args.output_space)
    dataset_info = json.loads(
        (dataset_root / "meta" / "info.json").read_text(encoding="utf-8")
    )
    force_contract = None
    if args.force_conditioning != "none":
        if args.force_vae_checkpoint is None:
            raise ValueError("force conditioning requires --force-vae-checkpoint")
        if args.model_type != "pi05":
            raise ValueError("force conditioning requires --model-type pi05")
        if __package__:
            from .force_conditioning import load_force_vae_contract
        else:
            from force_conditioning import load_force_vae_contract

        force_contract = load_force_vae_contract(
            args.force_vae_checkpoint,
            dataset_fps=float(dataset_info["fps"]),
            compute_sha256=True,
        )
        features = dataset_info.get("features") or {}
        missing_force_features = [
            key
            for key in (force_contract.wrench_key, force_contract.valid_key)
            if key not in features
        ]
        if missing_force_features:
            raise ValueError(
                "dataset is missing Force-VAE input feature(s): "
                + ", ".join(missing_force_features)
            )
    elif args.force_vae_checkpoint is not None:
        raise ValueError("select --force-conditioning when passing a Force-VAE checkpoint")
    action_source = policy_action_source(
        dataset_info.get("features"), output.key
    )
    active_cameras = _active_camera_keys(dataset_root, masked_cameras)
    _request_gpus(args.gpu_devices)

    # LeRobot reads this at import time.
    os.environ["HF_LEROBOT_HOME"] = str(dataset_home)
    _install_lerobot_v3_compat(
        tuple(f"observation.images.{camera}" for camera in active_cameras)
    )

    from openpi.models import pi0_config
    from openpi.training import config as training_config
    from openpi.training import weight_loaders
    from scripts import train as train_script

    from compute_norm_stats import compute_norm_stats
    from serve_dfc_policy import DFCDataConfig

    output_dir = args.output_dir.expanduser().resolve()
    config_name = (
        f"{args.model_type}_dfc_{args.finetune_mode}_finetune"
        + (f"_{args.force_conditioning}" if force_contract is not None else "")
    )
    model_kwargs = {"pi05": args.model_type == "pi05"}
    if force_contract is not None:
        feature_shape = (
            (force_contract.num_tokens, force_contract.latent_dim)
            if args.force_conditioning == "vae_adaln"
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
    assets_base = output_dir / "assets"
    checkpoints_base = output_dir / "checkpoints"
    norm_stats = assets_base / config_name / "dual_flexiv" / "norm_stats.json"
    compute_norm_stats(
        dataset_root,
        norm_stats,
        horizon=model_config.action_horizon,
        output_space=output.key,
    )
    packaged_force_vae = None
    if force_contract is not None:
        # Keep a run-owned copy from the beginning so even an in-progress or
        # interrupted policy can be pulled after the original VAE run moves.
        packaged_force_vae = assets_base / "force_vae.pt"
        source_force_vae = Path(force_contract.checkpoint_path)
        if source_force_vae.resolve() != packaged_force_vae.resolve():
            packaged_force_vae.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_force_vae, packaged_force_vae)

    base_checkpoint = args.base_checkpoint or (
        f"gs://openpi-assets/checkpoints/{args.model_type}_base"
    )
    checkpoint = base_checkpoint.rstrip("/")
    if not checkpoint.endswith("/params"):
        checkpoint += "/params"
    mode_config = {
        "freeze_filter": _model_freeze_filter(
            model_config,
            freeze_paligemma_backbone=args.freeze_paligemma_backbone,
        ),
    }
    if args.finetune_mode == "lora":
        mode_config["ema_decay"] = None
    config = training_config.TrainConfig(
        name=config_name,
        exp_name=output_dir.name,
        model=model_config,
        data=DFCDataConfig(
            repo_id=args.dataset_repo_id,
            camera_keys=active_cameras,
            masked_proprio=masked_proprio,
            output_space=output.key,
            action_source_direct=action_source.direct,
            action_gripper_indices=action_source.gripper_indices,
            action_primary_keys=action_source.primary_keys,
            force_vae_checkpoint=(
                str(packaged_force_vae.resolve()) if packaged_force_vae else None
            ),
            force_conditioning=args.force_conditioning,
            force_wrench_key=(force_contract.wrench_key if force_contract else ""),
            force_valid_key=(force_contract.valid_key if force_contract else ""),
            force_window_frames=(force_contract.window_frames if force_contract else 0),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            checkpoint,
            missing_regex=(r".*(lora|force_).*$" if force_contract else r".*lora.*"),
        ),
        assets_base_dir=str(assets_base),
        checkpoint_base_dir=str(checkpoints_base),
        num_train_steps=args.num_train_steps,
        batch_size=args.batch_size,
        log_interval=args.log_interval,
        # The v3 compatibility adapter above is installed at runtime. OpenPI's
        # spawned DataLoader workers import the pinned v2 LeRobot class afresh,
        # bypassing that adapter. Keep loading in this process, matching the
        # proven July DFC training configuration.
        num_workers=0,
        fsdp_devices=args.gpu_devices,
        resume=args.resume,
        wandb_enabled=args.wandb,
        policy_metadata={
            "policy_artifact_schema": POLICY_ARTIFACT_SCHEMA,
            "policy_artifact_schema_version": POLICY_ARTIFACT_SCHEMA_VERSION,
            "policy_contract": canonical_dfc_policy_contract(
                output_space=output.key,
                action_horizon=model_config.action_horizon
            ).to_dict(),
            "model_type": f"{args.model_type}_dfc_{args.finetune_mode}",
            "robot": "dual_flexiv",
            "dataset": args.dataset_repo_id,
            "base_checkpoint": base_checkpoint,
            "finetune_mode": args.finetune_mode,
            "output_space": output.key,
            "gpu_devices": args.gpu_devices,
            "camera_mapping": {
                "base_0_rgb": (
                    "observation.images.static_left"
                    if "static_left" in active_cameras
                    else None
                ),
                "left_wrist_0_rgb": (
                    "observation.images.wrist_left"
                    if "wrist_left" in active_cameras
                    else None
                ),
                "right_wrist_0_rgb": (
                    "observation.images.wrist_right"
                    if "wrist_right" in active_cameras
                    else None
                ),
            },
            "masked_cameras": list(masked_cameras),
            "masked_proprio": list(masked_proprio),
            "freeze_paligemma_backbone": args.freeze_paligemma_backbone,
            **(
                {
                    "force_conditioning": args.force_conditioning,
                    "force_encoder": force_contract.to_dict(),
                }
                if force_contract is not None
                else {}
            ),
        },
        **mode_config,
    )
    try:
        train_script.main(config)
    finally:
        if packaged_force_vae is not None:
            _package_force_vae_checkpoints(checkpoints_base, packaged_force_vae)


if __name__ == "__main__":
    main()
