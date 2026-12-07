"""Frozen Force-VAE preprocessing shared by DFC training and serving."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np


@dataclasses.dataclass(frozen=True)
class ForceVAEContract:
    checkpoint_path: str
    checkpoint_step: int
    checkpoint_format: str
    wrench_key: str
    valid_key: str
    wrench_dim: int
    num_tokens: int
    latent_dim: int
    target_fps: float
    effective_fps: float
    window_seconds: float
    window_frames: int
    ema_alpha: float
    sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def _checkpoint_metadata(path: Path) -> dict:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") not in {"openpi-force-vae-v1", "openpi-force-vae-v2"}:
        raise ValueError(f"not an OpenPI Force-VAE checkpoint: {path}")
    return checkpoint


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_force_vae_contract(
    checkpoint_path: str | Path,
    *,
    dataset_fps: float,
    compute_sha256: bool = False,
) -> ForceVAEContract:
    """Read and validate the immutable input/output contract in a VAE checkpoint."""
    path = Path(checkpoint_path).expanduser().resolve(strict=True)
    checkpoint = _checkpoint_metadata(path)
    model = checkpoint["model_config"]
    preprocessing = checkpoint["preprocessing"]
    normalization = checkpoint["normalization"]
    if float(dataset_fps) <= 0:
        raise ValueError(f"dataset_fps must be positive, got {dataset_fps}")
    effective_fps = min(float(dataset_fps), float(preprocessing["target_fps"]))
    window_seconds = float(preprocessing["window_seconds"])
    window_frames = round(window_seconds * effective_fps)
    if window_frames <= 0:
        raise ValueError("Force-VAE contract resolves to an empty input window")
    wrench_dim = int(model["wrench_dim"])
    for name in ("q01", "q99"):
        if np.asarray(normalization[name]).shape != (wrench_dim,):
            raise ValueError(
                f"Force-VAE normalization {name} does not match "
                f"wrench_dim={wrench_dim}"
            )
    valid_key = preprocessing.get("resolved_valid_key")
    if not valid_key:
        raise ValueError("Force-VAE checkpoint has no resolved validity key")
    return ForceVAEContract(
        checkpoint_path=str(path),
        checkpoint_step=int(checkpoint.get("step", 0)),
        checkpoint_format=str(checkpoint["format"]),
        wrench_key=str(preprocessing["wrench_key"]),
        valid_key=str(valid_key),
        wrench_dim=wrench_dim,
        num_tokens=int(model["num_latents"]),
        latent_dim=int(model["latent_dim"]),
        target_fps=float(preprocessing["target_fps"]),
        effective_fps=effective_fps,
        window_seconds=window_seconds,
        window_frames=window_frames,
        ema_alpha=float(preprocessing["ema_alpha"]),
        sha256=_sha256(path) if compute_sha256 else None,
    )


@dataclasses.dataclass
class ForceVAEEncode:
    """Turn one raw fixed-size wrench window into deterministic VAE features.

    The VAE stays in eval mode on CPU and is never included in OpenPI's trainable
    parameter tree. Only its posterior mean crosses into the JAX model.
    """

    checkpoint_path: str
    window_frames: int
    input_key: str = "force_history"
    valid_key: str = "force_history_valid"
    output_key: str = "force_features"

    def __post_init__(self) -> None:
        import torch

        from openpi.models.force_vae import load_force_vae_checkpoint

        model, checkpoint = load_force_vae_checkpoint(self.checkpoint_path, map_location="cpu")
        self._encoder = model.encoder.eval()
        self._encoder.requires_grad_(False)
        config = model.config
        self._wrench_dim = int(config.wrench_dim)
        self._num_tokens = int(config.num_latents)
        self._latent_dim = int(config.latent_dim)
        self._ema_alpha = float(checkpoint["preprocessing"]["ema_alpha"])
        self._q01 = np.asarray(checkpoint["normalization"]["q01"], dtype=np.float32)
        self._q99 = np.asarray(checkpoint["normalization"]["q99"], dtype=np.float32)
        self._torch = torch

    def _preprocess(self, wrench: np.ndarray, valid: np.ndarray) -> np.ndarray:
        smoothed = np.zeros_like(wrench, dtype=np.float32)
        previous = np.zeros(self._wrench_dim, dtype=np.float32)
        initialized = False
        for index, frame in enumerate(wrench):
            if valid[index]:
                if not initialized:
                    previous = frame.astype(np.float32, copy=True)
                    initialized = True
                else:
                    previous = self._ema_alpha * frame + (1.0 - self._ema_alpha) * previous
            smoothed[index] = previous
        return (smoothed - self._q01) / (self._q99 - self._q01 + 1e-6) * 2.0 - 1.0

    def __call__(self, data: dict) -> dict:
        wrench = np.asarray(data[self.input_key], dtype=np.float32)
        if wrench.shape != (self.window_frames, self._wrench_dim):
            raise ValueError(
                f"{self.input_key} must have shape ({self.window_frames}, {self._wrench_dim}), "
                f"got {wrench.shape}"
            )
        raw_valid = np.asarray(data[self.valid_key])
        if raw_valid.size != self.window_frames:
            raise ValueError(
                f"{self.valid_key} must contain {self.window_frames} values, got {raw_valid.shape}"
            )
        valid = raw_valid.reshape(self.window_frames).astype(np.bool_)
        valid &= np.isfinite(wrench).all(axis=-1)
        if not valid.any():
            raise ValueError("force history contains no valid finite frame")
        normalized = self._preprocess(wrench, valid).astype(np.float32, copy=False)
        with self._torch.inference_mode():
            tokens = self._encoder(
                self._torch.from_numpy(normalized).unsqueeze(0),
                self._torch.from_numpy(valid).unsqueeze(0),
            )[0]
        encoded = tokens.squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        expected = (self._num_tokens, self._latent_dim)
        if encoded.shape != expected or not np.all(np.isfinite(encoded)):
            raise RuntimeError(
                "Force-VAE emitted invalid latent tokens with shape "
                f"{encoded.shape}"
            )
        result = dict(data)
        result.pop(self.input_key, None)
        result.pop(self.valid_key, None)
        result[self.output_key] = encoded
        return result


@dataclasses.dataclass
class RawForceFeatures:
    """Apply the VAE's input preprocessing but skip the encoder entirely."""

    checkpoint_path: str
    window_frames: int
    input_key: str = "force_history"
    valid_key: str = "force_history_valid"
    output_key: str = "force_features"

    def __post_init__(self) -> None:
        checkpoint = _checkpoint_metadata(Path(self.checkpoint_path).expanduser())
        config = checkpoint["model_config"]
        self._wrench_dim = int(config["wrench_dim"])
        self._ema_alpha = float(checkpoint["preprocessing"]["ema_alpha"])
        self._q01 = np.asarray(checkpoint["normalization"]["q01"], dtype=np.float32)
        self._q99 = np.asarray(checkpoint["normalization"]["q99"], dtype=np.float32)

    def _preprocess(self, wrench: np.ndarray, valid: np.ndarray) -> np.ndarray:
        smoothed = np.zeros_like(wrench, dtype=np.float32)
        previous = np.zeros(self._wrench_dim, dtype=np.float32)
        initialized = False
        for index, frame in enumerate(wrench):
            if valid[index]:
                if not initialized:
                    previous = frame.astype(np.float32, copy=True)
                    initialized = True
                else:
                    previous = self._ema_alpha * frame + (1.0 - self._ema_alpha) * previous
            smoothed[index] = previous
        return (smoothed - self._q01) / (self._q99 - self._q01 + 1e-6) * 2.0 - 1.0

    def __call__(self, data: dict) -> dict:
        wrench = np.asarray(data[self.input_key], dtype=np.float32)
        if wrench.shape != (self.window_frames, self._wrench_dim):
            raise ValueError(
                f"{self.input_key} must have shape ({self.window_frames}, {self._wrench_dim}), "
                f"got {wrench.shape}"
            )
        raw_valid = np.asarray(data[self.valid_key])
        if raw_valid.size != self.window_frames:
            raise ValueError(
                f"{self.valid_key} must contain {self.window_frames} values, got {raw_valid.shape}"
            )
        valid = raw_valid.reshape(self.window_frames).astype(np.bool_)
        valid &= np.isfinite(wrench).all(axis=-1)
        if not valid.any():
            raise ValueError("force history contains no valid finite frame")
        features = self._preprocess(wrench, valid).astype(np.float32, copy=False)
        result = dict(data)
        result.pop(self.input_key, None)
        result.pop(self.valid_key, None)
        result[self.output_key] = features
        return result
