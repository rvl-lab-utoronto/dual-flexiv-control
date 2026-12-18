"""Batched offline adapter for the converted Jeju pi0.5 qvel checkpoints."""

import hashlib
import json
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from lerobot.configs import FeatureType, PolicyFeature, RTCAttentionSchedule
from lerobot.policies.pi05 import PI05Config, PI05Policy
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from safetensors.torch import load_file

IMAGES = ("observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb")


class JejuPolicy:
    def __init__(self):
        torch.set_num_threads(4)
        config = PI05Config(
            chunk_size=16,
            n_action_steps=16,
            max_state_dim=32,
            max_action_dim=32,
            dtype="bfloat16",
            device="cuda",
            rtc_config=RTCConfig(
                enabled=True,
                execution_horizon=10,
                max_guidance_weight=10.0,
                prefix_attention_schedule=RTCAttentionSchedule.LINEAR,
            ),
            input_features={
                OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(8,)),
                **{
                    k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
                    for k in IMAGES
                },
            },
            output_features={
                ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(8,))
            },
        )
        from transformers.initialization import no_init_weights

        with no_init_weights():
            self.policy = PI05Policy(config)
        self.active = None

    def load(self, server, prompt):
        checkpoint = Path(server["checkpoint"])
        norm = Path(server["normalization"]).read_bytes()
        if (
            hashlib.sha256(norm).hexdigest()
            != server["policy_artifact"]["normalization"]["sha256"]
        ):
            raise ValueError("normalization mismatch")
        self.prompt = prompt.strip().replace("_", " ").replace("\n", " ")
        if checkpoint == self.active:
            return
        stats = json.loads(norm)["norm_stats"]
        self.lo, self.hi = [
            np.asarray([stats[k][q] for k in ("state", "actions")], dtype=np.float32)
            for q in ("q01", "q99")
        ]
        self.tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(checkpoint / "paligemma_tokenizer.model")
        )
        converted = load_file(checkpoint / "model.safetensors")
        fixed = self.policy._fix_pytorch_state_dict_keys(converted, self.policy.config)
        missing, unexpected = self.policy.load_state_dict(
            {
                k if k.startswith("model.") else "model." + k: v
                for k, v in fixed.items()
            },
            strict=False,
        )
        allowed = {
            f"model.paligemma_with_expert.{k}.lm_head.weight"
            for k in ("paligemma", "gemma_expert")
        }
        if set(missing) != allowed or unexpected:
            raise ValueError((missing, unexpected))
        self.policy.eval().to("cuda")
        self.active = checkpoint

    def batch(self, images, states):
        states = np.asarray(states, dtype=np.float32)
        normalized = (states - self.lo[0]) / (self.hi[0] - self.lo[0] + 1e-6) * 2 - 1
        bins = np.digitize(normalized, np.linspace(-1, 1, 257)[:-1]) - 1
        sentences = [
            f"Task: {self.prompt}, State: {' '.join(map(str, row))};\nAction: "
            for row in bins
        ]
        ids = self.tokenizer.encode(sentences, add_bos=True, num_threads=1)
        # Trailing padding is attention-masked. Keep the same length for all rows.
        tokens = np.zeros((len(ids), 80), dtype=np.int64)
        mask = np.zeros_like(tokens, dtype=bool)
        for i, row in enumerate(ids):
            tokens[i, : len(row)] = row
            mask[i, : len(row)] = True
        batch = {
            OBS_STATE: torch.from_numpy(states).cuda(),
            OBS_LANGUAGE_TOKENS: torch.from_numpy(tokens).cuda(),
            OBS_LANGUAGE_ATTENTION_MASK: torch.from_numpy(mask).cuda(),
        }
        pixels = (
            torch.as_tensor(np.asarray(images), device="cuda")
            .permute(1, 0, 4, 2, 3)
            .contiguous()
            .float()
            / 255
        )
        for k, rgb in zip(IMAGES, pixels, strict=True):
            batch[k] = torch.nn.functional.pad(rgb, (0, 0, 49, 49))
        return batch

    @torch.no_grad()
    def predict(self, images, states, previous, noise):
        batch = self.batch(images, states)
        n = (
            self.policy.predict_action_chunk(
                batch,
                noise=torch.as_tensor(noise, device="cuda"),
                inference_delay=0 if previous is None else previous.shape[1],
                prev_chunk_left_over=None
                if previous is None
                else torch.as_tensor(previous, device="cuda"),
            )
            .cpu()
            .numpy()
        )
        return n, (n + 1) * 0.5 * (self.hi[1] - self.lo[1] + 1e-6) + self.lo[1]
