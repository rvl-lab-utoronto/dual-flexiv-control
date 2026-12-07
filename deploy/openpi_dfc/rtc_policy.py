"""Inference-time RTC adapter for OpenPI's JAX π0/π0.5 policy.

The robot sends the unexecuted tail in canonical DFC action space. This wrapper
re-applies the policy's input transforms so the prefix is expressed in exactly
the normalized model space used by flow sampling, then applies the published
Jacobian guidance at every denoising step. Standard requests remain supported.

References: Physical Intelligence's ``real-time-chunking-kinetix`` JAX sampler
and LeRobot's inference-time RTC processor.
"""

from __future__ import annotations

import dataclasses
import time

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_api
from openpi.models.pi0 import make_attn_mask
from openpi.shared import nnx_utils


RTC_PROTOCOL_VERSION = 1
RTC_SCHEDULES = ("exp", "linear", "ones", "zeros")


def prefix_weights(start, end: int, total: int, schedule: str):
    """Published RTC prefix taper, expressed with JAX operations."""
    start = jnp.minimum(start, end)
    positions = jnp.arange(total)
    if schedule == "ones":
        weights = jnp.ones(total)
    elif schedule == "zeros":
        weights = (positions < start).astype(jnp.float32)
    elif schedule in {"linear", "exp"}:
        weights = jnp.clip(
            (start - 1 - positions) / (end - start + 1) + 1,
            0,
            1,
        )
        if schedule == "exp":
            weights = weights * jnp.expm1(weights) / (jnp.e - 1)
    else:
        raise ValueError(f"unknown RTC prefix schedule {schedule!r}")
    return jnp.where(positions >= end, 0, weights)


class _JaxRTCSampler(nnx.Module):
    """Frozen-model JIT target implementing guided OpenPI flow sampling."""

    def __init__(
        self,
        model,
        *,
        execution_horizon: int,
        max_guidance_weight: float,
        schedule: str,
    ) -> None:
        self.model = model
        self.execution_horizon = int(execution_horizon)
        self.max_guidance_weight = float(max_guidance_weight)
        self.schedule = str(schedule)

    def sample_actions(
        self,
        rng,
        observation,
        previous_actions,
        inference_delay,
        prefix_length,
        *,
        num_steps=10,
        noise=None,
    ):
        model = self.model
        observation = model_api.preprocess_observation(
            None, observation, train=False
        )
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(
                rng,
                (batch_size, model.action_horizon, model.action_dim),
            )

        prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = model.PaliGemma.llm(
            [prefix_tokens, None], mask=prefix_attn_mask, positions=positions
        )
        weights = prefix_weights(
            inference_delay,
            jnp.minimum(self.execution_horizon, prefix_length),
            model.action_horizon,
            self.schedule,
        )[None, :, None]

        def velocity(x_t, time):
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_to_suffix = einops.repeat(
                prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1]
            )
            full_attn_mask = jnp.concatenate(
                [prefix_to_suffix, suffix_attn_mask], axis=-1
            )
            suffix_positions = (
                jnp.sum(prefix_mask, axis=-1)[:, None]
                + jnp.cumsum(suffix_mask, axis=-1)
                - 1
            )
            (prefix_out, suffix_out), _ = model.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=suffix_positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            return model.action_out_proj(
                suffix_out[:, -model.action_horizon :]
            )

        def step(carry):
            x_t, time = carry

            def denoiser(candidate):
                v_t = velocity(candidate, time)
                # OpenPI integrates from t=1 noise to t=0 actions.
                return candidate - time * v_t, v_t

            x_0, vjp_fun, v_t = jax.vjp(denoiser, x_t, has_aux=True)
            error = (previous_actions - x_0) * weights
            correction = vjp_fun(error)[0]

            tau = 1 - time
            one_minus_tau_sq = (1 - tau) ** 2
            inv_r2 = (one_minus_tau_sq + tau**2) / one_minus_tau_sq
            coefficient = jnp.nan_to_num(
                (1 - tau) / tau, posinf=self.max_guidance_weight
            )
            guidance_weight = jnp.minimum(
                jnp.nan_to_num(
                    coefficient * inv_r2,
                    posinf=self.max_guidance_weight,
                ),
                self.max_guidance_weight,
            )
            guided_velocity = v_t - guidance_weight * correction
            return x_t + dt * guided_velocity, time + dt

        def condition(carry):
            _x_t, time = carry
            return time >= -dt / 2

        actions, _ = jax.lax.while_loop(condition, step, (noise, 1.0))
        return actions


@dataclasses.dataclass
class OpenPITestTimeRTCPolicy:
    """OpenPI policy facade supporting the DFC RTC request envelope."""

    policy: object
    execution_horizon: int = 10
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: str = "exp"

    def __post_init__(self) -> None:
        if getattr(self.policy, "_is_pytorch_model", False):
            raise ValueError(
                "the DFC OpenPI RTC server currently requires the JAX π0/π0.5 backend"
            )
        if self.execution_horizon <= 0:
            raise ValueError("RTC execution_horizon must be positive")
        if self.max_guidance_weight <= 0:
            raise ValueError("RTC max_guidance_weight must be positive")
        if self.prefix_attention_schedule not in RTC_SCHEDULES:
            raise ValueError(
                f"RTC schedule must be one of {RTC_SCHEDULES}, got "
                f"{self.prefix_attention_schedule!r}"
            )
        model_horizon = int(self.policy._model.action_horizon)
        if self.execution_horizon > model_horizon:
            raise ValueError(
                f"RTC execution_horizon {self.execution_horizon} exceeds the "
                f"model action horizon {model_horizon}"
            )
        sampler = _JaxRTCSampler(
            self.policy._model,
            execution_horizon=self.execution_horizon,
            max_guidance_weight=self.max_guidance_weight,
            schedule=self.prefix_attention_schedule,
        )
        self._sample_actions_rtc = nnx_utils.module_jit(sampler.sample_actions)

    @property
    def metadata(self) -> dict:
        metadata = dict(self.policy.metadata)
        metadata["rtc"] = {
            "enabled": True,
            "protocol_version": RTC_PROTOCOL_VERSION,
            "mode": "guided",
            "backend": "jax",
            "execution_horizon": int(self.execution_horizon),
            "max_guidance_weight": float(self.max_guidance_weight),
            "prefix_attention_schedule": self.prefix_attention_schedule,
        }
        return metadata

    def infer(self, obs: dict) -> dict:
        request = dict(obs)
        rtc = request.pop("_rtc", None)
        if rtc is None:
            return dict(self.policy.infer(request))
        if int(rtc.get("protocol_version", 0)) != RTC_PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported RTC protocol version {rtc.get('protocol_version')!r}"
            )
        self._validate_server_settings(rtc)
        previous = np.asarray(rtc.get("previous_actions"), dtype=np.float32)
        if previous.ndim != 2:
            raise ValueError(
                "RTC previous_actions must have shape (steps, action_dim), got "
                f"{previous.shape}"
            )
        if previous.shape[0] == 0:
            return dict(self.policy.infer(request))
        return self._infer_guided(
            request,
            previous,
            max(0, int(rtc.get("inference_delay", 0))),
        )

    def _validate_server_settings(self, rtc: dict) -> None:
        expected = {
            "execution_horizon": int(self.execution_horizon),
            "prefix_attention_schedule": self.prefix_attention_schedule,
        }
        for key, value in expected.items():
            if rtc.get(key) != value:
                raise ValueError(
                    f"RTC request {key}={rtc.get(key)!r} does not match server {value!r}"
                )
        if not np.isclose(
            float(rtc.get("max_guidance_weight", float("nan"))),
            self.max_guidance_weight,
        ):
            raise ValueError("RTC request max_guidance_weight does not match server")

    @staticmethod
    def _copy_tree(tree):
        return jax.tree.map(
            lambda value: value.copy() if hasattr(value, "copy") else value,
            tree,
        )

    def _infer_guided(
        self, obs: dict, previous: np.ndarray, inference_delay: int
    ) -> dict:
        policy = self.policy
        model = policy._model
        horizon = int(model.action_horizon)
        previous_steps = min(len(previous), horizon)
        padded = np.zeros((horizon, previous.shape[1]), dtype=np.float32)
        padded[:previous_steps] = previous[:previous_steps]

        inputs = policy._input_transform(self._copy_tree(obs))
        prefix_obs = self._copy_tree(obs)
        # The inference pipeline already receives the canonical DFC schema, so
        # unlike the raw training dataset it expects the plural ``actions`` key.
        # Using ``action`` here causes OpenPIInputs to omit the committed prefix.
        prefix_obs["actions"] = padded
        prefix_inputs = policy._input_transform(prefix_obs)
        if "actions" not in prefix_inputs:
            raise ValueError(
                "OpenPI input transforms did not expose RTC prefix actions"
            )

        inputs = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], inputs)
        previous_model = jnp.asarray(prefix_inputs["actions"])[None, ...]
        policy._rng, sample_rng = jax.random.split(policy._rng)
        observation = model_api.Observation.from_dict(inputs)
        sample_kwargs = dict(policy._sample_kwargs)
        num_steps = sample_kwargs.pop("num_steps", 10)
        if sample_kwargs:
            raise ValueError(
                "OpenPI RTC does not support extra sample kwargs: "
                f"{sorted(sample_kwargs)}"
            )
        started = time.monotonic()
        actions = self._sample_actions_rtc(
            sample_rng,
            observation,
            previous_model,
            jnp.asarray(min(inference_delay, previous_steps), dtype=jnp.int32),
            jnp.asarray(previous_steps, dtype=jnp.int32),
            num_steps=num_steps,
        )
        outputs = {
            "state": np.asarray(inputs["state"][0]),
            "actions": np.asarray(actions[0]),
        }
        outputs = policy._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": (time.monotonic() - started) * 1000.0,
            "rtc": True,
            "inference_delay": int(inference_delay),
        }
        return outputs

    def reset(self) -> None:
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()
