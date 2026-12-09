# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone native and ApxInf inference. Both return model-space and decoded chunks."""

import hashlib
from threading import Lock
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from omegaconf import OmegaConf

from .guidance import Guidance, sample_vjp
from .expert import infer_from_kv, load_native
from .maxhub import pack_observation
from .timing import StageTimer


class MaxHubPolicy:
    def __init__(self, config):
        self.device = torch.device(config["device"])
        self.backend = config["backend"]
        self.steps = int(config["num_steps"])
        self.trace = config.get("trace_vjp", False)
        self.profile_stages = config.get("profile_stages", False)
        self.batch_views = config.get("batch_views", False)
        if self.batch_views and self.backend != "native":
            raise ValueError("batch_views applies to the native vision encoder")
        compile_suffix = config.get("compile_suffix", False)
        fast_native = config.get("fast_native_rtc", False)
        self._graph_lock = Lock() if fast_native else None
        if fast_native and (
            self.backend != "native" or self.device.type != "cuda" or not compile_suffix
        ):
            raise ValueError(
                "fast_native_rtc requires the native CUDA backend with compile_suffix"
            )
        if compile_suffix and self.backend not in {"native", "apxinf-kv"}:
            raise ValueError("compile_suffix needs a PyTorch action expert")
        if self.steps < 1:
            raise ValueError("num_steps must be positive")
        stats = Path(config["norm_stats"]).resolve(strict=True)
        stats_sha = hashlib.sha256(stats.read_bytes()).hexdigest()
        if stats.name != "norm_stats.json" or stats_sha != config["norm_stats_sha256"]:
            raise ValueError(
                "Expected the selected checkpoint's norm_stats.json digest"
            )
        self.identity = dict(
            backend=self.backend,
            checkpoint=config["checkpoint"],
            weights=config["source_weights_sha256"],
            normalization=stats_sha,
            transforms="pi05_maxhub_joint@583d2ed76b98",
            num_steps=self.steps,
        )
        model_cfg = OmegaConf.create(
            dict(
                model_path=config["checkpoint"],
                precision="fp32",
                num_action_chunks=50,
                action_dim=14,
                num_steps=self.steps,
                openpi=dict(
                    task="eval",
                    config_name="pi05_maxhub_joint",
                    action_env_dim=14,
                    model_action_dim=32,
                    action_horizon=50,
                    paligemma_variant="gemma_2b",
                    action_expert_variant="gemma_300m",
                    max_token_len=200,
                    embed_dtype="bf16",
                    discrete_state_input=True,
                    pytorch_numerics=True,
                    num_steps=self.steps,
                    torch_compile=False,
                ),
                openpi_data=dict(norm_stats_path=str(stats)),
            )
        )
        self.full_plain = config.get("apx_full_plain", False)
        if self.full_plain and self.backend != "apxinf-kv":
            raise ValueError("apx_full_plain requires apxinf-kv")
        self.calibration = config.get("calibration")
        if self.backend == "native":
            if config.get("precision", "bf16") != "bf16":
                raise ValueError("Native mode uses BF16")
            self.model = load_native(model_cfg, self.device, fast_native=fast_native)
            self.path = dict(
                backend="rlinf-pytorch",
                precision="bf16",
                execution="eager",
                fallback=None,
                calibration=None,
                autocast="disabled",
                parameter_dtypes=dict(
                    Counter(str(p.dtype) for p in self.model.parameters())
                ),
            )
        elif self.backend in ("apxinf", "apxinf-kv"):
            from rlinf.models.embodiment.openpi.apxinf_adapter import (
                OpenPIApxInfAdapter,
            )

            precision = config["precision"]
            if precision not in {"bf16", "int8", "fp8"}:
                raise ValueError("Expected ApxInf bf16, int8 or fp8")
            model_cfg.apxinf = dict(
                precision=precision,
                num_views=3,
                action_horizon=50,
                num_flow_steps=self.steps,
                noise_source="observation",
                calibration=self.calibration,
                tactics=config.get("tactics"),
                autotune=config.get("autotune", False),
            )
            self.model = OpenPIApxInfAdapter(model_cfg, str(self.device))
            if (self.model.model.action_dim, self.model.model.num_views) != (32, 3):
                raise ValueError("Expected a three-view 32D ApxInf checkpoint")
            variant = getattr(self.model.model, "model_variant", None)
            self.path = dict(
                backend="apxinf-l1",
                precision=variant or "unreported",
                requested_precision=precision,
                execution="engine-unreported",
                fallback="engine-unreported",
                calibration=self.calibration,
                autocast="none",
                parameter_dtypes={"engine_variant": variant},
            )
            if self.backend == "apxinf-kv":
                if not callable(getattr(self.model.model, "prefill_kv_rgb", None)):
                    raise RuntimeError(
                        "Build the pinned ApxInf prefix KV extension for apxinf-kv"
                    )
                model_cfg.model_path = config["native_checkpoint"]
                self.expert = load_native(model_cfg, self.device, expert_only=True)
                self.path.update(
                    backend="apxinf-prefill+torch-expert",
                    execution="eager",
                    precision=f"{variant}-prefill/bf16-expert",
                    fallback=None,
                )
                self.path["parameter_dtypes"]["expert"] = dict(
                    Counter(str(p.dtype) for p in self.expert.parameters())
                )
        else:
            raise ValueError("backend must be native, apxinf or apxinf-kv")
        if config.get("cache_step_modulation", False):
            if not fast_native and not self.full_plain:
                raise ValueError("cache_step_modulation requires fast_native_rtc")
            from .expert import prepare_step_modulation

            prepare_step_modulation(
                self.expert if self.full_plain else self.model, self.steps
            )
            self.path["cached_modulation_steps"] = self.steps
        if fast_native:
            from .euler_graph import EulerGraph
            from .vision import CapturedVision

            self.model.rtc_plain_euler = EulerGraph()
            self.model.img.forward = CapturedVision(self.model.img.forward)
            self.model.rtc_token_bucket = 864
            self.path.update(
                precision="fp8-language-ffn/bf16-expert",
                language_ffn="per-row-scaled-mm-e4m3fn",
                vision_execution="cuda-graph",
                prefix_token_bucket=self.model.rtc_token_bucket,
            )
            self.model.rtc_prefix_kv = torch.compile(
                self.model.prefix_kv_only,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
            self.path["language_prefill"] = "inductor-kv-only"
        if compile_suffix:
            expert = self.model if self.backend == "native" else self.expert
            # Only compile the differentiable expert. Guidance, target and all
            # sampler updates still run for this request. Compact APX KV varies
            # with the number of active tokens.
            expert.run_suffix = torch.compile(
                expert.run_suffix,
                backend="inductor",
                fullgraph=True,
                dynamic=self.backend == "apxinf-kv",
                options={"triton.cudagraphs": False},
            )
            self.path.update(execution="eager+inductor-suffix", suffix_cuda_graph=False)
        if self.batch_views:
            self.path["vision_batch_size"] = 3

    def infer(
        self,
        observation,
        noise,
        previous=None,
        consumed=0,
        delay=0,
        weight=10.0,
        decay_end=0,
        steps=None,
    ):
        args = (observation, noise, previous, consumed, delay, weight, decay_end, steps)
        if self._graph_lock is None:
            return self._infer(*args)
        # CUDA graphs write to static buffers until host copies at return.
        with self._graph_lock:
            return self._infer(*args)

    def _infer(
        self, observation, noise, previous, consumed, delay, weight, decay_end, steps
    ):
        timer = StageTimer(self.device) if self.profile_stages else None
        steps = self.steps if steps is None else int(steps)
        if steps < 1:
            raise ValueError("steps must be positive")
        env = pack_observation(observation)
        noise = np.ascontiguousarray(noise, dtype=np.float32)
        if noise.shape != (50, 32) or not np.isfinite(noise).all():
            raise ValueError("Expected finite model-space noise[50,32]")
        g = (
            None
            if previous is None
            else Guidance.from_previous(previous, consumed, delay, weight, decay_end)
        )
        trace = [] if self.trace and g is not None and g.weight else None
        runtime = dict(self.path)
        if timer:
            timer.mark("pack_and_guidance")
        full_chunk = (
            self.full_plain and (g is None or not g.weight) and steps == self.steps
        )
        if self.backend == "apxinf" or full_chunk:
            if full_chunk:
                runtime.update(
                    backend="apxinf-l1", precision=self.model.model.model_variant
                )
            if steps != self.steps:
                raise ValueError("ApxInf flow step count is bound at load")
            if g is not None and g.weight:
                raise NotImplementedError(
                    "Installed ApxInf L1 exposes full-chunk infer_rgb; "
                    "its action-expert VJP is not exported"
                )
            decoded, info = self.model.predict_action_batch(
                dict(env, noise=noise[None]), return_model_actions=True, timer=timer
            )
            raw = info["model_actions"]
            runtime["apx_model_ms"] = info["apxinf_timing"][0]["model_ms"]
            last_plan = getattr(self.model.model, "last_execution", None)
            if callable(last_plan):
                runtime["execution"], runtime["fallback"] = last_plan()
        elif self.backend == "apxinf-kv":
            inputs = self.model.processor.preprocess_batch(
                env, num_views=3, image_size=224
            )
            (row,) = inputs
            if timer:
                timer.mark("input_transforms")
            kv = self.model.model.prefill_kv_rgb(row["rgb_u8"], row["token_ids"], noise)
            if timer:
                timer.mark("apx_prefill_and_kv_to_host")
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.autocast(self.device.type, enabled=False),
            ):
                raw = infer_from_kv(
                    self.expert,
                    kv,
                    torch.from_numpy(noise).to(self.device)[None],
                    g,
                    steps,
                    trace,
                    timer,
                )
            raw = raw.detach().float().cpu()
            decoded = self.model.processor.postprocess_batch(raw.numpy(), inputs)
        else:
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.autocast(self.device.type, enabled=False),
            ):
                obs = self.model.env_obs_to_observation(env)
                initial = torch.from_numpy(noise).to(self.device)[None]
                if timer:
                    timer.mark("input_transforms_to_device")
                # Same FP32 Euler time recurrence for both modes, with a known
                # integer trip count instead of a CUDA scalar test per step.
                raw = sample_vjp(
                    self.model,
                    obs,
                    initial,
                    g,
                    steps,
                    trace,
                    timer,
                    batch_views=self.batch_views,
                )
                decoded = self.model.decode_actions(raw, obs.state)
        path = dict(
            runtime,
            raw_dtype=str(raw.dtype),
            decoded_dtype=str(decoded.dtype),
            guidance="vjp" if g and g.weight else "off",
            vjp_steps=steps if g and g.weight else 0,
        )
        if hasattr(self.model, "rtc_plain_euler"):
            path["execution"] = (
                "inductor-prefill+inductor-suffix"
                if g and g.weight
                else "inductor-prefill+cuda-graph-suffix"
            )
            path["plain_euler_graph_replays"] = 0 if g and g.weight else steps
            path["suffix_cuda_graph"] = not bool(g and g.weight)
        if trace:
            path["time_scale_vjp_norm"] = torch.stack(trace).cpu().tolist()
        raw = raw[0].detach().float().cpu().numpy()
        decoded = decoded[0].detach().float().cpu().numpy()
        if (
            raw.shape != (50, 32)
            or decoded.shape != (50, 14)
            or not np.isfinite(raw).all()
            or not np.isfinite(decoded).all()
        ):
            raise FloatingPointError("Invalid MaxHub inference output")
        if timer:
            timer.mark("decode_host_and_validate")
            path["stage_ms"] = timer.ms
        return raw, decoded, path

    def close(self):
        if self.backend.startswith("apxinf"):
            self.model.close()


def open_policy(config):
    return MaxHubPolicy(config)
