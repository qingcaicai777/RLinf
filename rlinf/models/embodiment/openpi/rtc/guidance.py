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

"""MaxHub prefix weights and clean-action VJP, in normalized model coordinates."""

from dataclasses import dataclass
import math

import numpy as np
import torch

from rlinf.models.embodiment.openpi.modules.model import preprocess_observation


@dataclass(frozen=True)
class Guidance:
    target: np.ndarray
    prefix_len: int
    weight: float
    decay_end: int

    @classmethod
    def from_previous(cls, previous, consumed, delay, weight, decay_end):
        previous = np.asarray(previous, dtype=np.float32)
        if previous.shape != (50, 32) or not np.isfinite(previous).all():
            raise ValueError("Expected a finite normalized 50x32 previous chunk")
        if not 0 <= consumed <= 50 or delay < 0 or not 0 <= decay_end <= 50:
            raise ValueError("Invalid cursor, delay or decay endpoint")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Guidance weight must be finite and nonnegative")
        overlap = 50 - consumed
        if overlap == 0:
            return None
        target = np.zeros_like(previous)
        target[:overlap] = previous[consumed:]
        prefix = min(delay, overlap)
        end = min(overlap, max(prefix, decay_end))
        return cls(target, prefix, weight, end)

    def weights(self, device):
        idx = torch.arange(len(self.target), device=device)
        frac = (idx - self.prefix_len) / max(1, self.decay_end - self.prefix_len)
        soft = torch.exp(-3 * frac.clamp(0, 1))
        return torch.where(
            idx < self.prefix_len, 1.0, torch.where(idx < self.decay_end, soft, 0.0)
        )[None, :, None]


@torch.no_grad()
def sample_vjp(
    model,
    observation,
    noise,
    guidance,
    steps,
    trace=None,
    timer=None,
    *,
    batch_views=False,
):
    observation = preprocess_observation(observation, train=False)
    prefix_args = {"batch_views": batch_views}
    if hasattr(model, "rtc_prefix_kv"):
        prefix_args.update(
            kv_forward=model.rtc_prefix_kv, token_bucket=model.rtc_token_bucket
        )
    _, mask, cache = model.build_prefix_cache(observation, **prefix_args)
    if timer:
        timer.mark("native_prefill")
    graph = getattr(model, "rtc_plain_euler", None)
    if graph is not None and (guidance is None or not guidance.weight):
        return graph(model, noise, mask, cache, steps, timer)
    return sample_suffix(
        model, observation, noise, guidance, steps, mask, cache, trace, timer
    )


@torch.no_grad()
def sample_suffix(
    model, observation, noise, guidance, steps, mask, cache, trace=None, timer=None
):
    x = noise
    dt = x.new_tensor(-1.0 / steps)
    time = x.new_tensor(1.0)
    guided = guidance is not None and guidance.weight > 0
    if guided:
        target = torch.from_numpy(guidance.target).to(x.device)[None]
        weights = guidance.weights(x.device)
    # Match the JAX lean sampler: differentiate only with respect to the current
    # noisy actions. Prefix features, weights and the residual are constants.
    if timer:
        timer.mark("suffix_setup")
    table = getattr(model, "rtc_step_modulation", None)
    for step in range(steps):
        with torch.set_grad_enabled(guided):
            x = x.detach().requires_grad_(guided)
            if table is not None and len(table) == steps:
                hidden = model.run_suffix(
                    observation, x, time.expand(x.shape[0]), cache, mask, table[step]
                )
            else:
                hidden = model.run_suffix(
                    observation, x, time.expand(x.shape[0]), cache, mask
                )
            velocity = model.velocity_from_suffix(hidden)
            if timer:
                timer.mark(f"step_{step}_forward")
            if guided:
                clean = x - time * velocity
                residual = ((target - clean) * weights).detach()
                (correction,) = torch.autograd.grad(clean, x, grad_outputs=residual)
                if timer:
                    timer.mark(f"step_{step}_vjp")
        if guided:
            clean_time = (1 - time).clamp_min(1e-6)
            noise_time = time.clamp_min(1e-6)
            scale = (clean_time / noise_time + noise_time / clean_time).clamp_max(
                guidance.weight
            )
            if trace is not None:
                trace.append(
                    torch.stack([time, scale, correction.float().norm()]).detach()
                )
            velocity = velocity - scale * correction
        x = x + dt * velocity
        time = time + dt
        if timer:
            timer.mark(f"step_{step}_update")
    return x
