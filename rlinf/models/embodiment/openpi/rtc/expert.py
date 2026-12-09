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

"""Load formal mixed-precision weights and consume compact ApxInf prefix K/V."""

import torch

from rlinf.models.embodiment.openpi import get_model

from .guidance import sample_suffix


def _to_fp8(x):
    scale = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 448
    return (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


class FP8FeedForward(torch.nn.Module):
    """Inference-only language MLP, with per-call activation scales."""

    def __init__(self, ffn):
        super().__init__()
        up, up_scale = _to_fp8(
            ffn.w_gating.detach().transpose(-1, -2).flatten(0, 1).contiguous()
        )
        down, down_scale = _to_fp8(ffn.w_linear.detach().T.contiguous())
        self.register_buffer("unit", torch.ones((), dtype=torch.float32))
        for name, value in (
            ("up", up),
            ("up_scale", up_scale),
            ("down", down),
            ("down_scale", down_scale),
        ):
            self.register_buffer(name, value)

    def forward(self, x):
        b, t, width = x.shape
        x8, scale = _to_fp8(x.reshape(-1, width))
        fused = torch._scaled_mm(
            x8, self.up.T, scale_a=self.unit, scale_b=self.unit, out_dtype=torch.float32
        )
        fused = (fused * scale * self.up_scale.T).to(torch.bfloat16)
        gate, value = fused.chunk(2, dim=-1)
        hidden, scale = _to_fp8(
            torch.nn.functional.gelu(gate, approximate="tanh") * value
        )
        out = torch._scaled_mm(
            hidden,
            self.down.T,
            scale_a=self.unit,
            scale_b=self.unit,
            out_dtype=torch.float32,
        )
        out = (out * scale * self.down_scale.T).to(torch.bfloat16)
        return out.reshape(b, t, width)


def load_native(model_cfg, device, *, expert_only=False, fast_native=False):
    model = get_model(model_cfg).eval().requires_grad_(False)
    if expert_only:
        # Load from the same source checkpoint on CPU. Only expert 1 and the
        # action/time projections move to the device; slot 0 stays uncalled.
        del model.img, model.llm.embedder
        model.llm.final_norms[0] = None
        for block in model.llm.layers:
            for group in (
                block.attn.q_proj,
                block.attn.k_proj,
                block.attn.v_proj,
                block.attn.o_proj,
                block.mlps,
                block.pre_attention_norms,
                block.pre_ffw_norms,
            ):
                group[0] = None
    for name, param in model.named_parameters():
        if name.startswith(("img.", "llm.")) and not (
            name.startswith(("img.stem.", "img.pos_embedding"))
            or any(
                k in name
                for k in ("pre_attention_norms", "pre_ffw_norms", "final_norms")
            )
        ):
            param.data = param.data.to(torch.bfloat16)
    if fast_native:
        for block in model.llm.layers:
            block.mlps[0] = FP8FeedForward(block.mlps[0])
            # Keep the BF16 expert weights transposed-contiguous for F.linear.
            expert_ffn = block.mlps[1]
            for weight in (expert_ffn.w_gating, expert_ffn.w_linear):
                weight.data = (
                    weight.data.transpose(-1, -2).contiguous().transpose(-1, -2)
                )
    return model.to(device)


@torch.no_grad()
def prepare_step_modulation(model, steps):
    """Precompute Pi0.5 expert scale/shift/gate for the configured Euler grid."""
    norms = [
        norm
        for block in model.llm.layers
        for norm in (block.pre_attention_norms[1], block.pre_ffw_norms[1])
    ]
    norms.append(model.llm.final_norms[1])
    for index, norm in enumerate(norms):
        norm.rtc_modulation_index = index
    noise = model.action_in_proj.weight.new_zeros(
        (1, model.action_horizon, model.action_dim)
    )
    time = noise.new_ones(1)
    dt = noise.new_tensor(-1.0 / steps)
    table = []
    for _ in range(steps):
        _, _, _, cond = model.embed_suffix(None, noise, time)
        table.append(
            torch.stack(
                [
                    norm.ada_modulation(cond.to(norm.ada_modulation.weight.dtype))
                    for norm in norms
                ]
            )
        )
        time = time + dt
    model.register_buffer("rtc_step_modulation", torch.stack(table), persistent=False)


def infer_from_kv(expert, kv, noise, guidance, steps, trace, timer=None):
    """ApxInf supplies active tokens only; reserved suffix KV slots are excluded."""
    if (
        kv.ndim != 4
        or kv.shape[:2] != (len(expert.llm.layers), 2)
        or kv.shape[-1] != 256
    ):
        raise ValueError("Expected layer x K/V x valid tokens x 256 from ApxInf")
    data = torch.as_tensor(kv, device=noise.device, dtype=torch.bfloat16)
    cache = tuple(
        (layer[0][None, :, None, :], layer[1][None, :, None, :]) for layer in data
    )
    mask = torch.ones((1, kv.shape[2]), device=noise.device, dtype=torch.bool)
    if timer:
        timer.mark("kv_host_to_expert")
    # For pi0.5 the discretized state is already encoded in prompt token IDs.
    return sample_suffix(
        expert, None, noise, guidance, steps, mask, cache, trace, timer
    )
