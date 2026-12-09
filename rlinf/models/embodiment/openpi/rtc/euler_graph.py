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

"""Replay one unguided Pi0.5 Euler step with the current request's GPU prefix."""

import torch


class EulerGraph:
    def __init__(self):
        self.signature = None

    def __call__(self, model, noise, mask, cache, steps, timer):
        # MaxHub Pi0.5 encodes the robot state in the prefix, and the expert
        # consumes only the K/V, mask, current noisy actions and time.
        table = getattr(model, "rtc_step_modulation", None)
        cached = table is not None and len(table) == steps
        signature = (
            cached,
            noise.shape,
            noise.device,
            noise.dtype,
            mask.shape,
            tuple((k.shape, v.shape, k.dtype, v.dtype) for k, v in cache),
        )
        if self.signature != signature:
            self._capture(
                model, noise, mask, cache, steps, table[0] if cached else None
            )
            self.signature = signature
        for static, current in zip(self.cache, cache, strict=True):
            static[0].copy_(current[0])
            static[1].copy_(current[1])
        self.mask.copy_(mask)
        self.x.copy_(noise)
        self.time.fill_(1.0)
        self.dt.fill_(-1.0 / steps)
        if timer:
            timer.mark("suffix_setup")
        for index in range(steps):
            if cached:
                self.modulation.copy_(table[index])
            self.graph.replay()
            if timer:
                timer.mark(f"step_{index}_forward")
            self.x.add_(self.dt * self.velocity)
            self.time.add_(self.dt)
            if timer:
                timer.mark(f"step_{index}_update")
        return self.x.clone()

    def _capture(self, model, noise, mask, cache, steps, modulation):
        self.modulation = None if modulation is None else modulation.clone()
        self.graph = None
        self.cache = tuple((k.clone(), v.clone()) for k, v in cache)
        self.mask = mask.clone()
        self.x = noise.clone()
        self.time = noise.new_full((), 1.0)
        self.dt = noise.new_full((), -1.0 / steps)

        def advance():
            hidden = model.run_suffix(
                None,
                self.x,
                self.time.expand(self.x.shape[0]),
                self.cache,
                self.mask,
                self.modulation,
            )
            self.velocity = model.velocity_from_suffix(hidden)

        stream = torch.cuda.Stream(device=noise.device)
        current = torch.cuda.current_stream(noise.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            advance()
            advance()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(noise.device), torch.cuda.graph(graph, stream=stream):
            advance()
        self.graph = graph
