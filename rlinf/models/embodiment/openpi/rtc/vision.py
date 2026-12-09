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

"""Single-image CUDA graph for the frozen MaxHub vision encoder."""

import torch


class CapturedVision:
    def __init__(self, forward):
        self.forward = forward
        self.graph = None

    @torch.no_grad()
    def __call__(self, image):
        if (
            self.graph is None
            or image.shape != self.image.shape
            or image.dtype != self.image.dtype
        ):
            self.image = image.clone()
            stream = torch.cuda.Stream(device=image.device)
            current = torch.cuda.current_stream(image.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward(self.image)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.device(image.device),
                torch.cuda.graph(graph, stream=stream),
            ):
                self.tokens, _ = self.forward(self.image)
            self.graph = graph
        self.image.copy_(image)
        self.graph.replay()
        # Later views reuse the same static output allocation.
        return self.tokens.clone(), None
