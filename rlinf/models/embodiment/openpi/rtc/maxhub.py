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

"""Map one RGB camera snapshot and native follower feedback to the trained ABI."""

import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def pack_observation(obs):
    state = np.asarray(obs["state"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected finite left-then-right follower qpos[14]")
    views = [np.asarray(obs["images"][key]) for key in CAMERAS]
    if any(v.dtype != np.uint8 or v.ndim != 3 or v.shape[-1] != 3 for v in views):
        raise ValueError(
            "Expected uint8 HWC RGB high, left-wrist and right-wrist views"
        )
    if not isinstance(obs["prompt"], str) or not obs["prompt"].strip():
        raise ValueError("Expected a nonempty task prompt")
    return dict(
        main_images=views[0][None],
        extra_view_images=np.stack(views[1:])[None],
        states=state[None],
        task_descriptions=[obs["prompt"]],
    )
