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

"""Single-owner control cursor and one background policy request.

The request retains its submission tick. Waiting for a new observation or for
an unfinished policy call never happens in tick(). Pass immutable snapshots.
"""

from collections import deque
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .maxhub import CAMERAS


@dataclass(frozen=True)
class ActionStep:
    chunk: int
    index: int
    action: np.ndarray


def _init_worker(config):
    from .policy import open_policy

    global _policy
    _policy = open_policy(config)


def _infer(*args):
    return _policy.infer(*args)


class ChunkScheduler:
    def __init__(self, config, *, rtc=True, delay_history=8):
        prefetch_step = config["prefetch_step"]
        initial_delay = config["initial_delay"]
        if (
            not 0 < prefetch_step < 50
            or not 0 <= initial_delay < 50
            or delay_history < 1
        ):
            raise ValueError("Invalid MaxHub scheduler settings")
        self.prefetch_step = prefetch_step
        self.initial_delay = initial_delay
        self.weight = config["guidance_weight"]
        self.rtc = rtc
        self.delays = deque(maxlen=delay_history)
        # PyO3's ApxInf handle is unsendable and may hold its interpreter's GIL.
        # Construct and use it on the same thread in a separate process.
        self.worker = ProcessPoolExecutor(
            1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(config,),
        )
        self.pending = None
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        if self.pending and self.pending.cancel():
            self.pending = None
        self.raw = self.actions = None
        self.index = self.tick_id = self.chunk = 0
        self.last_event = None
        self.delays.clear()

    def bootstrap(self, observation, noise):
        """Run before starting the control clock."""
        if self.pending and not self.pending.done():
            raise RuntimeError("Previous inference is still using this backend")
        self.reset()
        self.pending = None
        self.raw, self.actions, _ = self.worker.submit(
            _infer, observation, noise
        ).result()

    def tick(self, observation=None, noise=None):
        """Consume a command or return None (hold); caller owns the 30 Hz clock."""
        if self.actions is None:
            raise RuntimeError("Bootstrap before ticking")
        self.last_event = None
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            age = self.tick_id - self.submitted_tick
            if self.submitted_generation != self.generation:
                self.last_event = ("discarded", age)
            else:
                raw, actions, _ = future.result()
                if age >= min(len(raw), len(actions)):
                    self.last_event = ("discarded", age)
                else:
                    if raw.shape != (50, 32) or actions.shape != (50, 14):
                        raise ValueError("Expected a full 50-step policy result")
                    self.raw, self.actions = raw, actions
                    self.index = age
                    self.chunk += 1
                    self.delays.append(age)
                    self.last_event = ("accepted", age)
        if (
            self.pending is None
            and self.index >= self.prefetch_step
            and observation is not None
        ):
            if noise is None:
                raise ValueError("Provide noise with a prefetch observation")
            self.submitted_tick = self.tick_id
            self.submitted_generation = self.generation
            cursor = self.index
            remaining = 50 - cursor
            delay = max(self.initial_delay, max(self.delays, default=0))
            # The process feeder may serialize after this tick. Own its camera
            # buffers so the acquisition thread can immediately reuse its frame.
            snapshot = dict(
                state=np.array(observation["state"], copy=True),
                prompt=observation["prompt"],
                images={
                    k: np.array(observation["images"][k], copy=True) for k in CAMERAS
                },
            )
            self.pending = self.worker.submit(
                _infer,
                snapshot,
                np.array(noise, copy=True),
                self.raw if self.rtc and remaining else None,
                cursor,
                delay,
                self.weight,
                remaining,
            )
        step = None
        if self.index < 50:
            step = ActionStep(self.chunk, self.index, self.actions[self.index].copy())
            self.index += 1
        self.tick_id += 1
        return step

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
