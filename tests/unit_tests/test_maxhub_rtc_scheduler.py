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

"""Marker chunks prove the consumed row and skip offset at asynchronous handoff."""

from concurrent.futures import Future
from unittest.mock import patch

import numpy as np
import pytest

from rlinf.models.embodiment.openpi.rtc.guidance import Guidance
from rlinf.models.embodiment.openpi.rtc.maxhub import CAMERAS
from rlinf.models.embodiment.openpi.rtc.scheduler import ChunkScheduler


def chunk(index, length=50):
    actions = np.zeros((length, 14), np.float32)
    actions[:, 0] = index * 100 + np.arange(length)
    return np.zeros((length, 32), np.float32), actions, {}


@pytest.mark.parametrize(
    "arrival,length", [(32, 50), (34, 50), (37, 50), (50, 50), (37, 2), (81, 50)]
)
def test_consume_by_tick(arrival, length):
    with patch(
        "rlinf.models.embodiment.openpi.rtc.scheduler.ProcessPoolExecutor"
    ) as pool:
        first, pending = Future(), Future()
        first.set_result(chunk(0))
        worker = pool.return_value
        worker.submit.side_effect = [first, pending]
        scheduler = ChunkScheduler(
            dict(prefetch_step=30, initial_delay=4, guidance_weight=10)
        )
        obs = dict(
            state=np.zeros(14),
            prompt="sort parcels",
            images={k: np.zeros((2, 2, 3), np.uint8) for k in CAMERAS},
        )
        noise = np.zeros((50, 32), np.float32)
        scheduler.bootstrap(obs, noise)
        for tick in range(arrival + 1):
            if tick == arrival:
                pending.set_result(chunk(1, length))
            step = scheduler.tick(obs if tick == 30 else None, noise)
            if tick < arrival or length <= arrival - 30:
                assert (step is None) if tick >= 50 else (step.action[0] == tick)
            else:
                assert step.action[0] == 100 + tick - 30
        submitted = worker.submit.call_args.args
        assert submitted[4:] == (30, 4, 10, 20)
        assert scheduler.last_event == (
            "discarded" if arrival - 30 >= length else "accepted",
            arrival - 30,
        )
        scheduler.close()


def test_late_handoff_guides_only_remaining_rows():
    first, late, following = Future(), Future(), Future()
    first.set_result(chunk(0))
    obs = dict(
        state=np.zeros(14),
        prompt="sort parcels",
        images={k: np.zeros((2, 2, 3), np.uint8) for k in CAMERAS},
    )
    noise = np.zeros((50, 32), np.float32)
    with patch(
        "rlinf.models.embodiment.openpi.rtc.scheduler.ProcessPoolExecutor"
    ) as pool:
        worker = pool.return_value
        worker.submit.side_effect = [first, late, following]
        scheduler = ChunkScheduler(
            dict(prefetch_step=30, initial_delay=3, guidance_weight=10)
        )
        scheduler.bootstrap(obs, noise)
        for _ in range(61):
            scheduler.tick(obs, noise)
        raw, actions, meta = chunk(1)
        raw[:, 0] = np.arange(50)
        late.set_result((raw, actions, meta))
        step = scheduler.tick(obs, noise)
        assert (step.chunk, step.index, step.action[0]) == (1, 31, 131)
        assert scheduler.submitted_tick == 61
        previous, consumed, delay, weight, end = worker.submit.call_args.args[3:]
        guidance = Guidance.from_previous(previous, consumed, delay, weight, end)
        np.testing.assert_array_equal(guidance.target[:19], raw[31:])
        weights = guidance.weights("cpu").flatten().numpy()
        np.testing.assert_array_equal(weights[:19], 1)
        np.testing.assert_array_equal(weights[19:], 0)
        assert (consumed, delay, end) == (31, 31, 19)
        scheduler.close()


def test_explicit_decay_endpoint_is_bounded_by_overlap():
    raw, _, _ = chunk(0)
    guidance = Guidance.from_previous(
        raw, consumed=31, delay=3, weight=10, decay_end=31
    )
    weights = guidance.weights("cpu").flatten().numpy()
    np.testing.assert_array_equal(weights[:3], 1)
    np.testing.assert_allclose(
        weights[3:19], np.exp(-3 * np.arange(16) / 16), rtol=1e-6
    )
    np.testing.assert_array_equal(weights[19:], 0)
