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

"""Replay 240 recorded MaxHub observations through the 30 Hz RTC scheduler.

Run from the repository root with the RLinf OpenPI dependencies, OpenCV and h5py.
The checkpoint directory contains model.safetensors, norm_stats.json,
fixed-replay.npz (prompt and noise) and cache/ (the offline tokenizer).
Set PYTHONPATH to include the repository and OPENPI_DATA_HOME to its tokenizer
cache. Use the step-5000 weights matching source_weights_sha256 in the preset.

    python examples/embodiment/replay_maxhub_rtc.py --checkpoint CKPT --video QPOS_H5 --output NEW_DIR

The output contains worker requests (model-space and decoded action chunks)
and start-0.json (the chunk, row and action delivered on each control tick).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic_ns, sleep
from unittest.mock import patch

import cv2
import h5py
import numpy as np

from rlinf.models.embodiment.openpi.rtc import scheduler


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def fingerprint(obs):
    return [
        digest(obs["state"]),
        *(digest(obs["images"][k]) for k in scheduler.CAMERAS),
    ]


def read_observations(video, prompt):
    with h5py.File(video) as recording:
        return [
            dict(
                state=recording["raw_joints"][i].astype(np.float32),
                prompt=prompt,
                images={
                    k: cv2.cvtColor(
                        cv2.imdecode(recording["jpeg/" + k][i], cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB,
                    )
                    for k in scheduler.CAMERAS
                },
            )
            for i in range(240)
        ]


# The spawned worker imports this module with the original inference function.
# Recording runs on that worker so the control clock never waits for a file write.
infer = scheduler._infer
request_index = 0


def record_request(*args):
    global request_index
    start = monotonic_ns()
    raw, actions, meta = infer(*args)
    end = monotonic_ns()
    dest = Path(os.environ["MAXHUB_REPLAY_OUTPUT"])
    np.savez(dest / f"request-{request_index}.npz", raw=raw, actions=actions)
    record = dict(
        serial=request_index,
        input=fingerprint(args[0]),
        previous=digest(args[2]) if len(args) > 2 else None,
        control_args=args[3:],
        vjp_steps=meta["vjp_steps"],
        start=start,
        end=end,
    )
    with (dest / "worker.jsonl").open("a") as log:
        log.write(json.dumps(record) + "\n")
    request_index += 1
    return raw, actions, meta


def replay(cfg, obs, noise, output):
    with (
        patch.dict(os.environ, MAXHUB_REPLAY_OUTPUT=str(output)),
        patch.object(scheduler, "_infer", record_request),
    ):
        engine = scheduler.ChunkScheduler(cfg)
        try:
            engine.bootstrap(obs[0], noise)
            # Warm the VJP outside the clock without installing the result.
            cursor = cfg["prefetch_step"]
            engine.worker.submit(
                warm,
                obs[cursor],
                noise,
                engine.raw,
                cursor,
                cfg["initial_delay"],
                cfg["guidance_weight"],
                50 - cursor,
            ).result()
            rows = []
            origin = monotonic_ns()
            for i, frame in enumerate(obs):
                deadline = origin + round(i * 1e9 / 30)
                sleep(max(0, deadline - monotonic_ns()) / 1e9)
                start = monotonic_ns()
                step = engine.tick(frame, noise)
                rows.append(
                    dict(
                        tick=i,
                        obs=i,
                        start=start,
                        end=monotonic_ns(),
                        submit=getattr(engine, "submitted_tick", None) == i,
                        event=engine.last_event,
                        chunk=step.chunk if step else None,
                        index=step.index if step else None,
                        sent=step.action.tolist() if step else None,
                    )
                )
            (output / "start-0.json").write_text(json.dumps(rows))
        finally:
            engine.close()


def warm(*args):
    return infer(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--video",
        required=True,
        type=Path,
        help="HDF5 with raw_joints and jpeg/<camera>",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for request and tick logs",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "config/maxhub/rtc_step5000.json",
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for key in ("checkpoint", "native_checkpoint", "norm_stats"):
        cfg[key] = str((args.checkpoint / cfg[key]).resolve(strict=True))
    with np.load(args.checkpoint / "fixed-replay.npz", allow_pickle=False) as fixture:
        noise = fixture["noise"].reshape(50, 32)
        obs = read_observations(args.video, str(fixture["prompt"]))
    args.output.mkdir()
    (args.output / "observations.json").write_text(
        json.dumps([fingerprint(frame) for frame in obs])
    )
    replay(cfg, obs, noise, args.output.resolve())


if __name__ == "__main__":
    main()
