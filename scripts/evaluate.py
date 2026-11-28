#!/usr/bin/env python3
"""Evaluate a chunked-action WebSocket policy on LIBERO and record every trial."""
import argparse
import json
import os
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import msgpack
import numpy as np
from PIL import Image
from websockets.sync.client import connect

STEP_LIMIT = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
              "libero_10": 520, "libero_90": 400}
REPLAN = 5


def encode_array(array):
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise TypeError("Expected a numeric NumPy observation")
    return {b"__ndarray__": True, b"shape": array.shape,
            b"dtype": array.dtype.str, b"data": array.tobytes()}


def receive(ws):
    payload = ws.recv(timeout=180)
    if isinstance(payload, str):
        raise RuntimeError(f"Policy server reported: {payload}")
    return msgpack.unpackb(payload)


def request_actions(ws, obs, image, prompt):
    from robosuite.utils.transform_utils import quat2axisangle

    state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"]))
    sample = {"observation/image": image, "observation/wrist_image": camera(obs["robot0_eye_in_hand_image"]),
              "observation/state": state, "prompt": prompt}
    ws.send(msgpack.packb(sample, default=encode_array))
    record = receive(ws)["actions"]
    shape = tuple(record[b"shape"])
    dtype = np.dtype(record[b"dtype"])
    if not record[b"__ndarray__"] or dtype.kind not in "fiu" or len(shape) != 2 or shape[0] < REPLAN or shape[1] != 7:
        raise ValueError(f"Expected at least five 7-component numeric actions, received {shape}, {dtype}")
    actions = np.frombuffer(record[b"data"], dtype=dtype).reshape(shape)[:REPLAN]
    if not np.isfinite(actions).all():
        raise ValueError("Policy returned a non-finite action")
    return actions


def camera(frame):
    return np.asarray(Image.fromarray(frame[::-1, ::-1]).resize((224, 224), Image.Resampling.BILINEAR))


def rollout(env, state, prompt, ws, limit, video):
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.] * 6 + [-1.])
    plan = deque()
    with imageio.get_writer(str(video), fps=10, codec="libx264") as writer:
        for step in range(1, limit + 1):
            image = camera(obs["agentview_image"])
            writer.append_data(image)
            if not plan:
                plan.extend(request_actions(ws, obs, image, prompt))
            obs, _, done, _ = env.step(plan.popleft().tolist())
            if done:
                return True, step
    return False, limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--suite", choices=STEP_LIMIT, default="libero_spatial")
    parser.add_argument("--task-index", type=int, help="Default: all tasks in the suite")
    parser.add_argument("--trials", type=int, default=5, help="Initial states per task")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", required=True, type=Path, help="New or empty results directory")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    tasks = range(suite.n_tasks) if args.task_index is None else [args.task_index]
    if args.trials < 1 or any(i not in range(suite.n_tasks) for i in tasks):
        parser.error("Check --trials and --task-index for the selected suite")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory to preserve prior results")
    count = successes = 0
    with connect(f"ws://{args.host}:{args.port}", compression=None) as ws, (args.output / "episodes.jsonl").open("x") as log:
        receive(ws)  # Server sends metadata immediately after the handshake.
        for index in tasks:
            task = suite.get_task(index)
            states = suite.get_task_init_states(index)
            if args.trials > len(states):
                parser.error(f"Task {index} has only {len(states)} initial states")
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
            try:
                env.seed(args.seed)
                for trial in range(args.trials):
                    stem = f"{args.suite}_task{index:02d}_trial{trial:03d}"
                    video = args.output / f"{stem}_partial.mp4"
                    success, steps = rollout(env, states[trial], str(task.language), ws, STEP_LIMIT[args.suite], video)
                    result = "success" if success else "failure"
                    final_video = video.with_name(f"{stem}_{result}.mp4")
                    video.rename(final_video)
                    count += 1
                    successes += int(success)
                    row = dict(suite=args.suite, task=index, prompt=task.language, trial=trial, steps=steps,
                               success=success, seed=args.seed, video=final_video.name)
                    print(json.dumps(row), file=log, flush=True)
                    print(f"{stem}: {result} after {steps} steps", flush=True)
            finally:
                env.close()
    print(f"Success rate: {successes}/{count} ({successes/count:.1%})")


if __name__ == "__main__":
    main()
