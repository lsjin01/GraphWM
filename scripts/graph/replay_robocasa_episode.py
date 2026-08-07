#!/usr/bin/env python3
"""Replay one RoboCasa LeRobot episode and cache simulator GT, optionally video."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--camera", action="append", default=[])
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--video-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--backend", choices=("none", "egl", "osmesa"), default="none")
    parser.add_argument("--robocasa-root", type=Path, required=True)
    return parser.parse_args()


def configure_imports(args: argparse.Namespace) -> None:
    source_root = args.robocasa_root.resolve()
    sys.path[:0] = [str(source_root), str(source_root.parent / "robosuite")]
    os.environ["MUJOCO_GL"] = "disable" if args.backend == "none" else args.backend


def vec(value) -> list[float]:
    return np.asarray(value, dtype=float).round(7).tolist()


def snapshot(env, frame: int) -> dict:
    objects = {}
    for name, obj in env.objects.items():
        body_id = env.sim.model.body_name2id(obj.root_body)
        objects[name] = {
            "category": getattr(obj, "category", None),
            "position": vec(env.sim.data.body_xpos[body_id]),
            "quaternion_wxyz": vec(env.sim.data.body_xquat[body_id]),
        }

    fixtures = {}
    for ref_name, fixture in env.fixture_refs.items():
        body_id = env.sim.model.body_name2id(fixture.root_body)
        fixtures[ref_name] = {
            "class": type(fixture).__name__,
            "instance": fixture.name,
            "position": vec(env.sim.data.body_xpos[body_id]),
        }

    contacts = []
    for index in range(env.sim.data.ncon):
        contact = env.sim.data.contact[index]
        geom1 = env.sim.model.geom_id2name(contact.geom1)
        geom2 = env.sim.model.geom_id2name(contact.geom2)
        contacts.append([geom1, geom2])

    predicates = {"success": bool(env._check_success())}
    if hasattr(env, "coffee_machine") and "obj" in env.objects:
        machine = env.coffee_machine
        predicates.update(
            {
                "mug_under_dispenser": bool(
                    machine.check_receptacle_placement_for_pouring(env, "obj")
                ),
                "machine_on": bool(machine._turned_on),
                "gripper_button_far": bool(machine.gripper_button_far(env)),
            }
        )
    if hasattr(env, "stove") and "obj" in env.objects:
        from robocasa.utils import object_utils as OU

        stove = env.stove
        kettle = env.objects["obj"]
        kettle_body = env.sim.model.body_name2id(kettle.root_body)
        kettle_xy = np.asarray(env.sim.data.body_xpos[kettle_body])[:2]
        knobs_state = stove.get_knobs_state(env=env)
        on_stove = bool(OU.check_obj_fixture_contact(env, "obj", stove))
        burner_location = None
        burner_distance = None
        if on_stove:
            for location, site in stove.burner_sites.items():
                if site is None:
                    continue
                site_xy = np.asarray(env.sim.data.get_site_xpos(site.get("name")))[:2]
                distance = float(np.linalg.norm(site_xy - kettle_xy))
                if burner_distance is None or distance < burner_distance:
                    burner_location = location
                    burner_distance = distance
        on_burner = bool(burner_distance is not None and burner_distance < 0.15)
        burner_on = bool(
            on_burner
            and burner_location in knobs_state
            and stove.is_burner_on(env=env, burner_loc=burner_location)
        )
        active_burners = [
            location
            for location in knobs_state
            if stove.is_burner_on(env=env, burner_loc=location)
        ]
        counter_contact = bool(
            hasattr(env, "counter")
            and OU.check_obj_fixture_contact(env, "obj", env.counter)
        )
        distractor_on_stove = bool(
            "stove_distr" in env.objects
            and OU.check_obj_fixture_contact(env, "stove_distr", stove)
        )
        predicates.update(
            {
                "kettle_on_counter": counter_contact,
                "kettle_on_stove": on_stove,
                "kettle_on_burner": on_burner,
                "kettle_burner_location": burner_location,
                "kettle_burner_distance": burner_distance,
                "kettle_burner_on": burner_on,
                "active_burners": active_burners,
                "gripper_kettle_far": bool(OU.gripper_obj_far(env)),
                "distractor_on_stove": distractor_on_stove,
            }
        )

    return {
        "frame": frame,
        "objects": objects,
        "fixtures": fixtures,
        "contacts": contacts,
        "predicates": predicates,
    }


def main() -> None:
    args = parse_args()
    configure_imports(args)

    import imageio.v2 as imageio
    import robocasa  # noqa: F401
    import robocasa.utils.lerobot_utils as lu
    import robosuite
    from robocasa.scripts.dataset_scripts.playback_dataset import reset_to

    # robosuite 1.5.2 validates MUJOCO_EGL_DEVICE_ID as a physical CUDA id at
    # import time, while its EGL context later indexes the CUDA-filtered device
    # list. A single visible physical GPU is therefore local EGL device zero.
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.backend == "egl" and len(visible_devices.split(",")) == 1 and visible_devices:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

    metadata = lu.get_env_metadata(args.dataset)
    env_kwargs = dict(metadata["env_kwargs"])
    env_kwargs.update(
        env_name=metadata["env_name"],
        has_renderer=False,
        has_offscreen_renderer=args.backend != "none",
        use_camera_obs=False,
    )
    env = robosuite.make(**env_kwargs)
    states = lu.get_episode_states(args.dataset, args.episode)
    ep_meta = lu.get_episode_meta(args.dataset, args.episode)
    initial_state = {
        "states": states[0],
        "model": lu.get_episode_model_xml(args.dataset, args.episode),
        "ep_meta": json.dumps(ep_meta),
    }

    start = time.time()
    reset_to(env, initial_state)
    writer = None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(args.video, fps=20)
    cameras = args.camera or [
        "robot0_agentview_left",
        "robot0_agentview_right",
        "robot0_eye_in_hand",
    ]

    records = []
    limit = len(states) if args.max_frames is None else min(len(states), args.max_frames)
    for frame in range(limit):
        reset_to(env, {"states": states[frame]})
        if frame % args.frame_stride == 0 or frame == limit - 1:
            records.append(snapshot(env, frame))
        if writer is not None and (frame % args.video_stride == 0 or frame == limit - 1):
            views = [
                env.sim.render(
                    height=args.height, width=args.width, camera_name=camera
                )[::-1]
                for camera in cameras
            ]
            writer.append_data(np.concatenate(views, axis=1))

    if writer is not None:
        writer.close()
    env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": 1,
        "dataset": str(args.dataset.resolve()),
        "episode": args.episode,
        "instruction": ep_meta.get("lang"),
        "frames_total": int(len(states)),
        "frames_processed": limit,
        "frame_stride": args.frame_stride,
        "backend": args.backend,
        "elapsed_seconds": round(time.time() - start, 3),
        "snapshots": records,
    }
    serialized = json.dumps(result, separators=(",", ":"))
    if args.output.suffix == ".gz":
        with gzip.open(args.output, "wt", encoding="utf-8", compresslevel=6) as handle:
            handle.write(serialized)
    else:
        args.output.write_text(serialized, encoding="utf-8")
    print(json.dumps({k: result[k] for k in result if k != "snapshots"}, indent=2))


if __name__ == "__main__":
    main()
