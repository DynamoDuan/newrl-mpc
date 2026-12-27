"""Replay recorded chair FSM trajectories through Spot's wrist and head cameras.

The trajectory archive stores decision-time observations, not images.  This
script rebuilds the robot, chair, and base poses from each observation (the
same reconstruction as ``replay_chair_fsm.py``), keeps physics frozen, and
ray-traces the wrist and head cameras at their native 10 Hz cadence (held
between captures at the 50 Hz output rate).  The resulting MP4 shows the wrist
camera on the left and the head camera on the right.

Examples:

    .venv/bin/python scripts/replay_chair_fsm_cameras.py
    .venv/bin/python scripts/replay_chair_fsm_cameras.py --rows 0-4
    .venv/bin/python scripts/replay_chair_fsm_cameras.py --rows 0 --num 1 \
        --camera-width 768 --camera-height 576
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import imageio
import newton
import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw, ImageFont

from newrl.core.env import StatefulEnvironment
from newrl.mdp.perturbations import RandomForcePulse
from newrl.sensors import ContactSensorConfig
from newrl.tasks.drive import SpotArmChairDrag
from newrl.tasks.spot import SpotDragChair, flatten_blocks, layout_from_blocks

from replay_chair_fsm import (
    DT_DEFAULT,
    ROBOT_JOINTS,
    load_archive,
    map_rows_to_batches,
    reconstruct_poses,
    seed_world,
)

CAMERAS = ("wrist", "head")
DEFAULT_TRAJECTORIES = (
    Path(__file__).resolve().parents[1]
    / "recordings/chair_fsm_2000_seat_front_seed_1500/seed1500/trajectories.pt"
)


def make_replay_env(
    spec: SpotDragChair,
    *,
    episode_steps: int,
    seed: int,
    width: int,
    height: int,
) -> StatefulEnvironment:
    """Build the chair task with RGB cameras sized for replay.

    This mirrors ``SpotDragChair.make_env`` but overrides the camera resolution.
    Cameras keep their native cadence (10 Hz on the 50 Hz control loop), so the
    replay shows a held frame between captures rather than synthesizing extra
    high-rate frames.  A separate environment per world keeps the reset state
    identical to the original batch run.
    """
    task = SpotArmChairDrag(
        history=spec.env_history, episode_steps=episode_steps, cameras=("rgb",),
    )
    task.mdp.seed = seed
    task.object_seed = seed
    task.num_envs = 1
    task.deterministic = False
    camera_sensors = {
        name: replace(task.sensors[name], width=width, height=height)
        for name in CAMERAS
    }
    task = replace(task, sensors={
        **task.sensors,
        **camera_sensors,
        spec.touch_sensor: ContactSensorConfig("robot", ".*", counterpart=spec.entity),
    })
    fields = (
        ("robot", "body_pose_w"),
        ("robot", "body_twist_w"),
        ("robot", "joint_pos"),
        ("robot", "joint_vel"),
        (spec.entity, "body_pose_w"),
        (spec.entity, "body_twist_w"),
        (spec.touch_sensor, "loaded"),
    )
    task.output_physical_fields = tuple(dict.fromkeys((*task.output_physical_fields, *fields)))
    task.mdp.perturbations["wrist"] = RandomForcePulse(
        body="arm_link_wr1",
        wait_s=(0.6, 1.8),
        duration_s=(0.1, 0.25),
        acceleration=(0.05, 0.2),
        collision_contacts=False,
        seed=seed,
    )
    return StatefulEnvironment(task)


def observation_slices(env, layout) -> dict[str, slice]:
    """Feature slices within the stored observation rows."""
    offsets = {"state": layout["state"], "pose": layout["pose"]}
    group_offsets = {}
    cursor = 0
    for group_name, group in env.mdp.observations.items():
        if group_name in ("proprio", "privileged", "command"):
            inside = 0
            for term_name, term in group.terms:
                size = int(np.prod(term.shape))
                group_offsets[(group_name, term_name)] = slice(inside, inside + size)
                inside += size
            offsets[group_name] = slice(cursor, cursor + inside)
            cursor += inside

    # TaskSpec state is proprio followed by privileged.
    state_start = layout["state"].start
    prop_width = offsets["proprio"].stop - offsets["proprio"].start
    root_ang = group_offsets[("proprio", "root_ang_vel_b")]
    root_lin = group_offsets[("privileged", "root_lin_vel_b")]
    root_h = group_offsets[("privileged", "root_height")]
    joint_hist = group_offsets[("proprio", "joint_pos")]
    joint_hist_width = joint_hist.stop - joint_hist.start
    joint_current_start = joint_hist_width - ROBOT_JOINTS
    offsets["joint_pos_current"] = slice(
        state_start + joint_hist.start + joint_current_start,
        state_start + joint_hist.start + joint_hist_width,
    )
    offsets["ang_vel"] = slice(state_start + root_ang.start, state_start + root_ang.stop)
    offsets["lin_vel"] = slice(
        state_start + prop_width + root_lin.start,
        state_start + prop_width + root_lin.stop,
    )
    offsets["height"] = slice(
        state_start + prop_width + root_h.start,
        state_start + prop_width + root_h.stop,
    )
    return offsets


def build_pose_q(
    env: StatefulEnvironment,
    obs: np.ndarray,
    layout,
    *,
    dt: float,
    smooth: int,
) -> torch.Tensor:
    """Reconstruct all model joint coordinates for every observed step."""
    offsets = observation_slices(env, layout)
    q = wp.to_torch(env.state.body_q).cpu().numpy().reshape(-1, 7)
    robot = env.scene.entities["robot"]
    chair = env.scene.entities["chair"]
    robot_base_q = int(robot.root_q_indices[0, 0])
    robot_joint_q = robot.joint_q_indices[0].cpu().numpy().astype(int)
    chair_root_q = int(chair.root_q_indices[0, 0])
    robot_base_body = int(robot.body_indices[0, 0])
    base_pos0 = q[robot_base_body, :3].astype(np.float64)
    base_quat0 = q[robot_base_body, 3:7].astype(np.float64)

    base_pos, base_quat, joints, chair_pos, chair_quat = reconstruct_poses(
        obs, base_pos0, base_quat0, offsets, dt, smooth,
    )
    total_q = int(wp.to_torch(env.state.joint_q).shape[0])
    pose_q = np.zeros((len(obs), total_q), dtype=np.float32)
    pose_q[:, robot_base_q:robot_base_q + 7] = np.concatenate((base_pos, base_quat), axis=1)
    pose_q[:, robot_joint_q] = joints
    pose_q[:, chair_root_q:chair_root_q + 7] = np.concatenate((chair_pos, chair_quat), axis=1)
    return torch.from_numpy(pose_q)


def _load_font(size: int) -> ImageFont.ImageFont:
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _annotate(frame: np.ndarray, title: str, timestamp: str, font) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    margin = max(6, frame.shape[1] // 64)
    top = max(6, frame.shape[0] // 32)
    draw.text(
        (margin, top), title, font=font, fill=(255, 255, 255),
        stroke_width=2, stroke_fill=(0, 0, 0),
    )
    box = draw.textbbox((0, 0), timestamp, font=font, stroke_width=2)
    x = frame.shape[1] - margin - (box[2] - box[0])
    draw.text(
        (x, top), timestamp, font=font, fill=(255, 255, 255),
        stroke_width=2, stroke_fill=(0, 0, 0),
    )
    return np.asarray(image)


def render_camera_video(
    env: StatefulEnvironment,
    pose_q: torch.Tensor,
    out_path: Path,
    *,
    dt: float,
    fps: int,
    overlay: bool,
) -> float:
    """Ray-trace the wrist and head cameras at each step and encode an MP4."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_q = wp.to_torch(env.state.joint_q)
    out_qd = wp.to_torch(env.state.joint_qd)
    out_qd.zero_()
    cameras = {name: env.scene.cameras[name] for name in CAMERAS}
    font = _load_font(max(14, cameras["head"].shape[0] // 18)) if overlay else None
    writer = imageio.get_writer(
        str(out_path), fps=fps, quality=7, macro_block_size=None,
    )
    start = time.perf_counter()
    try:
        for t in range(len(pose_q)):
            out_q[:] = pose_q[t].to(out_q.device)
            newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
            # Refit the camera BVH to the reconstructed pose, then trace both views.
            env._sample_cameras()
            wrist = cameras["wrist"].rgb_frame(0).cpu().numpy().copy()
            head = cameras["head"].rgb_frame(0).cpu().numpy().copy()
            if overlay:
                timestamp = f"{t * dt:05.2f}s"
                wrist = _annotate(wrist, "WRIST", timestamp, font)
                head = _annotate(head, "HEAD", timestamp, font)
            writer.append_data(np.concatenate((wrist, head), axis=1))
    finally:
        writer.close()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectories", type=Path, default=DEFAULT_TRAJECTORIES,
        help=f"trajectory archive (default: {DEFAULT_TRAJECTORIES})",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="output directory (default: <trajectories dir>/camera_replays)",
    )
    parser.add_argument(
        "--rows", type=str, default=None,
        help="comma-separated trajectory row ids or ranges like 0-4,10",
    )
    parser.add_argument(
        "--num", type=int, default=1,
        help="evenly spaced successful rows to render when --rows is omitted",
    )
    parser.add_argument(
        "--camera-width", type=int, default=512,
        help="width of each camera image (default: 512)",
    )
    parser.add_argument(
        "--camera-height", type=int, default=384,
        help="height of each camera image (default: 384)",
    )
    parser.add_argument(
        "--fps", type=int, default=None,
        help="output video fps (default: control rate, one frame per step)",
    )
    parser.add_argument(
        "--smooth", type=int, default=9,
        help="Gaussian joint smoothing window (default: 9; raise it to steady noisy replays)",
    )
    parser.add_argument(
        "--overlay", action=argparse.BooleanOptionalAction, default=True,
        help="draw WRIST/HEAD labels and timestamps (default: on)",
    )
    parser.add_argument(
        "--require-done", action=argparse.BooleanOptionalAction, default=True,
        help="only consider completed successful trajectories (default: on)",
    )
    args = parser.parse_args()

    if args.camera_width < 16 or args.camera_height < 16:
        parser.error("--camera-width and --camera-height must be at least 16")
    shard_path = args.trajectories.resolve()
    if not shard_path.is_file():
        parser.error(f"trajectory archive does not exist: {shard_path}")

    data, layout = load_archive(shard_path)
    n_total = int(data["observation"].shape[0])
    dt = float(data.get("control_dt", DT_DEFAULT))
    fps = round(1.0 / dt) if args.fps is None else args.fps
    if fps < 1:
        parser.error("--fps must be positive")
    mapping = map_rows_to_batches(shard_path, n_total)
    done_rows = [
        i for i, (_, _, _, row) in enumerate(mapping)
        if (not args.require_done) or row.get("phase") == "done"
    ]
    if not done_rows:
        raise SystemExit("No completed successful trajectories found")

    if args.rows:
        rows = []
        for part in args.rows.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = (int(value) for value in part.split("-", 1))
                if lo > hi:
                    parser.error(f"invalid row range: {part!r}")
                rows.extend(range(lo, hi + 1))
            else:
                rows.append(int(part))
        allowed = set(done_rows)
        rows = list(dict.fromkeys(r for r in rows if r in allowed))
        if not rows:
            raise SystemExit(f"None of the requested rows are in the allowed set ({len(allowed)} rows)")
    else:
        count = min(max(args.num, 1), len(done_rows))
        picks = np.linspace(0, len(done_rows) - 1, count).round().astype(int)
        rows = [done_rows[i] for i in np.unique(picks)]

    out_dir = args.out or (shard_path.parent / "camera_replays")
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    spec = SpotDragChair()
    summary = []
    for row_index in rows:
        batch, world, seed, meta = mapping[row_index]
        valid = int(data["valid"][row_index].sum())
        if valid < 2:
            print(f"skipping row {row_index}: only {valid} valid steps", flush=True)
            continue
        obs = data["observation"][row_index, :valid].float().numpy()
        env = make_replay_env(
            spec, episode_steps=valid + 1, seed=seed,
            width=args.camera_width, height=args.camera_height,
        )
        env.reset()
        seed_world(env, seed, world)
        out = env.reset()
        goal = spec.initial_goal(env)
        blocks = spec.reader(env)(out, goal)
        env_layout = layout_from_blocks(blocks)
        if tuple(env_layout) != tuple(data["layout"]):
            raise ValueError("Shard layout does not match current task")
        first = flatten_blocks(blocks, env_layout)[0].cpu().numpy()
        mismatch = float(np.abs(first - obs[0]).max())
        if mismatch > 1e-3:
            raise ValueError(
                f"Row {row_index} (batch {batch}, world {world}) reset mismatch {mismatch}"
            )
        pose_q = build_pose_q(env, obs, layout, dt=dt, smooth=args.smooth)
        video_path = videos_dir / f"trial_{row_index:04d}_b{batch:02d}_w{world:03d}_cameras.mp4"
        elapsed = render_camera_video(
            env, pose_q, video_path, dt=dt, fps=fps, overlay=args.overlay,
        )
        entry = {
            "row": row_index,
            "batch": batch,
            "world": world,
            "seed": seed,
            "steps": valid,
            "seconds": valid * dt,
            "fps": fps,
            "phase": meta.get("phase"),
            "success": bool(meta.get("success")),
            "camera_order": list(CAMERAS),
            "camera_size": [args.camera_height, args.camera_width],
            "video": str(video_path),
        }
        summary.append(entry)
        print(
            f"replayed row {row_index} ({valid} steps, {valid * dt:.2f} s) "
            f"-> {video_path} [{elapsed:.1f}s]",
            flush=True,
        )
        del env
    (out_dir / "replay.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {len(summary)} camera video(s) under {videos_dir}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
