"""Replay recorded chair FSM trajectories and render one MP4 per trajectory.

The stored shard holds the decision-time observations.  Replaying the commands
open loop in physics drifts apart at contact, so this renders each recorded
observation sequence directly: robot joints come from the proprio history, the
base pose is integrated from the recorded body velocities, and the chair is
placed with the recorded pose block relative to the base.  Forward kinematics
updates the Newton model for the viewer, with no new physics decisions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

from newrl.tasks.spot import SpotDragChair, flatten_blocks, layout_from_blocks
from newrl.utils.hashing import initial_keys
from newrl.utils.math import quat_mul, quat_rotate, yaw_quat
from newrl.visualizations.configs import Mp4ViewerConfig

DT_DEFAULT = 0.02
ROBOT_JOINTS = 19
HISTORY = 4


def load_archive(path: Path):
    data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    layout = {name: slice(offset, offset + width) for name, offset, width in data["layout"]}
    return data, layout


def map_rows_to_batches(shard_path: Path, count: int) -> list[tuple[int, int, int, dict]]:
    """Map saved trajectory rows back to their batch, world and results row."""
    batches_root = shard_path.parent / "batches"
    if not batches_root.is_dir():
        raise FileNotFoundError(f"Missing batch directory {batches_root}")
    mapping: list[tuple[int, int, int, dict]] = []
    for batch_dir in sorted(p for p in batches_root.iterdir() if p.is_dir()):
        result_path = batch_dir / "results.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        batch_index = int(batch_dir.name.rsplit("_", 1)[-1])
        for row in result["worlds"]:
            if row["success"]:
                mapping.append((batch_index, int(row["world"]), int(result["seed"]), row))
                if len(mapping) == count:
                    return mapping
    raise ValueError(f"Found {len(mapping)} saved rows in batches, expected {count}")


def seed_world(env, seed: int, world: int) -> None:
    """Seed a one-world environment so its reset matches batch ``seed`` world ``world``."""
    from hashlib import blake2b

    modulus = 2147483646
    command_rng = ((seed % modulus) + world * 104729) % modulus + 1
    reset_rng = (command_rng * 48271 + 7919) % modulus + 1
    env.mdp_state["command_rng"][0] = command_rng
    env.mdp_state["reset_rng"][0] = reset_rng
    env.mdp_state["noise_key"][0] = initial_keys(0, world + 1, env.device)[world]
    for name, pulse in env.perturbations.items():
        key = blake2b(name.encode(), digest_size=8, key=seed.to_bytes(8, "little"))
        base = int.from_bytes(key.digest(), "little") % modulus
        pulse._initial_rng[0, 0] = ((base + world * 104729) % modulus) + 1
        pulse._rng[0, 0] = pulse._initial_rng[0, 0]


def quat_from_columns(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Quaternion (xyzw) from the first two rotation-matrix columns."""
    third = np.cross(first, second)
    m = np.stack((first, second, third), axis=-1)  # columns -> rotation matrix
    q = np.zeros((len(m), 4), dtype=np.float64)
    for i, r in enumerate(m):
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2
            q[i] = ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s,
                    (r[1, 0] - r[0, 1]) / s, 0.25 * s)
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[i] = (0.25 * s, (r[0, 1] + r[1, 0]) / s,
                    (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s)
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[i] = ((r[0, 1] + r[1, 0]) / s, 0.25 * s,
                    (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s)
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[i] = ((r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s,
                    0.25 * s, (r[1, 0] - r[0, 1]) / s)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # Keep a continuous hemisphere so interpolation does not flip.
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0:
            q[i] = -q[i]
    return q


def rotvec_to_quat(rot: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rot)
    if angle < 1e-12:
        return np.array([0.5 * rot[0], 0.5 * rot[1], 0.5 * rot[2], 1.0])
    axis = rot / angle
    s = np.sin(0.5 * angle)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(0.5 * angle)])


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    v = np.array([x, y, z])
    n = np.linalg.norm(v)
    if n < 1e-12:
        return 2.0 * v
    angle = 2.0 * np.arctan2(n, w)
    return v / n * angle


def smooth_joints(joints: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return joints
    pad = window // 2
    weights = np.exp(-0.5 * (np.arange(-pad, pad + 1) / max(pad / 2, 1e-6)) ** 2)
    weights /= weights.sum()
    padded = np.pad(joints, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([
        np.convolve(padded[:, j], weights, mode="valid")[: len(joints)]
        for j in range(joints.shape[1])
    ], axis=1)


def reconstruct_poses(
    obs: np.ndarray, base_pos0: np.ndarray, base_quat0: np.ndarray,
    offsets: dict[str, slice], dt: float, smooth: int,
):
    T = len(obs)
    state = obs[:, offsets["state"]]
    pose = obs[:, offsets["pose"]]
    joint_pos_slice = offsets["joint_pos_current"]
    joints = state[:, joint_pos_slice].astype(np.float64)
    joints = smooth_joints(joints, smooth)
    ang_vel = state[:, offsets["ang_vel"]].astype(np.float64)
    lin_vel = state[:, offsets["lin_vel"]].astype(np.float64)
    height = state[:, offsets["height"]].reshape(T).astype(np.float64)

    base_pos = np.zeros((T, 3), dtype=np.float64)
    base_quat = np.zeros((T, 4), dtype=np.float64)
    base_pos[0], base_quat[0] = base_pos0, base_quat0
    for t in range(T - 1):
        q = torch.from_numpy(base_quat[t:t + 1])
        v = torch.from_numpy(lin_vel[t:t + 1])
        world_v = quat_rotate(q, v)[0].numpy()
        base_pos[t + 1] = base_pos[t] + world_v * dt
        base_pos[t + 1, 2] = height[t + 1]
        body_q = torch.from_numpy(base_quat[t:t + 1])
        dq = rotvec_to_quat(ang_vel[t] * dt)
        next_q = quat_mul(body_q, torch.from_numpy(dq[None]))[0].numpy()
        base_quat[t + 1] = next_q / np.linalg.norm(next_q)
    base_pos[:, 2] = height

    # Chair pose relative to the yaw-aligned base frame is recorded directly.
    bt = torch.from_numpy(base_quat)
    yaw_q = yaw_quat(bt).numpy()
    rel_pos = pose[:, :3].astype(np.float64)
    rel_quat = quat_from_columns(pose[:, 3:6].astype(np.float64), pose[:, 6:9].astype(np.float64))
    chair_pos = base_pos + quat_rotate(torch.from_numpy(yaw_q), torch.from_numpy(rel_pos)).numpy()
    chair_quat = quat_mul(torch.from_numpy(yaw_q), torch.from_numpy(rel_quat)).numpy()
    chair_quat /= np.linalg.norm(chair_quat, axis=1, keepdims=True)
    return base_pos, base_quat, joints, chair_pos, chair_quat


def render_video(
    env, obs: np.ndarray, out_path: Path, *, dt: float, layout: dict[str, tuple[int, int]],
    width: int, height: int, smooth: int, fps: int | None,
) -> None:
    import newton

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
    offsets["lin_vel"] = slice(state_start + prop_width + root_lin.start,
                               state_start + prop_width + root_lin.stop)
    offsets["height"] = slice(state_start + prop_width + root_h.start,
                              state_start + prop_width + root_h.stop)

    q = wp.to_torch(env.state.body_q).cpu().numpy().reshape(-1, 7)
    robot = env.scene.entities["robot"]
    chair = env.scene.entities["chair"]
    robot_base_q = int(robot.root_q_indices[0, 0])
    robot_joint_q = robot.joint_q_indices[0].cpu().numpy().astype(int)
    chair_root_q = int(chair.root_q_indices[0, 0])
    joint_names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
    obs_joint_order = [name for name in joint_names]
    # Observation joint order is the robot joint order, which is model joint order.
    robot_base_body = int(robot.body_indices[0, 0])
    base_pos0 = q[robot_base_body, :3].astype(np.float64)
    base_quat0 = q[robot_base_body, 3:7].astype(np.float64)
    base_pos, base_quat, joints, chair_pos, chair_quat = reconstruct_poses(
        obs, base_pos0, base_quat0, offsets, dt, smooth,
    )

    total_q = int(wp.to_torch(env.state.joint_q).shape[0])
    joint_q = np.zeros((len(obs), total_q), dtype=np.float32)
    joint_q[:, robot_base_q:robot_base_q + 7] = np.concatenate((base_pos, base_quat), axis=1)
    joint_q[:, robot_joint_q] = joints
    joint_q[:, chair_root_q:chair_root_q + 7] = np.concatenate((chair_pos, chair_quat), axis=1)

    cfg = Mp4ViewerConfig(
        path=str(out_path), width=width, height=height,
        fps=round(1.0 / dt) if fps is None else fps,
    )
    viewer = cfg.build(env)
    viewer.set_model(env.model)
    viewer.set_world_offsets((0.0, 0.0, 0.0))
    out_q = wp.to_torch(env.state.joint_q)
    out_qd = wp.to_torch(env.state.joint_qd)
    out_qd.zero_()
    q_tensor = torch.as_tensor(joint_q)
    try:
        for t in range(len(obs)):
            out_q[:] = q_tensor[t].to(out_q.device)
            newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
            viewer.begin_frame(t * dt)
            viewer.log_state(env.state)
            viewer.end_frame()
    finally:
        viewer.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", type=Path,
                        default=Path("newrl-mpc/recordings/chair_fsm/seed0/trajectories.pt"))
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: <trajectories dir>/replay_videos)")
    parser.add_argument("--rows", type=str, default=None,
                        help="comma-separated trajectory row ids or ranges like 0-4,10")
    parser.add_argument("--num", type=int, default=20,
                        help="evenly spaced successful trajectories to render if --rows is omitted")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--smooth", type=int, default=5)
    parser.add_argument("--require-done", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    shard_path = args.trajectories.resolve()
    data, layout = load_archive(shard_path)
    n_total = int(data["observation"].shape[0])
    dt = float(data.get("control_dt", DT_DEFAULT))
    mapping = map_rows_to_batches(shard_path, n_total)
    done_rows = [i for i, (_, _, _, row) in enumerate(mapping)
                 if (not args.require_done) or row.get("phase") == "done"]
    if not done_rows:
        raise SystemExit("No completed successful trajectories found")

    if args.rows:
        rows = []
        for part in args.rows.split(","):
            if "-" in part:
                lo, hi = part.split("-", 1)
                rows.extend(range(int(lo), int(hi) + 1))
            else:
                rows.append(int(part))
        rows = [r for r in rows if r in set(done_rows)]
    else:
        count = min(max(args.num, 1), len(done_rows))
        picks = np.linspace(0, len(done_rows) - 1, count).round().astype(int)
        rows = [done_rows[i] for i in np.unique(picks)]

    out_dir = args.out or (shard_path.parent / "replay_videos")
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    spec = SpotDragChair()
    summary = []
    for row_index in rows:
        batch, world, seed, meta = mapping[row_index]
        valid = int(data["valid"][row_index].sum())
        obs = data["observation"][row_index, :valid].float().numpy()
        env = spec.make_env(num_envs=1, episode_steps=valid + 1, seed=seed,
                            cameras=(), perturb=True)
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
        video_path = videos_dir / f"trial_{row_index:04d}_b{batch:02d}_w{world:03d}.mp4"
        render_video(
            env, obs, video_path, dt=dt, layout=layout, width=args.width,
            height=args.height, smooth=args.smooth, fps=args.fps,
        )
        entry = {
            "row": row_index,
            "batch": batch,
            "world": world,
            "seed": seed,
            "steps": valid,
            "seconds": valid * dt,
            "phase": meta.get("phase"),
            "success": bool(meta.get("success")),
            "video": str(video_path),
        }
        summary.append(entry)
        print(f"replayed row {row_index} ({valid} steps, {valid * dt:.2f} s) -> {video_path}",
              flush=True)
    (out_dir / "replay.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {len(summary)} videos under {videos_dir}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    import os
    os._exit(0)
