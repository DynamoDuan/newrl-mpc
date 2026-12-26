"""Write robokit's Go2 jump targets (examples/sim_mpc/12_go2_jump.py) to an npz.

  .venv/bin/python scripts/make_go2_schedule.py [--vendor DIR] [--output data/go2_jump_schedule.npz]

`--vendor` is the Menagerie unitree_go2 directory (default: the robot_descriptions
cache, pinned to the commit in newrl_mpc.go2).

Saved arrays, one row per control step (50 Hz is not used: the control step is 20 ms):
  joint_names          robot hinge joints
  root_pose            [T, 7] torso target: XYZ + identity quaternion (upright, heading 0)
  joint_pos            [T, 12] nominal standing pose, the planner's reference
  circles              [T, 4, 2] landing-circle centres of the current stage, feet in FEET order
  previous_circles     [T, 4, 2] the previous stage's centres
  has_previous         [T, 1] 1 while a previous stage exists
  site_bodies          each foot's body; site_offsets [4, 3] its foot-sphere centre in that body
  num_frames           steps of the jumps (the horizon runs past them)
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from newrl_mpc.go2 import MENAGERIE_GO2, STANDING_HEIGHT, build_go2

FEET = ("FR", "FL", "RR", "RL")  # robokit's order
STEPS, STAGE = 400, 50  # 8 s; a jump each second
JUMP_LENGTH = 0.4
FOOT_OFFSETS = np.array([[0.2, -0.135, -0.27], [0.2, 0.135, -0.27], [-0.2, -0.135, -0.27], [-0.2, 0.135, -0.27]])
DEFAULT_VENDOR = Path.home() / ".cache/robot_descriptions/mujoco_menagerie/unitree_go2"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vendor", type=Path, default=DEFAULT_VENDOR)
    parser.add_argument("--output", type=Path, default=Path("data/go2_jump_schedule.npz"))
    args = parser.parse_args()
    if not (args.vendor / "go2.xml").is_file():
        raise FileNotFoundError(f"{args.vendor} has no go2.xml; clone {MENAGERIE_GO2} there")

    model = build_go2(args.vendor).spec.compile()
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    nominal = np.array([{"hip": 0.0, "thigh": 0.9, "calf": -1.8}[name.split("_")[1]] for name in joints])

    T = STEPS + 64  # the horizon runs past the episode
    stage = np.minimum(np.arange(T) // STAGE, 4)
    torso = np.c_[JUMP_LENGTH * np.arange(5), np.zeros(5), np.full(5, STANDING_HEIGHT)]
    circles = torso[:, None] + FOOT_OFFSETS  # [stage, foot, xyz]
    root_pose = np.c_[torso[stage], np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))]
    joint_pos = np.tile(nominal, (T, 1))
    site_bodies, site_offsets = [], []
    for leg in FEET:
        body = f"{leg}_calf"
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, leg)
        site_bodies.append(body)
        site_offsets.append(model.geom_pos[geom])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        joint_names=np.array(joints),
        root_pose=root_pose.astype(np.float32),
        joint_pos=joint_pos.astype(np.float32),
        circles=circles[stage][..., :2].astype(np.float32),
        previous_circles=circles[np.maximum(stage - 1, 0)][..., :2].astype(np.float32),
        has_previous=(stage > 0).astype(np.float32)[:, None],
        site_bodies=np.array(site_bodies),
        site_offsets=np.array(site_offsets, dtype=np.float32),
        num_frames=np.int64(STEPS),
    )
    print(f"wrote {args.output}: {STEPS} steps, {len(joints)} joints, feet {FEET} on {site_bodies}")
    print(f"  foot-sphere offsets in calf frames: {np.round(np.array(site_offsets), 3).tolist()}")


if __name__ == "__main__":
    main()
