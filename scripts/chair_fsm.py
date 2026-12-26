"""Grip a chair with Spot's arm and move it to a goal with a scripted state machine.

The trained SpotArmLoco controller walks and holds the arm. This script writes
only its commands: base velocity and arm joint targets. Arm targets come from
inverse kinematics on gripper poses. Every world runs its own state machine:

    APPROACH -> PREGRASP -> REACH -> CLOSE -> DRAG -> LOWER -> RELEASE -> DONE
    ^------------ RETRY (missed or lost grip) ---------|

After the gripper lets go, RELEASE backs the base away until the robot has had
no contact with the chair for 0.5 s before entering DONE.

Each world samples its grasp site (seat front, seat sides, backrest rail or
one of the four legs) and its settings (stand-off, speeds, grip depth, lift)
from configured portions and ranges. ``--site-portions`` sets the mixture,
for example ``seat_front=1`` for a single-strategy dataset or
``plate=0.7,leg=0.3``. Exact site names, ``plate``, ``seat`` and ``leg`` are
accepted. A world keeps the same sampled strategy and grasp site on retries.

Writes under ``--out``:

* ``results.json``: every world's settings and outcome, plus success rates by
  grasp edge and by setting tercile;
* ``run.mp4`` and ``strip.jpg`` with ``--viewer mp4``: all worlds side by side;
* ``trajectories.pt`` with ``--save-trajectories``: per-control-step named
  observation blocks, action (the command vector, in ``MDP.command_fields``
  order) and valid mask for every successful world. With ``--total-success N``
  batches run until N successful trials are collected and only those are merged.

    python scripts/chair_fsm.py [CHECKPOINT] [--num-envs 16] [--steps 1500] [--seed 0]
        [--save-trajectories] [--total-success N]
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.tasks.drive import CHAIR
from newrl.tasks.spot import SpotDragChair, flatten_blocks, layout_from_blocks
from newrl.utils.math import quat_rotate, quat_rotate_inverse, quat_yaw
from newrl.visualizations.configs import Mp4ViewerConfig, viewer_world_offsets
from newrl_mpc.arm import GRAVITY, ArmIK, ArmKinematics, Commands, planar, wrap
from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.report import frame_strip, write_results

PHASES = ("approach", "pregrasp", "reach", "close", "drag", "lower", "release", "done", "fail")
APPROACH, PREGRASP, REACH, CLOSE, DRAG, LOWER, RELEASE, DONE, FAIL = range(len(PHASES))

GRASP_CENTER = (0.21, 0.0, 0.008)
"""Where a gripped part's centre goes, in the wrist (``arm_link_wr1``) frame,
between the jaws. From the gripper's collision shapes: the fixed jaw's top is
at z = -0.036 and the palm ends at x = 0.146, so a 4 cm part centred here
clears the jaw by 2.4 cm and, with ``grip_depth`` up to 5 cm, stops short of
the palm. The finger opened to 1.4 rad clears it too. The offset is along the
jaw axis, so it stays right however the gripper is rolled."""
POST_ROLL = 0.7071
"""Jaw axis of a leg grasp, as the share of vertical and of horizontal: the
jaws close on the post's diagonal, 45 degrees from the seat-edge grasp. The
arm rolls the gripper with its forearm, and only reaches a level jaw when
fully extended, so 45 degrees is what a leg grasp can hold throughout."""
GRIPPER_OPEN, GRIPPER_CLOSED = -1.4, 0.0
CLOSE_TIME = 1.0
"""Seconds to close the finger. Closing jaws push the plate out toward the
fingertips, so a fast close shoves the chair over."""
BACK_OFF_TIME = 1.0
"""Seconds a regrasp spends opening and stepping back before the arm stows,
so stowing does not drag the chair up with it."""
RELEASE_OPEN_TIME = 0.5
"""Seconds the gripper opens at the lowered grip before the base backs away."""
RETREAT_CLEAR_TIME = 0.5
"""Seconds the final retreat must stay free of robot-chair contact to finish."""
STOW = (0.0, -1.9, 1.8, 0.0, -1.2, 0.0)
"""Arm raised while walking: the gripper about 0.8 m above the base, clear of
the chair top. The trained arm ranges cannot fold the arm closer than about
0.55 m ahead of the base, so raising it is the way out of the chair's way."""
IK_SEED = (0.0, -0.9, 1.2, 0.0, -0.9, 0.0)
"""Arm reaching forward at mid height: where IK starts when picking a site."""
TRANSFER_SPEED = 0.4
"""Gripper speed, m/s, carrying it over the pre-grasp point and down to it."""
ARM_RATE = (1.5,) * 6 + (3.0,)
"""Arm and gripper command rate limits, rad/s. They also smooth every switch
between stowed and reaching poses."""
SETTLE_TIME = 0.5
"""Seconds the gripper must hold the pre-grasp point before reaching in."""
GOAL_TOLERANCE = 0.2
"""Chair-to-goal distance that counts as delivered, SUMO's chair tolerance."""
MAX_TILT = math.radians(30.0)
DRAG_RAMP = 1.5
"""Seconds the drag takes to reach full speed. Setting off at once snaps the
chair about the grip and tips it, most of all when the grip is a leg."""

# Per-world settings, sampled uniformly. Wide ranges are deliberate: the
# outcomes rank them, and the spread is what makes trajectories diverse.
SETTINGS = {
    "standoff": (1.00, 1.08),       # base to grasp point, horizontally, m
    "walk_speed": (0.4, 0.9),       # approach speed cap, m/s
    "drag_speed": (0.2, 0.5),       # chair speed toward the goal, m/s
    "grip_depth": (0.03, 0.05),     # how far inside the edge to pinch, m
    "pregrasp": (0.14, 0.18),       # pre-grasp distance back along the approach, m
    "reach_time": (0.6, 1.5),       # pre-grasp to grasp, s
    "lift": (0.0, 0.04),            # raise the grip while dragging, m
    "site_noise": (0.0, 0.6),       # randomness in picking the grasp edge, rad
    "leg_height": (0.32, 0.46),     # where up a leg to pinch it, m above the floor
}
POST_SHARE = 0.5
"""Share of worlds that pinch a leg rather than a seat edge or the rail. Both
work, and mixing them is what makes the collected grasps diverse."""


# ---------------------------------------------------------------------------
# Grasp sites on the chair


@dataclass(frozen=True)
class Site:
    name: str
    point: tuple[float, float, float]
    """Edge point, ``grip_depth`` = 0, in the chair frame."""
    inward: tuple[float, float, float]
    """Direction from the edge into the plate: the gripper's pointing axis."""
    normal: tuple[float, float, float]
    """Plate normal: the jaw axis."""
    heading: tuple[float, float]
    """Horizontal direction the base faces when gripping, in the chair frame."""
    post: bool = False
    """A leg rather than a plate: ``point`` sits on the floor and the world's
    ``leg_height`` raises it."""


def chair_sites(chair) -> tuple[Site, ...]:
    x, y, h, t = chair.depth / 2, chair.width / 2, chair.seat_height, chair.thickness / 2
    seat = h - t
    sites = [
        Site("seat_front", (x, 0.0, seat), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0)),
        Site("seat_left", (0.0, y, seat), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0)),
        Site("seat_right", (0.0, -y, seat), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0)),
        Site("rail_back", (-x - chair.rail_overhang, 0.0, h + chair.back_height - t),
             (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0)),
    ]
    # Each leg is a square post whose outer faces are flush with the seat edges,
    # reachable from the chair's X side and from its Y side.
    for sx, xs in ((1.0, "front"), (-1.0, "back")):
        for sy, ys in ((1.0, "left"), (-1.0, "right")):
            sites.append(Site(
                f"leg_{xs}_{ys}_x", (sx * x, sy * (y - t), 0.0), (-sx, 0.0, 0.0),
                (0.0, POST_ROLL, POST_ROLL), (-sx, 0.0), post=True,
            ))
            sites.append(Site(
                f"leg_{xs}_{ys}_y", (sx * (x - t), sy * y, 0.0), (0.0, -sy, 0.0),
                (POST_ROLL, 0.0, POST_ROLL), (0.0, -sy), post=True,
            ))
    return tuple(sites)


def parse_site_portions(
    spec: str | None, sites: tuple[Site, ...],
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...], torch.Tensor]:
    """Resolve strategy portions into names, allowed site indices and weights.

    ``spec`` is comma-separated ``name=weight`` (or ``name=weight%``). Names are
    exact site names plus the groups ``seat``, ``plate`` and ``leg``. ``None``
    keeps the original 50/50 plate/leg split.
    """
    available = {
        site.name: (index,) for index, site in enumerate(sites)
    }
    available.update({
        "seat": tuple(i for i, site in enumerate(sites) if site.name.startswith("seat_")),
        "plate": tuple(i for i, site in enumerate(sites) if not site.post),
        "leg": tuple(i for i, site in enumerate(sites) if site.post),
    })
    entries: dict[str, float] = {}
    if spec is None:
        entries = {"plate": 1.0 - POST_SHARE, "leg": POST_SHARE}
    else:
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"site portion {item!r} must be name=weight")
            name, raw = (part.strip() for part in item.split("=", 1))
            if name not in available:
                choices = ", ".join(sorted(available))
                raise ValueError(f"unknown strategy {name!r}; choose from {choices}")
            weight = float(raw[:-1]) / 100.0 if raw.endswith("%") else float(raw)
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"portion for {name!r} must be finite and nonnegative")
            entries[name] = entries.get(name, 0.0) + weight
    entries = {name: weight for name, weight in entries.items() if weight > 0}
    if not entries:
        raise ValueError("site portions must contain at least one positive weight")
    names = tuple(entries)
    indices = tuple(available[name] for name in names)
    weights = torch.tensor([entries[name] for name in names], dtype=torch.float32)
    return names, indices, weights


def run_batch(args, out: Path, *, write_trajectory: bool = True, desc: str = "steps") -> dict:
    outputs = {"none": (), "rgb": ("rgb",), "depth": ("depth",), "rgbd": ("rgb", "depth")}[args.cameras]
    out.mkdir(parents=True, exist_ok=True)
    sites = chair_sites(CHAIR)
    strategy_names, strategy_sites, strategy_weights_cpu = parse_site_portions(
        getattr(args, "site_portions", None), sites,
    )

    spec = SpotDragChair(env_history=args.history)
    env = spec.make_env(
        num_envs=args.num_envs,
        episode_steps=args.steps + 1,
        cameras=outputs,
        seed=args.seed,
        deterministic=args.deterministic,
        perturb=True,
    )
    frames = CameraRecorder(env, out, args.steps) if outputs else None
    checkpoint = Path(args.checkpoint) if args.checkpoint else spec.controller
    controller = load_controller(str(checkpoint), env)
    device, n, dt = env.device, args.num_envs, env.control_dt
    robot = env.scene.entities["robot"]
    (base_body,), _ = robot.find_bodies("base_link")
    (wrist_body,), _ = robot.find_bodies("arm_link_wr1")
    (finger_body,), _ = robot.find_bodies("arm_link_fngr")
    chair_body = env.scene.entities["chair"].root_body_index(env.model)
    joint_names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
    arm_joints = [joint_names.index(name) for name in
                  ("arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1")]
    finger_joint = joint_names.index("arm_f1x")
    link_names = [name.rsplit("/", 1)[-1] for name in robot.body_names]

    arm = ArmKinematics(env, GRASP_CENTER)
    ik = ArmIK(arm, n)
    commands = Commands(env, arm_rate=ARM_RATE)
    site_point = torch.tensor([s.point for s in sites], device=device)
    site_inward = torch.tensor([s.inward for s in sites], device=device)
    site_normal = torch.tensor([s.normal for s in sites], device=device)
    site_heading = torch.tensor([s.heading for s in sites], device=device)
    site_post = torch.tensor([float(s.post) for s in sites], device=device)
    stow = torch.tensor(STOW, device=device)
    seed = torch.tensor(IK_SEED, device=device)

    generator = torch.Generator(device).manual_seed(args.seed)
    settings = {
        name: low + (high - low) * torch.rand(n, device=device, generator=generator)
        for name, (low, high) in SETTINGS.items()
    }

    strategy_weights = strategy_weights_cpu.to(device)
    strategy_index = torch.multinomial(
        strategy_weights, n, replacement=True, generator=generator,
    )
    allowed_sites = torch.zeros(
        (len(strategy_names), len(sites)), dtype=torch.bool, device=device,
    )
    for index, choices in enumerate(strategy_sites):
        allowed_sites[index, list(choices)] = True

    phase = torch.full((n,), APPROACH, device=device)
    phase_steps = torch.zeros(n, dtype=torch.long, device=device)
    settled_steps = torch.zeros(n, dtype=torch.long, device=device)
    clear_steps = torch.zeros(n, dtype=torch.long, device=device)
    site = torch.zeros(n, dtype=torch.long, device=device)
    retries = torch.zeros(n, dtype=torch.long, device=device)
    q_arm = stow.expand(n, 6).clone()
    finger = torch.full((n,), GRIPPER_OPEN, device=device)
    transfer = torch.zeros(n, 2, device=device)
    hold_q = q_arm.clone()
    hold_yaw = torch.zeros(n, device=device)
    pregrasp_start = torch.zeros(n, 3, device=device)
    pregrasp_from = torch.zeros(n, 3, device=device)
    fail_reason = ["" for _ in range(n)]
    grasped_at = torch.full((n,), float("nan"), device=device)
    delivered_at = torch.full((n,), float("nan"), device=device)
    max_tilt = torch.zeros(n, device=device)
    max_error = torch.zeros(n, device=device)
    site_log: list[list[str]] = [[] for _ in range(n)]
    touch_steps = torch.zeros(n, len(link_names), device=device)
    observations, action_steps, valid_steps = [], [], []

    def chair_frame(state):
        pose = state["chair", "body_pose_w"][:, chair_body]
        return pose[:, :3], pose[:, 3:7]

    def world_site(state, index, depth, lift=None):
        """Grip point, pointing axis, jaw axis and base heading of each world's site, in the world."""
        position, quat = chair_frame(state)
        inward = quat_rotate(quat, site_inward[index])
        up = site_post[index] * settings["leg_height"]
        local = site_point[index] + torch.stack((torch.zeros_like(up),) * 2 + (up,), -1)
        point = position + quat_rotate(quat, local) + depth[:, None] * inward
        if lift is not None:
            point = point + torch.stack((torch.zeros_like(lift),) * 2 + (lift,), -1)
        heading = quat_rotate(quat, torch.cat((site_heading[index], torch.zeros_like(depth[:, None])), -1))
        return point, inward, quat_rotate(quat, site_normal[index]), torch.atan2(heading[:, 1], heading[:, 0])

    def standoff_pose(point, heading, standoff):
        direction = torch.stack((heading.cos(), heading.sin()), -1)
        return point[:, :2] - standoff[:, None] * direction, heading

    def to_base(base, vector, *, position=True):
        offset = vector - base[:, :3] if position else vector
        return quat_rotate_inverse(base[:, 3:7], offset)

    def select_sites(state, mask):
        """Pick each masked world's grasp edge: the one facing the robot whose grip IK can reach."""
        if not bool(mask.any()):
            return
        ids = mask.nonzero().flatten()
        base = state["robot", "body_pose_w"][:, base_body]
        count = len(sites)
        allowed = allowed_sites[strategy_index[ids]]
        scores = []
        for index in range(count):
            # The solver is sized for every world, so all are scored and the
            # picking worlds keep theirs.
            choice = torch.full((n,), index, device=device)
            point, inward, normal, heading = world_site(state, choice, settings["grip_depth"])
            xy, yaw = standoff_pose(point, heading, settings["standoff"])
            # Base frame at the stand-off, level, so the check does not depend on the current pose.
            frame = torch.cat((planar(torch.cat((xy, torch.zeros_like(xy[:, :1])), -1)),
                               torch.stack((torch.zeros_like(yaw),) * 2 + ((yaw / 2).sin(), (yaw / 2).cos()), -1)), -1)
            frame[:, 2] = base[:, 2]
            _, error = ik.solve(seed.expand(n, 6), to_base(frame, point),
                                to_base(frame, inward, position=False),
                                to_base(frame, normal, position=False))
            xy, heading, error, picking_base = xy[ids], heading[ids], error[ids], base[ids]
            to_standoff = xy - picking_base[:, :2]
            approach = torch.atan2(to_standoff[:, 1], to_standoff[:, 0])
            misalign = wrap(heading - approach).abs()
            misalign = torch.where(to_standoff.norm(dim=-1) < 0.3, torch.zeros_like(misalign), misalign)
            noise = settings["site_noise"][ids] * torch.randn(len(ids), device=device, generator=generator)
            score = (misalign + noise
                     + torch.where(error > 0.03, torch.full_like(error, 1e3), torch.zeros_like(error))
                     + torch.where(allowed[:, index], torch.zeros_like(error), torch.full_like(error, 1e6)))
            scores.append(score)
        site[ids] = torch.stack(scores, -1).argmin(-1)
        for world in ids.tolist():
            site_log[world].append(sites[int(site[world])].name)

    def enter(mask, new_phase):
        phase[mask] = new_phase
        phase_steps[mask] = 0

    output = env.reset()
    carry = learner_reset(controller, output)
    viewer = None
    if args.viewer == "mp4":
        viewer = Mp4ViewerConfig(path=str(out / "run.mp4")).build(env)
        viewer.set_model(env.model)
        viewer.set_world_offsets(viewer_world_offsets(env.config.terrain, n))

    def record(step: int) -> None:
        if viewer is not None:
            viewer.begin_frame(step * dt)
            viewer.log_state(env.state)
            viewer.end_frame()

    record(0)
    select_sites(output["physical_state"], torch.ones(n, dtype=torch.bool, device=device))
    goal = spec.initial_goal(env)
    start_distance = (goal - chair_frame(output["physical_state"])[0][:, :2]).norm(dim=-1)
    if args.save_trajectories:
        reader = spec.reader(env)
        layout = layout_from_blocks(reader(output, goal))
    print(f"{n} worlds: chair {start_distance.mean():.2f} m from its goal on average")
    steps = 0
    bar = tqdm(total=args.steps, desc=desc, unit="step", leave=False, dynamic_ncols=True)
    try:
        for step in range(args.steps):
            bar.update(1)
            state = output["physical_state"]
            if frames is not None:
                frames.record(output, step)
            base = state["robot", "body_pose_w"][:, base_body]
            wrist = state["robot", "body_pose_w"][:, wrist_body]
            joints = state["robot", "joint_pos"]
            yaw = quat_yaw(base[:, 3:7])
            chair_position, chair_quat = chair_frame(state)
            tilt = torch.acos((1 - 2 * (chair_quat[:, 0] ** 2 + chair_quat[:, 1] ** 2)).clamp(-1, 1))
            measured = wrist[:, :3] + quat_rotate(wrist[:, 3:7], arm.center.expand(n, 3))
            to_goal = goal - chair_position[:, :2]
            touching = state["chair_touch", "loaded"].float()
            active = phase < DONE
            max_tilt = torch.where(active, torch.maximum(max_tilt, tilt), max_tilt)
            touch_steps += touching

            # --- transitions -------------------------------------------------
            # A reset output has no ending flags; every step output has them.
            ended = active & (
                output["terminated"].reshape(-1) if "terminated" in output.keys() else False
            )
            for world in ended.nonzero().flatten().tolist():
                fail_reason[world] = "robot fell"
            enter(ended, FAIL)
            toppled = (tilt > MAX_TILT) & active & ~ended
            for world in toppled.nonzero().flatten().tolist():
                fail_reason[world] = f"chair toppled during {PHASES[int(phase[world])]}"
            enter(toppled, FAIL)

            point, inward, normal, heading = world_site(state, site, settings["grip_depth"])
            target_xy, target_yaw = standoff_pose(point, heading, settings["standoff"])
            base_error = target_xy - base[:, :2]
            yaw_error = wrap(target_yaw - yaw)
            arrived = (base_error.norm(dim=-1) < 0.06) & (yaw_error.abs() < 0.1)
            go = (phase == APPROACH) & arrived & ((retries == 0) | (phase_steps * dt >= BACK_OFF_TIME))
            enter(go, PREGRASP)
            pregrasp_from[go] = measured[go]
            # Pre-grasp legs: level over the pre-grasp point, then down to it.
            first_pre = point - settings["pregrasp"][:, None] * inward
            first_hover = torch.cat((first_pre[:, :2], measured[:, 2:3].maximum(first_pre[:, 2:3])), -1)
            legs = torch.stack(((first_hover - measured).norm(dim=-1), (first_pre - first_hover).norm(dim=-1)), -1)
            transfer[go] = (legs / TRANSFER_SPEED).clamp(min=0.3)[go]
            slow = (phase == APPROACH) & (phase_steps * dt > 12.0)
            for world in slow.nonzero().flatten().tolist():
                fail_reason[world] = "approach timed out"
            enter(slow, FAIL)

            pre_point = point - settings["pregrasp"][:, None] * inward
            pre_error = (measured - pre_point).norm(dim=-1)
            # Reach only once the gripper has held the pre-grasp point for a while,
            # so the sag offset has settled: an unsettled one sends the jaw onto the plate.
            on_point = (phase == PREGRASP) & (phase_steps * dt >= transfer.sum(-1)) & (pre_error < 0.015)
            settled_steps = torch.where(on_point, settled_steps + 1, torch.zeros_like(settled_steps))
            reach = settled_steps * dt >= SETTLE_TIME
            pregrasp_start[reach] = pre_point[reach]
            enter(reach, REACH)

            grip_error = (measured - point).norm(dim=-1)
            reached = (phase == REACH) & (phase_steps * dt >= settings["reach_time"]) & (grip_error < 0.025)
            enter(reached, CLOSE)

            finger_q = joints[:, finger_joint]
            finger_touch = touching[:, finger_body] > 0
            closed = (phase == CLOSE) & (phase_steps * dt >= CLOSE_TIME + 0.2)
            holding = closed & finger_touch & (finger_q < GRIPPER_CLOSED - 0.06)
            grasped_at = torch.where(holding & grasped_at.isnan(), (step * dt) * torch.ones_like(grasped_at), grasped_at)
            if bool(holding.any()):
                # Raise the commanded grip straight up by ``lift``, keeping its orientation.
                center, pointing, jaw = arm.grasp_pose(q_arm)
                lift = torch.stack((torch.zeros_like(settings["lift"]),) * 2 + (settings["lift"],), -1)
                q_hold, _ = ik.solve(q_arm, center + lift, pointing, jaw)
                hold_q[holding] = q_hold[holding]
                hold_yaw[holding] = yaw[holding]
            enter(holding, DRAG)

            missed = (closed & ~holding) | (((phase == PREGRASP) | (phase == REACH)) & (phase_steps * dt > 6.0))
            lost = (phase == DRAG) & (grip_error > 0.10 + settings["lift"])
            delivered = (phase == DRAG) & (to_goal.norm(dim=-1) < GOAL_TOLERANCE)
            delivered_at = torch.where(delivered & delivered_at.isnan(), (step * dt) * torch.ones_like(delivered_at), delivered_at)
            enter(delivered, LOWER)
            # Set the chair back on all four legs before letting go: a chair
            # released while tilted on its far legs keeps falling.
            settled = (phase == LOWER) & (((phase_steps * dt >= 0.5) & (tilt < math.radians(3.0)))
                                          | (phase_steps * dt >= 2.0))
            enter(settled, RELEASE)
            drag_slow = (phase == DRAG) & (phase_steps * dt > 45.0)
            for world in drag_slow.nonzero().flatten().tolist():
                fail_reason[world] = "drag timed out"
            enter(drag_slow, FAIL)

            retry = missed | lost
            retries += retry.long()
            exhausted = retry & (retries > args.retries)
            for world in exhausted.nonzero().flatten().tolist():
                fail_reason[world] = "lost the grip" if bool(lost[world]) else "missed the grasp"
            enter(exhausted, FAIL)
            again = retry & ~exhausted
            # Retries keep the world's original strategy sample and exact site.
            for world in again.nonzero().flatten().tolist():
                site_log[world].append(sites[int(site[world])].name)
            enter(again, APPROACH)

            # The final retreat backs off after the gripper opens, and only
            # finishes once every robot link has been clear of the chair for
            # RETREAT_CLEAR_TIME continuously.
            retreating = (phase == RELEASE) & (phase_steps * dt >= RELEASE_OPEN_TIME)
            clear = retreating & ~touching.bool().any(dim=-1)
            clear_steps = torch.where(clear, clear_steps + 1, torch.zeros_like(clear_steps))
            released = (phase == RELEASE) & (clear_steps * dt >= RETREAT_CLEAR_TIME)
            enter(released, DONE)

            # --- commands --------------------------------------------------
            gravity = quat_rotate_inverse(base[:, 3:7], torch.tensor((0.0, 0.0, -GRAVITY), device=device).expand(n, 3))
            velocity = torch.zeros(n, 3, device=device)
            finger_target = torch.full((n,), GRIPPER_OPEN, device=device)
            arm_target = stow.expand(n, 6).clone()

            walking = (phase == APPROACH) | (phase == PREGRASP) | (phase == REACH) | (phase == CLOSE)
            local = quat_rotate_inverse(base[:, 3:7], planar(torch.cat((base_error, torch.zeros_like(base_error[:, :1])), -1)))[:, :2]
            speed = torch.where(phase == APPROACH, settings["walk_speed"], torch.full_like(yaw, 0.3))
            planar_cmd = 1.5 * local
            scale = (speed / planar_cmd.norm(dim=-1).clamp_min(1e-6)).clamp(max=1.0)
            planar_cmd = planar_cmd * scale[:, None]
            velocity = torch.where(walking[:, None], torch.cat((planar_cmd, (1.5 * yaw_error)[:, None]), -1), velocity)

            # Arm: IK toward the pre-grasp point, then along the approach line to the grip.
            fraction = (phase_steps * dt / settings["reach_time"]).clamp(max=1.0)
            # Pre-grasp: level at the stowed height over the pre-grasp point, then down.
            elapsed = phase_steps * dt
            hover = torch.cat((pre_point[:, :2], pregrasp_from[:, 2:3].maximum(pre_point[:, 2:3])), -1)
            first = (elapsed / transfer[:, 0]).clamp(max=1.0)[:, None]
            second = ((elapsed - transfer[:, 0]) / transfer[:, 1]).clamp(0.0, 1.0)[:, None]
            pre_path = torch.where((elapsed < transfer[:, 0])[:, None],
                                   pregrasp_from + first * (hover - pregrasp_from),
                                   hover + second * (pre_point - hover))
            arm_goal = torch.where((phase == PREGRASP)[:, None], pre_path,
                                   torch.where((phase == REACH)[:, None],
                                               pregrasp_start + fraction[:, None] * (point - pregrasp_start), point))
            # Closing holds the joints reached: tracking the chair's edge while the
            # jaws pinch it would follow any tilt the pinch starts and amplify it.
            reaching = (phase == PREGRASP) | (phase == REACH)
            q_ik, ik_error = ik.solve(q_arm, to_base(base, arm_goal),
                                      to_base(base, inward, position=False),
                                      to_base(base, normal, position=False),
                                      offset=arm.gravity_offset(torch.cat((q_arm, joints[:, finger_joint, None]), -1), gravity))
            q_arm = torch.where(reaching[:, None], q_ik, q_arm)
            max_error = torch.where(reaching, torch.maximum(max_error, ik_error), max_error)
            arm_target = torch.where((reaching | (phase == CLOSE))[:, None], q_arm, arm_target)
            finger_target = torch.where(phase == CLOSE,
                                        GRIPPER_OPEN + (GRIPPER_CLOSED - GRIPPER_OPEN) * (phase_steps * dt / CLOSE_TIME).clamp(max=1.0),
                                        finger_target)

            # Drag: hold the grip fixed on the base and walk the chair toward its goal.
            dragging = phase == DRAG
            chair_velocity = to_goal * (settings["drag_speed"] / to_goal.norm(dim=-1).clamp_min(1e-6)).clamp(max=1.5)[:, None]
            chair_velocity = torch.where((to_goal.norm(dim=-1) < 0.4)[:, None],
                                         chair_velocity * (to_goal.norm(dim=-1) / 0.4)[:, None], chair_velocity)
            chair_velocity = chair_velocity * (phase_steps * dt / DRAG_RAMP).clamp(max=1.0)[:, None]
            drag_local = quat_rotate_inverse(base[:, 3:7], planar(torch.cat((chair_velocity, torch.zeros_like(yaw[:, None])), -1)))[:, :2]
            drag_cmd = torch.cat((drag_local, (1.5 * wrap(hold_yaw - yaw))[:, None]), -1)
            velocity = torch.where(dragging[:, None], drag_cmd, velocity)
            arm_target = torch.where(dragging[:, None], hold_q, arm_target)
            finger_target = torch.where(dragging, torch.full_like(finger_target, GRIPPER_CLOSED), finger_target)

            # A regrasp first opens and steps back with the arm where it was.
            backing = (phase == APPROACH) & (retries > 0) & (phase_steps * dt < BACK_OFF_TIME)
            arm_target = torch.where(backing[:, None], q_arm, arm_target)
            velocity = torch.where(backing[:, None], torch.tensor((-0.3, 0.0, 0.0), device=device).expand(n, 3), velocity)

            # Lower and release: the arm returns to the unlifted grip pose, closed,
            # then opens there and stays while the base backs the open gripper off
            # the edge into the contact-free final retreat; stowing any earlier
            # sweeps the jaws up through the plate.
            lowering = phase == LOWER
            releasing = phase == RELEASE
            arm_target = torch.where((lowering | releasing)[:, None], q_arm, arm_target)
            finger_target = torch.where(lowering, torch.full_like(finger_target, GRIPPER_CLOSED), finger_target)
            velocity = torch.where((releasing & (phase_steps * dt >= RELEASE_OPEN_TIME))[:, None],
                                   torch.tensor((-0.3, 0.0, 0.0), device=device).expand(n, 3), velocity)

            # Gravity feedforward: offset the joint targets so the drives hold the
            # arm where IK put it. It is part of the command, so it is in the action.
            joint_goal = torch.cat((arm_target, finger_target[:, None]), -1)
            arm_command = torch.cat((arm_target + arm.gravity_offset(joint_goal, gravity), finger_target[:, None]), -1)
            row = commands.apply(carry.clone(), velocity, arm_command)
            if args.save_trajectories:
                observation = flatten_blocks(reader(output, goal), layout)
                observations.append(observation.detach().cpu())
                action_steps.append(commands.action(row).detach().cpu())
                valid_steps.append((phase < DONE).detach().cpu())
            output = env.step_(controller.act(row, deterministic=True))["next"]
            carry = output.select(*carry.keys())
            phase_steps += 1
            steps = step + 1
            record(steps)
            if not bool((phase < DONE).any()):
                break
    finally:
        bar.close()
        if viewer is not None:
            viewer.close()
        if frames is not None:
            frames.close(steps)

    task_metrics = spec.metrics(output, env.mdp_state, goal)
    success = task_metrics["success"] & (phase == DONE)
    final_distance = task_metrics["final_distance"]
    worlds = []
    for world in range(n):
        worlds.append({
            "world": world,
            "settings": {name: float(value[world]) for name, value in settings.items()},
            "strategy": strategy_names[int(strategy_index[world])],
            "sites": site_log[world],
            "site": sites[int(site[world])].name,
            "grasps": "leg" if bool(site_post[int(site[world])]) else "plate",
            "success": bool(success[world]),
            "phase": PHASES[int(phase[world])],
            "fail_reason": fail_reason[world] or None,
            "retries": int(retries[world]),
            "grasped_s": float(grasped_at[world]),
            "delivered_s": float(delivered_at[world]),
            "start_distance": float(start_distance[world]),
            "final_distance": float(final_distance[world]),
            "max_tilt_deg": math.degrees(float(max_tilt[world])),
            "max_ik_error": float(max_error[world]),
            "contact_share": {
                link_names[i]: float(touch_steps[world, i] / steps)
                for i in range(len(link_names)) if float(touch_steps[world, i]) > 0
            },
        })
    by_site = {}
    for row in worlds:
        if row["sites"]:
            by_site.setdefault(row["sites"][-1], []).append(row["success"])
    terciles = {}
    for name in SETTINGS:
        ordered = sorted(worlds, key=lambda row: row["settings"][name])
        third = max(1, len(ordered) // 3)
        groups = (ordered[:third], ordered[third:-third] or ordered[third:], ordered[-third:])
        terciles[name] = [
            {"range": [g[0]["settings"][name], g[-1]["settings"][name]],
             "success_rate": sum(r["success"] for r in g) / len(g)} for g in groups if g
        ]
    reasons = {}
    for row in worlds:
        if not row["success"]:
            key = row["fail_reason"] or f"unfinished ({row['phase']})"
            reasons[key] = reasons.get(key, 0) + 1
    results = {
        "task": spec.name,
        "seed": args.seed,
        "checkpoint": checkpoint.name,
        "history": args.history,
        "site_portions": {
            name: float(weight)
            for name, weight in zip(strategy_names, strategy_weights.tolist())
        },
        "num_envs": n,
        "steps": steps,
        "seconds": steps * dt,
        "summary": {
            "success_rate": float(success.float().mean()),
            "strategy_counts": {
                name: int((strategy_index == index).sum())
                for index, name in enumerate(strategy_names)
            },
            "by_last_site": {k: {"worlds": len(v), "success_rate": sum(v) / len(v)} for k, v in sorted(by_site.items())},
            "failures": reasons,
            "settings_terciles": terciles,
        },
        "worlds": worlds,
    }
    write_results(out / "results.json", results)
    archive = None
    if args.save_trajectories and observations:
        archive = {
            "task": spec.name,
            "layout": layout,
            "site_portions": {
                name: float(weight)
                for name, weight in zip(strategy_names, strategy_weights.tolist())
            },
            "observation": torch.stack(observations, 1),
            "action": torch.stack(action_steps, 1),
            "valid": torch.stack(valid_steps, 1),
            "joint_names": tuple(joint_names),
            "action_fields": tuple(commands.fields),
            "control_dt": float(dt),
        }
        if write_trajectory:
            successful = success.cpu().nonzero().flatten()
            if len(successful):
                torch.save(_select_archive(archive, successful), out / "trajectories.pt")
    if viewer is not None:
        frame_strip(out / "run.mp4", out / "strip.jpg")

    print(f"success {int(success.sum())}/{n} ({float(success.float().mean()):.0%}) in {steps * dt:.1f} s")
    for name, entry in results["summary"]["by_last_site"].items():
        print(f"  {name:13s} {entry['worlds']:3d} worlds  {entry['success_rate']:.0%}")
    for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  failed: {reason} x{count}")
    print(f"results: {out}/")
    return {
        "success": success.cpu(), "steps": steps, "n": n,
        "results": results, "trajectory": archive,
    }


_ARCHIVE_KEYS = ("observation", "action", "valid")
_ARCHIVE_METADATA = ("task", "layout", "site_portions", "joint_names", "action_fields", "control_dt")


def _select_archive(archive: dict, ids: torch.Tensor) -> dict:
    """Keep only selected worlds from one batch's trajectory archive."""
    selected = dict(archive)
    for key in _ARCHIVE_KEYS:
        selected[key] = archive[key][ids]
    return selected


def _merge_archives(chunks: list[dict], *, total_attempts: int, batches: int) -> dict:
    """Pad batches to a common length and concatenate their successful trials."""
    if not chunks:
        raise ValueError("No trajectory chunks to merge")
    max_steps = max(chunk["observation"].shape[1] for chunk in chunks)

    def pad(tensor: torch.Tensor) -> torch.Tensor:
        missing = max_steps - tensor.shape[1]
        if missing == 0:
            return tensor
        return torch.cat((tensor, tensor.new_zeros(
            (tensor.shape[0], missing, *tensor.shape[2:])
        )), 1)

    first = chunks[0]
    for chunk in chunks[1:]:
        for key in _ARCHIVE_METADATA:
            if chunk[key] != first[key]:
                raise ValueError(f"Trajectory chunks disagree on {key!r}")
    merged = {key: first[key] for key in _ARCHIVE_METADATA}
    for key in _ARCHIVE_KEYS:
        merged[key] = torch.cat([pad(chunk[key]) for chunk in chunks], 0)
    merged["total_attempts"] = total_attempts
    merged["batches"] = batches
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?", default=None,
                        help="frozen SpotArmLoco checkpoint (defaults to the task controller)")
    parser.add_argument("--history", type=int, default=1,
                        help="controller observation history length "
                             "(1 for checkpoint_005000.pt, 4 for checkpoint_002000.pt)")
    parser.add_argument("--num-envs", type=int, default=16,
                        help="number of parallel worlds/trials per batch")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False,
                        help="make the simulator repeat bit for bit from run to run")
    parser.add_argument("--retries", type=int, default=2, help="regrasps allowed before failing")
    parser.add_argument("--viewer", choices=("none", "mp4"), default="mp4")
    parser.add_argument("--cameras", choices=("none", "rgb", "depth", "rgbd"), default="none",
                        help="mount head and wrist cameras and record their frames")
    parser.add_argument("--save-trajectories", action="store_true")
    parser.add_argument("--site-portions", "--portions", "--strategy-portions",
                        dest="site_portions", default=None,
                        help="comma-separated strategy portions, e.g. "
                             "'seat_front=1' for one strategy or 'seat_front=0.5,leg=0.5'; "
                             "exact site names plus plate/seat/leg, fractions or %")
    parser.add_argument("--total-success", type=int, default=None,
                        help="keep running batches until this many successful trials are collected")
    parser.add_argument("--out", default="recordings/chair_fsm")
    args = parser.parse_args()
    if args.history < 1:
        parser.error("--history must be at least 1")
    try:
        parse_site_portions(args.site_portions, chair_sites(CHAIR))
    except ValueError as exc:
        parser.error(str(exc))
    root = Path(args.out) / f"seed{args.seed}"
    if args.total_success is None:
        run_batch(args, root)
        return
    if args.total_success < 1:
        parser.error("--total-success must be at least 1")

    root.mkdir(parents=True, exist_ok=True)
    chunks = []
    collected = attempted = batches = 0
    with tqdm(total=args.total_success, desc="successful trials", unit="trial",
              dynamic_ncols=True) as success_bar:
        while collected < args.total_success:
            batch_args = argparse.Namespace(**vars(args))
            batch_args.seed = args.seed + batches
            batch_args.save_trajectories = True
            batch_out = root / "batches" / f"batch_{batches:03d}"
            tqdm.write(f"=== batch {batches} seed {batch_args.seed} ===")
            result = run_batch(
                batch_args, batch_out, write_trajectory=False, desc=f"batch {batches}",
            )
            attempted += result["n"]
            ids = result["success"].nonzero().flatten()
            ids = ids[:args.total_success - collected]
            if len(ids):
                chunks.append(_select_archive(result["trajectory"], ids))
                collected += len(ids)
                success_bar.update(len(ids))
            tqdm.write(f"batch {batches}: total success {collected}/{args.total_success}")
            batches += 1

    if chunks:
        merged = _merge_archives(chunks, total_attempts=attempted, batches=batches)
        torch.save(merged, root / "trajectories.pt")
    else:
        merged = {"total_attempts": attempted, "batches": batches}
    write_results(root / "results.json", {
        "task": SpotDragChair().name,
        "seed": args.seed,
        "checkpoint": Path(args.checkpoint or SpotDragChair().controller).name,
        "history": args.history,
        "num_envs": args.num_envs,
        "target_success": args.total_success,
        "total_success": collected,
        "total_attempts": attempted,
        "batches": batches,
        "batch_dirs": [f"batches/batch_{index:03d}" for index in range(batches)],
    })
    print(f"collected {collected} successful trials from {attempted} attempts in {batches} batches")
    print(f"trajectories: {root / 'trajectories.pt'}")


if __name__ == "__main__":
    main()
    # Skip interpreter teardown: collecting Warp's and Newton's module objects
    # takes seconds and does nothing; every output is already written.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
