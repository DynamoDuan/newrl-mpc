"""Stand a toppled cone or tire back up by planning a frozen controller's commands.

Both tasks follow the same recipe. The FSM approaches and reaches the object.
MPC manipulates it until release. A stationary hold verifies success. Renewed
contact or tilt returns control to MPC. Use --recipe mpc to skip the approach
in a single-world run. The batch launchers use their vectorized FSM and MPC.

For the tire, the default approach samples an inner-rim or outer-rim surface
point within 20 degrees of the tire-centre-to-robot line. The inner rim point
is inset radially into the tire hole (--tire-inner-rim-inset) and the gripper
descends inside the hole by a sampled depth; the outer rim hovers above the
top sidewall by a sampled clearance. Both the inner depth and outer clearance
are sampled uniformly from --tire-hover-height-min to --tire-hover-height-max
(or fixed with --tire-hover-height). The approach is sequential: first raise the arm to stow, walk the base to the
stand-off while the arm stays stowed, then move/descend the EEF to the sampled
rim target (over the hole, then down into it for inner rim) before handing
directly to MPC. MPC adds a smooth hinge penalty on gripper contact force above
180 N (--impact-force-limit / --impact-force-weight). Select a rim with
--tire-rim inner|outer|both, or use legacy for the previous insertion FSM.

Writes, under ``--out/<task>_seed<seed>/``:

* ``results.json``: the run's summary and per-step series (upright error,
  gripper distance, commands, contacts) and the planner's stage timings;
* ``run.mp4`` and ``strip.jpg``, the video and five frames from it;
* ``paths.svg``: base and object paths with every plan's predicted object path;
* ``trajectories.pt`` with ``--save-trajectories``: a BC shard for accepted runs.

With ``--total-success N``, one persistent environment/planner collects accepted
trajectories until N are stored, verifying a continuous upright, contact-free
hold after arm contact. BC traces include the entire verified hold.

Use the batch command for parallel cone MPC or diverse tire MPC. It runs the
task launcher with its tested settings, including the one-second release hold.
Tire batches verify contact and lateral travel and split the count equally.

    python scripts/plan_upright.py batch CHECKPOINT --task tire --count 2000
    python scripts/plan_upright.py batch CHECKPOINT --task cone --gpus 0,1
    python scripts/plan_upright.py CHECKPOINT --task cone --steps 750 --seed 0
    python scripts/plan_upright.py CHECKPOINT --task cone --recipe fsm+mpc --save-trajectories
    python scripts/plan_upright.py CHECKPOINT --task cone --recipe fsm+mpc --total-success 2000
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
from newrl.algos.common.replay import (
    ReplayBuffer,
    compact_observations,
    rollout_row,
)
from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.core.env import StatefulEnvironment
from newrl.core.mdp import RewardGroup
from newrl.mdp.rewards import UndesiredContact
from newrl.sensors import ContactSensorConfig
from newrl.tasks.manipulation.upright import (
    UprightMDP,
    axis_height,
    upright_error,
)
from newrl.tasks.spot import (
    SpotUprightCone,
    SpotUprightTire,
    flatten_blocks,
    layout_from_blocks,
)
from newrl.tasks.upright import SpotArmConeUpright, SpotArmTireUpright
from newrl.utils.config import runtime_field
from newrl.utils.math import quat_from_yaw, quat_mul, quat_rotate
from newrl.visualizations.configs import Mp4ViewerConfig, viewer_world_offsets
from tensordict import TensorDict

from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.command_planner import CommandMPC, CommandMPCConfig, format_timings
from newrl_mpc.overlay import write_path_svg
from newrl_mpc.report import frame_strip, write_results
from newrl_mpc.spot import spot_channels
from newrl_mpc.upright_fsm import Approach, TireApproach
from newrl_mpc.upright_success import ReleaseHold

TASKS = {"cone": SpotArmConeUpright, "tire": SpotArmTireUpright}
SPECS = {"cone": SpotUprightCone(), "tire": SpotUprightTire()}
SOLVED = 0.1
"""SUMO's success tolerance on the upright error."""


@dataclass
class RandomizedUprightMDP(UprightMDP):
    """UprightMDP with small perturbations around the nominal reset pose.

    The base task already samples the object from the robot's reset pose and
    adds robot reset noise from ``seed``. These extra amplitudes perturb
    around that specific reset, as in the original upright FSM collector, so
    a seed anchors a reset neighborhood instead of a single deterministic
    layout.
    """

    robot_xy_noise: float = 0.05
    robot_yaw_noise: float = 0.10
    object_xy_noise: float = 0.08
    object_yaw_noise: float = 0.10
    object_tilt_noise: float = 0.05
    perturb_seed: int = 0

    def prepare_reset(self, mdp_state, ids):
        state, poses = super().prepare_reset(mdp_state, ids)
        pose = poses[self.entity]
        samples, rng = self._uniform(
            state["reset_rng"][ids],
            8,
            pose["root_pose"].dtype,
        )
        state["reset_rng"][ids] = rng
        if self.perturb_seed:
            shift = (self.perturb_seed * 0.6180339887498949) % 1.0
            samples = torch.frac(samples + shift)
        centered = 2.0 * samples - 1.0

        root = pose["root_pose"].clone()
        root[:, 0] += centered[:, 0] * self.robot_xy_noise
        root[:, 1] += centered[:, 1] * self.robot_xy_noise
        root[:, 3:7] = quat_mul(
            quat_from_yaw(centered[:, 2] * self.robot_yaw_noise),
            root[:, 3:7],
        )
        poses[self.entity] = pose.clone(False).set("root_pose", root)

        if self.object_entity in poses:
            object_pose = poses[self.object_entity]
            obj = object_pose["root_pose"].clone()
            obj[:, 0] += centered[:, 3] * self.object_xy_noise
            obj[:, 1] += centered[:, 4] * self.object_xy_noise
            yaw = centered[:, 5] * self.object_yaw_noise
            tilt = centered[:, 6] * self.object_tilt_noise
            axis_angle = math.pi * samples[:, 7]
            axis = torch.stack(
                (
                    axis_angle.cos(),
                    axis_angle.sin(),
                    torch.zeros_like(axis_angle),
                ),
                -1,
            )
            q_tilt = torch.cat(
                (
                    axis * (tilt / 2).sin()[:, None],
                    (tilt / 2).cos()[:, None],
                ),
                -1,
            )
            obj[:, 3:7] = quat_mul(
                q_tilt,
                quat_mul(quat_from_yaw(yaw), obj[:, 3:7]),
            )
            obj[:, 3:7] = obj[:, 3:7] / obj[:, 3:7].norm(dim=-1, keepdim=True)
            obj[:, 2] = state["spawn_height"][ids, 0] + self._clearance(obj[:, 3:7])
            poses[self.object_entity] = object_pose.clone(False).set("root_pose", obj)
        return state, poses


@dataclass(frozen=True)
class GripperContactReward:
    """Reward the gripper body making contact with the object."""

    sensor: str
    weight: float
    _num_bodies: int | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "loaded")})

    @property
    def range(self) -> tuple[float, float]:
        maximum = 0.0 if self._num_bodies is None else self.weight * self._num_bodies
        return (0.0, maximum)

    def _initialize(self, scene):
        scene.resolve_physical_fields(self.physical_fields)
        return replace(
            self,
            _num_bodies=scene.sensors[self.sensor].body_ids.shape[-1],
        )

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        loaded = physical_state[self.sensor, "loaded"]
        return self.weight * loaded.sum(dim=-1, keepdim=True).float()


@dataclass(frozen=True)
class GripperImpactPenalty:
    """Penalize gripper-object contact force above a threshold, capped per step."""

    sensor: str
    weight: float = 1.0
    threshold: float = 180.0

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "force_w")})

    @property
    def range(self) -> tuple[float, float]:
        return (-self.weight, 0.0)

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        force = physical_state[self.sensor, "force_w"]
        magnitude = force.reshape(force.shape[0], -1, 3).norm(dim=-1)
        excess = ((magnitude - self.threshold) / self.threshold).clamp(0.0, 1.0)
        penalty = excess.square().amax(dim=-1, keepdim=True)
        return -self.weight * penalty


def _merge_trajectories(
    paths: list[Path],
    *,
    total_attempts: int,
    batches: int,
) -> dict:
    """Pad accepted shards to a common length and concatenate them."""
    metadata = ("task", "layout", "joint_names", "action_fields", "control_dt")
    first = torch.load(paths[0], map_location="cpu", weights_only=False)
    observations, actions, valids = [], [], []
    max_steps = 0
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=False)
        for key in metadata:
            if shard.get(key) != first.get(key):
                raise ValueError(f"{path}: {key} differs from {paths[0]}")
        observation = shard["observation"].float()
        action = shard["action"].float()
        valid = shard["valid"].bool()
        if observation.ndim != 3 or action.ndim != 3 or valid.ndim != 2:
            raise ValueError(f"{path}: invalid trajectory shard shapes")
        max_steps = max(max_steps, observation.shape[1])
        observations.append(observation)
        actions.append(action)
        valids.append(valid)

    traces = sum(observation.shape[0] for observation in observations)
    observation = observations[0].new_zeros(
        (traces, max_steps, observations[0].shape[-1])
    )
    action = actions[0].new_zeros((traces, max_steps, actions[0].shape[-1]))
    valid = valids[0].new_zeros((traces, max_steps), dtype=torch.bool)
    offset = 0
    for obs, act, val in zip(observations, actions, valids, strict=True):
        count, steps = obs.shape[:2]
        observation[offset : offset + count, :steps] = obs
        action[offset : offset + count, :steps] = act
        valid[offset : offset + count, :steps] = val
        offset += count

    merged = {key: first[key] for key in metadata}
    merged.update(
        observation=observation,
        action=action,
        valid=valid,
        total_attempts=total_attempts,
        batches=batches,
    )
    return merged


class UprightRecipe:
    """Per-episode command selection shared by cone and tire single-world runs."""

    def __init__(self, executor, planner, approach: Approach | None):
        self.executor = executor
        self.planner = planner
        self.approach = approach
        self.commands = None
        self.cursor = 0
        self.wait_command = None
        self.predicted = []

    @property
    def phase(self) -> str:
        if self.wait_command is not None:
            return "wait"
        return self.approach.phase if self.approach else "mpc"

    @property
    def started_mpc(self) -> bool:
        return self.commands is not None

    def command(self, output, step: int, holding: bool):
        """Return the next command, or None if the approach failed."""
        if holding:
            return self._hold(output)
        if self.approach and self.approach.phase != "mpc":
            command = self._approach(output, step)
            if self.approach.phase != "mpc":
                return command
        return self._manipulate(output)

    def _approach(self, output, step):
        fsm = self.approach
        command = fsm.step(output, self.planner.current(output["mdp_state"]))
        if fsm.phase == "fail":
            return None
        if fsm.phase == "mpc":
            fsm.info.update(
                handoff_step=step, handoff_s=step * self.executor.control_dt
            )
            return None
        fsm.phase_steps += 1
        return command.clamp(self.planner.lower, self.planner.upper)

    def _manipulate(self, output):
        if self.wait_command is not None:
            # A failed hold invalidates the plan made before release.
            self.wait_command = None
            self.planner.reset()
            self.commands = None
        if self.commands is None or self.cursor == len(self.commands):
            sim, checkpoint = self.executor.snapshot()
            self.commands, _ = self.planner.plan(sim, checkpoint, output)
            self.cursor = 0
            if self.planner.predicted is not None:
                self.predicted.append(
                    [(float(x), float(y)) for x, y in self.planner.predicted]
                )
        command = self.commands[self.cursor]
        self.cursor += 1
        return command

    def _hold(self, output):
        if self.wait_command is None:
            self.wait_command = self.planner.current(output["mdp_state"]).clone()
            self.wait_command[:3] = 0
        return self.wait_command


class UprightRunner:
    """One executor and planner, reused across collection episodes."""

    def __init__(
        self,
        args: argparse.Namespace,
        out: Path | None = None,
        *,
        collection: bool = False,
        worlds: int = 1,
        measure_contact: bool = False,
    ) -> None:
        self.args = args
        self.collection = collection
        self.out = out

        outputs = (
            ()
            if collection
            else {
                "none": (),
                "rgb": ("rgb",),
                "depth": ("depth",),
                "rgbd": ("rgb", "depth"),
            }[args.cameras]
        )
        self.spec = SPECS[args.task]
        self.touch_sensor = self.spec.touch_sensor
        task = TASKS[args.task](
            history=args.history,
            episode_steps=args.steps + 1,
            cameras=outputs,
        )
        task.mdp.seed = args.seed
        task.object_seed = args.seed
        task.num_envs = worlds
        values = {
            name: getattr(task.mdp, name)
            for name in (f.name for f in fields(task.mdp) if f.init)
        }
        task = replace(
            task,
            mdp=RandomizedUprightMDP(
                **values,
                robot_xy_noise=args.robot_xy_noise,
                robot_yaw_noise=args.robot_yaw_noise,
                object_xy_noise=args.object_xy_noise,
                object_yaw_noise=args.object_yaw_noise,
                object_tilt_noise=args.object_tilt_noise,
                perturb_seed=args.random_seed,
            ),
        )
        # All robot-object contacts for reporting, plus separate non-arm and
        # gripper sensors for the FSM gate and MPC contact penalty. Sensor
        # history is part of the simulator checkpoint, so the planner's model
        # carries the same sensors.
        task = replace(
            task,
            sensors={
                **task.sensors,
                self.touch_sensor: ContactSensorConfig(
                    "robot",
                    ".*",
                    counterpart="object",
                    track_contact_pose=measure_contact,
                ),
                "body_object_touch": ContactSensorConfig(
                    "robot",
                    r"^(?!arm_).*",
                    counterpart="object",
                ),
                "gripper_touch": ContactSensorConfig(
                    "robot",
                    "arm_link_fngr",
                    counterpart="object",
                ),
            },
        )
        goal = task.mdp.rewards["goal"]
        terms = dict(goal.terms)
        proximity_weight = (
            args.proximity_weight
            if args.proximity_weight is not None
            else (0.6 if args.task == "cone" else None)
        )
        if proximity_weight is not None:
            terms["gripper_proximity"] = replace(
                terms["gripper_proximity"],
                weight=proximity_weight,
            )
        if hasattr(terms.get("uprightness"), "weight"):
            terms["uprightness"] = replace(
                terms["uprightness"],
                weight=args.uprightness_weight,
            )
        task.mdp.rewards["goal"] = replace(goal, terms=terms)
        if args.body_contact_weight > 0:
            task.mdp.rewards["contact"] = RewardGroup(
                {
                    "undesired_body_contact": UndesiredContact(
                        sensor="body_object_touch",
                        weight=args.body_contact_weight,
                    ),
                }
            )
        if args.gripper_contact_weight > 0:
            task.mdp.rewards["gripper_contact"] = RewardGroup(
                {
                    "gripper_contact": GripperContactReward(
                        sensor="gripper_touch",
                        weight=args.gripper_contact_weight,
                    ),
                }
            )
        if args.task == "tire" and args.impact_force_weight > 0:
            task.mdp.rewards["impact"] = RewardGroup(
                {
                    "gripper_impact": GripperImpactPenalty(
                        sensor="gripper_touch",
                        weight=args.impact_force_weight,
                        threshold=args.impact_force_limit,
                    ),
                }
            )
        if args.fsm:
            task.output_mdp_fields = (
                *task.output_mdp_fields,
                "velocity_command",
                "arm_command",
            )
        task.output_physical_fields = tuple(
            dict.fromkeys(
                (
                    *task.output_physical_fields,
                    ("robot", "body_pose_w"),
                    ("robot", "body_twist_w"),
                    ("robot", "joint_pos"),
                    ("robot", "joint_vel"),
                    ("object", "body_pose_w"),
                    ("object", "body_twist_w"),
                    (self.touch_sensor, "loaded"),
                    ("body_object_touch", "loaded"),
                    ("gripper_touch", "loaded"),
                    *((("gripper_touch", "force_w"),) if args.task == "tire" else ()),
                )
            )
        )
        if measure_contact:
            task.output_physical_fields += tuple(
                (self.touch_sensor, name)
                for name in (
                    "force_w",
                    "current_contact_pose_valid",
                    "current_contact_pose_w",
                )
            )
        self.task = task
        self.executor = StatefulEnvironment(task)
        self.controller = load_controller(args.checkpoint, self.executor)
        robot = self.executor.scene.entities["robot"]
        (self.base_body,), _ = robot.find_bodies(task.mdp.root_body)
        (self.gripper_body,), _ = robot.find_bodies("arm_link_fngr")
        self.object_body = self.executor.scene.entities["object"].root_body_index(
            self.executor.model,
        )
        self.link_names = [name.rsplit("/", 1)[-1] for name in robot.body_names]
        self.is_arm = [name.startswith("arm_link_") for name in self.link_names]
        self.arm_mask = torch.tensor(self.is_arm, device=self.executor.device)
        self.non_arm_mask = ~self.arm_mask
        self.joint_names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
        self.mdp = task.mdp
        self.grip_point = dict(self.mdp.rewards["goal"].terms)[
            "gripper_proximity"
        ].point
        self.reader = (
            self.spec.reader(self.executor)
            if collection or args.save_trajectories
            else None
        )
        self.command_slices = {}
        cursor = 0
        for name, term in self.executor.mdp.observations["command"].terms:
            width = int(torch.Size(term.shape).numel())
            self.command_slices[name] = slice(cursor, cursor + width)
            cursor += width

        profile = not args.no_profile and not collection
        self.config = CommandMPCConfig(
            num_samples=worlds * args.draws + 1,
            horizon_steps=args.horizon_steps,
            max_iterations=args.passes,
            node_steps=10,
            ctrl_steps=args.ctrl_steps,
            path_entity="object",
            record_predicted_path=not collection,
            profile=profile,
            profile_environment=profile,
            seed=args.seed,
        )
        channels = spot_channels(
            velocity_rate_cost=args.velocity_rate_cost,
            arm_std=args.arm_std,
            arm_rate_cost=args.arm_rate_cost,
        )
        self.planner = CommandMPC(self.config, task, args.checkpoint, channels)

        (self.wrist_body,), _ = robot.find_bodies("arm_link_wr1")

        self.frames = None
        self.replay = None
        self.viewer = None
        if not collection:
            self.frames = (
                CameraRecorder(self.executor, out, args.steps) if outputs else None
            )
            self.replay = (
                ReplayBuffer(
                    args.steps,
                    self.executor.num_envs,
                    "cpu",
                    compact=compact_observations(self.executor),
                )
                if args.save_transitions
                else None
            )
            if args.viewer == "mp4":
                self.viewer = Mp4ViewerConfig(path=str(out / "run.mp4")).build(
                    self.executor
                )
                self.viewer.set_model(self.executor.model)
                self.viewer.set_world_offsets(
                    viewer_world_offsets(self.executor.config.terrain, 1),
                )

    def _record(self, step: int) -> None:
        if self.viewer is not None:
            self.viewer.begin_frame(step * self.executor.control_dt)
            self.viewer.log_state(self.executor.state)
            self.viewer.end_frame()

    def _measure(self, output) -> dict:
        state = output["physical_state"]
        base = state["robot", "body_pose_w"][0, self.base_body]
        gripper = state["robot", "body_pose_w"][0, self.gripper_body]
        wrist = state["robot", "body_pose_w"][0, self.wrist_body]
        obj = state["object", "body_pose_w"][0, self.object_body]
        point = obj[:3] + quat_rotate(obj[3:7], obj.new_tensor(self.grip_point))
        eef = wrist[:3] + quat_rotate(
            wrist[3:7],
            wrist.new_tensor(self.spec.gripper_center),
        )
        error = upright_error(
            axis_height(obj[3:7], self.mdp.upright_axis), self.mdp.upright
        )
        return {
            "upright_error": float(error),
            "gripper_distance": float((point - gripper[:3]).norm()),
            "eef_distance": float((point - eef).norm()),
            "object": [float(v) for v in obj[:3]],
            "base": [float(v) for v in base[:3]],
        }

    def run_episode(self, seed: int, approach_seed: int, *, early_stop: bool = False):
        args = self.args
        self.executor.mdp.seed = seed
        self.executor.mdp_state = None
        self.planner.reset()
        self.planner.generator.manual_seed(seed)
        self.planner.predicted = None
        if self.planner.profiler is not None:
            self.planner.profiler._samples.clear()
        self.planner._plans = 0
        self.planner._plan_seconds = 0.0

        output = self.executor.reset()
        carry = learner_reset(self.controller, output)
        fsm = None
        if args.fsm:
            if args.task == "tire" and getattr(args, "tire_rim", "legacy") != "legacy":
                hover_height = (
                    args.tire_hover_height
                    if getattr(args, "tire_hover_height", None) is not None
                    else (args.tire_hover_height_min, args.tire_hover_height_max)
                )
                fsm = TireApproach(
                    self.executor,
                    args.task,
                    approach_seed,
                    rim=args.tire_rim,
                    hover_height=hover_height,
                    inner_rim_inset=getattr(args, "tire_inner_rim_inset", 0.10),
                    standoff=args.standoff,
                    walk_speed=args.walk_speed,
                    transfer_speed=args.transfer_speed,
                    settle_time=args.settle_time,
                    approach_timeout=args.approach_timeout,
                )
            else:
                fsm = Approach(
                    self.executor,
                    args.task,
                    approach_seed,
                    self.grip_point,
                    standoff=args.standoff,
                    walk_speed=args.walk_speed,
                    pregrasp_height=args.pregrasp_height,
                    transfer_speed=args.transfer_speed,
                    insert_speed=args.insert_speed,
                    insert_tolerance=args.insert_tolerance,
                    settle_time=args.settle_time,
                    approach_timeout=args.approach_timeout,
                    retries=args.retries,
                )
        recipe = UprightRecipe(self.executor, self.planner, fsm)
        self._record(0)

        bc_goal = (
            self.spec.initial_goal(self.executor) if self.reader is not None else None
        )
        observations, actions = [], []
        layout = None
        if self.reader is not None:
            layout = layout_from_blocks(self.reader(output, bc_goal))
        series = [] if self.collection else [{"t": 0.0, **self._measure(output)}]
        if not self.collection:
            print(
                f"{args.task}: upright error {series[0]['upright_error']:.2f}, "
                f"gripper {series[0]['gripper_distance']:.2f} m away; {args.draws} draws"
            )

        ended = None
        contact_counts = torch.zeros(
            len(self.link_names),
            dtype=torch.long,
            device=self.executor.device,
        )
        arm_contact_steps = torch.zeros(
            (), dtype=torch.long, device=self.executor.device
        )
        non_arm_contact_steps = torch.zeros(
            (),
            dtype=torch.long,
            device=self.executor.device,
        )
        max_gripper_force = 0.0
        impact_over_limit = 0
        steps = 0
        required = 1 + math.ceil(args.success_hold / self.executor.control_dt - 1e-9)
        if required >= args.steps:
            raise ValueError(
                "Allow enough steps for arm contact and the requested hold"
            )
        hold = ReleaseHold(required)
        early_stopped = False
        try:
            for step in range(args.steps):
                if self.frames is not None:
                    self.frames.record(output, step)
                command = recipe.command(output, step, holding=hold.consecutive > 0)
                if command is None:
                    ended = "fail"
                    break
                row = self.planner.apply_command(carry.clone(), command[None])
                if self.reader is not None:
                    observations.append(
                        flatten_blocks(self.reader(output, bc_goal), layout).detach()
                    )
                    observation_command = row["observation", "command"][0]
                    actions.append(
                        torch.cat(
                            [
                                observation_command[self.command_slices[name]]
                                for name in self.mdp.command_fields
                            ]
                        ).detach()
                    )
                decision = self.controller.act(row, deterministic=True)
                previous = (
                    output.select("observation", "mdp_state").clone()
                    if self.replay is not None
                    else None
                )
                output = self.executor.step_(decision)["next"]
                if self.replay is not None:
                    collected = rollout_row(previous, decision, output)
                    if self.replay.storage is None:
                        self.replay.build(collected)
                    self.replay.add(collected)
                steps = step + 1
                carry = output.select(*carry.keys())
                gripper_force = None
                if args.task == "tire":
                    force = output["physical_state", "gripper_touch", "force_w"]
                    gripper_force = float(
                        force.reshape(force.shape[0], -1, 3).norm(dim=-1).amax()
                    )
                    max_gripper_force = max(max_gripper_force, gripper_force)
                    impact_over_limit += int(
                        gripper_force > args.impact_force_limit
                    )
                touched = output["physical_state", self.touch_sensor, "loaded"][0]
                contact_counts += touched.long()
                arm = (touched & self.arm_mask).any()
                body = (touched & self.non_arm_mask).any()
                arm_contact_steps += arm
                non_arm_contact_steps += body
                if not self.collection:
                    row = {
                        "t": (step + 1) * self.executor.control_dt,
                        **self._measure(output),
                        "phase": recipe.phase,
                        "velocity_command": [float(v) for v in command[:3]],
                        "arm_command": [float(v) for v in command[3:]],
                        "touching": [
                            self.link_names[i]
                            for i in touched.nonzero().flatten().tolist()
                        ],
                    }
                    if gripper_force is not None:
                        row["gripper_force"] = gripper_force
                    series.append(row)
                    self._record(step + 1)
                obj = output["physical_state"]["object", "body_pose_w"][
                    0, self.object_body
                ]
                error = upright_error(
                    axis_height(obj[3:7], self.mdp.upright_axis),
                    self.mdp.upright,
                )
                # Transfer the stop flags together, once per control step.
                done, upright, arm_hit, body_hit = torch.stack(
                    (
                        output["done"].any(),
                        error.reshape(()) <= SOLVED,
                        arm,
                        body,
                    )
                ).tolist()
                passed = hold.update(upright, arm_hit, body_hit, recipe.started_mpc)
                if done:
                    ended = (
                        "terminated"
                        if bool(output["terminated"].any())
                        else "truncated"
                    )
                    break
                if passed:
                    early_stopped = True
                    break
                if early_stop and hold.forbidden:
                    ended = "non_arm_contact"
                    break
                if early_stop and hold.consecutive + args.steps - steps < required:
                    ended = "insufficient_time"
                    break
        finally:
            if self.viewer is not None:
                self.viewer.close()
            if self.frames is not None:
                self.frames.close(steps)
            if self.replay is not None and self.replay.filled:
                metadata = self.replay.save(self.out / "transitions.pt")
                print(
                    f"transitions: {self.out}/transitions.pt "
                    f"({metadata['steps']} steps)"
                )

        steps = steps if self.collection else len(series) - 1
        obj = output["physical_state"]["object", "body_pose_w"][0, self.object_body]
        final_error = float(
            upright_error(
                axis_height(obj[3:7], self.mdp.upright_axis),
                self.mdp.upright,
            )
        )

        counts = contact_counts.detach().cpu().tolist()
        arm_links = {
            self.link_names[i]: int(count)
            for i, count in enumerate(counts)
            if count and self.is_arm[i]
        }
        non_arm_links = {
            self.link_names[i]: int(count)
            for i, count in enumerate(counts)
            if count and not self.is_arm[i]
        }
        arm_contact_count = int(arm_contact_steps.item())
        non_arm_contact_count = int(non_arm_contact_steps.item())

        reasons = hold.reasons(ended, final_error <= SOLVED)
        if fsm and not recipe.started_mpc:
            reasons.append(f"unfinished_{fsm.phase}")
        # Retain the first free frame and the full interval after it.
        saved_steps = steps if not reasons else 0
        archive = None
        if self.reader is not None and observations and not reasons:
            archive = {
                "task": self.spec.name,
                "layout": layout,
                "observation": torch.stack(observations[:saved_steps], 1)
                .detach()
                .cpu(),
                "action": torch.stack(actions[:saved_steps])
                .unsqueeze(0)
                .detach()
                .cpu(),
                "valid": torch.ones((1, saved_steps), dtype=torch.bool),
                "joint_names": tuple(self.joint_names),
                "action_fields": tuple(self.mdp.command_fields),
                "control_dt": float(self.executor.control_dt),
            }

        if self.collection:
            return {
                "reasons": reasons,
                "steps": steps,
                "saved_steps": saved_steps,
                "hold_steps": hold.consecutive,
                "final_error": final_error,
                "early_stopped": early_stopped,
                "ended": ended,
                "archive": archive if not reasons else None,
                "arm_links": arm_links,
                "non_arm_links": non_arm_links,
                "arm_contact_steps": arm_contact_count,
                "non_arm_contact_steps": non_arm_contact_count,
                "max_gripper_force": float(max_gripper_force),
                "impact_steps_over_limit": int(impact_over_limit),
                "fsm": dict(fsm.info) if fsm else None,
            }

        if args.save_trajectories:
            if archive is not None and not reasons:
                torch.save(archive, self.out / "trajectories.pt")
                print(f"trajectories: {self.out}/trajectories.pt")
            else:
                print(f"trajectories: rejected ({', '.join(reasons)})")
        solved_at = next(
            (row["t"] for row in series if row["upright_error"] <= SOLVED),
            None,
        )
        final = series[-1]
        contact = (
            {
                self.link_names[i]: int(count) / steps
                for i, count in enumerate(counts)
                if count
            }
            if steps
            else {}
        )
        timings = self.planner.timings()
        results = {
            "task": self.task.name,
            "seed": args.seed,
            "checkpoint": Path(args.checkpoint).name,
            "recipe": args.recipe,
            "approach": fsm.info if fsm else None,
            "planner": {
                "draws": args.draws,
                "horizon_steps": args.horizon_steps,
                "iterations": self.config.max_iterations,
                "arm_std": args.arm_std,
                "arm_rate_cost": args.arm_rate_cost,
                "proximity_weight": args.proximity_weight,
                "velocity_rate_cost": args.velocity_rate_cost,
                "impact_force_weight": args.impact_force_weight,
                "impact_force_limit": args.impact_force_limit,
                "tire_rim": getattr(args, "tire_rim", None),
                "tire_hover_height": getattr(args, "tire_hover_height", None),
            },
            "summary": {
                "steps": steps,
                "saved_steps": saved_steps,
                "hold_steps": hold.consecutive,
                "seconds": steps * self.executor.control_dt,
                "ended": ended,
                "accepted": not reasons,
                "rejection_reasons": reasons,
                "solved": final["upright_error"] <= SOLVED,
                "first_solved_s": solved_at,
                "initial_error": series[0]["upright_error"],
                "final_error": final["upright_error"],
                "min_gripper_distance": min(row["gripper_distance"] for row in series),
                "min_eef_distance": min(
                    row.get("eef_distance", row["gripper_distance"]) for row in series
                ),
                "contact_share": dict(sorted(contact.items(), key=lambda kv: -kv[1])),
                "arm_contact_share": arm_contact_count / steps if steps else 0.0,
                "non_arm_contact_share": (
                    non_arm_contact_count / steps if steps else 0.0
                ),
                "max_gripper_force": float(max_gripper_force),
                "impact_steps_over_limit": int(impact_over_limit),
                "arm_links": arm_links,
                "non_arm_links": non_arm_links,
            },
            "timings_ms_per_plan": {
                name: {"gpu": gpu, "cpu": cpu, "calls": calls}
                for name, (gpu, cpu, calls) in timings.items()
            },
            "series": series,
        }
        write_results(self.out / "results.json", results)
        write_path_svg(
            self.out / "paths.svg",
            traces={
                "base": [tuple(r["base"][:2]) for r in series],
                "object": [tuple(r["object"][:2]) for r in series],
            },
            predicted=recipe.predicted,
        )
        if self.viewer is not None:
            frame_strip(self.out / "run.mp4", self.out / "strip.jpg")
        summary = results["summary"]
        touching = (
            ", ".join(
                f"{k} {v:.0%}" for k, v in list(summary["contact_share"].items())[:4]
            )
            or "none"
        )
        print(
            f"upright error {summary['initial_error']:.2f} -> "
            f"{summary['final_error']:.2f}"
            f"   solved {summary['solved']} (first at {solved_at})   ended {ended}"
        )
        print(
            f"closest gripper approach {summary['min_gripper_distance']:.2f} m"
            f"   contact: {touching}"
        )
        print(format_timings(timings))
        print(f"results: {self.out}/")
        return results


def _worker_command(
    args: argparse.Namespace,
    *,
    seed: int,
    approach_seed: int,
    out: Path,
    total_success: int,
) -> list[str]:
    """Command line for one persistent collector worker."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        args.checkpoint,
        "--task",
        args.task,
        "--steps",
        str(args.steps),
        "--draws",
        str(args.draws),
        "--ctrl-steps",
        str(args.ctrl_steps),
        "--passes",
        str(args.passes),
        "--horizon-steps",
        str(args.horizon_steps),
        "--seed",
        str(seed),
        "--history",
        str(args.history),
        "--success-hold",
        str(args.success_hold),
        "--velocity-rate-cost",
        str(args.velocity_rate_cost),
        "--arm-std",
        str(args.arm_std),
        "--arm-rate-cost",
        str(args.arm_rate_cost),
        "--uprightness-weight",
        str(args.uprightness_weight),
        "--body-contact-weight",
        str(args.body_contact_weight),
        "--gripper-contact-weight",
        str(args.gripper_contact_weight),
        "--tire-rim",
        str(args.tire_rim),
        "--tire-hover-height-min",
        str(args.tire_hover_height_min),
        "--tire-hover-height-max",
        str(args.tire_hover_height_max),
        "--tire-inner-rim-inset",
        str(args.tire_inner_rim_inset),
        "--impact-force-weight",
        str(args.impact_force_weight),
        "--impact-force-limit",
        str(args.impact_force_limit),
        "--standoff",
        str(args.standoff),
        "--walk-speed",
        str(args.walk_speed),
        "--pregrasp-height",
        str(args.pregrasp_height),
        "--transfer-speed",
        str(args.transfer_speed),
        "--insert-speed",
        str(args.insert_speed),
        "--insert-tolerance",
        str(args.insert_tolerance),
        "--settle-time",
        str(args.settle_time),
        "--approach-timeout",
        str(args.approach_timeout),
        "--retries",
        str(args.retries),
        "--random-seed",
        str(args.random_seed),
        "--robot-xy-noise",
        str(args.robot_xy_noise),
        "--robot-yaw-noise",
        str(args.robot_yaw_noise),
        "--object-xy-noise",
        str(args.object_xy_noise),
        "--object-yaw-noise",
        str(args.object_yaw_noise),
        "--object-tilt-noise",
        str(args.object_tilt_noise),
        "--viewer",
        args.viewer,
        "--cameras",
        args.cameras,
        "--out",
        str(out),
        "--save-trajectories",
        "--total-success",
        str(total_success),
        "--workers",
        "1",
    ]
    command.extend(("--recipe", args.recipe))
    if args.tire_hover_height is not None:
        command.extend(("--tire-hover-height", str(args.tire_hover_height)))
    if args.approach_seed is not None:
        command.extend(("--approach-seed", str(approach_seed)))
    if args.proximity_weight is not None:
        command.extend(("--proximity-weight", str(args.proximity_weight)))
    if args.no_profile:
        command.append("--no-profile")
    if args.save_transitions:
        command.append("--save-transitions")
    return command


def _run_total_success_parallel(args: argparse.Namespace) -> None:
    root = Path(args.out) / f"{args.task}_total{args.total_success}_seed{args.seed}"
    workers_dir = root / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    count = min(args.workers, args.total_success)
    base, extra = divmod(args.total_success, count)
    processes, worker_roots = [], []
    try:
        for worker in range(count):
            quota = base + (1 if worker < extra else 0)
            if quota < 1:
                continue
            offset = worker * 1_000_000
            worker_root = workers_dir / f"worker_{worker}"
            worker_root.mkdir(parents=True, exist_ok=True)
            command = _worker_command(
                args,
                seed=args.seed + offset,
                approach_seed=(
                    args.approach_seed + offset
                    if args.approach_seed is not None
                    else args.seed + offset
                ),
                out=worker_root,
                total_success=quota,
            )
            worker_seed = args.seed + offset
            print(
                f"starting worker {worker}: quota {quota}, seed {worker_seed}",
                flush=True,
            )
            env = os.environ.copy()
            if args.gpus:
                env["CUDA_VISIBLE_DEVICES"] = args.gpus[worker % len(args.gpus)]
            processes.append(subprocess.Popen(command, env=env))
            worker_result_root = (
                worker_root / f"{args.task}_total{quota}_seed{worker_seed}"
            )
            worker_roots.append((worker_result_root, quota))

        while processes:
            for process in processes.copy():
                code = process.poll()
                if code is None:
                    continue
                processes.remove(process)
                if code:
                    raise RuntimeError(f"collector worker exited with status {code}")
            if processes:
                time.sleep(0.25)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()

    shards = [root / "trajectories.pt" for root, _ in worker_roots]
    missing = [str(path) for path in shards if not path.is_file()]
    if missing:
        raise RuntimeError(f"collector workers did not write shards: {missing}")
    total_attempts = 0
    worker_results = []
    for worker_dir, quota in worker_roots:
        path = worker_dir / "results.json"
        result = json.loads(path.read_text())
        if result["total_success"] != quota:
            raise RuntimeError(f"Incorrect worker count in {path}")
        total_attempts += result["total_attempts"]
        worker_results.append(result)
    merged = _merge_trajectories(
        shards,
        total_attempts=total_attempts,
        batches=total_attempts,
    )
    if merged["valid"].shape[0] != args.total_success:
        raise RuntimeError("Incorrect merged trajectory count")
    torch.save(merged, root / "trajectories.pt")
    write_results(
        root / "results.json",
        {
            "task": args.task,
            "seed": args.seed,
            "checkpoint": Path(args.checkpoint).name,
            "target_success": args.total_success,
            "total_success": sum(
                int(r.get("total_success", 0)) for r in worker_results
            ),
            "total_attempts": total_attempts,
            "batches": total_attempts,
            "workers": count,
            "new_success": sum(r["new_success"] for r in worker_results),
            "worker_dirs": [
                str(root.relative_to(workers_dir)) for root, _ in worker_roots
            ],
        },
    )
    print(
        f"collected {args.total_success}/{args.total_success} accepted trajectories "
        f"from {total_attempts} attempts",
        flush=True,
    )
    print(f"trajectories: {root / 'trajectories.pt'}", flush=True)


def _run_total_success(args: argparse.Namespace) -> None:
    """Run one persistent collector until ``--total-success`` shards are accepted."""
    if args.workers > 1:
        _run_total_success_parallel(args)
        return

    root = Path(args.out) / f"{args.task}_total{args.total_success}_seed{args.seed}"
    batches_dir = root / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"collecting {args.total_success} accepted {args.task} trajectories into {root}",
        flush=True,
    )
    base_approach = args.seed if args.approach_seed is None else args.approach_seed

    # An old first-frame success must never enter a verified dataset on resume.
    manifest = root / "collection.json"
    settings = {"version": 4, **vars(args)}
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise ValueError(
                f"Collection settings changed. Choose a fresh --out for {root}"
            )
    elif any(batches_dir.glob("batch_*")):
        raise ValueError(f"Unverified legacy batches in {root}. Choose a fresh --out")
    else:
        write_results(manifest, settings)
    completed: dict[int, Path | None] = {}
    for batch_dir in sorted(batches_dir.glob("batch_*")):
        status_path = batch_dir / "status.json"
        if not status_path.is_file():
            continue
        try:
            index = int(batch_dir.name.split("_", 1)[1])
            status = json.loads(status_path.read_text())
        except (ValueError, json.JSONDecodeError):
            continue
        shard = batch_dir / "trajectories.pt"
        if status.get("accepted") and shard.is_file():
            completed[index] = shard
        else:
            completed[index] = None
    accepted = [path for _, path in sorted(completed.items()) if path is not None]
    accepted = accepted[: args.total_success]
    next_index = max(completed) + 1 if completed else 0
    if completed:
        print(
            f"resuming: {len(accepted)}/{args.total_success} accepted already, "
            f"{len(completed)} attempts recorded",
            flush=True,
        )

    resumed = len(accepted)
    runner = (
        UprightRunner(args, collection=True) if resumed < args.total_success else None
    )
    while len(accepted) < args.total_success:
        index = next_index
        next_index += 1
        seed = args.seed + index
        approach_seed = base_approach + index
        batch_dir = batches_dir / f"batch_{index:03d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        began = time.perf_counter()
        result = runner.run_episode(seed, approach_seed, early_stop=True)
        elapsed = time.perf_counter() - began
        reasons = list(result["reasons"])
        if not reasons and result["archive"] is None:
            reasons.append("no_trajectory")
        is_accepted = not reasons and result["archive"] is not None
        shard = batch_dir / "trajectories.pt"
        if is_accepted:
            torch.save(result["archive"], shard)
            accepted.append(shard)
        status = {
            "attempt": index,
            "seed": seed,
            "approach_seed": approach_seed,
            "accepted": is_accepted,
            "reasons": reasons,
            "steps": result["steps"],
            "saved_steps": result["saved_steps"],
            "hold_steps": result["hold_steps"],
            "final_error": result["final_error"],
            "early_stopped": result["early_stopped"],
            "ended": result["ended"],
            "arm_links": result.get("arm_links", {}),
            "non_arm_links": result.get("non_arm_links", {}),
            "arm_contact_steps": result.get("arm_contact_steps", 0),
            "non_arm_contact_steps": result.get("non_arm_contact_steps", 0),
            "max_gripper_force": result.get("max_gripper_force"),
            "impact_steps_over_limit": result.get("impact_steps_over_limit"),
            "tire_rim": (
                result.get("fsm", {}).get("rim")
                if isinstance(result.get("fsm"), dict) else None
            ),
            "fsm": result.get("fsm"),
            "seconds": elapsed,
        }
        write_results(batch_dir / "status.json", status)
        outcome = "accepted" if is_accepted else f"rejected ({', '.join(reasons)})"
        print(
            f"attempt {index}: seed {seed} {outcome} "
            f"steps={result['steps']} in {elapsed:.1f}s "
            f"({len(accepted)}/{args.total_success})",
            flush=True,
        )

    total_attempts = max(
        next_index,
        max((index for index in completed), default=-1) + 1,
    )
    merged = _merge_trajectories(
        accepted,
        total_attempts=total_attempts,
        batches=total_attempts,
    )
    if merged["valid"].shape[0] != args.total_success:
        raise RuntimeError("Incorrect merged trajectory count")
    torch.save(merged, root / "trajectories.pt")
    write_results(
        root / "results.json",
        {
            "task": args.task,
            "seed": args.seed,
            "checkpoint": Path(args.checkpoint).name,
            "target_success": args.total_success,
            "total_success": len(accepted),
            "total_attempts": total_attempts,
            "batches": total_attempts,
            "workers": 1,
            "new_success": len(accepted) - resumed,
        },
    )
    print(
        f"collected {len(accepted)}/{args.total_success} accepted trajectories "
        f"from {total_attempts} attempts",
        flush=True,
    )
    print(f"trajectories: {root / 'trajectories.pt'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan one upright episode or collect with persistent single-world workers.",
        epilog="For parallel MPC datasets, run plan_upright.py batch --help.",
    )
    parser.add_argument("checkpoint")
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument(
        "--ctrl-steps", type=int, default=10, help="Control steps between replans"
    )
    parser.add_argument("--draws", type=int, default=48)
    parser.add_argument(
        "--passes", type=int, default=1, help="refinement passes per plan"
    )
    parser.add_argument(
        "--horizon-steps",
        type=int,
        default=100,
        help="planning horizon in control steps (2 s)",
    )
    parser.add_argument("--seed", type=int, default=0)
    recipes = parser.add_mutually_exclusive_group()
    recipes.add_argument(
        "--recipe",
        choices=("fsm+mpc", "mpc"),
        default="fsm+mpc",
        help="Approach before manipulation (default) or start MPC immediately",
    )
    recipes.add_argument(
        "--fsm",
        dest="recipe",
        action="store_const",
        const="fsm+mpc",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--approach-seed",
        type=int,
        help="Sample approach and contact independently of --seed",
    )
    parser.add_argument(
        "--history",
        type=int,
        default=4,
        help="observation history length used to train the controller checkpoint "
             "(4 for checkpoint_002000.pt, 1 for checkpoint_005000.pt)",
    )
    parser.add_argument(
        "--success-hold",
        type=float,
        default=1.0,
        help="Continuous upright seconds without robot contact after release",
    )
    parser.add_argument(
        "--save-trajectories",
        action="store_true",
        help="write a BC trajectory shard for accepted runs",
    )
    parser.add_argument(
        "--total-success",
        type=int,
        default=None,
        help="keep running seeds until this many accepted trajectories are collected",
    )
    parser.add_argument(
        "--gpus",
        type=lambda value: value.split(","),
        help="Comma-separated CUDA device IDs assigned round-robin to workers",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel persistent collector processes for --total-success",
    )
    parser.add_argument("--velocity-rate-cost", type=float, default=0.3)
    parser.add_argument("--arm-std", type=float, default=0.1)
    parser.add_argument("--arm-rate-cost", type=float, default=1.0)
    parser.add_argument(
        "--proximity-weight",
        type=float,
        default=None,
        help="override the gripper proximity term's weight (cost at its 3 m cap)",
    )
    parser.add_argument(
        "--uprightness-weight",
        type=float,
        default=2.0,
        help="MPC reward weight on the object's upright angle",
    )
    parser.add_argument(
        "--body-contact-weight",
        type=float,
        default=5.0,
        help="MPC reward penalty per non-arm body touching the object",
    )
    parser.add_argument(
        "--gripper-contact-weight",
        type=float,
        default=0.5,
        help="MPC reward per step the gripper body touches the object",
    )
    parser.add_argument(
        "--tire-rim",
        choices=("inner", "outer", "both", "legacy"),
        default="both",
        help="tire grasp strategy: inner rim, outer rim, both (alternating by seed), or legacy center insertion",
    )
    parser.add_argument(
        "--tire-hover-height",
        type=float,
        default=None,
        help="fixed EEF hover clearance above the sampled tire rim surface, m; omit to sample the min/max range",
    )
    parser.add_argument(
        "--tire-hover-height-min",
        type=float,
        default=None,
        help="minimum sampled EEF hover clearance/depth above or inside the tire rim, m "
             "(default: 0.12 for inner rim, 0.02 otherwise)",
    )
    parser.add_argument(
        "--tire-hover-height-max",
        type=float,
        default=None,
        help="maximum sampled EEF hover clearance/depth above or inside the tire rim, m "
             "(default: 0.16 for inner rim, 0.08 otherwise)",
    )
    parser.add_argument(
        "--tire-inner-rim-inset",
        type=float,
        default=0.16,
        help="radial inset inward from the tire hole edge for the inner-rim strategy, m",
    )
    parser.add_argument(
        "--impact-force-weight",
        type=float,
        default=1.0,
        help="MPC penalty weight on gripper-object contact force above --impact-force-limit",
    )
    parser.add_argument(
        "--impact-force-limit",
        type=float,
        default=180.0,
        help="gripper-object contact force threshold in N for the smooth impact penalty",
    )
    parser.add_argument(
        "--standoff",
        type=float,
        default=0.85,
        help="base-origin to object-centre distance for insertion, m",
    )
    parser.add_argument(
        "--walk-speed", type=float, default=0.5, help="approach base speed cap, m/s"
    )
    parser.add_argument(
        "--pregrasp-height",
        type=float,
        default=0.18,
        help="height above the grasp point for the cone pre-grasp, m",
    )
    parser.add_argument(
        "--transfer-speed",
        type=float,
        default=0.4,
        help="tool-centre speed toward the pre-grasp point, m/s",
    )
    parser.add_argument(
        "--insert-speed",
        type=float,
        default=0.12,
        help="tool-centre descent speed toward the grasp point, m/s",
    )
    parser.add_argument(
        "--insert-tolerance",
        type=float,
        default=0.06,
        help="tool-centre distance to the grasp point counted as inserted, m",
    )
    parser.add_argument(
        "--settle-time",
        type=float,
        default=0.5,
        help="seconds to settle before approaching and before MPC hand-off",
    )
    parser.add_argument(
        "--approach-timeout",
        type=float,
        default=12.0,
        help="seconds per approach attempt before retrying",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="extra approach attempts from rotated bearings after a failure",
    )
    parser.add_argument(
        "--random-seed", type=int, default=0, help="reset perturbation seed anchor"
    )
    parser.add_argument(
        "--robot-xy-noise",
        type=float,
        default=0.05,
        help="robot reset XY noise around the seeded pose, m",
    )
    parser.add_argument(
        "--robot-yaw-noise",
        type=float,
        default=0.10,
        help="robot reset yaw noise around the seeded pose, rad",
    )
    parser.add_argument(
        "--object-xy-noise",
        type=float,
        default=0.08,
        help="object reset XY noise around the seeded pose, m",
    )
    parser.add_argument(
        "--object-yaw-noise",
        type=float,
        default=0.10,
        help="object reset yaw noise around the seeded pose, rad",
    )
    parser.add_argument(
        "--object-tilt-noise",
        type=float,
        default=0.05,
        help="object reset tilt noise around the seeded pose, rad",
    )
    parser.add_argument("--viewer", choices=("none", "mp4"), default="mp4")
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument(
        "--save-transitions",
        action="store_true",
        help="write a NewRL rollout archive of the executed transitions",
    )
    parser.add_argument(
        "--cameras",
        choices=("none", "rgb", "depth", "rgbd"),
        default="none",
        help="mount head and wrist cameras and record their frames",
    )
    parser.add_argument("--out", default="recordings/upright")
    args = parser.parse_args()
    args.fsm = args.recipe == "fsm+mpc"
    if args.tire_hover_height is None:
        if args.tire_hover_height_min is None:
            args.tire_hover_height_min = 0.12 if args.tire_rim == "inner" else 0.02
        if args.tire_hover_height_max is None:
            args.tire_hover_height_max = 0.16 if args.tire_rim == "inner" else 0.08
    else:
        if args.tire_hover_height_min is None:
            args.tire_hover_height_min = args.tire_hover_height
        if args.tire_hover_height_max is None:
            args.tire_hover_height_max = args.tire_hover_height
    if (
        not math.isfinite(args.success_hold)
        or args.success_hold <= 0
        or args.steps <= 0
    ):
        parser.error("--success-hold and --steps must be positive")
    if args.draws < 2 or args.passes < 1:
        parser.error("MPC requires at least two draws and one pass")
    if not 1 <= args.ctrl_steps <= args.horizon_steps:
        parser.error("--ctrl-steps must be between 1 and --horizon-steps")
    if args.standoff <= 0 or args.walk_speed <= 0 or args.pregrasp_height <= 0:
        parser.error("--standoff, --walk-speed and --pregrasp-height must be positive")
    if args.transfer_speed <= 0 or args.insert_speed <= 0 or args.insert_tolerance <= 0:
        parser.error(
            "--transfer-speed, --insert-speed and --insert-tolerance must be positive"
        )
    if args.settle_time < 0 or args.approach_timeout <= 0 or args.retries < 0:
        parser.error("FSM settle/timeout/retries values are invalid")
    if (
        args.uprightness_weight < 0
        or args.body_contact_weight < 0
        or args.gripper_contact_weight < 0
        or args.impact_force_weight < 0
    ):
        parser.error("reward weights must be nonnegative")
    if args.uprightness_weight <= 0:
        parser.error("--uprightness-weight must be positive")
    if (
        args.tire_hover_height is not None and args.tire_hover_height < 0
    ) or args.tire_hover_height_min < 0 or args.tire_hover_height_max < 0:
        parser.error("--tire-hover-height values must be nonnegative")
    if args.tire_hover_height_min > args.tire_hover_height_max:
        parser.error("--tire-hover-height-min must not exceed --tire-hover-height-max")
    if args.tire_inner_rim_inset < 0:
        parser.error("--tire-inner-rim-inset must be nonnegative")
    if args.impact_force_limit <= 0:
        parser.error("--impact-force-limit must be positive")
    if args.random_seed < 0:
        parser.error("--random-seed must be nonnegative")
    for name in (
        "robot_xy_noise",
        "robot_yaw_noise",
        "object_xy_noise",
        "object_yaw_noise",
        "object_tilt_noise",
    ):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    if args.approach_seed is not None and not args.fsm:
        parser.error("--approach-seed requires --fsm")
    if args.total_success is not None and args.total_success < 1:
        parser.error("--total-success must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.history < 1:
        parser.error("--history must be at least 1")
    if args.workers != 1 and args.total_success is None:
        parser.error("--workers requires --total-success")
    if args.gpus and args.workers == 1:
        parser.error("For one worker set CUDA_VISIBLE_DEVICES before starting Python")
    return args


def _batch(argv: list[str]) -> None:
    """Run the same task presets and acceptance checks as the dataset launchers."""
    parser = argparse.ArgumentParser(
        prog="plan_upright.py batch",
        description="Collect parallel MPC demonstrations with a one-second release hold.",
    )
    parser.add_argument("checkpoint", help="Local Spot checkpoint or run: reference")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument(
        "--recipe",
        choices=("fsm+mpc",),
        default="fsm+mpc",
        help="Batched approach, manipulation, and release verification",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=2000,
        help="Total accepted demonstrations. Tire requires an even count for equal left and right lifts.",
    )
    parser.add_argument(
        "--gpus", help="Comma-separated CUDA IDs. Defaults to visible devices."
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New output directory. Defaults to a timestamped recording.",
    )
    args = parser.parse_args(argv)
    if args.count < 1 or (args.task == "tire" and args.count % 2):
        parser.error("--count must be positive and even for tire")
    checkpoint = args.checkpoint
    if not checkpoint.startswith("run:"):
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            parser.error(f"Missing controller checkpoint {path}")
        checkpoint = str(path)
    devices = (
        args.gpus or os.environ.get("GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    if devices is None:
        devices = ",".join(map(str, range(torch.cuda.device_count())))
    ids = devices.replace(",", " ").split()
    if not ids or len(set(ids)) != len(ids) or "-1" in ids:
        parser.error("Choose one or more distinct CUDA devices with --gpus")
    env = dict(
        os.environ, CHECKPOINT=checkpoint, COUNT=str(args.count), GPUS=",".join(ids)
    )
    if args.out is not None:
        out = args.out.expanduser().resolve()
        if out.exists():
            parser.error(f"Choose a fresh output directory. {out} already exists")
        env["OUT"] = str(out)
    launcher = Path(__file__).resolve().with_name(f"run_{args.task}_batch.sh")
    subprocess.run(["bash", str(launcher)], env=env, check=True)


def main() -> None:
    if sys.argv[1:2] == ["batch"]:
        _batch(sys.argv[2:])
        return
    args = parse_args()
    if args.total_success is not None:
        started = time.perf_counter()
        _run_total_success(args)
        elapsed = time.perf_counter() - started
        summary = (
            Path(args.out)
            / f"{args.task}_total{args.total_success}_seed{args.seed}"
            / "results.json"
        )
        result = json.loads(summary.read_text())
        rate = result["new_success"] * 60 / elapsed
        result.update(elapsed_seconds=elapsed, accepted_per_minute=rate)
        write_results(summary, result)
        if rate:
            print(
                f"{args.task} collected {rate:.2f} new trajectories/minute "
                f"({2000 / rate:.1f} min per 2000 at this rate)",
                flush=True,
            )
        return
    approach_seed = args.seed if args.approach_seed is None else args.approach_seed
    suffix = f"_fsm{approach_seed}" if args.fsm else ""
    out = Path(args.out) / f"{args.task}_seed{args.seed}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    UprightRunner(args, out).run_episode(args.seed, approach_seed)


if __name__ == "__main__":
    main()
