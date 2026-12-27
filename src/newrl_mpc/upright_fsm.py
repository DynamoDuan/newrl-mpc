"""Stand-off approach and pregrasp FSM for upright tasks.

The base settles briefly, walks to a stand-off point on the line toward the
object, retries from rotated bearings if the approach is blocked or a non-arm
link touches the object, then moves the gripper to a hover pose above the
grasp point and lowers it there before handing off to the sampling MPC.
"""

from __future__ import annotations

import math
import random
from functools import cache

import numpy as np
import torch

from newrl.utils.math import quat_rotate, quat_rotate_inverse, quat_yaw
from newrl_mpc.arm import ARM_JOINTS, GRAVITY, ArmIK, ArmKinematics
from newrl_mpc.spot import SPOT_ARM_BOUNDS

PHASES = ("settle", "approach", "arrived", "pregrasp", "insert", "inserted", "mpc", "fail")
SETTLE, APPROACH, ARRIVED, PREGRASP, INSERT, INSERTED, MPC, FAIL = PHASES

STOW_ARM = (0.0, -1.9, 1.8, 0.0, -1.2, 0.0, -1.4)
"""Arm raised clear of the ground with the gripper open."""
GRIPPER_OPEN = -1.4
GRASP_CENTER = (0.21, 0.0, 0.008)
"""Gripper tool centre between the jaws, in the wrist frame."""
ARM_RATE = (1.5,) * 6 + (3.0,)
"""Arm and gripper command rate limits, rad/s."""
POSITION_GAIN = 1.5
"""Proportional gain from base position error to planar velocity command."""
YAW_GAIN = 1.5
"""Proportional gain from heading error to yaw-rate command."""
ARRIVE_DISTANCE = 0.06
ARRIVE_YAW = 0.1
"""Stand-off arrival tolerances in metres and radians."""
PREG_RASP_TOLERANCE = 0.08
"""Tool-centre distance to the pre-grasp point that counts as reaching it, m."""
PREG_RASP_TIMEOUT = 6.0
INSERT_TIMEOUT = 3.0
INSERTED_TIMEOUT = 3.0
"""Per-phase insertion timeouts, seconds."""
RETRY_OFFSETS = (
    0.0,
    math.pi / 4,
    -math.pi / 4,
    math.pi / 2,
    -math.pi / 2,
    3 * math.pi / 4,
    -3 * math.pi / 4,
    math.pi,
)
"""Approach bearings around the object: first the current side, then rotations."""
DEFAULT_STANDOFF = 0.85
DEFAULT_WALK_SPEED = 0.5
DEFAULT_PREGRASP_HEIGHT = 0.28
DEFAULT_TRANSFER_SPEED = 0.4
DEFAULT_INSERT_SPEED = 0.12
DEFAULT_INSERT_TOLERANCE = 0.06
DEFAULT_SETTLE_TIME = 0.5
DEFAULT_APPROACH_TIMEOUT = 12.0
DEFAULT_RETRIES = 2


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(angle.sin(), angle.cos())


def approach_pose(
    base_xy: torch.Tensor,
    yaw_now: torch.Tensor,
    object_xy: torch.Tensor,
    standoff: float,
    offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target base XY and heading for a stand-off approach to ``object_xy``.

    The robot stands on the ``offset``-rotated current bearing from the
    object, ``standoff`` metres from its centre, facing it. If the robot is
    already on top of the object's XY, its current heading is used as the
    bearing.
    """
    delta = object_xy - base_xy
    bearing = torch.where(
        delta.norm() < 0.05,
        yaw_now,
        torch.atan2(delta[1], delta[0]),
    )
    bearing = wrap(bearing + offset)
    direction = torch.stack((bearing.cos(), bearing.sin()))
    return object_xy - standoff * direction, bearing


class Approach:
    """Stand-off approach, pregrasp and insertion state machine.

    The arm command is computed with the same arm kinematics and IK as the
    chair FSM. Non-arm contact with the object aborts an approach attempt and
    rotates the stand-off bearing on retry.
    """

    def __init__(
        self,
        executor,
        task: str,
        seed: int,
        grip_point: tuple[float, float, float],
        *,
        standoff: float = DEFAULT_STANDOFF,
        walk_speed: float = DEFAULT_WALK_SPEED,
        pregrasp_height: float = DEFAULT_PREGRASP_HEIGHT,
        transfer_speed: float = DEFAULT_TRANSFER_SPEED,
        insert_speed: float = DEFAULT_INSERT_SPEED,
        insert_tolerance: float = DEFAULT_INSERT_TOLERANCE,
        settle_time: float = DEFAULT_SETTLE_TIME,
        approach_timeout: float = DEFAULT_APPROACH_TIMEOUT,
        retries: int = DEFAULT_RETRIES,
        body_sensor: str = "body_object_touch",
    ) -> None:
        self.executor = executor
        self.task = task
        self.seed = seed
        self.device = executor.device
        self.dt = float(executor.control_dt)
        self.n = int(executor.num_envs)
        self.grip_point = torch.as_tensor(
            grip_point, dtype=torch.float32, device=self.device,
        )
        self.standoff = float(standoff)
        self.walk_speed = float(walk_speed)
        self.pregrasp_height = float(pregrasp_height)
        self.transfer_speed = float(transfer_speed)
        self.insert_speed = float(insert_speed)
        self.insert_tolerance = float(insert_tolerance)
        self.settle_time = float(settle_time)
        self.approach_timeout = float(approach_timeout)
        self.max_retries = int(retries)
        self.body_sensor = body_sensor

        robot = executor.scene.entities["robot"]
        (self.base_body,), _ = robot.find_bodies("base_link")
        (self.wrist_body,), _ = robot.find_bodies("arm_link_wr1")
        self.object_body = executor.scene.entities["object"].root_body_index(
            executor.model,
        )
        self.joint_names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
        self.finger_joint = self.joint_names.index("arm_f1x")

        self.arm = ArmKinematics(executor, GRASP_CENTER)
        self.ik = ArmIK(self.arm, self.n)
        self.stow6 = torch.tensor(
            STOW_ARM[:6], dtype=torch.float32, device=self.device,
        ).expand(self.n, -1).clone()
        self.finger_target = torch.full(
            (self.n,), GRIPPER_OPEN, dtype=torch.float32, device=self.device,
        )
        self.gravity_world = torch.tensor(
            (0.0, 0.0, -GRAVITY), dtype=torch.float32, device=self.device,
        ).expand(self.n, 3)
        bounds = torch.tensor(SPOT_ARM_BOUNDS, dtype=torch.float32, device=self.device)
        self.arm_low, self.arm_high = bounds[:, 0], bounds[:, 1]
        self.arm_rate = torch.tensor(
            ARM_RATE, dtype=torch.float32, device=self.device,
        ) * self.dt

        self.q_arm = self.stow6.clone()
        self.phase = SETTLE
        self.phase_steps = 0
        self.retries = 0
        self.mpc_step = 0
        self.handoff_s: float | None = None
        self.handoff_eef_distance: float | None = None
        self.target_xy = torch.zeros(2, device=self.device)
        self.target_yaw = torch.zeros((), device=self.device)
        self.pregrasp_from = torch.zeros(3, device=self.device)
        self.insert_start = torch.zeros(3, device=self.device)
        self.transfer_time = 0.0
        self.insert_time = 0.0
        self.info = {
            "task": task,
            "seed": seed,
            "standoff": self.standoff,
            "walk_speed": self.walk_speed,
            "pregrasp_height": self.pregrasp_height,
            "transfer_speed": self.transfer_speed,
            "insert_speed": self.insert_speed,
            "insert_tolerance": self.insert_tolerance,
            "settle_time": self.settle_time,
            "approach_timeout": self.approach_timeout,
            "retries": self.retries,
            "handoff_step": None,
            "handoff_s": None,
            "handoff_eef_distance": None,
            "final_phase": self.phase,
        }

    def _world_grip(self, object_pose: torch.Tensor) -> torch.Tensor:
        """Grasp point in world coordinates."""
        return object_pose[:3] + quat_rotate(object_pose[3:7], self.grip_point)

    def _frame(
        self, object_pose: torch.Tensor, base_pose: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Grasp target, up axis, pointing axis and jaw axis in world."""
        center = self._world_grip(object_pose)
        up = object_pose.new_tensor((0.0, 0.0, 1.0))
        pointing = -up
        radial = torch.cat((center[:2] - base_pose[:2], center.new_zeros(1)))
        radial = radial - (radial * up).sum() * up
        if float(radial.norm()) < 1e-3:
            forward = quat_rotate(
                base_pose[3:7], base_pose.new_tensor((1.0, 0.0, 0.0)),
            )
            radial = forward - (forward * up).sum() * up
        jaw = radial / radial.norm().clamp_min(1e-6)
        return center, up, pointing, jaw

    def _to_base(
        self, base_pose: torch.Tensor, vector: torch.Tensor, *,
        position: bool = True,
    ) -> torch.Tensor:
        offset = vector - base_pose[:3] if position else vector
        return quat_rotate_inverse(base_pose[3:7], offset)

    def _begin_approach(
        self, base_pose: torch.Tensor, object_pose: torch.Tensor, yaw_now: torch.Tensor,
    ) -> None:
        offset = RETRY_OFFSETS[self.retries % len(RETRY_OFFSETS)]
        self.target_xy, self.target_yaw = approach_pose(
            base_pose[:2], yaw_now, object_pose[:2], self.standoff, offset,
        )
        self.phase = APPROACH
        self.phase_steps = 0
        self.q_arm = self.stow6.clone()
        self.info["retries"] = self.retries

    def _fail_or_retry(
        self, base_pose: torch.Tensor, object_pose: torch.Tensor, yaw_now: torch.Tensor,
    ) -> None:
        if self.retries < self.max_retries:
            self.retries += 1
            self._begin_approach(base_pose, object_pose, yaw_now)
        else:
            self.phase = FAIL
            self.phase_steps = 0
            self.info["final_phase"] = self.phase

    def _body_touch(self, state: torch.TensorDict) -> bool:
        try:
            loaded = state[self.body_sensor, "loaded"][0]
        except KeyError:
            return False
        return bool(loaded.any())

    def step(
        self, output: torch.TensorDict, current: torch.Tensor,
    ) -> torch.Tensor | None:
        """Advance the FSM at this decision boundary and return the command.

        Returns ``None`` at MPC hand-off (or failure), matching the existing
        runner's convention.
        """
        state = output["physical_state"]
        base = state["robot", "body_pose_w"][0, self.base_body]
        wrist = state["robot", "body_pose_w"][0, self.wrist_body]
        obj = state["object", "body_pose_w"][0, self.object_body]
        joints = state["robot", "joint_pos"][0]
        measured = wrist[:3] + quat_rotate(wrist[3:7], self.arm.center)
        yaw_now = quat_yaw(base[3:7])
        body_touch = self._body_touch(state)

        if self.phase == SETTLE:
            if self.phase_steps * self.dt >= self.settle_time:
                self._begin_approach(base, obj, yaw_now)
        elif self.phase == APPROACH:
            position_error = (self.target_xy - base[:2]).norm()
            yaw_error = wrap(self.target_yaw - yaw_now)
            arrived = (
                position_error < ARRIVE_DISTANCE
                and abs(float(yaw_error)) < ARRIVE_YAW
            )
            if body_touch or self.phase_steps * self.dt > self.approach_timeout:
                self._fail_or_retry(base, obj, yaw_now)
            elif arrived:
                self.phase = ARRIVED
                self.phase_steps = 0
        elif self.phase == ARRIVED:
            position_error = (self.target_xy - base[:2]).norm()
            yaw_error = wrap(self.target_yaw - yaw_now)
            if body_touch:
                self._fail_or_retry(base, obj, yaw_now)
            elif (
                position_error > 2 * ARRIVE_DISTANCE
                or abs(float(yaw_error)) > 2 * ARRIVE_YAW
            ):
                self.phase = APPROACH
                self.phase_steps = 0
            elif self.phase_steps * self.dt >= self.settle_time:
                self.phase = PREGRASP
                self.phase_steps = 0
                center, up, _, _ = self._frame(obj, base)
                hover = center + self.pregrasp_height * up
                self.pregrasp_from = measured.clone()
                self.transfer_time = max(
                    float((hover - measured).norm()) / self.transfer_speed, 0.3,
                )
        elif self.phase == PREGRASP:
            center, up, _, _ = self._frame(obj, base)
            hover = center + self.pregrasp_height * up
            eef_error = float((measured - hover).norm())
            if body_touch or self.phase_steps * self.dt > PREG_RASP_TIMEOUT:
                self._fail_or_retry(base, obj, yaw_now)
            elif (
                self.phase_steps * self.dt >= self.transfer_time + self.settle_time
                and eef_error < PREG_RASP_TOLERANCE
            ):
                if self.task == "cone":
                    self.phase = MPC
                    self.phase_steps = 0
                    self.handoff_eef_distance = eef_error
                    self.info["handoff_eef_distance"] = eef_error
                else:
                    self.phase = INSERT
                    self.phase_steps = 0
                    self.insert_start = measured.clone()
                    self.insert_time = max(
                        float((center - measured).norm()) / self.insert_speed, 0.4,
                    )
        elif self.phase == INSERT:
            center, _, _, _ = self._frame(obj, base)
            eef_error = float((measured - center).norm())
            if body_touch or self.phase_steps * self.dt > INSERT_TIMEOUT:
                self._fail_or_retry(base, obj, yaw_now)
            elif (
                self.phase_steps * self.dt >= self.insert_time
                and eef_error < self.insert_tolerance
            ):
                self.phase = INSERTED
                self.phase_steps = 0
        elif self.phase == INSERTED:
            center, _, pointing, jaw = self._frame(obj, base)
            eef_error = float((measured - center).norm())
            pointing_now = quat_rotate(
                wrist[3:7], wrist.new_tensor((1.0, 0.0, 0.0)),
            )
            jaw_now = quat_rotate(
                wrist[3:7], wrist.new_tensor((0.0, 0.0, 1.0)),
            )
            oriented = (
                float((pointing_now * pointing).sum()) > 0.85
                and float((jaw_now * jaw).sum()) > 0.45
            )
            if body_touch or self.phase_steps * self.dt > INSERTED_TIMEOUT:
                self._fail_or_retry(base, obj, yaw_now)
            elif (
                self.phase_steps * self.dt >= self.settle_time
                and eef_error < self.insert_tolerance
                and oriented
            ):
                self.phase = MPC
                self.phase_steps = 0
                self.handoff_s = self.phase_steps * self.dt
                self.handoff_eef_distance = eef_error
                self.info["handoff_step"] = None
                self.info["handoff_s"] = self.handoff_s
                self.info["handoff_eef_distance"] = eef_error
                self.info["final_phase"] = self.phase

        self.info["final_phase"] = self.phase
        if self.phase == MPC or self.phase == FAIL:
            return None

        # --- command generation -------------------------------------------
        velocity = torch.zeros((self.n, 3), dtype=torch.float32, device=self.device)
        if self.phase == APPROACH:
            error = self.target_xy - base[:2]
            local = quat_rotate_inverse(
                base[3:7], torch.cat((error, error.new_zeros(1)), -1),
            )[:2]
            planar = POSITION_GAIN * local
            speed = planar.norm()
            if float(speed) > self.walk_speed:
                planar = planar * (self.walk_speed / speed)
            yaw_error = wrap(self.target_yaw - yaw_now)
            velocity[0, :2] = planar
            velocity[0, 2] = YAW_GAIN * yaw_error

        arm_target = self.stow6.clone()
        reaching = self.phase in (PREGRASP, INSERT, INSERTED)
        if reaching:
            center, up, pointing, jaw = self._frame(obj, base)
            hover = center + self.pregrasp_height * up
            if self.phase == PREGRASP:
                fraction = min(
                    self.phase_steps * self.dt / max(self.transfer_time, 1e-6), 1.0,
                )
                arm_goal = self.pregrasp_from + fraction * (hover - self.pregrasp_from)
            elif self.phase == INSERT:
                fraction = min(
                    self.phase_steps * self.dt / max(self.insert_time, 1e-6), 1.0,
                )
                arm_goal = self.insert_start + fraction * (center - self.insert_start)
            else:
                arm_goal = center
            finger_now = joints[self.finger_joint][None].expand(self.n, 1)
            gravity = quat_rotate_inverse(
                base[3:7].unsqueeze(0), self.gravity_world,
            )
            q_ik, _ = self.ik.solve(
                self.q_arm,
                self._to_base(base, arm_goal).unsqueeze(0),
                self._to_base(base, pointing, position=False).unsqueeze(0),
                self._to_base(base, jaw, position=False).unsqueeze(0),
                weights=(0.1, 0.3),
                offset=self.arm.gravity_offset(
                    torch.cat((self.q_arm, finger_now), -1), gravity,
                ),
            )
            self.q_arm = q_ik
            arm_target = q_ik
        joint_goal = torch.cat((arm_target, self.finger_target[:, None]), -1)
        arm_command = torch.cat((
            arm_target + self.arm.gravity_offset(joint_goal, gravity)
            if reaching else
            arm_target + self.arm.gravity_offset(
                joint_goal,
                quat_rotate_inverse(base[3:7].unsqueeze(0), self.gravity_world),
            ),
            self.finger_target[:, None],
        ), -1)
        arm_command = arm_command.clamp(self.arm_low, self.arm_high)
        # Commands.apply rate-limits the arm against the command in force.
        if reaching:
            previous = current[3:]
            arm_command = (
                previous
                + (arm_command - previous).clamp(-self.arm_rate, self.arm_rate)
            ).clamp(self.arm_low, self.arm_high)
        return torch.cat((
            velocity.to(current.dtype), arm_command.to(current.dtype),
        ), -1).reshape(-1)


class ConeApproach:
    """Smooth sequential base+EEF approach to a cone, then MPC.

    The arm stows while the base follows a minimum-jerk path to a stand-off
    from the cone. The EEF then follows a minimum-jerk path to a clearance
    waypoint above the grasp point and down to a top-down pre-grasp hover pose
    before handing off to MPC. Any non-arm contact with the cone fails the
    attempt immediately: collection rejects such episodes, so there is no
    point retrying inside the same episode.
    """

    def __init__(
        self,
        executor,
        task: str,
        seed: int,
        grip_point: tuple[float, float, float],
        *,
        standoff: float = DEFAULT_STANDOFF,
        walk_speed: float = DEFAULT_WALK_SPEED,
        pregrasp_height: float = DEFAULT_PREGRASP_HEIGHT,
        transfer_speed: float = DEFAULT_TRANSFER_SPEED,
        approach_timeout: float = DEFAULT_APPROACH_TIMEOUT,
        hover_tolerance: float = 0.10,
        waypoint_clearance: float = 0.10,
        body_sensor: str = "body_object_touch",
    ) -> None:
        self.executor = executor
        self.task = task
        self.seed = seed
        self.device = executor.device
        self.dt = float(executor.control_dt)
        self.n = int(executor.num_envs)
        if self.n != 1:
            raise ValueError("ConeApproach is written for a single executor world")
        self.grip_point = torch.as_tensor(
            grip_point, dtype=torch.float32, device=self.device,
        )
        self.standoff = float(standoff)
        self.walk_speed = float(walk_speed)
        self.pregrasp_height = float(pregrasp_height)
        self.transfer_speed = float(transfer_speed)
        self.approach_timeout = float(approach_timeout)
        self.hover_tolerance = float(hover_tolerance)
        self.waypoint_clearance = float(waypoint_clearance)
        if not 0.0 <= self.waypoint_clearance:
            raise ValueError("waypoint_clearance must be nonnegative")
        self.body_sensor = body_sensor

        robot = executor.scene.entities["robot"]
        (self.base_body,), _ = robot.find_bodies("base_link")
        (self.wrist_body,), _ = robot.find_bodies("arm_link_wr1")
        self.object_body = executor.scene.entities["object"].root_body_index(
            executor.model,
        )
        self.joint_names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
        self.arm_indices = torch.tensor(
            [self.joint_names.index(name) for name in ARM_JOINTS],
            device=self.device,
        )
        self.finger_joint = self.joint_names.index("arm_f1x")
        self.arm = ArmKinematics(executor, GRASP_CENTER)
        self.ik = ArmIK(self.arm, self.n)
        self.stow6 = torch.tensor(
            STOW_ARM[:6], dtype=torch.float32, device=self.device,
        ).expand(self.n, -1).clone()
        self.gravity_world = torch.tensor(
            (0.0, 0.0, -GRAVITY), dtype=torch.float32, device=self.device,
        ).expand(self.n, 3)
        bounds = torch.tensor(SPOT_ARM_BOUNDS, dtype=torch.float32, device=self.device)
        self.arm_low, self.arm_high = bounds[:, 0], bounds[:, 1]
        self.arm_rate = torch.tensor(
            ARM_RATE, dtype=torch.float32, device=self.device,
        ) * self.dt
        self.q_arm = self.stow6.clone()

        self.phase = "walk"
        self.phase_steps = 0
        self.start_base_xy = None
        self.start_yaw = None
        self.target_base_xy = None
        self.target_yaw = None
        self.walk_duration = None
        self.start_eef = None
        self.start_quat = None
        self.target_pointing = None
        self.target_jaw = None
        self.target_quat = None
        self.local_hover = None
        self.local_above = None
        self.arm_duration = None
        self.path_split = None
        self.handoff_eef_distance: float | None = None
        self.info = {
            "task": task,
            "seed": seed,
            "standoff": self.standoff,
            "walk_speed": self.walk_speed,
            "pregrasp_height": self.pregrasp_height,
            "transfer_speed": self.transfer_speed,
            "approach_timeout": self.approach_timeout,
            "waypoint_clearance": self.waypoint_clearance,
            "handoff_step": None,
            "handoff_s": None,
            "handoff_eef_distance": None,
            "handoff_base_error": None,
            "handoff_yaw_error": None,
            "handoff_duration": None,
            "fail_reason": None,
            "final_phase": self.phase,
        }

    def _body_touch(self, state: torch.TensorDict) -> bool:
        try:
            return bool(state[self.body_sensor, "loaded"].any())
        except KeyError:
            return False

    def _fail(self, reason: str) -> None:
        self.phase = FAIL
        self.phase_steps = 0
        self.info["final_phase"] = FAIL
        self.info["fail_reason"] = reason
        return None

    def _world_grip(self, obj: torch.Tensor) -> torch.Tensor:
        return obj[:3] + quat_rotate(obj[3:7].unsqueeze(0), self.grip_point.unsqueeze(0))[0]

    def _target_worlds(self, obj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Hover and clearance waypoint in world coordinates."""
        obj_pos, obj_quat = obj[:3], obj[3:7]
        hover_world = obj_pos + quat_rotate(obj_quat.unsqueeze(0), self.local_hover.unsqueeze(0))[0]
        above_world = obj_pos + quat_rotate(obj_quat.unsqueeze(0), self.local_above.unsqueeze(0))[0]
        return hover_world, above_world

    def _begin_walk(self, base, obj, yaw_now) -> None:
        self.target_base_xy, self.target_yaw = approach_pose(
            base[:2], yaw_now, obj[:2], self.standoff, 0.0,
        )
        self.start_base_xy = base[:2].clone()
        self.start_yaw = yaw_now.clone()
        base_dist = (self.target_base_xy - self.start_base_xy).norm()
        yaw_dist = wrap(self.target_yaw - self.start_yaw).abs()
        # Minimum-jerk peak speed is 1.875 x the average. Give the base/yaw
        # feedforward 70% of its command range so feedback can still track.
        self.walk_duration = torch.maximum(
            base_dist * (1.875 / (0.7 * self.walk_speed)),
            yaw_dist * (1.875 / 0.7),
        ).clamp_min(0.5).reshape(1)
        self.info.update(
            target_base=[float(v) for v in self.target_base_xy],
            target_yaw=float(self.target_yaw),
            walk_duration=float(self.walk_duration),
        )

    def _begin_hover(self, obj, base, wrist, joints) -> None:
        measured = wrist[:3] + quat_rotate(wrist[3:7].unsqueeze(0), self.arm.center.unsqueeze(0))[0]
        self.start_eef = measured.clone()
        self.start_quat = wrist[3:7].clone()
        up = base.new_tensor((0.0, 0.0, 1.0))
        center = self._world_grip(obj)
        hover = center + self.pregrasp_height * up
        above = hover + self.waypoint_clearance * up
        self.local_hover = quat_rotate_inverse(
            obj[3:7].unsqueeze(0), (hover - obj[:3]).unsqueeze(0),
        )[0]
        self.local_above = quat_rotate_inverse(
            obj[3:7].unsqueeze(0), (above - obj[:3]).unsqueeze(0),
        )[0]
        self.target_pointing = -up
        radial = torch.cat((center[:2] - base[:2], center.new_zeros(1)))
        if float(radial.norm()) < 1e-3:
            radial = quat_rotate(base[3:7].unsqueeze(0), base.new_tensor((1.0, 0.0, 0.0)).unsqueeze(0))[0]
        self.target_jaw = radial / radial.norm().clamp_min(1e-6)

        from scipy.spatial.transform import Rotation

        p0 = self.target_pointing.detach().cpu().numpy()
        j0 = self.target_jaw.detach().cpu().numpy()
        y0 = np.cross(j0, p0)
        y0 = y0 / np.linalg.norm(y0)
        matrix = np.stack((p0, y0, j0), axis=1)
        self.target_quat = torch.as_tensor(
            Rotation.from_matrix(matrix).as_quat(), dtype=wrist.dtype, device=self.device,
        ).unsqueeze(0)
        self.q_arm = joints[self.arm_indices][:6].unsqueeze(0).clone()

        first = (above - measured).norm()
        second = (hover - above).norm()
        total = first + second
        self.path_split = (first / total.clamp_min(1e-6)).clamp(0.2, 0.85).reshape(1)
        self.arm_duration = (total / self.transfer_speed).clamp_min(0.5).reshape(1)
        self.info.update(
            hover_point=[float(v) for v in hover],
            above_point=[float(v) for v in above],
            hover_local=[float(v) for v in self.local_hover],
            handoff_duration=float(self.walk_duration + self.arm_duration),
            final_phase="hover",
        )

    @staticmethod
    def _min_jerk(u: float) -> float:
        return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)

    def step(
        self, output: torch.TensorDict, current: torch.Tensor,
    ) -> torch.Tensor | None:
        state = output["physical_state"]
        base = state["robot", "body_pose_w"][0, self.base_body]
        wrist = state["robot", "body_pose_w"][0, self.wrist_body]
        obj = state["object", "body_pose_w"][0, self.object_body]
        joints = state["robot", "joint_pos"][0]
        measured = wrist[:3] + quat_rotate(wrist[3:7].unsqueeze(0), self.arm.center.unsqueeze(0))[0]
        yaw_now = quat_yaw(base[3:7])
        body_touch = self._body_touch(state)
        gravity = quat_rotate_inverse(base[3:7].unsqueeze(0), self.gravity_world)
        finger_target = torch.full((1,), GRIPPER_OPEN, device=self.device)

        if self.phase == "walk":
            if self.target_base_xy is None:
                self._begin_walk(base, obj, yaw_now)
            elapsed = self.phase_steps * self.dt
            duration = float(self.walk_duration[0])
            if body_touch:
                return self._fail("body touched object while walking")
            if elapsed > duration + self.approach_timeout:
                return self._fail("walk timed out")

            u = min(elapsed / max(duration, 1e-6), 1.0)
            s = self._min_jerk(u)
            theta = wrap(self.target_yaw - self.start_yaw)
            desired_xy = self.start_base_xy + s * (self.target_base_xy - self.start_base_xy)
            desired_yaw = self.start_yaw + s * theta
            base_error = (self.target_base_xy - base[:2]).norm()
            target_yaw_error = wrap(self.target_yaw - yaw_now).abs()
            if (
                elapsed >= duration
                and float(base_error) < ARRIVE_DISTANCE
                and float(target_yaw_error) < ARRIVE_YAW
            ):
                self._begin_hover(obj, base, wrist, joints)
                self.phase = "hover"
                self.phase_steps = 0
            else:
                local_error = quat_rotate_inverse(
                    base[3:7].unsqueeze(0),
                    torch.cat((
                        desired_xy - base[:2], torch.zeros_like(desired_xy[:1]),
                    ), -1).unsqueeze(0),
                )[0, :2]
                ds_dt = 30.0 * u * u * (1.0 - u) * (1.0 - u) / max(duration, 1e-6)
                delta_xy = self.target_base_xy - self.start_base_xy
                feedforward = quat_rotate_inverse(
                    base[3:7].unsqueeze(0),
                    torch.cat((
                        ds_dt * delta_xy, torch.zeros_like(desired_xy[:1]),
                    ), -1).unsqueeze(0),
                )[0, :2]
                planar = feedforward + POSITION_GAIN * local_error
                speed = planar.norm()
                if float(speed) > self.walk_speed:
                    planar = planar * (self.walk_speed / float(speed))
                yaw_ff = ds_dt * float(theta)
                velocity = torch.zeros((1, 3), device=self.device)
                velocity[0, :2] = planar
                velocity[0, 2] = (
                    yaw_ff + YAW_GAIN * wrap(desired_yaw - yaw_now)
                ).clamp(-1.0, 1.0)
                joint_goal = torch.cat((self.stow6, finger_target[:, None]), -1)
                arm_command = torch.cat((
                    self.stow6 + self.arm.gravity_offset(joint_goal, gravity),
                    finger_target[:, None],
                ), -1).clamp(self.arm_low, self.arm_high)
                return torch.cat((
                    velocity.to(current.dtype), arm_command.to(current.dtype),
                ), -1).reshape(-1)

        if self.phase == "hover":
            elapsed = self.phase_steps * self.dt
            duration = float(self.arm_duration[0])
            if body_touch:
                return self._fail("body touched object while hovering")
            if elapsed > duration + self.approach_timeout:
                return self._fail("hover timed out")

            u = min(elapsed / max(duration, 1e-6), 1.0)
            s = self._min_jerk(u)
            hover_world, above_world = self._target_worlds(obj)
            split = float(self.path_split[0])
            if s <= split:
                q = s / max(split, 1e-6)
                w = self._min_jerk(q)
                eef_goal = self.start_eef + w * (above_world - self.start_eef)
            else:
                q = (s - split) / max(1.0 - split, 1e-6)
                w = self._min_jerk(q)
                eef_goal = above_world + w * (hover_world - above_world)

            # Keep the gripper at the final top-down orientation through the
            # EEF move, as the legacy approach does, so IK reaches the same
            # joint branch that MPC expects instead of a slerped one.
            pointing = self.target_pointing.unsqueeze(0)
            jaw = self.target_jaw.unsqueeze(0)

            eef_error = (measured - hover_world).norm()
            base_error = (self.target_base_xy - base[:2]).norm()
            target_yaw_error = wrap(self.target_yaw - yaw_now).abs()
            if (
                elapsed >= duration
                and float(eef_error) < self.hover_tolerance
                and float(base_error) < 2 * ARRIVE_DISTANCE
                and float(target_yaw_error) < 2 * ARRIVE_YAW
            ):
                self.phase = MPC
                self.phase_steps = 0
                self.handoff_eef_distance = float(eef_error)
                self.info["handoff_eef_distance"] = float(eef_error)
                self.info["handoff_base_error"] = float(base_error)
                self.info["handoff_yaw_error"] = float(target_yaw_error)
                self.info["final_phase"] = MPC
                return None

            finger_now = joints[self.finger_joint][None].expand(1, 1)
            q_base = quat_rotate_inverse(
                base[3:7].unsqueeze(0), (eef_goal - base[:3]).unsqueeze(0),
            )
            p_base = quat_rotate_inverse(base[3:7].unsqueeze(0), pointing)
            j_base = quat_rotate_inverse(base[3:7].unsqueeze(0), jaw)
            q_ik, ik_error = self.ik.solve(
                self.q_arm,
                q_base,
                p_base,
                j_base,
                offset=self.arm.gravity_offset(
                    torch.cat((self.q_arm, finger_now), -1), gravity,
                ),
            )
            self.q_arm = q_ik
            arm_target = q_ik
            joint_goal = torch.cat((arm_target, finger_target[:, None]), -1)
            arm_command = torch.cat((
                arm_target + self.arm.gravity_offset(joint_goal, gravity),
                finger_target[:, None],
            ), -1)
            arm_command = arm_command.clamp(self.arm_low, self.arm_high)
            previous = current[3:]
            arm_command = (
                previous + (arm_command - previous).clamp(-self.arm_rate, self.arm_rate)
            ).clamp(self.arm_low, self.arm_high)
            self.info["max_ik_error"] = max(
                float(self.info.get("max_ik_error", 0.0)), float(ik_error.max()),
            )
            velocity = torch.zeros((1, 3), device=self.device)
            return torch.cat((
                velocity.to(current.dtype), arm_command.to(current.dtype),
            ), -1).reshape(-1)

        if self.phase in (MPC, FAIL):
            return None

        velocity = torch.zeros((1, 3), device=self.device)
        joint_goal = torch.cat((self.stow6, finger_target[:, None]), -1)
        arm_command = torch.cat((
            self.stow6 + self.arm.gravity_offset(joint_goal, gravity),
            finger_target[:, None],
        ), -1).clamp(self.arm_low, self.arm_high)
        self.info["final_phase"] = self.phase
        return torch.cat((
            velocity.to(current.dtype), arm_command.to(current.dtype),
        ), -1).reshape(-1)


@cache
def tire_extents() -> tuple[float, float, float]:
    """Tire mesh inner radius, outer radius and half width from ``tire.npz``."""
    from newrl.assets.objects.props import TIRE_ASSET

    with np.load(TIRE_ASSET) as data:
        vertices = data["vertices"]
    radius = np.hypot(vertices[:, 0], vertices[:, 2])
    return float(radius.min()), float(radius.max()), float(np.abs(vertices[:, 1]).max())


class TireApproach:
    """Smooth sequential base+EEF move to a sampled tire rim hover point, then MPC.

    The rim point lies on the top sidewall at the inner hole radius or the outer
    tread radius, within ``rim_angle`` of the line from the tire centre to the
    robot. The arm is raised to stow first, the base walks to the rim stand-off
    while the arm stays stowed, then the EEF moves down to the sampled target:
    outer rim hovers above the sidewall, while inner rim moves over the hole and
    descends inside it to the sampled depth. Reaching the target hands directly
    to the manipulation MPC; ``rim="both"`` picks the rim from the episode seed.
    """

    def __init__(
        self,
        executor,
        task: str,
        seed: int,
        *,
        rim: str = "inner",
        hover_height: float | tuple[float, float] = (0.02, 0.08),
        inner_rim_inset: float = 0.16,
        rim_angle: float = math.radians(20.0),
        standoff: float = DEFAULT_STANDOFF,
        walk_speed: float = DEFAULT_WALK_SPEED,
        transfer_speed: float = DEFAULT_TRANSFER_SPEED,
        settle_time: float = DEFAULT_SETTLE_TIME,
        approach_timeout: float = DEFAULT_APPROACH_TIMEOUT,
        hover_tolerance: float = 0.06,
        body_sensor: str = "body_object_touch",
    ) -> None:
        if rim not in ("inner", "outer", "both"):
            raise ValueError(f"Unknown tire rim {rim!r}")
        self.executor = executor
        self.task = task
        self.seed = seed
        self.device = executor.device
        self.dt = float(executor.control_dt)
        self.n = int(executor.num_envs)
        if self.n != 1:
            raise ValueError("TireApproach is written for a single executor world")
        self.rim_request = rim
        self.rim = ("inner" if seed % 2 == 0 else "outer") if rim == "both" else rim
        self.rim_angle = float(rim_angle)
        self.standoff = float(standoff)
        self.walk_speed = float(walk_speed)
        self.transfer_speed = float(transfer_speed)
        self.settle_time = float(settle_time)
        self.approach_timeout = float(approach_timeout)
        self.hover_tolerance = float(hover_tolerance)
        self.body_sensor = body_sensor
        self.rng = random.Random(int(seed))
        self.delta = self.rng.uniform(-self.rim_angle, self.rim_angle)
        if isinstance(hover_height, (tuple, list)):
            low, high = map(float, hover_height)
            if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low <= high):
                raise ValueError("hover_height range must be finite, ordered and nonnegative")
            self.hover_range = (low, high)
            self.hover_height = self.rng.uniform(low, high)
        else:
            self.hover_height = float(hover_height)
            if not math.isfinite(self.hover_height) or self.hover_height < 0.0:
                raise ValueError("hover_height must be finite and nonnegative")
            self.hover_range = (self.hover_height, self.hover_height)
        self.inner_rim_inset = float(inner_rim_inset)
        if not math.isfinite(self.inner_rim_inset) or self.inner_rim_inset < 0.0:
            raise ValueError("inner_rim_inset must be finite and nonnegative")
        inner_radius, outer_radius, half_width = tire_extents()
        self.half_width = half_width
        if self.rim == "inner":
            self.radius = inner_radius - self.inner_rim_inset
            if not 0.0 < self.radius < outer_radius:
                raise ValueError(
                    f"inner_rim_inset {self.inner_rim_inset} leaves no room inside "
                    f"the tire hole radius {inner_radius}"
                )
            if not self.hover_height < 2.0 * half_width:
                raise ValueError("inner rim hover depth must stay inside the tire width")
            self.hover_kind = "inside_hole"
        else:
            self.radius = outer_radius
            self.hover_kind = "above_surface"

        robot = executor.scene.entities["robot"]
        (self.base_body,), _ = robot.find_bodies("base_link")
        (self.wrist_body,), _ = robot.find_bodies("arm_link_wr1")
        self.object_body = executor.scene.entities["object"].root_body_index(
            executor.model,
        )
        self.joint_names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
        self.arm_indices = torch.tensor(
            [self.joint_names.index(name) for name in ARM_JOINTS], device=self.device,
        )
        self.finger_joint = self.joint_names.index("arm_f1x")
        self.arm = ArmKinematics(executor, GRASP_CENTER)
        self.ik = ArmIK(self.arm, self.n)
        self.stow6 = torch.tensor(
            STOW_ARM[:6], dtype=torch.float32, device=self.device,
        ).expand(self.n, -1).clone()
        self.gravity_world = torch.tensor(
            (0.0, 0.0, -GRAVITY), dtype=torch.float32, device=self.device,
        ).expand(self.n, 3)
        bounds = torch.tensor(SPOT_ARM_BOUNDS, dtype=torch.float32, device=self.device)
        self.arm_low, self.arm_high = bounds[:, 0], bounds[:, 1]
        self.arm_rate = torch.tensor(
            ARM_RATE, dtype=torch.float32, device=self.device,
        ) * self.dt

        self.q_arm = self.stow6.clone()
        self.phase = SETTLE
        self.phase_steps = 0
        self.mpc_step = 0
        self.started_at = None
        self.local_rim = None
        self.local_hover = None
        self.local_above = None
        self.local_jaw = None
        self.path_split = None
        self.arm_path_split = None
        self.approach_clearance = 0.10
        self.start_base_xy = None
        self.start_yaw = None
        self.target_base_xy = None
        self.target_yaw = None
        self.arm_start_eef = None
        self.arm_start_quat = None
        self.target_pointing = None
        self.target_jaw = None
        self.duration = None
        self.walk_duration = None
        self.arm_duration = None
        self.start_quat = None
        self.start_eef = None
        self.start_pointing = None
        self.start_jaw = None
        self.handoff_eef_distance: float | None = None
        self.info = {
            "task": task,
            "seed": seed,
            "rim": self.rim,
            "rim_request": rim,
            "rim_angle_deg": math.degrees(self.rim_angle),
            "delta_deg": math.degrees(self.delta),
            "rim_radius": self.radius,
            "inner_rim_inset": self.inner_rim_inset,
            "hover_kind": self.hover_kind,
            "hover_height": self.hover_height,
            "hover_height_range": list(self.hover_range),
            "standoff": self.standoff,
            "walk_speed": self.walk_speed,
            "transfer_speed": self.transfer_speed,
            "settle_time": self.settle_time,
            "approach_timeout": self.approach_timeout,
            "handoff_step": None,
            "handoff_s": None,
            "handoff_eef_distance": None,
            "handoff_base_error": None,
            "handoff_yaw_error": None,
            "handoff_duration": None,
            "final_phase": self.phase,
        }

    def _body_touch(self, state: torch.TensorDict) -> bool:
        try:
            return bool(state[self.body_sensor, "loaded"].any())
        except KeyError:
            return False

    def _begin_hover(self, obj, base, wrist, joints) -> None:
        obj_pos, obj_quat = obj[:, :3], obj[:, 3:7]
        axis_world = quat_rotate(
            obj_quat.expand(self.n, 4),
            obj.new_tensor((0.0, 1.0, 0.0)).expand(self.n, 3),
        )
        side = torch.where(
            axis_world[:, 2] >= 0,
            torch.ones(self.n, device=self.device),
            -torch.ones(self.n, device=self.device),
        )
        to_robot = base[:, :3] - obj_pos
        planar = to_robot - (to_robot * axis_world).sum(-1, keepdim=True) * axis_world
        local_planar = quat_rotate_inverse(obj_quat.expand(self.n, 4), planar)
        norm = local_planar[:, [0, 2]].norm(dim=-1)
        fallback = torch.stack((
            torch.ones_like(norm), torch.zeros_like(norm), torch.zeros_like(norm),
        ), -1)
        local_planar = torch.where(
            (norm > 1e-4)[:, None], local_planar, fallback,
        )
        phi = torch.atan2(local_planar[:, 2], local_planar[:, 0]) + self.delta
        radial_local = torch.stack((phi.cos(), torch.zeros_like(phi), phi.sin()), -1)
        y_rim = side * self.half_width
        if self.rim == "inner":
            # The inner-rim point is in the hole, with the gripper lowered into
            # the tire width by the sampled depth rather than hovering above it.
            y_hover = side * (self.half_width - self.hover_height)
        else:
            y_hover = side * (self.half_width + self.hover_height)
        rim_local = radial_local * self.radius + torch.stack((
            torch.zeros_like(phi), y_rim, torch.zeros_like(phi),
        ), -1)
        hover_local = radial_local * self.radius + torch.stack((
            torch.zeros_like(phi), y_hover, torch.zeros_like(phi),
        ), -1)
        above_local = radial_local * self.radius + torch.stack((
            torch.zeros_like(phi),
            side * (self.half_width + self.approach_clearance),
            torch.zeros_like(phi),
        ), -1)
        radial_world = quat_rotate(obj_quat.expand(self.n, 4), radial_local)
        surface_normal = axis_world * side[:, None]
        rim_world = obj_pos + quat_rotate(obj_quat.expand(self.n, 4), rim_local)
        hover_world = obj_pos + quat_rotate(obj_quat.expand(self.n, 4), hover_local)
        above_world = obj_pos + quat_rotate(obj_quat.expand(self.n, 4), above_local)
        self.local_rim = rim_local
        self.local_hover = hover_local
        self.local_above = above_local if self.rim == "inner" else None
        self.local_jaw = -radial_world
        self.target_pointing = -surface_normal
        self.target_jaw = -radial_world

        yaw_now = quat_yaw(base[:, 3:7])
        outward = radial_world[:, :2]
        outward_norm = outward.norm(dim=-1)
        fallback = base[:, :2] - obj_pos[:, :2]
        fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        outward = torch.where(
            (outward_norm > 1e-4)[:, None],
            outward / outward_norm.clamp_min(1e-6)[:, None],
            fallback,
        )
        target_xy = rim_world[:, :2] + self.standoff * outward
        target_yaw = torch.atan2(-outward[:, 1], -outward[:, 0])
        self.start_base_xy = base[:, :2].clone()
        self.start_yaw = yaw_now.clone()
        self.target_base_xy = target_xy
        self.target_yaw = target_yaw

        from scipy.spatial.transform import Rotation

        p0, j0 = self.target_pointing[0].detach().cpu().numpy(), self.target_jaw[0].detach().cpu().numpy()
        y0 = np.cross(j0, p0)
        y0 = y0 / np.linalg.norm(y0)
        matrix = np.stack((p0, y0, j0), axis=1)
        self.target_quat = torch.as_tensor(
            Rotation.from_matrix(matrix).as_quat(), dtype=base.dtype, device=self.device,
        ).unsqueeze(0)

        base_dist = (target_xy - base[:, :2]).norm(dim=-1)
        yaw_dist = wrap(target_yaw - yaw_now).abs()
        # Minimum-jerk peak speed is 1.875 x the average. Give the base/yaw
        # feedforward 70% of its command range so feedback can still track.
        self.walk_duration = torch.maximum(
            base_dist * (1.875 / (0.7 * self.walk_speed)),
            yaw_dist * (1.875 / 0.7),
        ).clamp_min(0.5)
        self.duration = self.walk_duration
        self.info.update(
            rim=self.rim,
            rim_radius=self.radius,
            inner_rim_inset=self.inner_rim_inset,
            hover_kind=self.hover_kind,
            hover_height=self.hover_height,
            rim_point=[float(v) for v in rim_world[0]],
            hover_point=[float(v) for v in hover_world[0]],
            hover_local=[float(v) for v in hover_local[0]],
            rim_local=[float(v) for v in rim_local[0]],
            final_phase="walk",
        )

    def _target_worlds(self, obj) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obj_pos, obj_quat = obj[:3], obj[3:7]
        rim_world = obj_pos + quat_rotate(obj_quat, self.local_rim[0])
        hover_world = obj_pos + quat_rotate(obj_quat, self.local_hover[0])
        above_world = (
            obj_pos + quat_rotate(obj_quat, self.local_above[0])
            if self.local_above is not None
            else hover_world
        )
        return rim_world, hover_world, above_world, obj_quat

    def _begin_arm(self, obj, base, wrist, joints) -> None:
        measured = wrist[:3] + quat_rotate(wrist[3:7], self.arm.center)
        _, hover_world, above_world, _ = self._target_worlds(obj)
        self.arm_start_eef = measured.unsqueeze(0).clone()
        self.arm_start_quat = wrist[3:7].unsqueeze(0).clone()
        self.q_arm = joints[self.arm_indices[:6]].unsqueeze(0).clone()
        if self.rim == "inner":
            first = (above_world - measured).norm()
            second = (hover_world - above_world).norm()
            path_length = first + second
            self.arm_path_split = (first / path_length.clamp_min(1e-6)).clamp(0.3, 0.85).reshape(1)
        else:
            path_length = (hover_world - measured).norm()
            self.arm_path_split = None
        self.arm_duration = (path_length / self.transfer_speed).clamp_min(0.4).reshape(1)
        self.info["handoff_duration"] = float(
            self.walk_duration[0] + self.arm_duration[0]
        )

    def step(
        self, output: torch.TensorDict, current: torch.Tensor,
    ) -> torch.Tensor | None:
        state = output["physical_state"]
        base = state["robot", "body_pose_w"][0, self.base_body]
        wrist = state["robot", "body_pose_w"][0, self.wrist_body]
        obj = state["object", "body_pose_w"][0, self.object_body]
        joints = state["robot", "joint_pos"][0]
        measured = wrist[:3] + quat_rotate(wrist[3:7], self.arm.center)
        yaw_now = quat_yaw(base[3:7])
        body_touch = self._body_touch(state)

        if self.phase == SETTLE:
            if self.phase_steps * self.dt >= self.settle_time:
                self._begin_hover(obj.unsqueeze(0), base.unsqueeze(0), wrist.unsqueeze(0),
                                  joints.unsqueeze(0))
                self.phase = "walk"
                self.phase_steps = 0
                self.started_at = self.phase_steps

        if self.phase == "walk":
            elapsed = self.phase_steps * self.dt
            duration = float(self.walk_duration[0])
            if body_touch or elapsed > duration + self.approach_timeout:
                self.phase = FAIL
                self.phase_steps = 0
                self.info["final_phase"] = self.phase
                self.info["fail_reason"] = (
                    "body touched object while walking" if body_touch else "walk timed out"
                )
                return None
            u = min(elapsed / max(duration, 1e-6), 1.0)
            s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
            theta = self.target_yaw - self.start_yaw
            theta = torch.atan2(theta.sin(), theta.cos())
            desired_xy = self.start_base_xy + s * (self.target_base_xy - self.start_base_xy)
            desired_yaw = self.start_yaw + s * theta
            base_error = (self.target_base_xy[0] - base[:2]).norm()
            target_yaw_error = wrap(self.target_yaw[0] - yaw_now).abs()
            if (
                elapsed >= duration
                and float(base_error) < ARRIVE_DISTANCE
                and float(target_yaw_error) < ARRIVE_YAW
            ):
                self._begin_arm(obj, base, wrist, joints)
                self.phase = "hover"
                self.phase_steps = 0
            else:
                local_error = quat_rotate_inverse(
                    base[3:7].unsqueeze(0),
                    torch.cat((
                        desired_xy - base[:2], torch.zeros_like(desired_xy[:, :1]),
                    ), -1),
                )[0, :2]
                ds_dt = 30.0 * u * u * (1.0 - u) * (1.0 - u) / max(duration, 1e-6)
                delta_xy = self.target_base_xy - self.start_base_xy
                feedforward = quat_rotate_inverse(
                    base[3:7].unsqueeze(0),
                    torch.cat((
                        ds_dt * delta_xy, torch.zeros_like(desired_xy[:, :1]),
                    ), -1),
                )[0, :2]
                planar = feedforward + POSITION_GAIN * local_error
                speed = planar.norm()
                if float(speed) > self.walk_speed:
                    planar = planar * (self.walk_speed / float(speed))
                velocity = torch.zeros((1, 3), device=self.device)
                velocity[0, :2] = planar
                yaw_feedforward = ds_dt * float(theta[0])
                velocity[0, 2] = (
                    yaw_feedforward + YAW_GAIN * wrap(desired_yaw - yaw_now)
                ).clamp(-1.0, 1.0)
                gravity = quat_rotate_inverse(
                    base[3:7].unsqueeze(0), self.gravity_world,
                )
                finger_target = torch.full((1,), GRIPPER_OPEN, device=self.device)
                joint_goal = torch.cat((self.stow6, finger_target[:, None]), -1)
                arm_command = torch.cat((
                    self.stow6 + self.arm.gravity_offset(joint_goal, gravity),
                    finger_target[:, None],
                ), -1).clamp(self.arm_low, self.arm_high)
                return torch.cat((
                    velocity.to(current.dtype), arm_command.to(current.dtype),
                ), -1).reshape(-1)

        if self.phase == "hover":
            elapsed = self.phase_steps * self.dt
            duration = float(self.arm_duration[0])
            if body_touch or elapsed > duration + self.approach_timeout:
                self.phase = FAIL
                self.phase_steps = 0
                self.info["final_phase"] = self.phase
                self.info["fail_reason"] = (
                    "body touched object" if body_touch else "hover timed out"
                )
                return None

            u = min(elapsed / max(duration, 1e-6), 1.0)
            s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
            _, hover_world, above_world, obj_quat = self._target_worlds(obj)
            if self.local_above is not None:
                above_w = above_world.unsqueeze(0)
                hover_w = hover_world.unsqueeze(0)
                split = float(self.arm_path_split[0])
                if s <= split:
                    q = s / max(split, 1e-6)
                    w = q * q * q * (10.0 - 15.0 * q + 6.0 * q * q)
                    eef_goal = self.arm_start_eef + w * (above_w - self.arm_start_eef)
                else:
                    q = (s - split) / max(1.0 - split, 1e-6)
                    w = q * q * q * (10.0 - 15.0 * q + 6.0 * q * q)
                    eef_goal = above_w + w * (hover_w - above_w)
            else:
                eef_goal = self.arm_start_eef + s * (
                    hover_world.unsqueeze(0) - self.arm_start_eef
                )
            quat = self.arm_start_quat
            other = self.target_quat
            dot = (quat * other).sum(-1, keepdim=True)
            other = torch.where(dot < 0, -other, other)
            dot = dot.abs().clamp(max=1.0)
            angle = torch.acos(dot)
            sin = torch.sin(angle)
            small = sin.abs() < 1e-5
            w0 = torch.where(small, torch.full_like(dot, 1.0 - s), torch.sin((1.0 - s) * angle) / sin.clamp_min(1e-6))
            w1 = torch.where(small, torch.full_like(dot, s), torch.sin(s * angle) / sin.clamp_min(1e-6))
            quat = w0 * quat + w1 * other
            quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            p = quat_rotate(quat, quat.new_tensor((1.0, 0.0, 0.0)).expand(self.n, 3))
            j = quat_rotate(quat, quat.new_tensor((0.0, 0.0, 1.0)).expand(self.n, 3))

            eef_error = (measured - hover_world).norm()
            base_error = (self.target_base_xy[0] - base[:2]).norm()
            target_yaw_error = wrap(self.target_yaw[0] - yaw_now).abs()
            if (
                elapsed >= duration
                and float(eef_error) < self.hover_tolerance
                and float(base_error) < 2 * ARRIVE_DISTANCE
                and float(target_yaw_error) < 2 * ARRIVE_YAW
            ):
                self.phase = MPC
                self.phase_steps = 0
                self.handoff_eef_distance = float(eef_error)
                self.info["handoff_eef_distance"] = float(eef_error)
                self.info["handoff_base_error"] = float(base_error)
                self.info["handoff_yaw_error"] = float(target_yaw_error)
                self.info["final_phase"] = self.phase
                return None

            gravity = quat_rotate_inverse(
                base[3:7].unsqueeze(0), self.gravity_world,
            )
            finger_now = joints[self.finger_joint][None].expand(1, 1)
            finger_target = torch.full((1,), GRIPPER_OPEN, device=self.device)
            q_base = quat_rotate_inverse(
                base[3:7].unsqueeze(0), eef_goal - base[:3],
            )
            p_base = quat_rotate_inverse(base[3:7].unsqueeze(0), p)
            j_base = quat_rotate_inverse(base[3:7].unsqueeze(0), j)
            q_ik, ik_error = self.ik.solve(
                self.q_arm,
                q_base,
                p_base,
                j_base,
                offset=self.arm.gravity_offset(
                    torch.cat((self.q_arm, finger_now), -1), gravity,
                ),
            )
            self.q_arm = q_ik
            arm_target = q_ik
            joint_goal = torch.cat((arm_target, finger_target[:, None]), -1)
            arm_command = torch.cat((
                arm_target + self.arm.gravity_offset(joint_goal, gravity),
                finger_target[:, None],
            ), -1)
            arm_command = arm_command.clamp(self.arm_low, self.arm_high)
            previous = current[3:]
            arm_command = (
                previous
                + (arm_command - previous).clamp(-self.arm_rate, self.arm_rate)
            ).clamp(self.arm_low, self.arm_high)
            self.info["max_ik_error"] = max(
                float(self.info.get("max_ik_error", 0.0)), float(ik_error.max()),
            )
            velocity = torch.zeros((1, 3), device=self.device)
            return torch.cat((
                velocity.to(current.dtype), arm_command.to(current.dtype),
            ), -1).reshape(-1)

        if self.phase in (MPC, FAIL):
            return None

        velocity = torch.zeros((1, 3), device=self.device)
        arm_target = self.stow6
        gravity = quat_rotate_inverse(base[3:7].unsqueeze(0), self.gravity_world)
        finger_target = torch.full((1,), GRIPPER_OPEN, device=self.device)
        joint_goal = torch.cat((arm_target, finger_target[:, None]), -1)
        arm_command = torch.cat((
            arm_target + self.arm.gravity_offset(joint_goal, gravity),
            finger_target[:, None],
        ), -1).clamp(self.arm_low, self.arm_high)
        self.info["final_phase"] = self.phase
        return torch.cat((
            velocity.to(current.dtype), arm_command.to(current.dtype),
        ), -1).reshape(-1)


def rejection_reasons(
    series: list[dict],
    ended: str | None,
    control_dt: float,
    success_hold: float,
    solved: float,
) -> list[str]:
    """Reasons a rollout fails the final upright and hold requirements."""
    if not series:
        return ["no_steps"]

    reasons: list[str] = []
    if ended == "terminated":
        reasons.append("terminated")

    if float(series[-1]["upright_error"]) > solved:
        reasons.append("not_solved")

    held = 0.0
    for row in reversed(series):
        if float(row["upright_error"]) > solved:
            break
        held += control_dt

    if held + 1e-9 < success_hold:
        reasons.append("upright_not_held")

    return reasons
