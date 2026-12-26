"""Unitree Go2 for the jumping task: robokit's jump scene (examples/sim_mpc/12_go2_jump.py).

Robokit starts from Menagerie's MJX Go2 (`go2_mjx.xml`) and tunes it for jumping
with weak position servos at a 20 ms step. `RobokitJumpScene` applies the same edits:
- base mass 7.921 kg;
- only the feet and fitted thigh/calf capsules meet the floor; the base, hips and the
  original leg shapes have no contacts, and nothing touches itself;
- foot spheres of 33 mm with condim 3 and priority 0, so MuJoCo mixes their friction
  with the floor's by maximum (robokit's 1.0 sliding friction);
- no joint friction loss.
Robokit's light joint damping (0.65, integrated explicitly: Euler without Euler damping)
lives in the servo here (`ActuatorGroup.damping`), whose velocity term MuJoCo's Euler
integrator treats explicitly; the joints' passive damping is zeroed. Menagerie's
2.0 damping would make the legs four times slower to swing.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import mujoco
from assetx import (
    Compose,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveSceneSettings,
    RemoveSensors,
    Transform,
)

from newrl.assets.cooking import cooked_robot, cooked_usd, robot_model_dir
from newrl.core.robots import ActuatorGroup, RobotConfig

MENAGERIE_GO2 = (
    "https://github.com/google-deepmind/mujoco_menagerie/tree/"
    "79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_go2"
)
RECIPE = "newrl_mpc:go2"
LEGS = ("FL", "FR", "RL", "RR")
STANDING_HEIGHT = 0.27  # the menagerie keyframe "home": base height with the legs in this pose
FOOT_RADIUS = 0.033  # robokit's foot sphere; Menagerie's MJX sphere is 0.0175
BASE_MASS = 7.921
SERVO_STIFFNESS, SERVO_DAMPING = 30.0, 0.65
# Robokit's floor capsules (fromto, radius) in each link's frame: the thigh below the hip head, and the calf's floor side.
CAPSULES = {"thigh": ([-0.01, 0, -0.05, -0.0025, 0, -0.2], 0.03), "calf": ([0, 0, 0.01, 0.001, 0, -0.195], 0.02)}


@dataclass(frozen=True)
class RobokitJumpScene(Transform):
    """Robokit's contact, mass and joint edits of the MJX Go2 for jumping."""

    @override
    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        spec.body("base").mass = BASE_MASS
        for joint in spec.joints:
            if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
                joint.damping[0], joint.frictionloss = 0.0, 0.0  # damping moves to the servo
        for geom in list(spec.geoms):
            if geom.group != 3:  # visual
                continue
            if geom.name in LEGS:
                geom.priority, geom.condim, geom.size[0] = 0, 3, FOOT_RADIUS
                geom.contype, geom.conaffinity = 0, 1
            else:
                spec.delete(geom)
        for leg in LEGS:
            for link, (fromto, radius) in CAPSULES.items():
                spec.body(f"{leg}_{link}").add_geom(
                    name=f"{leg}_{link}_capsule", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=fromto,
                    size=[radius, 0, 0], group=3, contype=0, conaffinity=1,
                )
        spec.compile()
        return replace(asset, spec=spec)


def build_go2(vendor_dir: Path) -> MujocoAsset:
    return Compose([
        NormalizeGeomNames(),
        NormalizeJointNames(),
        RemoveSensors(names=[".*"]),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        RobokitJumpScene(),
    ]).transform(MujocoAsset.from_file(vendor_dir / "go2_mjx.xml"))


def assetx_go2() -> RobotConfig:
    """The 12-DoF Go2 standing at 27 cm with robokit's position servos (kp 30, explicit damping 0.65)."""
    bundle = cooked_robot(RECIPE, robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        position=(0.0, 0.0, STANDING_HEIGHT),
        joint_position={".*_hip_joint": 0.0, ".*_thigh_joint": 0.9, ".*_calf_joint": -1.8},
        actuators=(ActuatorGroup(
            joint_names=(".*",), stiffness=SERVO_STIFFNESS, damping=SERVO_DAMPING, armature=0.01,
            viscous_damping=0.0, friction=0.0,
        ),),
    )
