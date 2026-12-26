"""Release-hold acceptance tracker for upright MPC rollouts."""

from dataclasses import dataclass


@dataclass
class ReleaseHold:
    """Track continuous upright, contact-free steps after the arm has released.

    ``update`` advances one control step once manipulation is underway and
    returns whether a continuous hold of ``required`` steps has completed.
    Any renewed arm contact or tilt resets the streak; non-arm contact marks
    the run forbidden. ``reasons`` names why a finished rollout was rejected.
    """

    required: int
    consecutive: int = 0
    arm_contacted: bool = False
    forbidden: bool = False

    def __post_init__(self) -> None:
        if self.required < 1:
            raise ValueError("ReleaseHold required steps must be positive")

    def update(
        self,
        upright: bool,
        arm_contact: bool,
        body_contact: bool,
        started_mpc: bool,
    ) -> bool:
        if bool(body_contact):
            self.forbidden = True
        if bool(arm_contact):
            self.arm_contacted = True
        if not started_mpc:
            self.consecutive = 0
            return False
        if bool(arm_contact) or not bool(upright):
            self.consecutive = 0
            return False
        self.consecutive += 1
        return self.consecutive >= self.required

    def reasons(self, ended: str | None, solved: bool) -> list[str]:
        reasons: list[str] = []
        if ended == "terminated":
            reasons.append("terminated")
        if not solved:
            reasons.append("not_solved")
        if not self.arm_contacted:
            reasons.append("no_arm_contact")
        if self.forbidden:
            reasons.append("non_arm_contact")
        if not reasons and self.consecutive < self.required:
            reasons.append("not_settled")
        return reasons
