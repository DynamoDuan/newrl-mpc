"""Receding-horizon sampling MPC on NewRL's stateless environment.

A port of robokit's SimMPC (MPPI with an elite temperature), without its
coarse-to-fine stages, start-state replicas, wide draws and iLQR mode.

Each `plan` from every instance's executed checkpoint:
1. Tile the checkpoint into `num_samples - 1` planner worlds per instance
   (instance-major) and roll out the plan (draw 0) plus Gaussian draws of the
   knot offsets added to the reference joint targets.
2. Move the plan to the softmax-weighted mean of its elite draws (temperature:
   the elites' cost spread), refit and decay the knot noise, and redraw until
   the best draw beats the plan by less than `min_improvement`, `patience` times.
3. Score the moved plan on the planner model (the executor when both share a
   config); keep the best draw instead if it costs over `best_draw_margin`
   temperatures more.
4. Return the next `ctrl_steps` actions, then shift the knots forward.

Rewards are per-step tracking rewards; a draw's cost is the negative mean reward
over the horizon, the last step weighted by `terminal_scale`.
"""

import re
from dataclasses import dataclass, replace

import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.configs import EnvironmentConfig
from newrl.core.env import StatelessEnvironment

from newrl_mpc.cameras import without_cameras


def quadratic_spline_basis(positions: np.ndarray, horizon: float, num_nodes: int) -> np.ndarray:
    """Robokit's quadratic not-a-knot spline: weights [len(positions), num_nodes] of nodes spaced evenly on [0, horizon]."""
    x = np.linspace(0, horizon, num_nodes)
    knots = np.r_[x[0] - (x[1] - x[0]) / 2, (x[1:] + x[:-1]) / 2, x[-1] + (x[-1] - x[-2]) / 2]
    n, h, dt = len(knots), np.diff(knots), x - knots[:-1]
    A = np.diag(np.r_[1.0, 2 * dt[1:] - dt[1:] ** 2 / h[1:] - dt[:-1] ** 2 / h[:-1] + h[:-1], 1.0])
    A += np.diag(np.r_[-(1 + h[0] / h[1]), dt[1:] ** 2 / h[1:]], 1) + np.diag(np.r_[h[0] / h[1], np.zeros(n - 3)], 2)
    A += np.diag(np.r_[h[:-1] - 2 * dt[:-1] + dt[:-1] ** 2 / h[:-1], -(1 + h[-1] / h[-2])], -1)
    A += np.diag(np.r_[np.zeros(n - 3), h[-1] / h[-2]], -2)
    i = np.clip(np.digitize(positions, knots) - 1, 0, n - 2)
    t, hi, di = positions - knots[i], h[i], dt[i]
    slopes = np.linalg.solve(A, np.r_[np.zeros((1, num_nodes)), 2 * np.diff(np.eye(num_nodes), axis=0),
                                       np.zeros((1, num_nodes))])
    b0, b1 = slopes[i], slopes[i + 1]
    basis = np.eye(num_nodes)[i] - b0 * di[:, None] - (b1 - b0) * (di**2 / (2 * hi))[:, None] + b0 * t[:, None]
    return basis + (b1 - b0) * (t**2 / (2 * hi))[:, None]


@dataclass(frozen=True)
class SamplingMPCConfig:
    num_samples: int = 2048
    """Draws per iteration, one budget reserved for scoring the moved plan."""
    horizon_steps: int = 40
    node_steps: int = 5
    ctrl_steps: int = 5
    max_iterations: int = 16
    min_improvement: float = 0.01
    relative_improvement: bool = False
    """Compare the best draw's improvement with min_improvement times the plan's cost."""
    min_iterations: int = 1
    patience: int = 1
    ctrl_std: float = 0.05
    ctrl_std_range: float | None = None
    """If set, each joint's knot noise is this fraction of half its target range (robokit's DIAL-style schedule);
    it replaces ctrl_std."""
    interpolation: str = "linear"
    """How knots shape a plan between them: "linear", or "quadratic" (robokit's spline)."""
    torque_std: float | None = None
    """If set, each joint's knot noise is at least torque_std / stiffness (rad), so soft joints explore more."""
    std_growth: float = 2.0
    noise_decay: float = 0.1 ** (1 / 16)
    std_gamma: float = 0.5
    min_std: float = 1e-3
    elite_ratio: float = 0.2
    best_draw_margin: float = 4.0
    terminal_scale: float = 1.0
    compile_mdp: bool = True
    """Fuse the task step of planner rollouts with torch.compile (NewRL's rollout_rewards)."""
    seed: int = 0

    def __post_init__(self) -> None:
        if self.num_samples < 3 or self.horizon_steps < 1 or self.node_steps < 1:
            raise ValueError("Need num_samples >= 3 and positive horizon/node steps")
        if not 1 <= self.ctrl_steps <= self.horizon_steps:
            raise ValueError("ctrl_steps must lie in [1, horizon_steps]")
        if self.interpolation not in ("linear", "quadratic"):
            raise ValueError("interpolation must be 'linear' or 'quadratic'")


class SamplingMPC:
    """Plan joint-target offsets around a reference for `batch_size` instances.

    The environment's MDP must expose `reference_frames(frames)["joint_pos"]`
    (robot joint order) and `motion_t` in its state; actions must be a single
    `JointPosition(scale=1)` component, so action = target - nominal.
    """

    def __init__(
        self,
        config: SamplingMPCConfig,
        env_config: EnvironmentConfig,
        batch_size: int = 1,
        feedforward: dict[str, torch.Tensor] | None = None,
        planner_config: EnvironmentConfig | None = None,
        record_entities: tuple[str, ...] = (),
        target_limits: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        """`feedforward` maps joint names to holding torques per reference frame [frames] (N m).
        The reference targets the plans offset are shifted by torque / stiffness, so the
        position drives supply that torque at the reference pose.

        `planner_config` is the model the draws are rolled out in; it defaults to
        `env_config`, the executed system. It must share the scene, task and checkpoint
        fields and may use cheaper solver settings (iterations, substeps).

        With `record_entities`, each `plan` rolls the executed plan out once more on the
        planner model and keeps its per-step world body poses in `planned`
        (entity -> [batch, horizon, bodies, 7]): what the planner expected to happen."""
        self.config = config
        self.batch_size = batch_size
        self.num_draws = config.num_samples - 1
        planner_config = env_config if planner_config is None else planner_config
        recorded = tuple((entity, "body_pose_w") for entity in record_entities)

        def with_recorded(config: EnvironmentConfig) -> EnvironmentConfig:
            fields = tuple(dict.fromkeys((*config.output_physical_fields, *recorded)))
            return replace(config, num_envs=batch_size, output_physical_fields=fields)

        # The recording rollout starts from executor outputs, which must carry the recorded fields.
        self.executor = StatelessEnvironment(with_recorded(env_config))
        # Exploding draws are an expected sampling outcome; they get infinite cost below.
        self.planner = StatelessEnvironment(
            replace(without_cameras(planner_config), num_envs=batch_size * self.num_draws),
            nan_guard=False,
        )
        # The moved plan is compared with the draws, so it is scored on the same model.
        self.record_entities = record_entities
        self.planned: dict[str, torch.Tensor] = {}
        if planner_config == env_config:
            self.scorer = self.executor
        else:
            self.scorer = StatelessEnvironment(
                with_recorded(without_cameras(planner_config)), nan_guard=False
            )
        env = self.planner
        self.device = env.device
        robot = env.scene.robots["robot"]
        joints = [label.rsplit("/", 1)[-1] for label in robot.joint_names]
        channels = env.scene.actions.channels
        if any(getattr(channel, "scale", None) != 1.0 for channel in channels):
            raise ValueError("SamplingMPC expects JointPosition(scale=1) actions")
        self.channel_joints = torch.tensor([joints.index(c.joint) for c in channels], device=self.device)
        self.nominal = robot.default_position[0, self.channel_joints]
        dofs = robot.joint_qd_indices[0, self.channel_joints]
        model = env.model
        self.lower = wp.to_torch(model.joint_limit_lower)[dofs]
        self.upper = wp.to_torch(model.joint_limit_upper)[dofs]
        if target_limits:
            # The first pattern matching a joint's name gives its target range, tighter than its limits.
            for column, joint in enumerate(c.joint for c in channels):
                match = next((limits for pattern, limits in target_limits.items() if re.fullmatch(pattern, joint)), None)
                if match is not None:
                    self.lower[column] = max(float(self.lower[column]), match[0])
                    self.upper[column] = min(float(self.upper[column]), match[1])
        self.stiffness = wp.to_torch(model.joint_target_ke)[dofs]
        self.nu = len(channels)
        frames = env.mdp.num_reference_frames
        self.target_offset = torch.zeros(frames, self.nu, device=self.device)
        for name, torque in (feedforward or {}).items():
            column = [c.joint for c in channels].index(name)
            torque = torch.as_tensor(torque, device=self.device, dtype=torch.float32)[:frames]
            self.target_offset[:, column] = torque / self.stiffness[column]

        # Knot interpolation: one row of node weights per step, linear, clamped at the ends.
        num_nodes = -(-config.horizon_steps // config.node_steps) + 1
        self.num_nodes = num_nodes
        steps = torch.arange(config.ctrl_steps + (num_nodes - 1) * config.node_steps + 1, dtype=torch.float64)
        node = torch.clamp(torch.div(steps, config.node_steps, rounding_mode="floor"), max=num_nodes - 1).long()
        phase = torch.clamp(steps / config.node_steps - node, max=1.0)
        basis = torch.zeros(len(steps), num_nodes, dtype=torch.float64)
        basis[torch.arange(len(steps)), node] += 1 - phase
        basis[torch.arange(len(steps)), (node + 1).clamp(max=num_nodes - 1)] += phase
        if config.interpolation == "quadratic":
            basis = torch.as_tensor(
                quadratic_spline_basis(steps.numpy(), (num_nodes - 1) * config.node_steps, num_nodes)
            )
        self.basis = basis.float().to(self.device)
        shifted = steps[config.ctrl_steps :: config.node_steps]
        tail = torch.clamp(1 - (shifted - config.horizon_steps) / config.ctrl_steps, 0, 1)
        self.shift = (tail[:, None] * basis[config.ctrl_steps :: config.node_steps]).float().to(self.device)

        # Knot noise: zero at the first (held) knot, ctrl_std growing to std_growth x at the last.
        ramp = torch.clamp(
            torch.arange(num_nodes - 1) / max(config.horizon_steps // config.node_steps - 1, 1), max=1.0
        )
        joint_std = torch.full((self.nu,), config.ctrl_std, device=self.device)
        if config.ctrl_std_range is not None:
            joint_std = config.ctrl_std_range * (self.upper - self.lower) / 2
        if config.torque_std is not None:
            joint_std = torch.maximum(joint_std, config.torque_std / self.stiffness)
        growth = torch.cat([torch.zeros(1), config.std_growth**ramp]).to(self.device)
        self.node_std = growth[:, None] * joint_std
        self.nodes = torch.zeros(batch_size, num_nodes, self.nu, device=self.device)
        self.generator = torch.Generator(self.device).manual_seed(config.seed)
        self.tile = torch.arange(batch_size, device=self.device).repeat_interleave(self.num_draws)

    def reference_targets(self, motion_t: torch.Tensor, steps: int) -> torch.Tensor:
        """Reference joint targets [batch, steps, nu] from each instance's frame, in channel order."""
        frames = motion_t.reshape(-1, 1) + torch.arange(steps, device=self.device)
        joints = self.planner.mdp.reference_frames(frames)["joint_pos"][..., self.channel_joints]
        return joints + self.target_offset[frames.clamp(0, len(self.target_offset) - 1)]

    def actions(self, nodes: torch.Tensor, reference: torch.Tensor, steps: int) -> torch.Tensor:
        """Clamped targets from knots [n, nodes, nu] and reference [n, steps, nu], as actions."""
        offsets = torch.einsum("sk,nku->nsu", self.basis[:steps], nodes)
        targets = torch.minimum(torch.maximum(reference + offsets, self.lower), self.upper)
        return targets - self.nominal

    def _costs(self, env: StatelessEnvironment, sim: TensorDict, mdp: TensorDict, actions: torch.Tensor) -> torch.Tensor:
        scored = env.rollout_rewards(sim, mdp, actions, compile_mdp=self.config.compile_mdp)
        reward = sum(value.sum(-1) for value in scored["reward"].values())  # [worlds, steps]
        reward = torch.where(scored["valid"].squeeze(-1), reward, 0.0)
        weights = torch.ones(reward.shape[1], device=self.device)
        weights[-1] = self.config.terminal_scale
        cost = -(reward * weights).sum(-1) / reward.shape[1]
        return torch.where(torch.isfinite(cost), cost, torch.inf)

    def plan(self, sim: TensorDict, mdp: TensorDict, output: TensorDict) -> tuple[torch.Tensor, list[dict]]:
        """Refine every instance's plan from the executor checkpoint; return [batch, ctrl_steps, nu] actions."""
        config, B, D = self.config, self.batch_size, self.num_draws
        horizon = config.horizon_steps
        reference = self.reference_targets(mdp["motion_t"], horizon)
        tiled = sim[self.tile], mdp[self.tile]
        tiled_reference = reference[self.tile]
        std = self.node_std.expand(B, -1, -1).clone()
        center = self.nodes.clone()
        elite = max(2, int(config.elite_ratio * D))
        history, stall = [], 0
        best_nodes = center.clone()
        temperature = torch.ones(B, device=self.device)
        for _ in range(config.max_iterations):
            noise = std.repeat_interleave(D, 0) * torch.randn(
                B * D, self.num_nodes, self.nu, device=self.device, generator=self.generator
            )
            noise.view(B, D, self.num_nodes, self.nu)[:, 0] = 0  # draw 0 scores the plan itself
            draws = center.repeat_interleave(D, 0) + noise
            cost = self._costs(self.planner, *tiled, self.actions(draws, tiled_reference, horizon)).view(B, D)
            order = cost.argsort(dim=1)
            elites = cost.gather(1, order[:, :elite])
            if not torch.isfinite(elites).all():
                raise RuntimeError("Elite draws diverged; reduce ctrl_std or check the scene")
            temperature = elites.std(dim=1, correction=0) + 1e-9
            best = order[:, 0]
            best_nodes = draws.view(B, D, self.num_nodes, self.nu)[torch.arange(B), best]
            history.append((cost[:, 0].clone(), cost.gather(1, best[:, None]).squeeze(1)))
            # Softmax over the elites only; the remaining draws get zero weight.
            elite_cost = torch.full_like(cost, torch.inf).scatter(1, order[:, :elite], elites)
            weights = torch.softmax(-(elite_cost - elites[:, :1]) / temperature[:, None], dim=1)
            weights = weights[..., None, None]
            noise = noise.view(B, D, self.num_nodes, self.nu)
            std = torch.clamp(std * config.noise_decay, min=config.min_std)
            spread = (weights * noise.square()).sum(1)
            refit = torch.sqrt((1 - config.std_gamma) * std.square() + config.std_gamma * spread)
            std = torch.where(self.node_std > 0, refit.clamp(min=config.min_std), 0.0)
            center = center + (weights * noise).sum(1)
            plan_cost, best_cost = history[-1]
            threshold = config.min_improvement * (plan_cost.abs() if config.relative_improvement else 1.0)
            stalled = bool(((plan_cost - best_cost) < threshold).all())
            stall = stall + 1 if stalled else 0
            if stall >= config.patience and len(history) >= config.min_iterations:
                break

        # Score the moved plans on the planner model; fall back to the best draw if much worse.
        moved = self._costs(self.scorer, sim, mdp, self.actions(center, reference, horizon))
        keep_best = moved > history[-1][1] + config.best_draw_margin * temperature
        execution = torch.where(keep_best[:, None, None], best_nodes, center)
        actions = self.actions(execution, reference[:, : config.ctrl_steps], config.ctrl_steps)
        if self.record_entities:
            _, _, rows = self.scorer.rollout_action_sequence(
                sim, mdp, self.actions(execution, reference, horizon), initial_output=output, snapshot_final=False
            )
            self.planned = {e: rows["next", "physical_state", e, "body_pose_w"] for e in self.record_entities}
        self.nodes = torch.einsum("jk,bku->bju", self.shift, execution)
        infos = [
            dict(
                iterations=len(history),
                plan_cost=float(history[-1][0][b]),
                best_cost=float(history[-1][1][b]),
                moved_cost=float(moved[b]),
                kept_best_draw=bool(keep_best[b]),
                temperature=float(temperature[b]),
            )
            for b in range(B)
        ]
        return actions, infos

    def reset(self) -> None:
        self.nodes.zero_()
