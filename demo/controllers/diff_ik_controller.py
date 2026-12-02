"""
Copyright (c) 2026 Analog Devices, Inc. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch  # type: ignore

from isaaclab.controllers import (  # type: ignore
    DifferentialIKController,
    DifferentialIKControllerCfg,
)
from isaaclab.managers import SceneEntityCfg  # type: ignore
from isaaclab.scene import InteractiveScene  # type: ignore
from isaaclab.sim import SimulationContext  # type: ignore
from isaaclab.utils.math import (  # type: ignore
    combine_frame_transforms,
    matrix_from_quat,
    quat_inv,
    subtract_frame_transforms,
)


@dataclass
class DiffIKControllerCfg:
    """Configuration for :class:`DiffIKController`."""

    ik_method: str = "dls"
    max_joint_speed: float = 2.0  # rad/s
    pos_tolerance: float = 0.005  # m
    ori_tolerance: float = 0.052  # ~3 deg rad
    settle_frames: int = 30


class DiffIKController:
    """Differential IK controller for a fixed-base arm.

    Resolves the given scene entity, computes rate- and joint-limit-clamped joint-position
    targets from a Cartesian pose command. Never writes to or steps the simulation -- the
    caller is responsible for applying :meth:`compute`'s output and stepping the scene.
    """

    def __init__(
        self,
        scene: InteractiveScene,
        entity_cfg: SceneEntityCfg,
        device: str,
        cfg: DiffIKControllerCfg = DiffIKControllerCfg(),
    ):
        self.cfg = cfg
        entity_cfg.resolve(scene)
        self._entity_cfg = entity_cfg
        self._robot = scene[entity_cfg.name]
        sim_ctx = SimulationContext.instance()
        if sim_ctx is not None:
            solver_cfg = getattr(sim_ctx.cfg.physics, "solver_cfg", None)
        else:
            solver_cfg = None
        integrator = getattr(solver_cfg, "integrator", None)
        if integrator is not None:
            assert integrator == "implicitfast", (
                f"MJWarpSolverCfg.integrator={integrator!r}; set integrator='implicitfast'."
                " Currently only 'implicitfast' is supported w/ Newton/MuJoCo-Warp"
                " and physics backends."
            )
        # PhysX/Newton jacobian rows exclude the fixed root body, matching body_ids - 1
        self._ee_jacobi_idx = (
            self._entity_cfg.body_ids[0] - 1
            if self._robot.is_fixed_base
            else self._entity_cfg.body_ids[0]
        )
        self._ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method=cfg.ik_method
            ),
            num_envs=scene.num_envs,
            device=device,
        )
        # consecutive-frame counter for the settle-frames requirement in `at_goal`
        self._settle_count = torch.zeros(
            scene.num_envs, dtype=torch.long, device=device
        )

    @property
    def action_dim(self) -> int:
        """Dimension of the pose command expected by :meth:`set_command`."""

        return self._ik.action_dim

    @property
    def joint_ids(self) -> list[int]:
        """Indices (into the robot's full joint set) that :meth:`compute` produces targets for."""

        return self._entity_cfg.joint_ids

    @property
    def body_id(self) -> int:
        """Index of the controlled end-effector body."""

        return self._entity_cfg.body_ids[0]

    @property
    def at_goal(self) -> torch.Tensor:
        """Per-env bool mask: True once the EE has held pose tolerance for cfg.settle_frames
        consecutive calls (assumes this property is polled once per simulated frame)."""

        ee_pos, ee_quat = self._ee_pose_b()
        pos_error = torch.norm(ee_pos - self._ik.ee_pos_des, dim=-1)
        quat_dot = torch.abs(torch.sum(ee_quat * self._ik.ee_quat_des, dim=-1))
        angle_error = 2.0 * torch.acos(quat_dot.clamp(max=1.0))
        within_tol = (pos_error < self.cfg.pos_tolerance) & (
            angle_error < self.cfg.ori_tolerance
        )
        self._settle_count = torch.where(
            within_tol, self._settle_count + 1, torch.zeros_like(self._settle_count)
        )
        return self._settle_count >= self.cfg.settle_frames

    def reset(self) -> None:
        """Reset internal IK state (call after teleporting the robot)."""

        self._ik.reset()
        self._settle_count.zero_()

    def set_command(
        self, command: torch.Tensor, frame: Literal["base", "world"] = "base"
    ) -> None:
        """Set the target end-effector pose, shape ``(num_envs, action_dim)``.

        Args:
            command: Target pose (position + quaternion).
            frame: ``"base"`` (robot root frame, default) or ``"world"``. World-frame commands
                are converted into the robot's current root frame before being stored -- these
                only coincide when the robot's root is at the world origin with identity rotation.
        """

        if frame == "world":
            command = torch.cat(self._to_base(command), dim=-1)
        elif frame != "base":
            raise ValueError(
                f"Unsupported frame '{frame}', expected 'base' or 'world'."
            )
        self._ik.set_command(command)
        self._settle_count.zero_()

    def ee_pose_b(self) -> torch.Tensor:
        """Current end-effector pose ``(num_envs, 7)`` in the robot's root frame."""

        return torch.cat(self._ee_pose_b(), dim=-1)

    def command_pose_w(
        self, command: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a base-frame ``(pos, quat)`` command into world frame."""

        root_pose_w = self._robot.data.root_pose_w.torch
        return combine_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], command[:, 0:3], command[:, 3:7]
        )

    def compute(self, dt: float) -> torch.Tensor:
        """Compute the next joint-position target for :attr:`joint_ids`.

        The raw IK solution is rate-limited (``cfg.max_joint_speed``) and clamped to
        joints' own position limits before being returned.
        """

        robot = self._robot
        joint_pos = robot.data.joint_pos.torch[:, self._entity_cfg.joint_ids]
        # add DoF axis ``num_base_dofs`` floating-base columns, 0 for fixed-base
        # 6 for floating-base shift the actuated-joint ids also
        jacobi_joint_ids = [j + robot.num_base_dofs for j in self._entity_cfg.joint_ids]
        jacobian = robot.data.body_link_jacobian_w.torch[
            :, self._ee_jacobi_idx, :, jacobi_joint_ids
        ]
        # jac in world ref frame; rotate into robot ref frame
        root_quat_w = robot.data.root_pose_w.torch[:, 3:7]
        rot_w_to_b = matrix_from_quat(quat_inv(root_quat_w))
        jacobian = torch.cat(
            [
                torch.bmm(rot_w_to_b, jacobian[:, 0:3, :]),
                torch.bmm(rot_w_to_b, jacobian[:, 3:6, :]),
            ],
            dim=1,
        )
        ee_pos_b, ee_quat_b = self._ee_pose_b()

        if not torch.isfinite(jacobian).all() or not torch.isfinite(joint_pos).all():
            raise RuntimeError(
                "Non-finite robot state (NaN/Inf) in joint_pos or Jacobian going into the IK solve "
            )

        joint_pos_des = self._ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
        # rate-limit step (MuJoCo/Newton doesn't enforce velocity_limit_sim!!)
        max_delta = self.cfg.max_joint_speed * dt
        joint_pos_des = joint_pos + torch.clamp(
            joint_pos_des - joint_pos, min=-max_delta, max=max_delta
        )
        # don't command past the joint's on limits (oscillates!!)
        joint_limits = robot.data.joint_pos_limits.torch[:, self._entity_cfg.joint_ids]
        joint_pos_des = torch.clamp(
            joint_pos_des, min=joint_limits[..., 0], max=joint_limits[..., 1]
        )
        return joint_pos_des

    def _to_base(self, pose_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World ``(num_envs, 7)`` pose -> (position, quaternion) in the robot's root frame."""

        root_pose_w = self._robot.data.root_pose_w.torch
        return subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], pose_w[:, 0:3], pose_w[:, 3:7]
        )

    def _ee_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """End-effector (position, quaternion) in the robot's root frame."""

        return self._to_base(
            self._robot.data.body_pose_w.torch[:, self._entity_cfg.body_ids[0]]
        )
