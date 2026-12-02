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

import torch  # type: ignore

from isaaclab.scene import InteractiveScene  # type: ignore


@dataclass
class GripperControllerCfg:
    """Configuration for :class:`GripperController`."""

    stroke_min: float = 0.0
    stroke_max: float = 0.8
    limit_margin: float = 0.02
    """rad; keep commanded open/closed targets this far inside the hard stops, or the PD fights
    the limit stop (chatter/oscillation)."""
    max_speed: float = 2.0
    """rad/s; ramps the target -- MuJoCo/Newton doesn't enforce velocity_limit_sim in software."""

    @property
    def open_pos(self) -> float:
        """Fully-open target (robotiq finger_joint 0 = open), inside the lower stop."""
        return self.stroke_min + self.limit_margin

    @property
    def closed_pos(self) -> float:
        """Fully-closed target (robotiq finger_joint ~0.8 rad = closed), inside the upper stop."""
        return self.stroke_max - self.limit_margin


class GripperController:
    """Rate-limited position controller for a single prismatic gripper joint.

    Owns the joint's simulation target: :meth:`open`, :meth:`close`, and :meth:`set_position`
    each ramp one step toward the requested position and write it directly to the robot --
    the caller only needs to step the sim afterward.
    """

    def __init__(
        self,
        scene: InteractiveScene,
        robot_name: str,
        joint_name: str,
        device: str,
        cfg: GripperControllerCfg = GripperControllerCfg(),
    ):
        self.cfg = cfg
        self._robot = scene[robot_name]
        self._num_envs = scene.num_envs
        self._device = device
        self._joint_ids, _ = self._robot.find_joints([joint_name])
        self._cmd = self.position  # ramp from where the fingers are
        self._still = 0  # consecutive stationary frames, for stall detection

    def open(self, dt: float) -> torch.Tensor:
        """Ramp toward fully open by one step and apply it to the robot."""
        return self.set_position(self.cfg.open_pos, dt)

    def close(self, dt: float) -> torch.Tensor:
        """Ramp toward fully closed by one step and apply it to the robot."""
        return self.set_position(self.cfg.closed_pos, dt)

    @property
    def position(self) -> float:
        """Current joint position (rad); the ramped command runs ahead of it."""
        return float(self._robot.data.joint_pos.torch[:, self._joint_ids][0, 0])

    def stop(self) -> float:
        """Hold where the fingers are: the command drops its lead over the joint."""
        self._cmd = self.position
        return self._cmd

    def _clamp(self, target: float) -> float:
        """Keep ``target`` inside the open/closed stops."""
        lo, hi = sorted((self.cfg.open_pos, self.cfg.closed_pos))
        return min(hi, max(lo, target))

    def settled(self, target: float, tol: float, hold_frames: int = 4) -> bool:
        """Whether the ramp has finished and the joint reached ``target`` or stalled on contact."""
        target = self._clamp(target)
        if abs(self._cmd - target) > 1e-6:  # command still ramping toward target
            self._still = 0
            return False
        pos = self._robot.data.joint_pos.torch[:, self._joint_ids]
        vel = self._robot.data.joint_vel.torch[:, self._joint_ids]
        if bool((torch.abs(pos - target) < tol).all()):
            return True
        # stall until fully stopped
        self._still = self._still + 1 if bool((torch.abs(vel) < 1e-3).all()) else 0
        return self._still >= hold_frames

    def set_position(self, target: float, dt: float) -> torch.Tensor:
        """Ramp toward an arbitrary ``target`` by one step and apply it to the robot."""
        target = self._clamp(target)
        step = self.cfg.max_speed * dt
        self._cmd += max(-step, min(step, target - self._cmd))
        cmd = torch.full((self._num_envs, 1), self._cmd, device=self._device)
        self._robot.set_joint_position_target_index(
            target=cmd, joint_ids=self._joint_ids
        )
        return cmd
