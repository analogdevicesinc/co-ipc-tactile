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

# pylint: disable=too-many-instance-attributes, too-many-arguments
# pylint: disable=too-many-positional-arguments, too-many-locals
# step sequencer: many tunables

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch  # type: ignore
from scipy.spatial.transform import Rotation  # type: ignore

from controllers.diff_ik_controller import DiffIKController
from controllers.gripper_controller import GripperController
from builders import live_points


class _Step(NamedTuple):
    name: str
    ref: str  # "obj" live centroid | "hold" prev goal
    offset: tuple  # (x, y, z) world offset (m) from ``ref``
    grip: float  # gripper target (robotiq finger_joint rad)
    force: float = 0.0  # N; stop closing once the pads feel this much (0 = none)
    speed: float = 0.25  # m/s; the commanded tcp glides to the goal at this speed


class Picker:
    """Sequence an existing IK + robotiq gripper controller over IPC objects.

    Holds home until settled, then runs ``self._steps`` in order, each an offset
    from the object centre with its own grip, and freezes after the last one. Each
    task is ``(ipc_object, mode[, hint])``: ``"lift"`` grasps, lifts and drops the
    object, ``"squeeze"`` squeezes it first. The hint is either a cable, the
    pads then close across it where it enters the object, or an ``(offset, yaw)``
    pair, the grasp then sits ``offset`` from the centre turned by ``yaw`` degrees.
    Steps with a ``force`` close only until the tactile pads feel it steadily.
    """

    def __init__(
        self,
        ik: DiffIKController,
        gripper: GripperController,
        tasks,
        table_top: float,
        device: str,
        grasp_quat=(0.92388, -0.38268, 0.0, 0.0),  # top-down xyzw, pads close along y
        grasp_dz: float = 0.008,  # tcp above the object centre when grasping
        pad_half_height: float = 0.013,  # pads brushing the table (TUNE)
        grip_open: float = 0.4,  # finger_joint rad
        contact_force: float = 1.5,  # N, pads squeezing (TUNE)
        squeeze_force: float = 0.0,  # N; 0 = close as far as the bunny allows (TUNE)
        lift: float = 0.15,
        slow: float = 0.1,  # m/s, descend and lift
        grip_tol: float = 1e-2,
        touch_frames: int = 5,  # force must hold this many frames: a graze doesn't count
    ):
        self._ik = ik
        self._gripper = gripper
        self._device = device
        self._floor = table_top + pad_half_height
        self._grip_tol = grip_tol
        self._touch_frames = touch_frames
        home = ik.ee_pose_b()  # home = the spawn pose: no travel before the sequence
        ik.set_command(home, frame="base")  # hold home until the first step
        home_pos, home_quat = (t[0].cpu().numpy() for t in ik.command_pose_w(home))
        self._pos = home_pos.copy()  # commanded world tcp position (glides to the goal)
        closed = gripper.cfg.closed_pos
        self._steps, self._objs, self._hints = [], [], []
        for obj, mode, *hint in tasks:
            dz = grasp_dz if mode == "lift" else 0.0
            steps = [
                _Step("APPROACH", "obj", (0.0, 0.0, 0.1), grip_open),
                _Step("PRE_GRASP", "obj", (0.0, 0.0, dz + 0.02), grip_open),
                _Step("DESCEND", "obj", (0.0, 0.0, dz), grip_open, speed=slow),
                _Step("GRASP", "hold", (0.0, 0.0, 0.0), closed, contact_force),
            ]
            if mode == "squeeze":
                steps.append(
                    _Step("SQUEEZE", "hold", (0.0, 0.0, 0.0), closed, squeeze_force)
                )
            steps += [
                _Step("LIFT", "hold", (0.0, 0.0, lift), closed, contact_force, slow),
                _Step("DROP", "hold", (0.0, 0.0, 0.0), grip_open),
            ]
            self._steps += steps
            self._objs += [obj] * len(steps)
            self._hints += [hint[0] if hint else None] * len(steps)
        self._quat = grasp_quat
        self._quat_cmd = tuple(home_quat)
        self._i = -1  # -1 = holding home before the first step
        self._goal = home_pos  # world tcp position of the current step
        self._hold = None  # gripper position latched once a force step is reached
        self._touch = 0  # consecutive frames at or above the step's force

    @property
    def done(self) -> bool:
        """True once the last step has finished."""

        return self._i >= len(self._steps)

    def _advance(self) -> None:
        """Move to the next step; ``step`` then glides the commanded tcp to its goal."""

        self._i += 1
        if self.done:  # the runner stops solving the IK: the arm is locked
            return
        step = self._steps[self._i]
        if step.ref == "obj":
            base = live_points(self._objs[self._i]).mean(0)
            hint, yaw = self._hints[self._i], 0.0
            if isinstance(hint, tuple):  # (offset, yaw): e.g. the bunny's ears
                base, yaw = base + np.array(hint[0]), np.radians(hint[1])
            elif hint is not None:
                # pads across the cable: yaw the grasp onto the cable's direction
                # where it leaves the object (its first node 4 cm out of the centre)
                cpts = live_points(hint)
                dist = np.linalg.norm(cpts - base, axis=1)
                away = cpts[np.argmin(np.where(dist > 0.04, dist, np.inf))] - base
                yaw = (np.arctan2(away[1], away[0]) + np.pi / 2) % np.pi - np.pi / 2
            base[2] = max(base[2], self._floor - step.offset[2])  # pads off the table
            quat = Rotation.from_euler("z", yaw) * Rotation.from_quat(self._quat)
            self._quat_cmd = tuple(quat.as_quat())  # scipy is xyzw
        else:  # hold
            base = self._goal
        self._goal = base + np.array(step.offset)
        self._hold, self._touch = None, 0

    def step(self, dt: float, force: float = 0.0) -> None:
        """Advance by one frame; ``force`` is the pads' current contact force (N)."""

        if self.done:
            return
        if self._i < 0:  # hold home
            self._gripper.set_position(self._steps[0].grip, dt)
            if bool(self._ik.at_goal.all()):
                self._advance()
            return
        step = self._steps[self._i]
        # glide the commanded tcp toward the goal: small IK steps keep the path straight
        gap = self._goal - self._pos
        dist = np.linalg.norm(gap)
        if dist > 1e-9:
            reach = step.speed * dt
            self._pos = (
                self._goal if dist <= reach else self._pos + gap * (reach / dist)
            )
            cmd = torch.tensor(
                [[*self._pos, *self._quat_cmd]],
                dtype=torch.float32,
                device=self._device,
            )
            self._ik.set_command(cmd, frame="world")
        # force steps: close until the pads have felt ``step.force`` for a few frames
        # in a row (first touch is a one-frame spike), then hold there
        self._touch = self._touch + 1 if step.force and force >= step.force else 0
        if self._touch >= self._touch_frames and self._hold is None:
            self._hold = self._gripper.stop()
        grip = step.grip if self._hold is None else self._hold
        self._gripper.set_position(grip, dt)
        at_goal = bool(self._ik.at_goal.all())
        settled = self._gripper.settled(grip, self._grip_tol)
        if at_goal and settled:
            self._advance()
