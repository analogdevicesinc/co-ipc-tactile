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

Tactile pads on a gripper: an IPC tactile pad is attached to each finger link of
an articulation (``ARTICULATION_IPC``), here the Franka; any ``Articulation`` and
link name work. The gripper closes until the pads press on each other, and the
contact force and pressure on each pad are printed every frame.

Run: ``python .claude/skills/co-ipc-tactile/scripts/tactile_on_link.py``
(Newton when launched with a newton experience, PhysX otherwise)
"""

# pylint: disable=wrong-import-position, wrong-import-order, duplicate-code
# ignored some warning due to Isaac Lab app launch structure

import argparse
import os
import sys

import numpy as np  # type: ignore
from isaaclab.app import AppLauncher  # type: ignore

# backend helpers next to this script (PhysX / Newton)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend import (
    box_tets,
    simulation_cfg,
    apply_newton_pd_gains,
)

parser = argparse.ArgumentParser(description="Tactile pads on Franka fingers")
parser.add_argument(
    "--steps", type=int, default=600, help="Number of frames to simulate (default 600)"
)
parser.add_argument(
    "--pad_max_volume",
    type=float,
    default=5e-10,
    help="Tet volume cap for the pad mesh; smaller = finer (default 5e-10)",
)
parser.add_argument(
    "--print_every",
    type=int,
    default=10,
    help="Print contacts every N frames (default 10)",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # type: ignore
import trimesh  # type: ignore
from scipy.spatial.transform import Rotation  # type: ignore
from pxr import UsdGeom  # type: ignore
from uipc.geometry import tetmesh, compute_mesh_d_hat  # type: ignore

import omni.usd  # type: ignore
import isaaclab.sim as sim_utils  # type: ignore
from isaaclab.assets import Articulation  # type: ignore
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG  # type: ignore

from adi_sensors.tactile.surrogate_physics.ipc.constitutions import load_constitution
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.ipctactile import IPCTactile
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import (
    IPCWorld,
    ConstraintType,
)
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh
from adi_sensors.tactile.tactileviz import TactileViz
from adi_sensors.utils import to_numpy, quat_to_wxyz


PAD_SIZE = (0.025, 0.005, 0.035)  # pad box (x, y, z) in the link frame, metres
PAD_OFFSET = np.array([0.0, 0.0, 0.038])  # pad centre w.r.t. the link frame, metres
GRID = (16, 16)  # taxel grid (rows, cols) used for the pressure map


def link_pose_world(robot, link_name):
    """World position and ``(w, x, y, z)`` quaternion of an articulation link (env 0)."""
    idx = robot.find_bodies(link_name)[0][0]
    pos = to_numpy(robot.data.body_pos_w)
    quat = to_numpy(robot.data.body_quat_w)
    if pos.ndim == 3:  # (num_envs, num_bodies, ...) --> env 0
        pos, quat = pos[0], quat[0]
    return (
        pos[idx].astype(np.float64),
        quat_to_wxyz(quat[idx], robot.data).astype(np.float64),
    )


# pylint: disable-next=too-many-locals
def create_tactile_pad(robot, link_name, prim_path, color):
    """Create a soft IPC tactile pad placed at ``PAD_OFFSET`` in the link frame."""
    link_pos, link_quat = link_pose_world(robot, link_name)
    pad_pos = link_pos + Rotation.from_quat(np.roll(link_quat, -1)).apply(PAD_OFFSET)

    # visual USD mesh (rendered from the IPC mesh every step)
    box = trimesh.creation.box(PAD_SIZE)
    stage = omni.usd.get_context().get_stage()
    prim = UsdGeom.Mesh.Define(stage, prim_path)
    prim.GetPointsAttr().Set(box.vertices.tolist())
    prim.GetFaceVertexIndicesAttr().Set(box.faces.flatten().tolist())
    prim.GetFaceVertexCountsAttr().Set([3] * len(box.faces))
    prim.CreateDisplayColorAttr([color])
    usd_mesh = USDMesh(prim, pos=pad_pos, quat=link_quat)

    # volumetric IPC mesh, centred at the origin; IPCMesh applies pos/quat
    verts, elems = box_tets(PAD_SIZE, args_cli.pad_max_volume)

    constit = load_constitution("tactile_sensor_pad")
    surrogate_mesh = IPCMesh(
        ipc_mesh=tetmesh(verts, elems), pos=pad_pos, quat=link_quat, constit=constit
    )
    return IPCObject(usd_mesh=usd_mesh, constit=constit, surrogate_mesh=surrogate_mesh)


def pressure_map(contact, width, height, grid=GRID):
    """Bin normal contact force into a ``(rows, cols)`` pressure grid in Pa.
    Expects ``contact`` extracted with ``local_coords=True, normal_only=True``;
    the sensing face spans local x (columns) and z (rows)."""
    if not contact.in_contact:
        return np.zeros(grid)
    force, _, _ = np.histogram2d(
        contact.positions[:, 2],
        contact.positions[:, 0],
        bins=grid,
        range=[[-height / 2, height / 2], [-width / 2, width / 2]],
        weights=contact.magnitudes,
    )
    cell_area = (width / grid[1]) * (height / grid[0])
    return force / cell_area


def main():  # pylint: disable=too-many-locals
    """Run the tactile-pad demo."""
    dt = 1 / 60.0
    sim_cfg = simulation_cfg(dt)  # newton if the app loaded it, else physx
    isaac_sim = sim_utils.SimulationContext(sim_cfg)
    isaac_sim.set_camera_view(eye=(1.2, 1.2, 1.0), target=(0.4, 0.0, 0.4))
    for prim_path, spawn_cfg in (
        ("/World/ground", sim_utils.GroundPlaneCfg()),
        ("/World/light", sim_utils.DomeLightCfg(intensity=1500.0)),
    ):
        spawn_cfg.func(prim_path, spawn_cfg)

    robot = Articulation(FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/Robot"))
    isaac_sim.reset()
    finger_ids, _ = robot.find_joints(["panda_finger_joint.*"])
    arm_ids, _ = robot.find_joints(
        [f"panda_joint{i}" for i in range(1, 8)], preserve_order=True
    )
    apply_newton_pd_gains(robot, arm_ids, finger_ids)  # no-op on PhysX
    # settle the default pose (fingers open) before reading link poses
    isaac_sim.step(render=True)
    robot.update(dt)

    # (link, pad prim, colour): any link in ``robot.body_names`` of any articulation
    sensors = {
        "left": ("panda_leftfinger", "/World/left_pad", (1.0, 0.2, 0.2)),
        "right": ("panda_rightfinger", "/World/right_pad", (0.2, 0.2, 1.0)),
    }
    pads = {side: create_tactile_pad(robot, *cfg) for side, cfg in sensors.items()}

    d_hat = 1e-3
    for pad in pads.values():  # per-mesh contact distance, capped at d_hat
        compute_mesh_d_hat(pad.surrogate_mesh.mesh, max_d_hat=d_hat)
    ipc_world = IPCWorld(
        list(pads.values()),
        config=IPCWorld.WorldConfig(
            dt=dt, d_hat=d_hat, resistance=1e9, log_level="warn"
        ),
    )
    for side, (link_name, _, _) in sensors.items():
        ipc_world.register_constraint(
            ConstraintType.ARTICULATION_IPC,
            ipc_object=pads[side],
            target_articulation=robot,
            target_link_name=link_name,
            offset=PAD_OFFSET,
        )

    tactile = {side: IPCTactile(ipc_world, pad) for side, pad in pads.items()}
    viz = {}
    if not args_cli.headless:  # heatmap window with contour overlay (+ force vectors)
        viz = {
            side: TactileViz(
                mesh_width=PAD_SIZE[0],
                mesh_height=PAD_SIZE[2],
                position_axes=(0, 2),
                title=f"{side} pad",
                show_contour=True,
                show_vectors=True,
            )
            for side in pads
        }

    for frame in range(args_cli.steps):
        if not simulation_app.is_running():
            break
        # open (0.04 m) for the first second, then close the gripper
        width = 0.04 if frame < 60 else 0.0
        robot.set_joint_position_target(
            torch.full((1, len(finger_ids)), width, device=robot.device),
            joint_ids=finger_ids,
        )
        robot.write_data_to_sim()

        isaac_sim.step()
        robot.update(dt)
        ipc_world.step()

        for side, sensor in tactile.items():
            contact = sensor.extract_contact_forces(local_coords=True)
            if side in viz:
                viz[side].update(contact)
            if frame % args_cli.print_every:
                continue
            if not contact.in_contact:
                print(f"[{frame:04d}] {side}: no contact")
                continue
            normal = sensor.extract_contact_forces(local_coords=True, normal_only=True)
            pressure = pressure_map(normal, PAD_SIZE[0], PAD_SIZE[2])
            print(
                f"[{frame:04d}] {side}: {len(contact.magnitudes)} contacts, "
                f"total |F|={contact.magnitudes.sum():.3f} N, "
                f"net F={np.round(contact.forces.sum(axis=0), 3)} N, "
                f"peak pressure={pressure.max():.1f} Pa"
            )


if __name__ == "__main__":
    main()
    simulation_app.close()
