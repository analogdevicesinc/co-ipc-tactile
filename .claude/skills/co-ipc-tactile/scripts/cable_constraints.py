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

Cables: by default the rj45 cable of ``demo/`` with its two ethernet connectors
stitched to its ends (``IPC_IPC``), dropped on the ground. With ``--free`` a cable
of a given ``--length`` / ``--radius`` from a ``CableCfg``, unconstrained. With
``--connector`` the same cable, its first end pinned to a USD prim
(``PRIM_IPC_DYNAMIC``) and its last end constrained to a rigid IPC connector
(``IPC_IPC``), which falls under gravity with the cable end following it.

Run: ``python .claude/skills/co-ipc-tactile/scripts/cable_constraints.py``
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
sys.path.insert(  # demo builders (rj45 cable and connectors)
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "demo")
)
from backend import (
    box_tets,
    is_newton,
    simulation_cfg,
    create_newton_dummy_joint,
)

parser = argparse.ArgumentParser(description="IPC cables, free or with connectors")
what = parser.add_mutually_exclusive_group()
what.add_argument(
    "--ethernet", action="store_true", help="rj45 cable and connectors (default)"
)
what.add_argument("--free", action="store_true", help="unconstrained cable")
what.add_argument(
    "--connector", action="store_true", help="cable pinned and tied to a connector"
)
parser.add_argument(
    "--steps", type=int, default=600, help="Number of frames to simulate (default 600)"
)
parser.add_argument(
    "--length", type=float, default=0.5, help="Cable length in metres (default 0.5)"
)
parser.add_argument(
    "--radius", type=float, default=0.004, help="Cable radius in metres (default 0.004)"
)
parser.add_argument(
    "--kappa",
    type=float,
    default=None,
    help="Use a SoftVertexStitch of this stiffness instead of the releasable pin",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import trimesh  # type: ignore
from pxr import Gf, UsdGeom  # type: ignore
from uipc.geometry import tetmesh  # type: ignore

import omni.usd  # type: ignore
import isaaclab.sim as sim_utils  # type: ignore

from adi_sensors.assets.cable import CableCfg, VolumetricIpcCable
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import load_constitution
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import (
    IPCWorld,
    ConstraintType,
)
from adi_sensors.tactile.surrogate_physics.ipc.mesh_settings import CableResolution
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh
from builders import (  # type: ignore
    ASSETS_DIR,
    ETHERNET,
    make_ethernet,
    stitch_cables,
    bind_rigid_meshes,
    sync_rigid_meshes,
)


CONNECTOR_SIZE = (0.02, 0.02, 0.02)  # metres


def create_rigid_box(prim_path, verts, elems, pos, material, color):
    """Rigid IPC box (``RigidBody`` material) with a USD mesh for rendering."""
    box = trimesh.creation.box(CONNECTOR_SIZE)
    usd_mesh = USDMesh(
        prim_path=prim_path, vertices=box.vertices, faces=box.faces, pos=pos
    )
    usd_mesh.prim.CreateDisplayColorAttr([color])
    constit = load_constitution(material)
    surrogate_mesh = IPCMesh(ipc_mesh=tetmesh(verts, elems), pos=pos, constit=constit)
    return IPCObject(usd_mesh=usd_mesh, constit=constit, surrogate_mesh=surrogate_mesh)


def build_cable(config):  # pylint: disable=too-many-locals
    """Cable from a ``CableCfg``: free, or with ``--connector`` pinned to USD prims
    and constrained to a rigid connector. Returns ``(ipc_world, cable, handle,
    followers)``."""
    stage = omni.usd.get_context().get_stage()

    # 1. cable from a configuration: horizontal along +x at z = 0.4 m. Cable material
    # (1D linemesh, as the ethernet cable in demo/). Keep length / height_subdivisions
    # >= 4 * thickness
    cfg = CableCfg(
        length=args_cli.length,
        radius=args_cli.radius,
        material="pvc_cable_hookeanspring_kirchhoff",
        position=(0.0, 0.0, 0.4),
        orientation=(np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0),  # (w,x,y,z): z-axis --> x
        mesh_resolution=CableResolution(
            radial_subdivisions=8,
            height_subdivisions=max(1, round(args_cli.length / 0.025)),
        ),
    )
    cable = VolumetricIpcCable(cfg).create_ipc_object(prim_path="/World/cable")
    cable_verts = np.array(cable.surrogate_mesh.mesh.positions().view()).reshape(-1, 3)
    if not args_cli.connector:  # free cable, falls on the ground
        return IPCWorld([cable], config=config), cable, None, []

    # 2. rigid connector placed so one of its surface vertices sits on the cable end
    verts, elems = box_tets(CONNECTOR_SIZE)
    face = np.where(np.isclose(verts[:, 0], verts[:, 0].min()))[0]  # -x face
    anchor_idx = int(face[np.argmin(np.linalg.norm(verts[face, 1:], axis=1))])
    connector_pos = cable_verts[-1] - verts[anchor_idx]
    connector = create_rigid_box(
        "/World/connector", verts, elems, connector_pos, "finger_link", (0.2, 0.6, 1.0)
    )

    # 3. IPC world: the constrained vertices coincide, so disable cable <--> connector contact
    ipc_world = IPCWorld(
        [cable, connector], config=config, contact_exclusions=[[cable, connector]]
    )

    # 4a. PRIM_IPC_DYNAMIC: pin the first two cable vertices to USD Xform prims
    pins = []
    for i in range(2):
        xform = UsdGeom.Xform.Define(stage, f"/World/cable_pin_{i}")
        xform.AddTranslateOp().Set(Gf.Vec3d(*cable_verts[i].tolist()))
        pins.append(xform.GetPrim())
    ipc_world.register_constraint(
        ConstraintType.PRIM_IPC_DYNAMIC,
        ipc_object=cable,
        vertex_indices=[0, 1],
        usd_prims=pins,
    )

    # 4b. IPC_IPC: cable's last vertex (A) follows the connector vertex (B, anchor).
    # With kappa=None the constraint is releasable via ipc_world.remove_constraint(handle)
    handle = ipc_world.register_constraint(
        ConstraintType.IPC_IPC,
        ipc_object_a=cable,
        ipc_object_b=connector,
        vertex_pairs=[[-1, anchor_idx]],
        kappa=args_cli.kappa,
    )
    return ipc_world, cable, handle, []


def build_ethernet(config):
    """The rj45 cable of ``demo/`` and its two connectors, stitched to its ends; the
    detailed connector prims follow their IPC bodies. Returns ``(ipc_world, cable,
    handle, followers)``."""
    config.resistance, config.newton_velocity_tol = 3e8, 1e-2  # demo/runner.py
    cable, conns = make_ethernet()
    ipc_world = IPCWorld(
        [cable, *conns], config=config, contact_exclusions=[[cable, c] for c in conns]
    )
    stitch_cables(ipc_world, [cable], conns, depth=1)
    followers = bind_rigid_meshes(zip(ETHERNET["connectors"], conns))
    return ipc_world, cable, None, followers


def main():
    """Run the cable demo."""
    dt = 1 / 60.0
    sim_cfg = simulation_cfg(dt)  # newton if the app loaded it, else physx
    isaac_sim = sim_utils.SimulationContext(sim_cfg)
    isaac_sim.set_camera_view(eye=(0.0, 1.2, 0.6), target=(0.0, 0.0, 0.3))
    for prim_path, spawn_cfg in (
        ("/World/ground", sim_utils.GroundPlaneCfg()),
        ("/World/light", sim_utils.DomeLightCfg(intensity=1500.0)),
    ):
        spawn_cfg.func(prim_path, spawn_cfg)

    config = IPCWorld.WorldConfig(dt=dt, d_hat=1e-3, resistance=1e9, log_level="warn")
    built = None
    if args_cli.free or args_cli.connector:
        built = build_cable(config)
    else:  # the demo asset, 0.1 m above the ground
        usd_cfg = sim_utils.UsdFileCfg(usd_path=str(ASSETS_DIR / "ethernet.usda"))
        usd_cfg.func("/World/ethernet", usd_cfg, translation=(0.0, 0.0, 0.1))

    if is_newton(sim_cfg):  # MuJoCo/Newton needs at least one joint
        create_newton_dummy_joint()
    isaac_sim.reset()
    # the rj45 cable is built after the reset, as in demo/runner.py
    ipc_world, cable, handle, followers = built or build_ethernet(config)
    for frame in range(args_cli.steps):
        if not simulation_app.is_running():
            break
        isaac_sim.step()
        ipc_world.step()
        sync_rigid_meshes(followers)
        if frame == args_cli.steps // 2 and handle is not None:
            # release the constraint half-way through
            ipc_world.remove_constraint(handle)
            print(f"[{frame:04d}] released cable <--> connector constraint")
        if frame % 30 == 0:
            ends = np.array(cable.surrogate_mesh.get_geometry().positions().view())
            ends = ends.reshape(-1, 3)[[0, -1]]
            print(f"[{frame:04d}] cable ends: {np.round(ends, 3).tolist()}")


if __name__ == "__main__":
    main()
    simulation_app.close()
