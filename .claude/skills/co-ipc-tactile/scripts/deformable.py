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

Deformable object: a soft (rubber) body is tetrahedralised from a surface mesh
(wildmeshing; ``--mesh``, the Stanford bunny by default) with a NeoHookean
material and rests on the IPC ground.

Run: ``python .claude/skills/co-ipc-tactile/scripts/deformable.py``
(Newton when launched with a newton experience, PhysX otherwise)
"""

# pylint: disable=wrong-import-position, wrong-import-order, duplicate-code
# ignored some warning due to Isaac Lab app launch structure

import argparse
import io
import os
import sys
import urllib.request

import numpy as np  # type: ignore
from isaaclab.app import AppLauncher  # type: ignore

# backend helpers next to this script (PhysX / Newton)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend import (
    is_newton,
    simulation_cfg,
    create_newton_dummy_joint,
)

BUNNY_URL = "https://graphics.stanford.edu/~mdfisher/Data/Meshes/bunny.obj"

parser = argparse.ArgumentParser(description="Soft Stanford bunny")
parser.add_argument(
    "--steps", type=int, default=600, help="Number of frames to simulate (default 600)"
)
parser.add_argument(
    "--mesh", type=str, default=None, help="Surface mesh (.obj/.stl); default bunny"
)
parser.add_argument(
    "--size", type=float, default=0.1, help="Largest extent in metres (default 0.1)"
)
parser.add_argument(
    "--edge_length",
    type=float,
    default=0.3,
    help="Wildmeshing edge length, relative to the bbox; larger = coarser (default 0.3)",
)
parser.add_argument(
    "--youngs_modulus",
    type=float,
    default=None,
    help="Override the soft_bunny Young's modulus in Pa (default from the YAML)",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import trimesh  # type: ignore

import isaaclab.sim as sim_utils  # type: ignore

from adi_sensors.tactile.surrogate_physics.ipc.constitutions import load_constitution
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import IPCWorld
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh


def load_surface(path, size):
    """Surface mesh centred at the origin, scaled so its largest extent is ``size``."""
    if path is None:  # download the Stanford bunny
        with urllib.request.urlopen(BUNNY_URL) as resp:
            mesh = trimesh.load(io.BytesIO(resp.read()), file_type="obj", force="mesh")
    else:
        mesh = trimesh.load(path, force="mesh")
    mesh.vertices -= mesh.centroid
    mesh.apply_scale(size / mesh.extents.max())
    return mesh


def main():  # pylint: disable=too-many-locals
    """Run the soft-bunny demo."""
    dt = 1 / 60.0
    sim_cfg = simulation_cfg(dt)  # newton if the app loaded it, else physx
    isaac_sim = sim_utils.SimulationContext(sim_cfg)
    isaac_sim.set_camera_view(eye=(0.4, 0.4, 0.3), target=(0.0, 0.0, 0.05))
    for prim_path, spawn_cfg in (
        ("/World/ground", sim_utils.GroundPlaneCfg()),
        ("/World/light", sim_utils.DomeLightCfg(intensity=1500.0)),
    ):
        spawn_cfg.func(prim_path, spawn_cfg)

    # 1. visual USD mesh, 2 mm above the ground (z = 0 is the IPC ground plane)
    surface = load_surface(args_cli.mesh, args_cli.size)
    pos = np.array([0.0, 0.0, 0.002 - surface.bounds[0][2]])
    usd_mesh = USDMesh(
        prim_path="/World/bunny",
        vertices=surface.vertices,
        faces=surface.faces,
        pos=pos,
        quat=np.array([1.0, 0.0, 0.0, 0.0]),  # (w, x, y, z)
    )
    usd_mesh.set_smooth_normals()
    usd_mesh.prim.GetDisplayColorAttr().Set([(1.0, 0.3, 0.3)])

    # 2. soft NeoHookean material, optionally softer / stiffer
    constit = load_constitution("soft_bunny")
    if args_cli.youngs_modulus is not None:
        constit.properties.youngs_modulus = args_cli.youngs_modulus

    # 3. IPC object, tetrahedralised from the USD surface
    bunny = IPCObject(
        usd_mesh=usd_mesh,
        constit=constit,
        mesh_res=IPCObject.WildmeshingResolution(edge_length=args_cli.edge_length),
    )
    ipc_world = IPCWorld(
        [bunny],
        config=IPCWorld.WorldConfig(
            dt=dt, d_hat=1e-3, resistance=1e9, log_level="warn"
        ),
    )

    if is_newton(sim_cfg):  # MuJoCo/Newton needs at least one joint
        create_newton_dummy_joint()
    isaac_sim.reset()
    for frame in range(args_cli.steps):
        if not simulation_app.is_running():
            break
        isaac_sim.step()
        ipc_world.step()
        if frame % 30 == 0:  # settles under its own weight
            geom = bunny.surrogate_mesh.get_geometry()  # live, not the rest copy
            verts = np.array(geom.positions().view()).reshape(-1, 3)
            height = verts[:, 2].max() - verts[:, 2].min()
            print(
                f"[{frame:04d}] min z={verts[:, 2].min():.4f} m, "
                f"height={height:.4f} m ({height / surface.extents[2]:.0%})"
            )


if __name__ == "__main__":
    main()
    simulation_app.close()
