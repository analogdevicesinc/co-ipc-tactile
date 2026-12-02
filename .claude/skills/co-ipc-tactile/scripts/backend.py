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

Physics backend helpers (PhysX / Newton) shared by the skill's example scripts.
Safe to import before the ``AppLauncher``: Isaac modules are imported lazily.
"""

# pylint: disable=import-outside-toplevel
# isaac modules can only be imported once the app is launched

import sys

import numpy as np  # type: ignore

# explicit PD gains for the Franka on Newton (PhysX takes them from the asset cfg)
ARM_GAINS = {"stiffness": 650.0, "damping": 160.0, "armature": 0.6, "effort": 80.0}
FINGER_GAINS = {"stiffness": 650.0, "damping": 25.0, "armature": 0.2, "effort": 100.0}


def box_tets(size, max_volume=1e-7):
    """Tetrahedralise a box centred at the origin; returns ``(verts, elems)``.

    The box is a regular grid of cells, each split into 6 tets of volume at most
    ``max_volume`` (smaller = finer).
    """
    size = np.asarray(size, dtype=np.float64)
    # a cell of edge h holds 6 tets of volume h^3 / 6
    n = np.maximum(1, np.ceil(size / (6.0 * max_volume) ** (1 / 3))).astype(int)
    verts = np.indices(n + 1).reshape(3, -1).T * (size / n) - size / 2
    # vertex index steps along x, y, z; 6 tets from a cell's first to its last corner
    x, y, z = (n[1] + 1) * (n[2] + 1), n[2] + 1, 1
    cell = np.array(
        [
            [0, x, x + y, x + y + z],
            [0, x + z, x, x + y + z],
            [0, x + y, y, x + y + z],
            [0, y, y + z, x + y + z],
            [0, z, x + z, x + y + z],
            [0, y + z, z, x + y + z],
        ]
    )
    first = np.ravel_multi_index(np.indices(n).reshape(3, -1), n + 1)
    elems = (first[:, None, None] + cell).reshape(-1, 4)
    return np.ascontiguousarray(verts), np.ascontiguousarray(elems, dtype=np.int32)


def newton_loaded():
    """Whether the launched app has loaded Newton (e.g. a newton kit experience).

    Checks ``sys.modules`` only, never imports: nothing in ``adi_sensors`` imports
    ``newton``, so a hit means the app did. Physx on Isaac Lab 3.x stays physx.
    """
    return any(name in sys.modules for name in ("newton", "isaaclab_newton"))


def simulation_cfg(dt):
    """``SimulationCfg`` on Newton when the app has loaded it, else PhysX.

    On Newton, MJWarp contacts are disabled: libuipc computes all contact and
    MJWarp only does kinematics / PD.
    """
    import isaaclab.sim as sim_utils  # type: ignore

    if not newton_loaded():
        return sim_utils.SimulationCfg(dt=dt)  # PhysX
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg  # type: ignore

    return sim_utils.SimulationCfg(
        dt=dt,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(iterations=200, disable_contacts=True),
            num_substeps=8,
        ),
    )


def is_newton(sim_cfg):
    """Whether a ``SimulationCfg`` runs on Newton (the cfg is the source of truth)."""
    return type(getattr(sim_cfg, "physics", None)).__name__ == "NewtonCfg"


def create_newton_dummy_joint():
    """Minimal invisible articulation: Newton's MuJoCo solver needs at least one
    joint in the stage. Call before the first ``reset()`` in scenes without a robot.
    """
    import omni.usd  # type: ignore
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics  # type: ignore

    stage = omni.usd.get_context().get_stage()
    root = UsdGeom.Xform.Define(stage, "/World/_newton_dummy")
    root.AddTranslateOp().Set(Gf.Vec3d(0, 0, -1000))
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

    body = UsdGeom.Cube.Define(stage, "/World/_newton_dummy/body")
    body.GetSizeAttr().Set(0.001)
    body.MakeInvisible()
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr().Set(0.001)

    joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/_newton_dummy/joint")
    joint.CreateAxisAttr("X")
    joint.CreateBody1Rel().SetTargets([Sdf.Path("/World/_newton_dummy/body")])


def apply_newton_pd_gains(robot, arm_joint_ids, finger_joint_ids=()):
    """Write PD gains, armature and effort limits for arm and fingers on Newton.
    No-op on PhysX.
    """
    import torch  # type: ignore

    if hasattr(robot, "root_physx_view"):  # PhysX articulation
        return
    setattr(robot.data, "__backend_name__", "newton")  # read by quat_to_wxyz
    joint_ids = list(arm_joint_ids) + list(finger_joint_ids)

    def row(key):
        values = [ARM_GAINS[key]] * len(arm_joint_ids)
        values += [FINGER_GAINS[key]] * len(finger_joint_ids)
        return torch.tensor([values], device=robot.device)

    robot.write_joint_stiffness_to_sim(row("stiffness"), joint_ids=joint_ids)
    robot.write_joint_damping_to_sim(row("damping"), joint_ids=joint_ids)
    robot.write_joint_armature_to_sim(row("armature"), joint_ids=joint_ids)
    robot.write_joint_effort_limit_to_sim(row("effort"), joint_ids=joint_ids)
