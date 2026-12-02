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

Demo: a Franka + Robotiq gripper with IPC tactile pads on a table grasps, lifts and
drops two cables (ethernet, automotive) and a gear, then squeezes a soft Stanford bunny.

Run: ``python demo/runner.py [--all|--cables|--gear|--stanford]``
(``--tactile`` adds the live pad plots; Newton when launched with a newton experience,
PhysX otherwise)
"""

# pylint: disable=wrong-import-position, wrong-import-order
# Isaac Lab app launch structure

import argparse
import os
import sys

from isaaclab.app import AppLauncher  # type: ignore

_DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DEMO_DIR)
sys.path.insert(
    0, os.path.join(_DEMO_DIR, "..", ".claude", "skills", "co-ipc-tactile", "scripts")
)
from backend import simulation_cfg  # type: ignore  # PhysX / Newton

parser = argparse.ArgumentParser(description="CO-IPC-Tactile demo")
what = parser.add_mutually_exclusive_group()
what.add_argument("--all", action="store_true", help="cables, gear and bunny (default)")
what.add_argument(
    "--cables", action="store_true", help="grasp, lift and drop each cable"
)
what.add_argument("--gear", action="store_true", help="grasp, lift and drop the gear")
what.add_argument("--stanford", action="store_true", help="squeeze the soft bunny")
parser.add_argument("--tactile", action="store_true", help="show the tactile pad plots")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])  # TactileViz needs the Kit UI (omni.ui)
parser.set_defaults(experience="isaacsim.exp.full.newton.kit")  # as in the base runner
args_cli = parser.parse_args()
EXPERIENCE = args_cli.experience or ""  # AppLauncher drops it from args_cli
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # type: ignore
import torch  # type: ignore
import isaaclab.sim as sim_utils  # type: ignore
from isaaclab.scene import InteractiveScene  # type: ignore
from isaaclab.managers import SceneEntityCfg  # type: ignore

try:  # as in the base runner
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg  # type: ignore
except ImportError:
    NewtonCfg = MJWarpSolverCfg = None

from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import IPCWorld, ConstraintType
from adi_sensors.tactile.surrogate_physics.ipc.ipctactile import IPCTactile
from adi_sensors.tactile.tactileviz import TactileViz
from uipc.geometry import compute_mesh_d_hat  # type: ignore

from scene_cfg import (
    DemoSceneCfg,
    TABLE_TOP,
    GEAR_POS,
    GEAR_GRIP,
    BUNNY_POS,
    BUNNY_SIZE,
    BUNNY_EARS,
)
from builders import (
    ASSETS_DIR,
    ETHERNET,
    AUTOMOTIVE,
    make_tactile_pad,
    make_connector,
    make_ethernet,
    make_automotive,
    make_gear,
    make_bunny,
    stitch_cables,
    bind_rigid_meshes,
    sync_rigid_meshes,
)
from controllers.diff_ik_controller import DiffIKController, DiffIKControllerCfg
from controllers.gripper_controller import GripperController, GripperControllerCfg
from controllers.picker import Picker

# the table top is a static IPC body
TABLE_TOP_PRIM = "/World/table/Trays/Tray_top/Tray_top"
PADS = [
    ("robotiq_left_inner_finger", (-0.0437, 0.0, -0.1329)),
    ("robotiq_right_inner_finger", (-0.0438, 0.0, -0.1329)),
]


def physics_cfg(sim_dt):
    """Newton (MJWarp) for a newton experience, else PhysX."""

    if NewtonCfg and "newton" in EXPERIENCE:  # newton kit (default)
        return sim_utils.SimulationCfg(
            dt=sim_dt,
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(
                    iterations=200,
                    disable_contacts=False,
                    integrator="implicitfast",  # stiff arm PD damping, stably
                ),
                num_substeps=8,
            ),
        )
    return simulation_cfg(sim_dt)


def reset_robot(robot):
    """Hold the default joint state, as in the base runner."""

    pos, vel = robot.data.default_joint_pos.torch, robot.data.default_joint_vel.torch
    robot.write_joint_position_to_sim_index(position=pos)
    robot.write_joint_velocity_to_sim_index(velocity=vel)
    robot.set_joint_position_target_index(target=pos)
    robot.set_joint_velocity_target_index(target=torch.zeros_like(vel))
    robot.reset()


def main():  # pylint: disable=too-many-locals, too-many-statements, too-many-branches
    """Build the scene and the IPC world, then run the pick / squeeze sequence."""

    sim_dt = 1.0 / 60.0
    sim_cfg = physics_cfg(sim_dt)
    sim = sim_utils.SimulationContext(sim_cfg)
    only = args_cli.cables or args_cli.gear or args_cli.stanford  # else --all
    cables, gear, bunny = (
        not only or f for f in (args_cli.cables, args_cli.gear, args_cli.stanford)
    )
    scene_cfg = DemoSceneCfg(num_envs=1, env_spacing=1.0)
    if not cables:
        scene_cfg.ethernet = scene_cfg.automotive = None
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    sim.set_camera_view(eye=(1.5, -1.5, 1.8), target=(0.0, -0.15, TABLE_TOP))
    robot = scene["franka_fr3"]
    reset_robot(robot)

    # ipc objects: pads and table, then the optional cables, gear and bunny
    pads = [make_tactile_pad(robot, name, offset) for name, offset in PADS]
    for pad in pads:  # 0.5 mm pads: d_hat from their own edges (0.37 mm), and the
        compute_mesh_d_hat(pad.surrogate_mesh.mesh, max_d_hat=1e-3)  # two faces are
        pad.self_collision = False  # closer than d_hat: no contact with themselves
    table_top = make_connector(
        TABLE_TOP_PRIM, ASSETS_DIR / "table_top.msh", world_align=True
    )
    objs, tasks, bound = [*pads, table_top], [], []
    exclusions = [[*pads, table_top]]  # pads: not each other, not the desk
    if cables:
        eth_cable, eth_conns = make_ethernet()
        wires, auto_conns = make_automotive()
        objs += [eth_cable, *eth_conns, *wires, *auto_conns]
        exclusions += [[eth_cable, c] for c in eth_conns]
        exclusions += [[w, c] for w in wires for c in auto_conns]
        bound += zip(ETHERNET["connectors"], eth_conns)
        bound += zip(AUTOMOTIVE["groups"], auto_conns)
        # the ones in reach; the cable sets the grasp yaw
        tasks += [(eth_conns[0], "lift", eth_cable), (auto_conns[1], "lift", wires[0])]
    if gear:
        gear_obj = make_gear(GEAR_POS)
        objs.append(gear_obj)
        tasks.append((gear_obj, "lift", GEAR_GRIP))
    if bunny:
        bunny_obj = make_bunny(BUNNY_POS, BUNNY_SIZE, TABLE_TOP)
        objs.append(bunny_obj)
        tasks.append((bunny_obj, "squeeze", BUNNY_EARS))

    ipc_world = IPCWorld(
        objs=objs,
        config=IPCWorld.WorldConfig(
            dt=sim_dt,
            d_hat=1e-3,
            resistance=3e8,
            newton_velocity_tol=1e-2,
            linear_tol_rate=1e-3,
            # solver="fused_pcg",  # libuipc >= 0.0.29: CUDA-graph PCG
            # semi_implicit_enable=True,  # and early Newton termination
            log_level="info" if args_cli.info else "warn",
        ),
        contact_exclusions=exclusions,
    )
    ipc_world.set_friction(0.3)  # plastic, brass, pvc
    for pad in pads:
        ipc_world.set_friction(1.0, pad)  # silicone overlay
    ipc_world.register_constraint(ConstraintType.PRIM_IPC_STATIC, ipc_object=table_top)
    for (name, offset), pad in zip(PADS, pads):  # pads follow the fingers
        ipc_world.register_constraint(
            ConstraintType.ARTICULATION_IPC,
            ipc_object=pad,
            target_articulation=robot,
            target_link_name=name,
            offset=offset,
        )
    if cables:  # cable ends into the connectors; the inner pin `depth` segments in
        stitch_cables(ipc_world, [eth_cable], eth_conns, depth=1)
        stitch_cables(ipc_world, wires, auto_conns, depth=3)  # 2 wires: 4 pins/end
    followers = bind_rigid_meshes(bound)  # detailed connectors follow their bodies
    tactile = [IPCTactile(ipc_world, pad) for pad in pads]

    # controllers
    diff_ik = DiffIKController(
        scene,
        SceneEntityCfg(
            "franka_fr3", joint_names=["fr3_joint.*"], body_names=["fr3_tcp"]
        ),
        device=sim.device,
        # 8 mm
        cfg=DiffIKControllerCfg(pos_tolerance=0.008),
    )
    gripper = GripperController(
        scene,
        "franka_fr3",
        "robotiq_finger_joint",
        device=sim.device,
        # 0.2 rad/s: ~0.2 mm per finger per frame, fine enough for the 0.5 mm pads
        cfg=GripperControllerCfg(max_speed=0.2, stroke_max=0.82, limit_margin=0.01),
    )
    picker = Picker(
        diff_ik, gripper, tasks, TABLE_TOP, device=sim.device, grip_open=0.2
    )

    # pad msh local frame: x = normal, y = width (cols), z = height (rows)
    viz = [  # the live pad plots, with --tactile
        TactileViz(
            mesh_width=0.015,
            mesh_height=0.034,
            title=f"{s} pad",
            position_axes=[1, 2],
            filtered=True,  # Gaussian smoothing on
        )
        for s in (("Left", "Right") if args_cli.tactile else ())
    ]
    force, joint_pos_des = 0.0, diff_ik.compute(sim_dt)
    while simulation_app.is_running():
        picker.step(sim_dt, force)
        if not picker.done:  # done: keep the last joint targets, the arm is locked
            joint_pos_des = diff_ik.compute(sim_dt)
        robot.set_joint_position_target_index(
            target=joint_pos_des, joint_ids=diff_ik.joint_ids
        )
        scene.write_data_to_sim()
        sim.step()
        ipc_world.step()
        scene.update(sim_dt)
        sync_rigid_meshes(followers)
        force = 0.0
        for i, sensor in enumerate(tactile):
            contact = sensor.extract_contact_forces(
                local_coords=True, exclude_self_contact=False  # pads: none
            )
            if viz:
                viz[i].update(contact)
            if contact.in_contact:
                force = max(force, float(np.sum(contact.magnitudes)))


if __name__ == "__main__":
    main()
    simulation_app.close()
