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
from pathlib import Path

from isaaclab.scene import InteractiveSceneCfg  # type: ignore
from isaaclab.utils.configclass import configclass  # type: ignore
from isaaclab.assets import AssetBaseCfg  # type: ignore
from isaaclab.assets import ArticulationCfg  # type: ignore
from isaaclab.actuators import ImplicitActuatorCfg  # type: ignore
import isaaclab.sim as sim_utils  # type: ignore

from spawners import spawn_table, FrankaSpawner  # type: ignore

ASSETS_DIR = Path(__file__).parent / "assets"

# layout (world, metres): table at the origin, robot at its +y end facing -y
TABLE_TOP = 0.842  # table top height, spawn_table lifts the table by its bbox
# the cable assets are centred, lowest point at z = 0
ETHERNET_POS = (0.1, 0.02, TABLE_TOP + 0.004)  # datacenter rj45 cable, along x
AUTOMOTIVE_POS = (0.12, -0.2, TABLE_TOP + 0.003)  # automotive twisted pair, diagonal
AUTOMOTIVE_ROT = (0.0, 0.0, 0.3826834, 0.9238795)  # 45 deg yaw (xyzw)
GEAR_POS = (0.105, -0.26, TABLE_TOP + 0.012)  # flat, clear of the settled wires
GEAR_GRIP = ((0.0, 0.0, -0.008), 0.0)  # grasp 8 mm lower: pads over its full height
BUNNY_POS = (-0.14, -0.17)  # z from the bunny height, see runner
BUNNY_SIZE = 0.08  # largest extent
BUNNY_EARS = ((-0.01, 0.02, 0.04), 54.0)


@configclass
class DemoSceneCfg(InteractiveSceneCfg):  # pylint: disable=too-few-public-methods
    """Franka + Robotiq on a table; the cables are optional (set them to None)."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(color=None),
        init_state=AssetBaseCfg.InitialStateCfg(),
    )
    table = AssetBaseCfg(
        prim_path="/World/table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSETS_DIR / "table.usda"),
            func=spawn_table,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.7071068, 0.7071068)
        ),
    )
    desk_light = AssetBaseCfg(
        prim_path="/World/desk_light",
        spawn=sim_utils.SphereLightCfg(
            intensity=2000.0, radius=0.35, exposure=2.0, color=(1.0, 1.0, 1.0)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 1.4)),
    )
    franka_fr3 = ArticulationCfg(
        prim_path="/World/franka_fr3",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSETS_DIR / "fr3_robotiq_2f_85_rerig.usda"),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                solver_velocity_iteration_count=3,
                enabled_self_collisions=False,
            ),
            func=FrankaSpawner.spawn,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        ),
        actuators={
            "fr3_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["fr3_joint[1-4]"],
                effort_limit_sim=80,
                stiffness=6.5e3,
                damping=2e2,  # K/D ~30/s: the arm tracks the IK within a few frames
                armature=0.1,
            ),
            "fr3_forearm": ImplicitActuatorCfg(
                joint_names_expr=["fr3_joint[5-7]"],
                effort_limit_sim=20,
                stiffness=6.5e3,
                damping=2e2,
                armature=0.1,
            ),
            "gripper_drive": ImplicitActuatorCfg(
                joint_names_expr=["robotiq_finger_joint"],
                effort_limit_sim=1650.0,
                velocity_limit_sim=10.0,
                stiffness=40.0,
                damping=2.0,
            ),
            "gripper_finger": ImplicitActuatorCfg(  # keep the pads parallel
                joint_names_expr=["robotiq_.*_inner_finger_joint"],
                effort_limit_sim=50.0,
                velocity_limit_sim=10.0,
                stiffness=0.2,
                damping=0.001,
            ),
            "gripper_passive": ImplicitActuatorCfg(
                joint_names_expr=[
                    "robotiq_.*_inner_finger_knuckle_joint",
                    "robotiq_right_outer_knuckle_joint",
                ],
                effort_limit_sim=1.0,
                velocity_limit_sim=10.0,
                stiffness=0.0,
                damping=0.0,
            ),
        },
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={**FrankaSpawner.JOINT_HOME_Q_RAD, "robotiq_.*": 0.0},  # open
        ),
    )
    # franka & Robotiq 2F-85 gripper, spawned on the table by FrankaSpawner
    ethernet = AssetBaseCfg(
        prim_path="/World/ethernet",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_DIR / "ethernet.usda")),
        init_state=AssetBaseCfg.InitialStateCfg(pos=ETHERNET_POS),
    )
    automotive = AssetBaseCfg(
        prim_path="/World/automotive",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS_DIR / "automotive.usda")),
        init_state=AssetBaseCfg.InitialStateCfg(pos=AUTOMOTIVE_POS, rot=AUTOMOTIVE_ROT),
    )
    # cable centrelines + detailed connectors; IPC-ized in the runner (see builders)
