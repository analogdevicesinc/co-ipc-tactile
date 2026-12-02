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

import math

import isaaclab.sim as sim_utils  # type: ignore
from pxr import Usd, UsdPhysics, UsdGeom, PhysxSchema, Gf  # type: ignore


def xform_ops(prim: Usd.Prim) -> dict:
    """The prim's xform ops keyed by type (translate, orient, ...)."""

    return {op.GetOpType(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}


def child_named(prim: Usd.Prim, name: str, stage: Usd.Stage) -> Usd.Prim | None:
    """First descendant of ``prim`` called ``name``."""

    return sim_utils.get_first_matching_child_prim(
        prim_path=prim.GetPath(), predicate=lambda p: p.GetName() == name, stage=stage
    )


def filter_collisions(prim: Usd.Prim, other: Usd.Prim) -> None:
    """Stop PhysX from colliding ``prim`` with ``other`` (and with itself)."""

    rel = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
    rel.AddTarget(other.GetPath())
    rel.AddTarget(prim.GetPath())


def spawn_table(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float],
    orientation: tuple[float, float, float, float] | None = None,
) -> Usd.Prim:
    """Spawn a table into the scene, use bbox to get the height"""

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation)

    # table bbox
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])

    world_bound = bbox_cache.ComputeWorldBound(prim)
    bounding_box = world_bound.GetBox()

    xform_ops(prim)[UsdGeom.XformOp.TypeTranslate].Set(
        Gf.Vec3d(
            translation[0],
            translation[1],
            translation[2] + abs(bounding_box.GetMin()[2]),
        )
    )

    return prim


class FrankaSpawner:  # pylint: disable=too-few-public-methods
    """Spawner class for the Franka FR3 robot"""

    _FLANGE_LINK_NAME: str = "fr3_link8"  # attachment for ee
    _WRIST_LINK_NAME: str = "fr3_link7"  # link before flange

    # def. joint angular config in rads: tcp top-down, 0.4 m in front of the base
    # and 0.3 m above the table, the pose the picker's grasps are in
    JOINT_HOME_Q_RAD: dict[str, float] = {
        "fr3_joint1": 0.0,
        "fr3_joint2": math.radians(-26.84),
        "fr3_joint3": 0.0,
        "fr3_joint4": math.radians(-142.99),
        "fr3_joint5": 0.0,
        "fr3_joint6": math.radians(116.15),
        "fr3_joint7": math.radians(-45.0),
    }

    @staticmethod
    def spawn(
        prim_path: str,
        cfg: sim_utils.UsdFileCfg,
        translation: tuple[float, float, float] | None = None,
        orientation: tuple[float, float, float, float] | None = None,
    ):
        """Robot spawner; the robotiq gripper is pre-welded in the combined USD."""

        prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation)
        stage = prim.GetStage()

        # flange keeps a small mass so the welded gripper has a valid parent body
        flange = child_named(prim, FrankaSpawner._FLANGE_LINK_NAME, stage)
        if flange is not None and flange.IsValid():
            FrankaSpawner._author_flange_mass(flange)

        FrankaSpawner._author_home_joint_positions(prim, stage)

        # spawn Franka on table
        anchor_xform = FrankaSpawner._get_xform_to_table_anchor_point(stage)

        ops = xform_ops(prim)
        translate_op = ops[UsdGeom.XformOp.TypeTranslate]
        orient_op = ops[UsdGeom.XformOp.TypeOrient]

        translate_op.Set(anchor_xform.ExtractTranslation())

        anchor_rotation = anchor_xform.ExtractRotationQuat()
        if orient_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble:
            orient_op.Set(anchor_rotation)
        else:
            orient_op.Set(Gf.Quatf(anchor_rotation))

        # keep the gripper-bearing flange from colliding with the wrist
        FrankaSpawner._filter_flange_wrist(prim, stage, flange)
        FrankaSpawner._create_tcp_link(
            stage,
            prim,
            flange,
            ee_translation=(0.0, 0.0, 0.15),  # tune to the robotiq grasp point
            ee_rotation=(0.0, 0.0, 0.0, 1.0),
        )

        return prim

    @staticmethod
    def _author_flange_mass(flange: Usd.Prim) -> None:
        """Give the flange a valid mass (pruning Franka hand orphaned the mass?)"""
        mass_api = UsdPhysics.MassAPI.Apply(flange)
        mass_api.CreateMassAttr(0.1)
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(5e-4, 5e-4, 5e-4))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))

    @staticmethod
    def _filter_flange_wrist(
        prim: Usd.Prim, stage: Usd.Stage, flange_prim: Usd.Prim
    ) -> None:
        """Stop the gripper-bearing flange from colliding with the wrist link."""
        wrist_prim = child_named(prim, FrankaSpawner._WRIST_LINK_NAME, stage)
        if wrist_prim is None:
            raise RuntimeError(
                f"Could not find wrist link '{FrankaSpawner._WRIST_LINK_NAME}'"
                " in the Franka FR3 USD"
            )
        filter_collisions(flange_prim, wrist_prim)

    @staticmethod
    def _author_home_joint_positions(prim: Usd.Prim, stage: Usd.Stage):
        """Author the home joint positions for the Franka FR3 robot."""
        for joint_name, joint_pos_rad in FrankaSpawner.JOINT_HOME_Q_RAD.items():
            joint_prim = child_named(prim, joint_name, stage)
            if joint_prim is not None and joint_prim.IsValid():

                # rest pose
                state_api = PhysxSchema.JointStateAPI.Apply(joint_prim, "angular")
                state_api.CreatePositionAttr().Set(math.degrees(joint_pos_rad))
                state_api.CreateVelocityAttr().Set(0.0)

                # set def. drive target to home pose
                drive_api = UsdPhysics.DriveAPI.Get(joint_prim, "angular")
                if not drive_api:
                    drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, "angular")
                drive_api.CreateTargetPositionAttr().Set(math.degrees(joint_pos_rad))

    @staticmethod
    def _get_xform_to_table_anchor_point(stage: Usd.Stage):
        """Get world xform to the anchor pt. on table where Franka should spawn"""

        table_prim = None

        for candidate in stage.Traverse():
            if candidate.GetName() == "table" and candidate.GetTypeName() == "Xform":
                table_prim = candidate
                break

        local_anchor_translation = Gf.Vec3d(0.3, 0.0, 0.0)
        local_anchor_rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), 180.0)

        anchor_local_xform = (
            Gf.Matrix4d()
            .SetRotateOnly(local_anchor_rotation)
            .SetTranslateOnly(local_anchor_translation)
        )
        table_xform = UsdGeom.Xform(table_prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )

        anchor_world_xform = anchor_local_xform * table_xform

        return anchor_world_xform

    @staticmethod
    def _create_tcp_link(
        stage: Usd.Stage,
        robot_prim: Usd.Prim,
        flange_prim: Usd.Prim,
        ee_translation: tuple[float, float, float],
        ee_rotation: tuple[float, float, float, float],
    ) -> Usd.Prim:
        """Create fr3_tcp as its own rigid-body link, fixed-jointed to the flange.

        This lets it be passed to an IK controller by name.
        """
        tcp_prim = stage.DefinePrim(f"{robot_prim.GetPath()}/fr3_tcp", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(tcp_prim)

        mass_api = UsdPhysics.MassAPI.Apply(tcp_prim)

        mass_api.CreateMassAttr().Set(1e-3)  # Negligible mass;
        mass_api.CreateDiagonalInertiaAttr().Set(
            Gf.Vec3d(1e-6, 1e-6, 1e-6)
        )  # Negligible inertia;

        joint = UsdPhysics.FixedJoint.Define(
            stage, f"{tcp_prim.GetPath()}/tcp_fixed_joint"
        )
        joint.CreateBody0Rel().SetTargets([flange_prim.GetPath()])
        joint.CreateBody1Rel().SetTargets([tcp_prim.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*ee_translation))

        joint.CreateLocalRot0Attr().Set(
            Gf.Quatf(ee_rotation[3], Gf.Vec3f(*ee_rotation[:3]))
        )
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

        marker = UsdGeom.Sphere.Define(stage, f"{tcp_prim.GetPath()}/marker")
        marker.CreateRadiusAttr().Set(0.0025)
        marker.CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.0, 0.0)])
        marker.CreatePurposeAttr().Set(UsdGeom.Tokens.default_)
        marker.MakeInvisible()

        filter_collisions(tcp_prim, flange_prim)
        return tcp_prim
