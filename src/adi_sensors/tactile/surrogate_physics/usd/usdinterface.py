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

# pylint: disable=no-member, ungrouped-imports

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import pdist, squareform
from isaaclab.envs import ManagerBasedEnv
from isaaclab.scene import InteractiveScene

from pxr import Usd, Sdf, UsdGeom, Gf, UsdShade
from uipc.geometry import linemesh, label_surface
from adi_sensors.utils import log_str_id, omni

from adi_sensors.tactile.surrogate_physics.interfaces import SurrogateMesh
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import (
    IPCWorld,
    ConstraintType,
)
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh
from adi_sensors.tactile.surrogate_physics.ipc.ipctactile import IPCTactile
from adi_sensors.tactile.tactileviz import TactileViz
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import (
    import_usd_mesh_from_prim,
    USDMesh,
)
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    Constitution,
    NeoHookeanConstitution,
    RigidBodyConstitution,
    FabricConstitution,
    CableConstitution,
)

from adi_sensors.tactile.surrogate_physics.usd.usdconstraints import (
    register_prim_ipc_static,
    register_prim_ipc_dynamic,
    register_ipc_fixedjoint,
    register_ipc_ipc,
    register_prim_ipc_articulation,
)


def order_points_along_path(points: np.ndarray) -> np.ndarray:
    """Reorder an unordered point cloud sampled along a curve into a path. Builds
    the minimum spanning tree, starts from one end of its longest path (an endpoint
    of an open curve) and sorts the points by their distance along the tree.
    """

    # + 1e-12 keeps coincident points connected (zero entries are dropped)
    tree = minimum_spanning_tree(squareform(pdist(points) + 1e-12))
    dists = shortest_path(tree, directed=False)
    start = np.unravel_index(np.argmax(dists), dists.shape)[0]
    return points[np.argsort(dists[start])]


def resample_polyline(points: np.ndarray, min_step: float) -> np.ndarray:
    """Resample an ordered polyline into equal arc-length steps of at least
    ``min_step`` (a polyline shorter than that becomes a single segment),
    preserving the original curve's shape.
    """

    seg_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = cumulative[-1]

    n_segments = max(1, int(total_length / min_step))
    sample_lengths = np.linspace(0.0, total_length, n_segments + 1)

    # index of the original segment each resampled point falls into
    seg_idx = np.searchsorted(cumulative, sample_lengths, side="right") - 1
    seg_idx = np.clip(seg_idx, 0, len(seg_lengths) - 1)

    seg_start_len = cumulative[seg_idx]
    seg_frac = np.divide(
        sample_lengths - seg_start_len,
        seg_lengths[seg_idx],
        out=np.zeros_like(sample_lengths),
        where=seg_lengths[seg_idx] > 0,
    )

    resampled = points[seg_idx] + seg_frac[:, None] * (
        points[seg_idx + 1] - points[seg_idx]
    )
    return np.ascontiguousarray(resampled, dtype=np.float64)


def get_api_instance_names(prim: Usd.Prim, schema_identifier: str) -> list[str]:
    """Return the instance names of all applied instances of the multiple-apply
    API schema ``schema_identifier`` on ``prim``.
    """

    instance_names = []
    for schema in prim.GetAppliedSchemas():
        type_name, instance_name = Usd.SchemaRegistry.GetTypeNameAndInstance(schema)
        if type_name == schema_identifier:
            instance_names.append(instance_name)
    return instance_names


def ipc_prim_path(prim: Usd.Prim) -> str:
    """Path of the IPC mesh prim created next to ``prim``."""

    return f"{prim.GetParent().GetPath()}/ipc_{prim.GetName()}"


def decompose_world_transform(prim: Usd.Prim) -> tuple:
    """Return the world ``(position, scale, quaternion wxyz)`` of ``prim``."""

    transform = Gf.Transform(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    quat = transform.GetRotation().GetQuat()
    return (
        np.array(transform.GetTranslation()),
        np.array(transform.GetScale()),
        np.array([quat.GetReal(), *quat.GetImaginary()]),
    )


def apply_api(
    src_prim: Usd.Prim,
    dst_prim: Usd.Prim,
    schema_identifier,
    instance_name: str | None,
) -> bool:
    """Apply ``schema_identifier`` (optionally its named instance) to ``dst_prim``
    if authored on ``src_prim``. Returns whether the API was applied.
    """

    if instance_name is not None:
        if not src_prim.HasAPI(
            schemaIdentifier=schema_identifier, instanceName=instance_name
        ):
            return False
        dst_prim.ApplyAPI(
            schemaIdentifier=schema_identifier, instanceName=instance_name
        )
    else:
        if not src_prim.HasAPI(schemaIdentifier=schema_identifier):
            return False
        dst_prim.ApplyAPI(schemaIdentifier=schema_identifier)
    return True


class UIPCInterface:
    """Singleton Interface for working CO-IPC-Tactile & LibUIPC"""

    def __new__(cls):
        """Singleton pattern for UIPCInterface"""

        if not hasattr(cls, "_instance"):
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Singleton UIPCInterface instance"""

        if hasattr(self, "_ipc_world"):
            return
        self.__log_str_id = log_str_id(UIPCInterface)
        self._ipc_world: IPCWorld | None = None
        self._ipc_objects: list[IPCObject] | None = None
        self._constraint_release_handles: list[Callable] = []
        # (IPCObject, TactileViz) until the world exists, then (IPCTactile, TactileViz)
        self._tactiles: list[tuple] = []

    def initialize_ipc_world(
        self, env: ManagerBasedEnv, _env_ids: torch.Tensor, config: IPCWorld.WorldConfig
    ) -> None:
        """Initialize the IPCWorld instance with the given environment.

        Parameters
        ----------
        env : ManagerBasedEnv
            The Isaac Lab environment whose stage is parsed for ``IPCObjectAPI`` prims.
        _env_ids : torch.Tensor
            Environment ids (unused; keeps the Isaac Lab event signature).
        config : IPCWorld.WorldConfig
            The configuration of the IPC world.
        """

        stage = env.sim.stage

        if not isinstance(stage, Usd.Stage):
            err_str = (
                f"{self.__log_str_id}Expected stage to be an instance of Usd.Stage"
            )
            omni.log.error(err_str)
            raise RuntimeError(err_str)

        self._ipc_objects = self.__get_ipc_objects(stage)
        self._ipc_world = IPCWorld(
            config=config,
            objs=self._ipc_objects,
            contact_exclusions=self.__get_ipc_filter_lists(self._ipc_objects),
        )
        self._tactiles = [
            (IPCTactile(self._ipc_world, obj), viz) for obj, viz in self._tactiles
        ]
        self.__register_constraints(self._ipc_objects, env.scene)  # type: ignore

    def step_ipc_world(self) -> None:
        """Step the IPC world simulation forward by one step"""

        if self._ipc_world is None:
            return
        self._ipc_world.step()
        for tactile, viz in self._tactiles:
            viz.update(tactile.extract_contact_forces(local_coords=True))

    def close_ipc_world(self) -> None:
        """Close the IPC world and release all constraints"""

        if self._ipc_world is not None:
            IPCWorld._instance = None  # pylint: disable=protected-access
            self._ipc_world = None

        for release_handle in self._constraint_release_handles:
            release_handle()
        self._constraint_release_handles.clear()

        for _, viz in self._tactiles:
            viz.destroy()
        self._tactiles.clear()

    # pylint: disable-next=too-many-locals
    def __get_ipc_objects(self, stage: Usd.Stage) -> list[IPCObject]:
        """
        Take a given USD stage, search for objects that have IPCObjectAPI applied
        and return them as a list of IPCObject instances
        """

        ipc_prims = [
            prim
            for prim in Usd.PrimRange(stage.GetPseudoRoot())
            if prim.HasAPI(schemaIdentifier="IPCObjectAPI")
        ]

        ipc_objects = []

        for prim in ipc_prims:

            constitution = self.__get_prim_constitution(prim)

            if prim.GetAttribute("ipc:is_cable").Get() is True:
                ipc_objects.append(self.__make_cable(prim, constitution))
                continue

            # Will be used to create surrogate mesh in IPC object
            ipc_mesh: SurrogateMesh | None = None

            # Check if user has a pre-determined mesh for this prim
            mesh_file: Sdf.AssetPath = prim.GetAttribute("ipc:meshFile").Get()

            # a pre-determined mesh is placed at its parent's transform
            xform_prim = prim.GetParent() if mesh_file else prim
            position, scale, rotation = decompose_world_transform(xform_prim)

            if mesh_file:

                if not Path(mesh_file.resolvedPath).exists():
                    err_str = (
                        f"{self.__log_str_id}Mesh file not found: {mesh_file.resolvedPath} - "
                        f"referenced by prim: {prim.GetPath()}"
                    )
                    omni.log.error(err_str)
                    raise FileNotFoundError(err_str)

                ipc_mesh = IPCMesh(
                    file_path=str(mesh_file.resolvedPath),
                    pos=position,
                    quat=rotation,
                    constit=constitution,
                    recenter_mesh=False,
                )

            usd_mesh = import_usd_mesh_from_prim(
                source_prim_path=str(prim.GetParent().GetPath()),
                dest_prim_path=ipc_prim_path(prim),
                child_name=str(prim.GetName()),
                pos=position,
                quat=rotation,
            )

            if not np.allclose(scale, 1.0):
                usd_mesh.mesh = usd_mesh.mesh * scale
                usd_mesh.prim.GetPointsAttr().Set(usd_mesh.mesh.tolist())

            # strip ancestor transform stack so we dont double apply transforms
            UsdGeom.Xformable(usd_mesh.prim.GetPrim()).SetResetXformStack(True)

            self.__hand_over(prim, usd_mesh.prim.GetPrim())

            ipc_objects.append(
                IPCObject(
                    usd_mesh=usd_mesh, constit=constitution, surrogate_mesh=ipc_mesh  # type: ignore
                )
            )

            if prim.GetAttribute("ipc:tactile:enabled").Get():
                width, height = prim.GetAttribute("ipc:tactile:size").Get()
                axes = tuple(prim.GetAttribute("ipc:tactile:position_axes").Get())
                viz = TactileViz(
                    width, height, title=str(prim.GetPath()), position_axes=axes
                )
                self._tactiles.append((ipc_objects[-1], viz))

        return ipc_objects

    def __hand_over(self, src_prim: Usd.Prim, dst_prim: Usd.Prim) -> None:
        """Rebind the material and copy the IPC constraint / collision filter APIs
        from the source prim to the new IPC mesh prim, then disable the source prim.
        """

        self.__rebind_material(src_prim=src_prim, dst_prim=dst_prim)
        for instance_name in get_api_instance_names(src_prim, "IPCConstraintAPI"):
            self.__copy_applied_api(
                src_prim,
                dst_prim,
                schema_identifier="IPCConstraintAPI",
                instance_name=instance_name,
            )
        self.__copy_applied_api(
            src_prim, dst_prim, schema_identifier="IPCCollisionFilterAPI"
        )
        src_prim.SetActive(False)

    def __rebind_material(self, src_prim: Usd.Prim, dst_prim: Usd.Prim) -> None:
        """Rebind the material from the source prim to the destination prim."""
        src_binding = UsdShade.MaterialBindingAPI(src_prim)
        material, _ = src_binding.ComputeBoundMaterial(
            materialPurpose=UsdShade.Tokens.allPurpose
        )
        if material:
            UsdShade.MaterialBindingAPI(dst_prim).Bind(material)

    def __get_ipc_filter_lists(
        self, ipc_objects: list[IPCObject]
    ) -> list[list[IPCObject]]:
        """Build the mutual contact-exclusion groups authored via 'IPCCollisionFilterAPI'."""

        ipc_filter_lists: list[list[IPCObject]] = []

        if not ipc_objects:
            return ipc_filter_lists

        objects_by_path = {
            obj.usd_mesh.prim.GetPrim().GetPath(): obj for obj in ipc_objects
        }

        for ipc_object in ipc_objects:
            usd_prim = ipc_object.usd_mesh.prim.GetPrim()

            if not usd_prim.HasAPI(schemaIdentifier="IPCCollisionFilterAPI"):
                continue

            targets = usd_prim.GetRelationship("ipc:filter:targets").GetTargets()
            if not targets:
                continue

            filter_list: list[IPCObject] = [ipc_object]
            for target_path in targets:
                if target_path not in objects_by_path:
                    err_str = (
                        f"{self.__log_str_id}Prim {usd_prim.GetPath()} 'ipc:filter:targets' "
                        f"has a dangling/non-IPC target: {target_path}"
                    )
                    omni.log.error(err_str)
                    raise ValueError(err_str)
                filter_list.append(objects_by_path[target_path])
            ipc_filter_lists.append(filter_list)

        return ipc_filter_lists

    def __register_constraints(
        self,
        ipc_objects: list[IPCObject],
        scene: InteractiveScene,
    ) -> None:
        """Register IPC constraints for the given IPC objects."""

        if self._ipc_world is None:
            err_str = f"{self.__log_str_id}IPC world is not initialized."
            omni.log.error(err_str)
            raise RuntimeError(err_str)

        registered_fixed_joints: set[frozenset] = set()

        for ipc_object in ipc_objects:
            usd_prim = ipc_object.usd_mesh.prim.GetPrim()

            for instance_name in get_api_instance_names(usd_prim, "IPCConstraintAPI"):
                constraint_type_token = usd_prim.GetAttribute(
                    f"ipc:constraint:{instance_name}:type"
                ).Get()

                # schema default for "instance applied but no type chosen yet"; nothing to register
                if constraint_type_token in (None, "None"):
                    continue

                try:
                    constraint_type = ConstraintType(constraint_type_token.lower())
                except ValueError as exc:
                    err_str = (
                        f"{self.__log_str_id}Prim {usd_prim.GetPath()} constraint '{instance_name}'"
                        f"has unsupported type: {constraint_type_token!r}"
                    )
                    omni.log.error(err_str)
                    raise ValueError(err_str) from exc

                release = None
                match constraint_type:
                    case ConstraintType.PRIM_IPC_STATIC:
                        release = register_prim_ipc_static(
                            self._ipc_world, ipc_object, usd_prim, instance_name  # type: ignore
                        )

                    case ConstraintType.PRIM_IPC_DYNAMIC:
                        release = register_prim_ipc_dynamic(
                            self._ipc_world, ipc_object, usd_prim, instance_name  # type: ignore
                        )
                    case ConstraintType.IPC_FIXEDJOINT:
                        release = register_ipc_fixedjoint(
                            self._ipc_world,
                            ipc_object,
                            usd_prim,
                            instance_name,
                            registered_fixed_joints,  # type: ignore
                        )
                    case ConstraintType.IPC_IPC:
                        release = register_ipc_ipc(
                            self._ipc_world,
                            ipc_object,
                            usd_prim,
                            instance_name,
                            ipc_objects,
                        )
                    case ConstraintType.ARTICULATION_IPC:
                        release = register_prim_ipc_articulation(
                            self._ipc_world,
                            ipc_object,
                            usd_prim,
                            instance_name,
                            scene,
                        )
                    case _:
                        err_str = (
                            f"{self.__log_str_id}"
                            f"Unsupported constraint type: {constraint_type}"
                        )
                        omni.log.error(err_str)
                        raise ValueError(err_str)

                if release is not None:
                    self._constraint_release_handles.append(release)

    def __make_cable(self, prim: Usd.Prim, constitution: Constitution):
        """IPC-ize a saved 1D cable centerline mesh prim."""

        thickness = getattr(constitution.properties, "thickness", None)

        if thickness is None:
            err_str = (
                f"{self.__log_str_id}Prim {prim.GetPath()} has no 'thickness' property."
            )
            omni.log.error(err_str)
            raise ValueError(err_str)

        local_pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if len(local_pts) < 2:
            err_str = (
                f"{self.__log_str_id}Prim {prim.GetPath()} cable centerline mesh has "
                f"{len(local_pts)} point(s); at least 2 are required."
            )
            omni.log.error(err_str)
            raise ValueError(err_str)
        world_xform = np.array(
            UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
        )  # row-vector convention
        verts = np.array(local_pts, dtype=np.float64) @ world_xform[:3, :3]
        verts = np.ascontiguousarray(verts + world_xform[3, :3])

        # authored points come in any order (e.g. vertex-creation order), so
        # reconstruct the order along the path before resampling
        verts = order_points_along_path(verts)

        # authored centerlines can be densely sampled (e.g. 50 points over 2cm), with spacing
        # below the tube thickness; resampling along the curve's own arc length keeps
        # its shape between the two endpoints
        verts = resample_polyline(verts, min_step=4.0 * thickness)

        edges = np.c_[np.arange(len(verts) - 1), np.arange(1, len(verts))].astype(
            np.int32
        )
        mesh = IPCMesh()
        mesh.mesh = linemesh(verts, edges)
        label_surface(mesh.mesh)
        setattr(mesh, "_tube_radius", thickness)

        mesh_prim = UsdGeom.Mesh.Define(prim.GetStage(), ipc_prim_path(prim))

        UsdGeom.Xformable(mesh_prim.GetPrim()).SetResetXformStack(True)

        self.__hand_over(prim, mesh_prim.GetPrim())

        return IPCObject(
            surrogate_mesh=mesh, constit=constitution, usd_mesh=USDMesh(prim=mesh_prim)
        )

    def __get_prim_constitution(self, prim: Usd.Prim) -> Constitution:
        """Build the Constitution matching a prim's authored `ipc:*` attributes."""

        _constitution_types = {
            "NeoHookean": (
                NeoHookeanConstitution,
                NeoHookeanConstitution.NeoHookeanProperties,
                "ipc:neo_hookean",
            ),
            "RigidBody": (
                RigidBodyConstitution,
                RigidBodyConstitution.RigidBodyProperties,
                "ipc:rigid_body",
            ),
            "Fabric": (
                FabricConstitution,
                FabricConstitution.FabricProperties,
                "ipc:fabric",
            ),
            "Cable": (
                CableConstitution,
                CableConstitution.CableProperties,
                "ipc:cable",
            ),
        }

        model = prim.GetAttribute("ipc:constitutive_model").Get()
        if model not in _constitution_types:
            err_str = (
                f"{self.__log_str_id}Prim {prim.GetPath()} has unknown"
                f"'ipc:constitutive_model': {model!r}"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)

        constitution_cls, properties_cls, namespace = _constitution_types[model]

        values = {}
        for prop in prim.GetAuthoredPropertiesInNamespace("ipc"):
            name = prop.GetName()
            if name == "ipc:mass_density":
                values["mass_density"] = prop.Get()
            elif name.startswith(f"{namespace}:"):
                values[prop.GetBaseName()] = prop.Get()

        return constitution_cls(properties_cls(**values))

    def __copy_applied_api(
        self,
        src_prim: Usd.Prim,
        dst_prim: Usd.Prim,
        schema_identifier,
        instance_name: str | None = None,
    ):
        """Copy the applied API from the source prim to the destination prim for the given schema
        identifier.

        If 'instance_name' is given, copies that single named instance of a multiple-apply
        API schema, substituting it into the schema's '__INSTANCE_NAME__' property-name
        template.
        """

        if not apply_api(src_prim, dst_prim, schema_identifier, instance_name):
            return

        prim_def = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(schema_identifier)
        if prim_def is None:
            err_str = (
                f"{self.__log_str_id}Unknown applied API schema: {schema_identifier}"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)

        for prop_name in prim_def.GetPropertyNames():
            if instance_name is not None:
                prop_name = prop_name.replace("__INSTANCE_NAME__", instance_name)
            self.__copy_property(src_prim, dst_prim, prop_name)

    def __copy_property(
        self, src_prim: Usd.Prim, dst_prim: Usd.Prim, prop_name: str
    ) -> None:
        """Copy a single authored property from 'src_prim' to 'dst_prim', remapping
        relationship targets that point at an IPC-ized source prim."""

        src_prop = src_prim.GetProperty(prop_name)
        if not src_prop.IsAuthored():
            return

        if isinstance(src_prop, Usd.Relationship):
            targets = src_prop.GetTargets()

            # Retarget constraints that point at the source prim to the destination prim.
            for idx, target in enumerate(targets):
                target_prim = src_prim.GetStage().GetPrimAtPath(target)
                if target_prim.IsValid() and target_prim.HasAPI(
                    schemaIdentifier="IPCObjectAPI"
                ):
                    targets[idx] = Sdf.Path(ipc_prim_path(target_prim))

            dst_rel = dst_prim.CreateRelationship(prop_name)
            dst_rel.SetTargets(targets)
            if len(dst_rel.GetTargets()) != len(targets):
                err_str = (
                    f"{self.__log_str_id}Failed to copy relationship '{prop_name}' "
                    f"from {src_prim.GetPath()} to {dst_prim.GetPath()}: authored"
                    f"{targets} but read back {dst_rel.GetTargets()}."
                )
                omni.log.error(err_str)
                raise RuntimeError(err_str)
        else:
            attr = src_prim.GetAttribute(prop_name)
            value = attr.Get()
            if not dst_prim.CreateAttribute(prop_name, attr.GetTypeName()).Set(value):
                err_str = (
                    f"{self.__log_str_id}Failed to copy attribute '{prop_name}' "
                    f"from {src_prim.GetPath()} to {dst_prim.GetPath()}."
                )
                omni.log.error(err_str)
                raise RuntimeError(err_str)
