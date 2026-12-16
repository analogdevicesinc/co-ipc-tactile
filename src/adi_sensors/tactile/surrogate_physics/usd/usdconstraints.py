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

# pylint: disable=no-member, wrong-import-order, ungrouped-imports

from __future__ import annotations

from typing import Callable
import re

from pxr import Sdf, Usd, UsdGeom
import numpy as np

from isaaclab.scene import InteractiveScene

# pylint:disable=import-error
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import IPCWorld, ConstraintType
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject

from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    NeoHookeanConstitution,
    RigidBodyConstitution,
    CableConstitution,
)

from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from uipc.geometry import extract_surface
from adi_sensors.utils import omni

from isaaclab.assets.articulation import Articulation


def register_prim_ipc_static(
    ipc_world: IPCWorld, ipc_object: IPCObject, usd_prim: Usd.Prim, instance_name: str
) -> Callable:
    """Pin a rigid body at its initial pose, or have it track a target USD prim."""

    target_paths = usd_prim.GetRelationship(
        f"ipc:constraint:{instance_name}:targets"
    ).GetTargets()

    if not target_paths:
        return ipc_world.register_constraint(
            ConstraintType.PRIM_IPC_STATIC, ipc_object=ipc_object
        )

    if len(target_paths) > 1:
        err_str = (
            "[usdconstraints.register_prim_ipc_static] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}'"
            f"has multiple targets for 'PRIM_IPC_STATIC', which is not supported."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    target_prim = usd_prim.GetStage().GetPrimAtPath(target_paths[0])
    if not target_prim.IsValid():
        err_str = (
            "[usdconstraints.register_prim_ipc_static] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}'"
            f"has an invalid target: {target_paths[0]}"
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    return ipc_world.register_constraint(
        ConstraintType.PRIM_IPC_STATIC, ipc_object=ipc_object, usd_prim=target_prim
    )


def register_prim_ipc_dynamic(
    ipc_world: IPCWorld, ipc_object: IPCObject, usd_prim: Usd.Prim, instance_name: str
) -> Callable:
    """Bind a soft body's vertices (sampled evenly) to one or more USD prim targets."""

    if not isinstance(
        ipc_object.material_constitution, (NeoHookeanConstitution, CableConstitution)
    ):
        err_str = (
            "[usdconstraints.register_prim_ipc_dynamic] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has type"
            f"'{ConstraintType.PRIM_IPC_DYNAMIC}', which requires a NeoHookean "
            f"or Cable constitution, got {type(ipc_object.material_constitution).__name__}."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    targets_rel_name = f"ipc:constraint:{instance_name}:targets"
    target_paths = usd_prim.GetRelationship(targets_rel_name).GetTargets()
    if not target_paths:
        err_str = (
            "[usdconstraints.register_prim_ipc_dynamic] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has type"
            f"'{ConstraintType.PRIM_IPC_DYNAMIC}' but no authored '{targets_rel_name}'."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    targets = []
    for path in target_paths:
        target_prim = usd_prim.GetStage().GetPrimAtPath(path)
        if not target_prim.IsValid():
            err_str = (
                "[usdconstraints.register_prim_ipc_dynamic] "
                f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
                f"has a dangling target: {path}"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)
        targets.append(target_prim)

    vert_positions = np.array(
        ipc_object.surrogate_mesh.mesh.positions().view()  # type: ignore
    ).reshape(-1, 3)

    if len(targets) > len(vert_positions):
        err_str = (
            "[usdconstraints.register_prim_ipc_dynamic] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
            f"has {len(targets)} targets but only {len(vert_positions)} mesh vertices "
            "to bind them to."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    vertex_indices = np.linspace(
        0, len(vert_positions) - 1, num=len(targets), dtype=int
    ).tolist()
    targets = match_targets_to_vertices(vert_positions[vertex_indices], targets)

    return ipc_world.register_constraint(  # type: ignore
        ConstraintType.PRIM_IPC_DYNAMIC,
        ipc_object=ipc_object,
        vertex_indices=vertex_indices,
        usd_prims=targets,
    )


def register_ipc_fixedjoint(
    ipc_world: IPCWorld,
    ipc_object: IPCObject,
    usd_prim: Usd.Prim,
    instance_name: str,
    registered_fixed_joints: set[frozenset],
) -> Callable | None:
    """Weld two affine (rigid) bodies together, deduplicating mutually-authored pairs."""

    target_paths = usd_prim.GetRelationship(
        f"ipc:constraint:{instance_name}:targets"
    ).GetTargets()

    if not len(target_paths) == 1:
        err_str = (
            "[usdconstraints.register_ipc_fixedjoint] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
            f"has {len(target_paths)} targets for 'IPC_FIXEDJOINT', "
            "but exactly one is required."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)
    target_prim = usd_prim.GetStage().GetPrimAtPath(target_paths[0])
    if not target_prim.IsValid():
        err_str = (
            "[usdconstraints.register_ipc_fixedjoint] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has a "
            f"dangling target: {target_paths[0]}"
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    target_prim_ipc_object = next(
        (obj for obj in ipc_world.objs if obj.usd_mesh.prim.GetPrim() == target_prim),
        None,
    )
    if target_prim_ipc_object is None:
        err_str = (
            "[usdconstraints.register_ipc_fixedjoint] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
            f"targets {target_prim.GetPath()} which is not part of the IPC world."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    # skip if this pair was already welded (mutually authored constraints)
    pair_key = frozenset((id(ipc_object), id(target_prim_ipc_object)))
    if pair_key in registered_fixed_joints:
        return None
    registered_fixed_joints.add(pair_key)

    return ipc_world.register_constraint(  # type: ignore
        ConstraintType.IPC_FIXEDJOINT,
        ipc_object_a=ipc_object,
        ipc_object_b=target_prim_ipc_object,
    )


def register_ipc_ipc(
    ipc_world: IPCWorld,
    ipc_object: IPCObject,
    usd_prim: Usd.Prim,
    instance_name: str,
    ipc_objects: list[IPCObject],
) -> Callable | None:
    """Stitch a soft body to another IPC object at one or more marker locations."""

    markers, target_prim_ipc_object = resolve_ipc_ipc_targets(
        usd_prim, instance_name, ipc_objects
    )

    pos_a = world_vertex_positions(ipc_object)
    tris_a = surface_triangles_with_mesh_indices(ipc_object)

    vertex_pairs: list = []
    b_local_points: list = []
    kappa = None
    for marker in markers:
        pairs, points, kappa = stitch_marker_vertex_pairs(
            marker,
            usd_prim,
            instance_name,
            pos_a,
            tris_a,
            target_prim_ipc_object,
            isinstance(
                target_prim_ipc_object.material_constitution, RigidBodyConstitution
            ),
            kappa,
        )
        vertex_pairs.extend(pairs)
        b_local_points.extend(points)

    return ipc_world.register_constraint(  # type: ignore
        ConstraintType.IPC_IPC,
        ipc_object_a=ipc_object,
        ipc_object_b=target_prim_ipc_object,
        vertex_pairs=vertex_pairs,
        kappa=kappa,
        b_local_points=(np.array(b_local_points) if b_local_points else None),
    )


# pylint: disable-next=too-many-locals
def register_prim_ipc_articulation(
    ipc_world: IPCWorld,
    ipc_object: IPCObject,
    usd_prim: Usd.Prim,
    instance_name: str,
    scene: InteractiveScene,
) -> Callable | None:
    """Drive an IPC object from an articulation link.

    The link is authored as a plain path string (USD drops relationship
    targets that point outside the referenced subtree). See
    ``resolve_articulation_link_path`` for the accepted forms. For a multi-env
    articulation, only this object's env is read, through ``EnvArticulationView``.
    """

    target_path_str, env_id = resolve_articulation_link_path(
        usd_prim, instance_name, scene
    )

    target_prim = usd_prim.GetStage().GetPrimAtPath(target_path_str)
    if not target_prim.IsValid():
        err_str = (
            "[usdconstraints.register_prim_ipc_articulation] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has "
            f"a dangling articulationLinkPath: {target_path_str!r}"
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    env_ns = scene.env_regex_ns.replace("[^/]+", env_id)
    for articulation in scene.articulations.values():
        template = articulation.cfg.prim_path
        is_multi_env = scene.env_regex_ns in template or ".*" in template
        env_n_prefix = (
            template.replace(scene.env_regex_ns, env_ns).replace(".*", env_id) + "/"
        )
        if not target_path_str.startswith(env_n_prefix):
            continue

        link_name = (
            target_prim.GetName()
        )  # links may be nested (e.g. '<robot>/gripper/<link>')
        if link_name not in articulation.body_names:
            err_str = (
                "[usdconstraints.register_prim_ipc_articulation] "
                f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
                "resolved link "
                f"'{link_name}' from target {target_path_str!r}, but it isn't in articulation "
                f"'{template}''s body_names: {articulation.body_names}"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)

        target_articulation = (
            EnvArticulationView(articulation, int(env_id))
            if is_multi_env
            else articulation
        )

        return ipc_world.register_constraint(  # type: ignore
            ConstraintType.ARTICULATION_IPC,
            ipc_object=ipc_object,
            target_articulation=target_articulation,
            target_link_name=link_name,
            offset=np.array(
                usd_prim.GetAttribute(f"ipc:constraint:{instance_name}:offset").Get()
                or (0.0, 0.0, 0.0),
                dtype=np.float64,
            ),
        )

    err_str = (
        "[usdconstraints.register_prim_ipc_articulation] "
        f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
        f"target {target_path_str!r} doesn't match any known articulation's"
        f" prim path."
    )
    omni.log.error(err_str)
    raise ValueError(err_str)


def resolve_articulation_link_path(
    usd_prim: Usd.Prim, instance_name: str, scene: InteractiveScene
) -> tuple[str, str]:
    """Resolve the authored 'articulationLinkPath' template into a concrete target path.

    The env index is recovered from `usd_prim`'s own path under `scene.env_regex_ns`
    (per-env clones all carry the same literal template string); the prim's env
    (e.g. `/World/envs/env_1`) then replaces any '{ENV_REGEX_NS}' in the template,
    and its index any raw '.*'.

    Returns the resolved target path string and the env index string it was resolved with.
    """
    link_path_template = usd_prim.GetAttribute(
        f"ipc:constraint:{instance_name}:articulationLinkPath"
    ).Get()

    if not link_path_template:
        err_str = (
            "[usdconstraints.resolve_articulation_link_path] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has "
            "no 'articulationLinkPath' for "
            f"'{ConstraintType.ARTICULATION_IPC}'."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    # Isaac Lab's env namespace is `/World/envs/env_[^/]+`: its wildcard is the env index
    env_pattern = re.escape(scene.env_regex_ns).replace(re.escape("[^/]+"), r"(\d+)")
    env_match = re.search(env_pattern, str(usd_prim.GetPath()))
    if env_match is None:
        err_str = (
            "[usdconstraints.resolve_articulation_link_path] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
            "isn't under the expected "
            f"env namespace '{scene.env_regex_ns}', so its own env index can't be determined."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)
    env_id = env_match.group(1)

    if not link_path_template.startswith(("/", "{ENV_REGEX_NS}")):
        link_path_template = str(
            Sdf.Path(link_path_template).MakeAbsolutePath(usd_prim.GetPath())
        )

    # '{ENV_REGEX_NS}' becomes the prim's own env (e.g. /World/envs/env_1)
    target_path_str = link_path_template.replace(
        "{ENV_REGEX_NS}", env_match.group(0)
    ).replace(".*", env_id)
    return target_path_str, env_id


def resolve_ipc_ipc_targets(
    usd_prim: Usd.Prim, instance_name: str, ipc_objects: list[IPCObject]
) -> tuple[list[Usd.Prim], IPCObject]:
    """Resolve an 'IPC_IPC' constraint's targets into stitch markers and the other IPC object."""

    targets_rel_name = f"ipc:constraint:{instance_name}:targets"
    target_paths = usd_prim.GetRelationship(targets_rel_name).GetTargets()
    if not target_paths:
        err_str = (
            "[usdconstraints.resolve_ipc_ipc_targets] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
            f"has type '{ConstraintType.IPC_IPC}' but no authored '{targets_rel_name}'."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    resolved = []
    for path in target_paths:
        target_prim = usd_prim.GetStage().GetPrimAtPath(path)
        if not target_prim.IsValid():
            err_str = (
                "[usdconstraints.resolve_ipc_ipc_targets] "
                f"Prim {usd_prim.GetPath()} constraint '{instance_name}' "
                f"has a dangling target: {path}"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)
        resolved.append(target_prim)

    # split into "the other IPC object" (already built) vs. "stitch markers"
    objects_by_prim = {obj.usd_mesh.prim.GetPrim(): obj for obj in ipc_objects}
    b_candidates = [t for t in resolved if t in objects_by_prim]
    markers = [t for t in resolved if t not in objects_by_prim]

    if len(b_candidates) != 1:
        err_str = (
            "[usdconstraints.resolve_ipc_ipc_targets] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has type "
            f"'{ConstraintType.IPC_IPC}', which requires exactly one target that is another"
            f"IPC object, found {len(b_candidates)}."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)
    if not markers:
        err_str = (
            "[usdconstraints.resolve_ipc_ipc_targets] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has type "
            f"'{ConstraintType.IPC_IPC}' but no stitch-marker targets."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    target_prim = b_candidates[0]
    if target_prim == usd_prim:
        err_str = (
            "[usdconstraints.resolve_ipc_ipc_targets] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' cannot "
            f"target itself for '{ConstraintType.IPC_IPC}'."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    return markers, objects_by_prim[target_prim]


# pylint: disable=too-many-arguments,too-many-locals,too-many-positional-arguments
# One function keeps the per-marker logic together
def stitch_marker_vertex_pairs(
    marker: Usd.Prim,
    usd_prim: Usd.Prim,
    instance_name: str,
    pos_a: np.ndarray,
    tris_a: np.ndarray,
    target_prim_ipc_object: IPCObject,
    b_is_rigid: bool,
    kappa: float | None,
) -> tuple[list, list, float | None]:
    """Compute one stitch marker's vertex pairs, rigid local points, and running kappa.

    `kappa` carries over across markers, accumulating over the caller's whole loop.
    """

    if not marker.HasAPI(schemaIdentifier="IPCVertexStitchAPI"):
        err_str = (
            "[usdconstraints.stitch_marker_vertex_pairs] "
            f"Prim {usd_prim.GetPath()} constraint '{instance_name}' has "
            f"stitch-marker target {marker.GetPath()} "
            "which is missing 'IPCVertexStitchAPI'."
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    marker_kappa = marker.GetAttribute("ipc:stitch:kappa").Get()
    if marker_kappa and marker_kappa > 0.0:
        kappa = marker_kappa

    marker_pos = np.array(
        UsdGeom.Xformable(marker)
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        .ExtractTranslation()
    )

    indices_a = boundary_stitch_indices(pos_a, tris_a, marker_pos)

    b_local_points: list = []

    if b_is_rigid and kappa is None:
        ring_pos = pos_a[indices_a]
        target_world = marker_pos + (ring_pos - ring_pos.mean(axis=0))
        vertex_pairs = [[idx_a, 0] for idx_a in indices_a]
        b_local_points = list(
            rigid_world_to_local(target_prim_ipc_object, target_world)
        )
    else:
        pos_b = world_vertex_positions(target_prim_ipc_object)
        tris_b = surface_triangles_with_mesh_indices(target_prim_ipc_object)
        indices_b = np.array(boundary_stitch_indices(pos_b, tris_b, marker_pos))
        nearest_b = cdist(pos_a[indices_a], pos_b[indices_b]).argmin(axis=1)
        vertex_pairs = [
            [idx_a, int(idx_b)] for idx_a, idx_b in zip(indices_a, indices_b[nearest_b])
        ]

    return vertex_pairs, b_local_points, kappa


# pylint: enable=too-many-arguments,too-many-locals,too-many-positional-arguments


def world_vertex_positions(ipc_object: IPCObject) -> np.ndarray:
    """Vertex positions in world space.

    Soft bodies (NeoHookean/Cable) bake world positions directly into `positions()`,
    but rigid bodies keep `positions()` in the rest/local frame and store their world
    placement separately in `transforms()`, so that has to be applied here explicitly.
    """

    mesh = ipc_object.surrogate_mesh.mesh  # type: ignore
    positions = np.array(mesh.positions().view()).reshape(-1, 3)  # type: ignore

    if isinstance(ipc_object.material_constitution, RigidBodyConstitution):
        tf = np.array(mesh.transforms().view())[0]  # type: ignore
        positions = positions @ tf[:3, :3].T + tf[:3, 3]

    return positions


def rigid_world_to_local(ipc_object: IPCObject, world_points: np.ndarray) -> np.ndarray:
    """Convert world-space point(s) into `ipc_object`'s rigid rest-frame (local) coordinates.

    Inverse of the `local @ tf[:3,:3].T + tf[:3,3]` map used in `world_vertex_positions`
    and by the physics layer's live anchor tracking; `tf[:3,:3]` is orthonormal so its
    transpose is its inverse. Only meaningful for `RigidBodyConstitution` objects.
    """

    tf = np.array(ipc_object.surrogate_mesh.mesh.transforms().view())[0]  # type: ignore
    rot, trans = tf[:3, :3], tf[:3, 3]
    return (world_points - trans) @ rot


def surface_triangles_with_mesh_indices(ipc_object: IPCObject) -> np.ndarray:
    """Boundary-surface triangles of `ipc_object`'s surrogate mesh, expressed in that
    mesh's own vertex indices (i.e. consistent with `world_vertex_positions`/`vertex_pairs`).

    For volumetric (tetrahedral) meshes, `extract_surface` returns a separate mesh that
    drops interior vertices but keeps the rest at the same position, so those are mapped
    back to the parent mesh's vertex indices by a nearest-vertex lookup.
    """

    mesh = ipc_object.surrogate_mesh.mesh  # type: ignore

    if mesh.dim() == 3:  # type: ignore
        surf = extract_surface(mesh)  # type: ignore
        surf_pos = np.array(surf.positions().view()).reshape(-1, 3)
        mesh_pos = np.array(mesh.positions().view()).reshape(-1, 3)  # type: ignore

        _, surf_to_mesh = cKDTree(mesh_pos).query(surf_pos)

        surf_tris = np.array(surf.triangles().topo().view()).reshape(-1, 3)
        return surf_to_mesh[surf_tris]

    # real 2D triangle surface: the mesh itself IS the surface
    return np.array(mesh.triangles().topo().view()).reshape(-1, 3)  # type: ignore


def boundary_stitch_indices(
    positions: np.ndarray, triangles: np.ndarray, marker_pos: np.ndarray
) -> list:
    """Vertex indices to stitch near `marker_pos`: the nearest vertex plus its immediate
    topological 1-ring, following the mesh's own connectivity.
    """

    nearest = int(np.argmin(np.linalg.norm(positions - marker_pos, axis=1)))
    ring = triangles[(triangles == nearest).any(axis=1)]
    return np.union1d(ring, nearest).tolist()


def match_targets_to_vertices(
    vertex_positions: np.ndarray, targets: list[Usd.Prim]
) -> list[Usd.Prim]:
    """Reorder targets so ``targets[i]`` is matched to ``vertex_positions[i]``, the
    one-to-one assignment with the smallest total world-space distance.
    """

    target_positions = np.array(
        [
            np.array(
                UsdGeom.Xformable(t)
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .ExtractTranslation()
            )
            for t in targets
        ]
    )

    dists = cdist(vertex_positions, target_positions)
    _, target_idx = linear_sum_assignment(dists)  # globally closest one-to-one match
    return [targets[t] for t in target_idx]


class _EnvDataView:
    """Proxy over an `Articulation`'s `.data`, slicing all per-body tensors to a single env."""

    def __init__(self, data, env_index: int):
        self._data = data
        self._env_index = env_index

    @property
    def body_pos_w(self):
        """Return the world-space positions of the bodies for this environment."""
        return self._data.body_pos_w[self._env_index : self._env_index + 1]

    @property
    def body_quat_w(self):
        """Return the world-space orientations (quaternions) of the bodies for this environment."""
        return self._data.body_quat_w[self._env_index : self._env_index + 1]

    def __getattr__(self, name):
        # only body_pos_w/body_quat_w above are sliced to this env; add a property
        # here before reading any other per-env batched tensor off this view
        return getattr(self._data, name)


class EnvArticulationView:
    """Narrows a batched multi-env `Articulation` down to a single env's slice.

    `IPCWorld`'s articulation-driven constraint only ever reads one env's worth of pose
    data off `target_articulation`, so a per-env-cloned IPC object needs this to pick out
    just the env it belongs to.
    """

    def __init__(self, articulation: Articulation, env_index: int):
        self._articulation = articulation
        self.data = _EnvDataView(articulation.data, env_index)

    def find_bodies(self, *args, **kwargs):
        """Proxy to find bodies within the underlying articulation."""
        return self._articulation.find_bodies(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._articulation, name)
