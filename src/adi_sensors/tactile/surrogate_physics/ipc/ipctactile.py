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

from dataclasses import dataclass
from typing import Optional
import numpy as np  # type: ignore
from scipy.spatial.transform import Rotation  # type: ignore
from uipc import view, builtin  # type: ignore

# import warnings are temporarily disabled (i.e., runs on remote machine)
from uipc.core import ContactSystemFeature  # type: ignore
from uipc.geometry import Geometry  # type: ignore

from adi_sensors.tactile.surrogate_physics.interfaces import SurrogateTactile
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import IPCWorld
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    RigidBodyConstitution,
)
from adi_sensors.utils import log_str_id, omni


def force_parser(
    contact_result: "IPCTactile.ContactResult",
    position_axes: tuple = (0, 2),
    grid_size: tuple = (32, 32),
    mesh_width: float = 0.025,
    mesh_height: float = 0.05,
    obj_center: tuple = (0.0, 0.0),
    patch: Optional[int] = None,
) -> np.ndarray:
    """Utility function that parse a ``ContactResult`` into a 2D normal-force grid.
    Bins force magnitudes onto a taxel grid using one of two projection modes,
    selected by the length of ``position_axes``:

        - **flatten** (two axes, e.g. ``(0, 2)``): project contacts onto the plane
          spanned by ``(col_axis, row_axis)``, drop the third axis. For single
          planar sensing face. This matches the binning logic in
          ``TactileViz._populate_grid()``.
        - **unwrap** (one axis, e.g. ``(2,)``): treat the given axis as the
          longitudinal (row) direction and unroll the perimeter around it into
          the column direction via the polar angle in the cross-section plane.
          This maps the multiple side faces of a sensor onto a single continuous
          strip instead of collapsing them onto one plane.

    When the ``ContactResult`` has ``patch_ids`` (i.e. the sensor mesh was
    tagged with ``Physical Surface("tactile*")`` groups), only tactile contacts
    are reported: ``patch=None`` keeps all tactile patches (``patch_id > 0``),
    while an integer ``patch`` restricts to that single patch. Untagged sensors
    (``patch_ids is None``) report every contact.

    Parameters
    ----------
    contact_result : IPCTactile.ContactResult
        Result from ``IPCTactile.extract_contact_forces()`` call.
    position_axes : tuple, optional
        Either ``(col_axis, row_axis)`` for flatten mode (default is ``(0, 2)``,
        x/z), or ``(long_axis,)`` for unwrap mode where ``long_axis`` is the
        unwrapping (longitudinal) direction.
    grid_size : tuple, optional
        Size of the output grid (default is ``(32, 32)``).
    mesh_width : float, optional
        Width of the tactile mesh in meters (default is ``0.025``). Ignored in
        unwrap mode, where the column axis spans the full ``2*pi`` perimeter.
    mesh_height : float, optional
        Height of the tactile mesh in meters (default is ``0.05``).
    obj_center : tuple, optional
        2D center offset. In flatten mode it offsets ``(col_axis, row_axis)``;
        in unwrap mode it is the center of the cross-section plane (the two
        non-longitudinal axes) about which the angle is measured (default is
        ``(0.0, 0.0)``).
    patch : int, optional
        Tactile patch id to report. ``None`` (default) reports all tactile
        patches; an integer reports only that patch. Only used when the
        ``ContactResult`` carries ``patch_ids``.

    Returns
    -------
    np.ndarray
        ``(rows, cols)`` ``uint16`` array of normal force magnitudes scaled
        to ``[0, 4095]``. All zeros when not in contact.
    """

    shape = grid_size
    if not contact_result.in_contact:
        return np.zeros(shape, dtype=np.uint16)

    positions = contact_result.positions
    magnitudes = contact_result.magnitudes

    # select tactile contacts only when the sensor mesh was tagged
    if contact_result.patch_ids is not None:
        if patch is None:
            select = contact_result.patch_ids > 0
        else:
            select = contact_result.patch_ids == patch
        if not np.any(select):
            return np.zeros(shape, dtype=np.uint16)
        positions = positions[select]
        magnitudes = magnitudes[select]

    if len(position_axes) == 1:
        col_idx, row_idx = _unwrap_indices(
            positions, position_axes[0], shape, mesh_height, obj_center
        )
    else:
        col_idx, row_idx = _flatten_indices(
            positions, position_axes, shape, mesh_width, mesh_height, obj_center
        )

    grid = np.zeros(shape, dtype=np.float32)
    np.add.at(grid, (row_idx, col_idx), magnitudes)

    # flip grid to (convention)
    grid = np.flip(grid)
    # normalize to 12-bit range (0-4095) (convention)
    max_val = grid.max()
    if max_val > 0:
        grid *= 4095.0 / max_val
    return grid.astype(np.uint16)


def _flatten_indices(
    positions: np.ndarray,
    position_axes: tuple,
    shape: tuple,
    mesh_width: float,
    mesh_height: float,
    obj_center: tuple,
) -> tuple[np.ndarray, np.ndarray]:
    """Project contacts onto the plane ``(col_axis, row_axis)`` and bin to grid
    indices. Returns ``(col_idx, row_idx)``.
    """

    col_axis, row_axis = position_axes
    local_pos = positions[:, [col_axis, row_axis]] - np.array(obj_center)
    col_idx = np.clip(
        ((local_pos[:, 0] + mesh_width / 2) / mesh_width * shape[1]).astype(int),
        0,
        shape[1] - 1,
    )
    row_idx = np.clip(
        ((local_pos[:, 1] + mesh_height / 2) / mesh_height * shape[0]).astype(int),
        0,
        shape[0] - 1,
    )
    return col_idx, row_idx


def _unwrap_indices(
    positions: np.ndarray,
    long_axis: int,
    shape: tuple,
    mesh_height: float,
    obj_center: tuple,
) -> tuple[np.ndarray, np.ndarray]:
    """Unroll the perimeter around ``long_axis`` into a single strip. The column
    is the polar angle in the cross-section plane; the row is the longitudinal
    position. Returns ``(col_idx, row_idx)``.
    """

    cross_axes = [a for a in (0, 1, 2) if a != long_axis]
    dx = positions[:, cross_axes[0]] - obj_center[0]
    dy = positions[:, cross_axes[1]] - obj_center[1]

    # angle in [0, 1) around the longitudinal axis maps to the column dimension
    theta = (np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi)
    col_idx = np.clip((theta * shape[1]).astype(int), 0, shape[1] - 1)

    long_pos = positions[:, long_axis]
    row_idx = np.clip(
        ((long_pos + mesh_height / 2) / mesh_height * shape[0]).astype(int),
        0,
        shape[0] - 1,
    )
    return col_idx, row_idx


class IPCTactile(SurrogateTactile):  # pylint: disable=too-few-public-methods
    """IPC-based tactile sensor simulation class.

    Parameters
    ----------
    world : IPCWorld
        The IPC world containing all objects.
    obj : IPCObject
       The tactile sensor object.
    """

    @dataclass
    class ContactResult:  # pylint: disable=too-few-public-methods
        """Result of contact force extraction.

        Parameters
        ----------
        in_contact : bool
            Whether any contact was detected.
        magnitudes : np.ndarray, optional
            Force magnitudes at each contact point expressed in N.
        forces : np.ndarray, optional
            Force vectors (Nx3) at each contact point expressed in N.
        positions : np.ndarray, optional
            Positions on the object mesh (Nx3) of contact points.
        contact_types : np.ndarray, optional
            Types of contact at each contact point.
        patch_ids : np.ndarray, optional
            Tactile patch id at each contact point (``None`` when the sensor
            mesh carries no ``patch_id`` attribute, i.e. the whole surface is
            tactile).
        """

        in_contact: bool
        magnitudes: Optional[np.ndarray] = None
        forces: Optional[np.ndarray] = None
        positions: Optional[np.ndarray] = None
        contact_types: Optional[np.ndarray] = None
        patch_ids: Optional[np.ndarray] = None

    def __init__(self, world: IPCWorld, obj: IPCObject):
        """Initialize the IPC tactile sensor given a world and
        the ``IPCObject`` representing the tactile sensor.
        """

        self.__log_str_id = log_str_id(IPCTactile)

        self.world = world
        self.obj = obj

    def __get_all_vert(self) -> tuple[np.ndarray, list, list]:
        """Collect all vertex positions in world frame, using ``global_vertex_offset``.
        Results cached per-frame (keyed by world time) so multiple tactile objects
        sharing the same world avoid redundant geometry lookups.

        Returns
        -------
        tuple
            ``(global_pos, pos_list, offset_list)`` arrays.
        """

        # pylint: disable=protected-access
        # disable protected access warning for caching
        cache_key = self.world._time
        if (
            hasattr(self.world, "_vert_cache_key")
            and self.world._vert_cache_key == cache_key
        ):
            return self.world._vert_cache_data  # reuse from earlier sensor this frame
        # pylint: enable=protected-access

        pos_list = []
        offset_list = []
        max_idx = 0
        for obj in self.world.objs:
            geom = obj.surrogate_mesh.get_geometry()
            positions = np.array(geom.positions().view()).reshape(-1, 3)
            if isinstance(obj.material_constitution, RigidBodyConstitution):
                trans = view(geom.transforms())
                rot = trans[0][:3, :3]
                positions = (positions @ rot.T) + trans[0][:3, 3]
            pos_list.append(positions)

            # get global vertex offset from libuipc (if available), otherwise use sequential
            gvo = geom.meta().find(builtin.global_vertex_offset)
            if gvo is not None:
                offset = int(view(gvo)[0])
            else:
                offset = max_idx
            offset_list.append(offset)
            max_idx = max(max_idx, offset + len(positions))

        # build global position array using offsets
        global_pos = np.zeros((max_idx, 3))
        for positions, offset in zip(pos_list, offset_list):
            global_pos[offset : offset + len(positions)] = positions

        result = (global_pos, pos_list, offset_list)
        self.world._vert_cache_key = cache_key  # pylint: disable=protected-access
        self.world._vert_cache_data = result  # pylint: disable=protected-access
        return result

    def __get_obj_vert(self, offset_list: list, pos_list: list) -> tuple[int, int]:
        """Get the global vertex range for ``self.obj``.

        Returns
        -------
        tuple
            ``(obj_start, obj_end)``.
        """

        obj_idx = self.world.objs.index(self.obj)
        obj_start = offset_list[obj_idx]
        obj_end = obj_start + len(pos_list[obj_idx])

        return obj_start, obj_end

    def __process_contact(  # pylint: disable=too-many-locals, too-many-branches
        self,
        cont_sys: ContactSystemFeature,
        prim_type: str,
        obj_start: int,
        obj_end: int,
        exclude_self_contact: bool = False,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Process a single contact primitive type.

        Parameters
        ----------
        cont_sys : ContactSystemFeature
            Contact system feature.
        prim_type : str
            Contact primitive type string (e.g., ``"PT+N"``, ``"EE+F"``).
        obj_start : int
            Start index of this object's vertices in global array.
        obj_end : int
            End index of this object's vertices in global array.
        exclude_self_contact : bool, optional
            If ``True``, filter out contacts where all vertices
                belong to this object (self-contact) (default is ``False``).

        Returns
        -------
        tuple[Optional[np.ndarray], Optional[np.ndarray]]
            ``(vert_idx_filtered, grads_filtered)`` or ``(None, None)`` if empty.
        """

        # disabled too many locals pylint warning due to self contact filtering logic
        # pylint: disable=protected-access
        cache = self.world.__dict__.setdefault("_grad_cache", {})  # shared by the
        if cache.get("time") != self.world._time:  # sensors: one GPU read per type
            cache.clear()
            cache["time"] = self.world._time
        # pylint: enable=protected-access
        if prim_type not in cache:
            vert_grad = Geometry()
            cont_sys.contact_gradient(prim_type, vert_grad)
            inst = vert_grad.instances()
            cache[prim_type] = (
                (
                    np.array(view(inst.find("i")), dtype=np.int32).flatten(),
                    np.array(view(inst.find("grad")), dtype=np.float32).reshape(-1, 3),
                )
                if inst.size()
                else None
            )
        if cache[prim_type] is None:
            return None, None
        vert_idx, gradients = cache[prim_type]

        # filter to vertices belonging to this object
        filter_idx = (vert_idx >= obj_start) & (vert_idx < obj_end)

        if not filter_idx.any():  # nothing on this object: no topology read needed
            return None, None

        # if excluding self-contacts, need topo from contact_energy
        if exclude_self_contact:
            if (prim_type, "topo") not in cache:  # shared by the sensors, as the grad
                energy_geo = Geometry()
                cont_sys.contact_energy(prim_type, energy_geo)
                energy_instances = energy_geo.instances()
                topo_attr = (
                    energy_instances.find("topo") if energy_instances.size() else None
                )
                # topo shape depends on contact type: (***)
                # PT: (N, 4) - [P, T0, T1, T2]
                # EE: (N, 4) - [E0_v0, E0_v1, E1_v0, E1_v1]
                # PE: (N, 3) - [P, E_v0, E_v1]
                # PP: (N, 2) - [P0, P1]
                cache[(prim_type, "topo")] = (
                    None
                    if topo_attr is None
                    else np.array(view(topo_attr), dtype=np.int32).reshape(
                        energy_instances.size(), -1
                    )
                )
            topo = cache[(prim_type, "topo")]

            if topo is not None:
                # for each contact primitive, check if ALL vertices are within obj range
                # if so, it's a self-contact and should be excluded
                all_in_obj = np.all((topo >= obj_start) & (topo < obj_end), axis=1)
                # contacts involving external objects have at least one vertex outside
                external_contact_mask = ~all_in_obj

                # collect verts from ext (non-self) contacts
                # (vertex-set avoids ratio-based expansion)
                external_verts = np.unique(topo[external_contact_mask])
                if external_verts.size:
                    filter_idx &= np.isin(vert_idx, external_verts)
                else:
                    # all contacts are self-contacts, exclude everything
                    filter_idx[:] = False

        vert_idx_filtered = vert_idx[filter_idx]
        grads_filtered = gradients[filter_idx]

        if len(vert_idx_filtered) == 0:
            return None, None
        return vert_idx_filtered, grads_filtered

    # pylint: disable-next=too-many-locals
    def extract_contact_forces(
        self,
        local_coords: bool = False,
        exclude_self_contact: bool = True,
        normal_only: bool = False,
    ) -> ContactResult:
        """Extract contact forces exerted on this ``IPCObject``.

        Parameters
        ----------
        local_coords : bool
            If ``True``, transform positions and forces to sensor-local coordinates.
        exclude_self_contact : bool
            If ``True`` (default), filter out self-contacts where all vertices
            in the contact primitive belong to this object.
        normal_only : bool
            If ``True``, skip friction (``+F``) primitives so the
            grid holds only normal force.

        Returns
        -------
        ContactResult
            Dataclass containing contact information.
        """

        cont_sys = self.world.world.features().find(ContactSystemFeature)

        if cont_sys is None:
            omni.log.warn(
                f"{self.__log_str_id}contact system not available. World may have "
                "failed sanity check"
            )
            return self.ContactResult(in_contact=False)

        # get all objs world positions (using global_vertex_offset)
        global_pos, pos_list, offset_list = self.__get_all_vert()

        # get self.obj vertices
        obj_start, obj_end = self.__get_obj_vert(offset_list, pos_list)

        all_vert_idx, all_grads, all_cont_types = [], [], []

        for prim_type in cont_sys.contact_primitive_types():
            if (
                "PH" in prim_type
            ):  # PH = Point-HalfPlane (vertex to ground/half-plane contact)
                continue

            if normal_only and "+F" in str(prim_type):
                continue

            # check each contact type
            vert_idx, grads = self.__process_contact(
                cont_sys, prim_type, obj_start, obj_end, exclude_self_contact
            )
            if vert_idx is not None:
                all_vert_idx.append(vert_idx)
                all_grads.append(grads)
                all_cont_types.append(np.full(len(vert_idx), str(prim_type)))

        if not all_grads:
            return self.ContactResult(in_contact=False)

        global_ids = np.concatenate(all_vert_idx)
        dt = self.world.config.dt
        forces = -np.vstack(all_grads) / (
            dt * dt
        )  # gradient of energy w.r.t. position (N) -->
        # force: divide by dt^2
        cont_types = np.concatenate(all_cont_types)  # contact types (***)

        # filter out indices beyond objs (e.g., const. vertices)
        valid_mask = global_ids < len(global_pos)
        global_ids = global_ids[valid_mask]
        forces = forces[valid_mask]
        cont_types = cont_types[valid_mask]
        if len(global_ids) == 0:
            return self.ContactResult(in_contact=False)

        positions = global_pos[global_ids]  # contact positions on obj mesh
        if len(positions) == 0:
            return self.ContactResult(in_contact=False)
        # transform positions to sensor local coords. if needed
        if local_coords:
            sensor_center = self.obj.surrogate_mesh.pos.mean(axis=0)
            q = self.obj.surrogate_mesh.quat
            if isinstance(q, np.ndarray):
                quat_np = q  # already (w, x, y, z)
            else:
                # Gf.Quatd / Gf.Quatf
                quat_np = np.array(
                    [
                        q.GetReal(),
                        q.GetImaginary()[0],
                        q.GetImaginary()[1],
                        q.GetImaginary()[2],
                    ]
                )
            rot = Rotation.from_quat(np.roll(quat_np, -1)).inv()  # (w,x,y,z) -->
            positions = rot.apply(positions - sensor_center)  # (x,y,z,w) for scipy
            forces = rot.apply(forces)  # same frame as the positions

        magnitudes = np.linalg.norm(forces, axis=1)  # force magnitudes

        # per-contact tactile patch id (None when the sensor mesh is untagged);
        # filtering by patch happens downstream in force_parser at report time
        patch_ids = self.__lookup_patch_ids(global_ids, obj_start)

        omni.log.info(
            f"{self.__log_str_id}obj_{self.obj.surrogate_mesh.mesh_id}: "
            f"{len(magnitudes)} contacts, "  # no. of contacts
            f"types={np.unique(cont_types)}, "  # contact types
            f"x=[{positions[:,0].min()}, {positions[:,0].max()}], "
            f"y=[{positions[:,1].min()}, {positions[:,1].max()}], "
            f"z=[{positions[:,2].min()}, {positions[:,2].max()}], "  # pos
            f"F=[{magnitudes.min()}, {magnitudes.max()}] N"  # force
        )

        return self.ContactResult(
            in_contact=True,
            magnitudes=magnitudes,
            forces=forces,
            positions=positions,
            contact_types=cont_types,
            patch_ids=patch_ids,
        )

    def __lookup_patch_ids(
        self, global_ids: np.ndarray, obj_start: int
    ) -> Optional[np.ndarray]:
        """Look up the per-contact tactile ``patch_id`` from the sensor mesh.

        Returns an ``int32`` array aligned with ``global_ids``, or ``None`` when
        the sensor mesh carries no ``patch_id`` attribute (whole surface tactile).
        """

        geom = self.obj.surrogate_mesh.get_geometry()
        pid_attr = geom.vertices().find("patch_id")
        if pid_attr is None:
            return None

        patch_all = np.asarray(view(pid_attr)).astype(np.int32).flatten()
        local_ids = global_ids - obj_start
        patch_ids = np.zeros(len(local_ids), dtype=np.int32)
        valid = (local_ids >= 0) & (local_ids < len(patch_all))
        patch_ids[valid] = patch_all[local_ids[valid]]
        return patch_ids
