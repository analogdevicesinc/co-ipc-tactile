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

# pylint: disable=too-many-lines

import re
import struct
from typing import TYPE_CHECKING

# import warnings are temporarily disabled (i.e., runs on remote machine)
import numpy as np
import trimesh as tm  # type: ignore
from pxr import Gf, UsdGeom  # type: ignore

try:  # legacy support for pyuipc, which was renamed to uipc
    from pyuipc.core import Animation  # type: ignore
except ModuleNotFoundError:
    from uipc.core import Animation  # type: ignore
from uipc import view  # type: ignore
from uipc.geometry import tetmesh, trimesh, linemesh, label_surface  # type: ignore
from adi_sensors.tactile.surrogate_physics.interfaces import SurrogateMesh
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (  # type: ignore
    Constitution,
    RigidBodyConstitution,
    FabricConstitution,
    CableConstitution,
)
from adi_sensors.utils import log_str_id, omni, call_once, to_numpy, quat_to_wxyz

if TYPE_CHECKING:
    from uipc.geometry import Geometry, SimplicialComplex  # type: ignore
    from uipc.constitution import SoftPositionConstraint  # type: ignore

    try:
        from pyuipc.core import Scene, SceneObject  # type: ignore
    except ModuleNotFoundError:
        from uipc.core import Scene, SceneObject  # type: ignore
    from isaaclab.assets import Articulation  # type: ignore


class IPCMesh(SurrogateMesh):  # pylint: disable=too-many-instance-attributes
    # disabled too many instance attributes warning, each serves a purpose
    """IPC implementation of ``SurrogateMesh``.
    Wraps a tetrahedral mesh (``SimplicialComplex``) for use in IPC simulation.
    Can be loaded from a Gmsh ``.msh`` file or initialized with an existing mesh.

    Parameters
    ----------
    file_path : str, optional
        Path to a Gmsh ``.msh`` file to load.
        Supported formats are ASCII and binary MSH 2.2 (default is
        ``None``, see NOTE).
    ipc_mesh : SimplicialComplex, optional
        Existing IPC mesh object (default is ``None``, see NOTE).
    pos : np.ndarray, optional:
        Initial position (default is origin).
    quat : np.ndarray, optional
        Initial orientation as quaternion (default is identity).
    constit : Constitution, optional
        Material constitution type.
        Determines mesh type and transform behavior:

            - ``NeoHookean`` (default): ``tetmesh``, transform vertices
            - ``RigidBody``: ``tetmesh``, no transform (view set later)
            - ``Fabric``: ``trimesh``, transform vertices
            - ``Cable``: ``linemesh`` (1D edges), transform vertices
    ipc_constraints : SoftPositionConstraint, optional
        IPC constraints for the mesh (required if ``ipc_mesh`` not provided).
    ipc_scene : Scene, optional
        IPC scene containing the mesh (required if ``ipc_mesh`` not provided).
    ipc_scene_object : SceneObject, optional
        IPC scene object for the mesh (required if ``ipc_mesh`` not provided).
    scale : float, optional
        Uniform scale applied to mesh vertices after centering at origin
        (before transform) (default is ``1.0``).

    NOTE
    ----
    This class supports two constructor signatures:

        - ``IPCMesh(file_path, ...)`` - Load from ``.msh`` file
        - ``IPCMesh(ipc_mesh=mesh, ...)``   - Use existing mesh

    Behavior:

    +-----------+----------+---------+----------------------------------------+
    | file_path | ipc_mesh | constit | Action                                 |
    +===========+==========+=========+========================================+
    | provided  | None     | provided| Load from .msh, apply transform        |
    +-----------+----------+---------+----------------------------------------+
    | None      | provided | provided| Use existing mesh, apply transform     |
    +-----------+----------+---------+----------------------------------------+
    | provided  | None     | None    | Load from .msh, no transform (warned)  |
    +-----------+----------+---------+----------------------------------------+
    | None      | provided | None    | Use existing mesh, no transform        |
    +-----------+----------+---------+----------------------------------------+
    | None      | None     | any     | Mesh set later (e.g., by IPCObject)    |
    +-----------+----------+---------+----------------------------------------+
    | provided  | provided | any     | ValueError (cannot specify both)       |
    +-----------+----------+---------+----------------------------------------+

    Transform is only applied during ``__init__`` when BOTH constitution AND
    mesh are present. This prevents ``@call_once`` from being consumed when
    mesh is ``None`` (e.g., ``IPCMesh(constit=c)`` deferred mesh via ``IPCObject``).

    If you call ``transform``, remember to pass constitution. Transforms
    are constitution dependent (i.e., rigid bodies use ``transform_view``,
    soft bodies use ``transform_vertices``).
    """

    _instance_count = 1
    _articulation_pose_cache = (
        {}
    )  # shared cache: {art_id: (pos_cpu, quat_cpu, body_indices)}

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        # disabled too many arguments for .msh file loading overload
        self,
        file_path: str = None,
        ipc_mesh: "SimplicialComplex" = None,
        pos: np.ndarray = None,
        quat: np.ndarray = None,
        constit: Constitution = None,
        ipc_constraints: "SoftPositionConstraint" = None,
        ipc_scene: "Scene" = None,
        ipc_scene_object: "SceneObject" = None,
        scale: float = 1.0,
        recenter_mesh: bool = True,
    ):
        """Initialize ``IPCMesh`` given either a ``.msh`` file path or an existing IPC mesh,
        along with optional position, orientation, constitution, and IPC parameters (see NOTE).
        """

        self.__log_str_id = log_str_id(IPCMesh)
        self._scale = scale

        # initialize defaults before super().__init__
        self._pos = pos if pos is not None else np.array([0.0, 0.0, 0.0])
        # pylint: disable=no-member
        # Quatd/f not recognized by type checker
        self._quat = quat if quat is not None else Gf.Quatd(1.0, 0.0, 0.0, 0.0)
        self._constitution = constit
        self._rest_positions = None  # unrotated vertices, used by __set_target_pose
        self._target_rotation = np.eye(
            3
        )  # rigid transform rotation (set by __set_target_pose)
        self._target_translation = np.zeros(3)  # rigid transform translation

        # validate constitution parameter
        has_mesh_source = file_path is not None or ipc_mesh is not None
        has_pose = pos is not None or quat is not None

        if has_mesh_source and constit is None:
            if has_pose:
                omni.log.warn(
                    f"{self.__log_str_id}pos/quat provided without constitution; "
                    "transforms will NOT be applied. Pass constit to enable transforms."
                )
            elif file_path is not None:
                omni.log.warn(
                    f"{self.__log_str_id}constitution not provided with file_path, "
                    "mesh will be loaded at origin without transforms"
                )
        elif file_path is not None and constit is not None:
            omni.log.warn(
                f"{self.__log_str_id}constitution provided with file_path, "
                "ensure constitutions in IPCObject and IPCMesh match"
            )

        # cannot provide both file_path and ipc_mesh
        if file_path is not None and ipc_mesh is not None:
            err_str = f"{self.__log_str_id}cannot provide both file_path and ipc_mesh"
            omni.log.error(err_str)
            raise ValueError(err_str)

        self.mesh_id = IPCMesh._instance_count
        IPCMesh._instance_count += 1

        # Load mesh from file if provided (before super().__init__)
        if file_path is not None:
            ipc_mesh = self.__load_from_msh_file(file_path, recenter_mesh=recenter_mesh)

        super().__init__(ipc_mesh)
        self.constraints = ipc_constraints  # constraints for material binding

        self.ipc_scene = ipc_scene
        self.ipc_scene_object = ipc_scene_object

        # apply transform only when both constitution and mesh are present
        # avoids consuming @call_once on transform_vertices/transform_view
        # when mesh is None (e.g., IPCMesh(constit=c) used by IPCObject)
        if self._constitution is not None and self.mesh is not None:
            self.transform()

    # pylint warning regarding locals/statement disabled for parser functions
    # pylint: disable-next=too-many-locals,too-many-statements
    def __load_from_msh_file(
        self, file_path: str, recenter_mesh: bool = True
    ) -> "SimplicialComplex":
        # pylint: disable=too-many-branches
        """Load mesh from a Gmsh ``.msh`` file (ASCII or binary).

        Mesh type and transform behavior depends on constitution:
            - ``NeoHookean`` (default): ``tetmesh``, transform vertices
            - ``RigidBody``: ``tetmesh``, no transform (view set later)
            - ``Fabric``: ``trimesh`` (surface), transform vertices
            - ``Cable``: ``linemesh`` (1D edges), transform vertices

        Parameters
        ---------
        file_path : str
            Path to the ``.msh`` file.

        Returns
        -------
        SimplicialComplex
            The loaded mesh.
        """

        try:
            with open(file_path, "rb") as f:
                content = f.read()
        except FileNotFoundError as exc:
            err_str = (
                f"{self.__log_str_id}.msh file not found: '{file_path}'. "
                f"Verify the path exists/is not relative to an unexpected working directory."
            )
            omni.log.error(err_str)
            raise FileNotFoundError(err_str) from exc

        # check if ASCII or binary by parsing $MeshFormat header
        # (use \r?\n so the regex works with both Unix and Windows line endings)
        header_match = re.search(rb"\$MeshFormat\r?\n([^\r\n]+)\r?\n", content)
        if not header_match:
            first_bytes = content[:80] if content else b"<empty>"
            err_str = (
                f"{self.__log_str_id}.msh file missing $MeshFormat header "
                f"in '{file_path}' (size={len(content)}, first_bytes={first_bytes!r})"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)
        _, file_type, _ = header_match.group(1).decode().split()
        is_binary = file_type == "1"

        # determine mesh type based on constitution
        is_fabric = isinstance(self._constitution, FabricConstitution)
        is_cable = isinstance(self._constitution, CableConstitution)
        if is_cable:
            elem_type = 1  # 1=edge (line)
        elif is_fabric:
            elem_type = 2  # 2=triangle
        else:
            elem_type = 4  # 4=tetrahedron

        if is_binary:
            vertices, elements = self.__parse_msh_binary(content, elem_type)
        else:
            # normalize line endings for ASCII files only
            content = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            vertices, elements = self.__parse_msh_ascii(
                content.decode("utf-8"), elem_type
            )

        # center at origin; store raw centroid for callers that need it
        self._msh_centroid = vertices.mean(axis=0).copy()
        if recenter_mesh:
            vertices -= self._msh_centroid

        # apply uniform scale
        if self._scale != 1.0:
            vertices *= self._scale

        if elements.shape[0] == 0:
            elem_names = {1: "edges", 2: "triangles", 4: "tetrahedra"}
            elem_name = elem_names.get(elem_type, "elements")
            err_str = f"{self.__log_str_id}no {elem_name} in {file_path}"
            omni.log.error(err_str)
            raise ValueError(err_str)

        elem_names = {1: "edges", 2: "triangles", 4: "tetrahedra"}
        elem_name = elem_names.get(elem_type, "elements")
        omni.log.info(
            f"{self.__log_str_id}loaded mesh from {file_path} with "
            f"{vertices.shape[0]} vertices and {elements.shape[0]} {elem_name}"
        )

        # per-vertex tactile patch id from Gmsh `Physical Surface("tactile*")`
        # groups; None with no group (assume all-tactile default)
        patch_id = self.__parse_msh_tactile_tags(content, is_binary, vertices.shape[0])

        if is_cable:
            mesh = linemesh(vertices, elements)
            label_surface(mesh)
            return mesh

        if is_fabric:
            # fabric runs remove_unreferenced_vertices
            # deletes unused vertices which shifts indices
            # mask the survivors so patch_id can be subset to match
            referenced = np.zeros(vertices.shape[0], dtype=bool)
            referenced[elements.ravel()] = True

            # fix_normals for consistent winding; IPC uses unsigned area so sign doesn't matter
            repair_mesh = tm.Trimesh(vertices=vertices, faces=elements)
            repair_mesh.fix_normals()

            # NOTE: remove unreferenced vertices (IPC gives them volume=0)
            # which fails the sanity check (volume>0)
            repair_mesh.remove_unreferenced_vertices()

            n_removed = vertices.shape[0] - len(repair_mesh.vertices)
            omni.log.info(
                f"{self.__log_str_id}fabric mesh: is_watertight={repair_mesh.is_watertight}, "
                f"trimesh_volume={repair_mesh.volume:.6f}, "
                f"removed {n_removed} unreferenced vertices"
            )
            vertices = np.ascontiguousarray(repair_mesh.vertices, dtype=np.float64)
            elements = np.ascontiguousarray(repair_mesh.faces, dtype=np.int32)
            mesh = trimesh(vertices, elements)
            label_surface(mesh)  # required for shell/fabric constitutions
            if patch_id is not None:
                self.__attach_patch_id(mesh, patch_id[referenced])
            return mesh

        mesh = tetmesh(vertices, elements)
        self.__attach_patch_id(mesh, patch_id)
        return mesh

    @call_once
    def __parse_msh_ascii(
        self, content: str, elem_type: int = 4
    ) -> tuple[np.ndarray, np.ndarray]:  # pylint: disable=too-many-locals
        """Parse ASCII Gmsh MSH 2.2 format.

        Parameters
        ----------
        content : str
            File content as string.
        elem_type : int, optional
            Element type to extract (``1``=edge, ``2``=triangle, ``4``=tetrahedron)
            (default is ``4``, tetrahedron).

        Returns
        -------
        vertices : np.ndarray
            Array of vertex positions.
        elements : np.ndarray
            Array of element connectivity.
        """

        nodes_per_elem = {1: 2, 2: 3, 4: 4}[elem_type]

        nodes_match = re.search(r"\$Nodes\n\d+\n(.*?)\$EndNodes", content, re.DOTALL)
        vertices = np.loadtxt(
            nodes_match.group(1).strip().split("\n"),
            usecols=(1, 2, 3),
            dtype=np.float64,
        )

        elem_match = re.search(
            r"\$Elements\n\d+\n(.*?)\$EndElements", content, re.DOTALL
        )
        elements = []
        for line in elem_match.group(1).strip().split("\n"):
            parts = list(map(int, line.split()))
            if parts[1] == elem_type:
                elements.append(
                    [parts[3 + parts[2] + i] - 1 for i in range(nodes_per_elem)]
                )
        return vertices, np.ascontiguousarray(elements, dtype=np.int32)

    @call_once
    # pylint: disable-next=too-many-locals
    def __parse_msh_binary(
        self, content: bytes, target_elem_type: int = 4
    ) -> tuple[np.ndarray, np.ndarray]:
        """Parse binary Gmsh MSH 2.2 format.

        Parameters
        ----------
        content : bytes
            File content as bytes.
        target_elem_type : int, optional
            Element type to extract (``1``=edge, ``2``=triangle, ``4``=tetrahedron)
            (default is ``4``, tetrahedron).

        Returns
        -------
        vertices : np.ndarray
            Array of vertex positions.
        elements : np.ndarray
            Array of element connectivity.
        """
        nodes_per_target = {1: 2, 2: 3, 4: 4}[target_elem_type]

        # find $Nodes section (handle both \n and \r\n line endings in
        # the ASCII portion of binary MSH files)
        nodes_marker = content.find(b"$Nodes")
        nodes_start = content.find(b"\n", nodes_marker) + 1  # skip past $Nodes line
        newline_pos = content.find(b"\n", nodes_start)
        num_nodes = int(content[nodes_start:newline_pos].decode().strip())
        data_start = newline_pos + 1

        # read nodes: [int id, double x, double y, double z] per node
        node_size = 4 + 24  # int32 + 3*float64
        vertices = np.zeros((num_nodes, 3), dtype=np.float64)
        for i in range(num_nodes):
            offset = data_start + i * node_size
            _, x, y, z = struct.unpack("<iddd", content[offset : offset + node_size])
            vertices[i] = [x, y, z]

        # find $Elements section (handle both \n and \r\n)
        elem_marker_pos = content.find(b"$Elements", data_start)
        elem_start = content.find(b"\n", elem_marker_pos) + 1
        newline_pos = content.find(b"\n", elem_start)
        data_start = newline_pos + 1

        # binary elements grouped by type: [type, num_in_group, num_tags, ...]
        elements = []
        pos = data_start
        end_marker = b"$EndElements"
        while pos < len(content) and not content[pos:].startswith(end_marker):
            elem_type, num_elems, num_tags = struct.unpack(
                "<iii", content[pos : pos + 12]
            )
            pos += 12
            nodes_per_elem = {1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 15: 1}.get(elem_type, 0)
            elem_size = 4 + num_tags * 4 + nodes_per_elem * 4  # id + tags + nodes
            for _ in range(num_elems):
                if elem_type == target_elem_type:
                    node_offset = pos + 4 + num_tags * 4
                    fmt = "<" + "i" * nodes_per_target
                    nodes = struct.unpack(
                        fmt, content[node_offset : node_offset + nodes_per_target * 4]
                    )
                    elements.append([n - 1 for n in nodes])
                pos += elem_size

        return vertices, np.ascontiguousarray(elements, dtype=np.int32)

    def __attach_patch_id(self, mesh: "SimplicialComplex", patch_id: np.ndarray):
        """Attach a per-vertex ``patch_id`` attribute (int) to the mesh so it
        stays along with the geometry into the scene.
        No-op when ``patch_id`` is ``None``.
        """

        if patch_id is None:
            return
        attr = mesh.vertices().create("patch_id", 0)
        pv = view(attr)
        pv[:] = np.asarray(patch_id, dtype=np.int32).reshape(pv.shape)

    def __parse_tactile_patch_map(self, raw: bytes) -> dict:
        """Parse ``$PhysicalNames`` and return ``{physical_tag: 1}`` for every
        group whose name starts with ``tactile`` (case-insensitive), e.g.
        ``tactile``, ``tactile_0``, ``tactile_1``, ``tactile_anything``. Any
        other group is omitted, so its vertices keep patch id ``0`` (not tactile).
        """

        match = re.search(
            rb"\$PhysicalNames\r?\n\d+\r?\n(.*?)\$EndPhysicalNames", raw, re.DOTALL
        )
        if not match:
            return {}

        patch_map = {}
        for line in match.group(1).strip().split(b"\n"):
            parts = line.strip().split()
            if len(parts) < 3:  # expected: dim tag "name"
                continue
            tag = int(parts[1])
            name = parts[2].decode("utf-8").strip().strip('"')
            if name.lower().startswith("tactile"):
                patch_map[tag] = 1
        return patch_map

    def __parse_msh_tactile_tags(
        self, content: bytes, is_binary: bool, num_vertices: int
    ) -> "np.ndarray | None":
        """Build a per-vertex ``patch_id`` array from ``Physical Surface`` tags.

        Returns an ``int32`` array of length ``num_vertices`` (``0`` = non-tactile),
        or ``None`` when the file declares no ``tactile*`` physical group (in which
        case callers treat every vertex as tactile).
        """

        patch_map = self.__parse_tactile_patch_map(content)
        if not patch_map:
            return None

        patch_id = np.zeros(num_vertices, dtype=np.int32)
        if is_binary:
            self.__fill_tactile_verts_binary(content, patch_map, patch_id)
        else:
            self.__fill_tactile_verts_ascii(
                content.decode("utf-8"), patch_map, patch_id
            )
        return patch_id

    def __fill_tactile_verts_ascii(
        self, content: str, patch_map: dict, patch_id: np.ndarray
    ):
        """Mark tactile vertices from ASCII ``$Elements`` triangles (type ``2``)."""

        elem_match = re.search(
            r"\$Elements\n\d+\n(.*?)\$EndElements", content, re.DOTALL
        )
        if elem_match is None:
            return
        for line in elem_match.group(1).strip().split("\n"):
            parts = list(map(int, line.split()))
            if parts[1] != 2:  # triangles only
                continue
            num_tags = parts[2]
            phys_tag = parts[3] if num_tags >= 1 else -1
            if phys_tag in patch_map:
                for i in range(3):
                    patch_id[parts[3 + num_tags + i] - 1] = patch_map[phys_tag]

    def __fill_tactile_verts_binary(
        self, content: bytes, patch_map: dict, patch_id: np.ndarray
    ):
        """Mark tactile vertices from binary ``$Elements`` triangles (type ``2``)."""

        elem_marker_pos = content.find(b"$Elements")
        elem_start = content.find(b"\n", elem_marker_pos) + 1
        data_start = content.find(b"\n", elem_start) + 1

        pos = data_start
        end_marker = b"$EndElements"
        while pos < len(content) and not content[pos:].startswith(end_marker):
            elem_type, num_elems, num_tags = struct.unpack(
                "<iii", content[pos : pos + 12]
            )
            pos += 12
            nodes_per_elem = {1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 15: 1}.get(elem_type, 0)
            elem_size = 4 + num_tags * 4 + nodes_per_elem * 4  # id + tags + nodes
            for _ in range(num_elems):
                if elem_type == 2 and num_tags >= 1:
                    self.__mark_binary_triangle(
                        content, pos, num_tags, patch_map, patch_id
                    )
                pos += elem_size

    @staticmethod
    def __mark_binary_triangle(
        content: bytes,
        pos: int,
        num_tags: int,
        patch_map: dict,
        patch_id: np.ndarray,
    ):
        """Mark the three nodes of one binary triangle element if its tag matches."""

        phys_tag = struct.unpack("<i", content[pos + 4 : pos + 8])[0]
        if phys_tag not in patch_map:
            return
        node_offset = pos + 4 + num_tags * 4
        nodes = struct.unpack("<iii", content[node_offset : node_offset + 12])
        for n in nodes:
            patch_id[n - 1] = patch_map[phys_tag]

    def __get_rotation_matrix(self) -> np.ndarray:
        """Get rotation matrix from the stored quaternion.

        Returns
        -------
        np.ndarray
            3x3 rotation matrix.
        """

        # pylint: disable=no-member
        # disabled, Quatd/f not recognized by type checker
        if isinstance(self._quat, (Gf.Quatd, Gf.Quatf)):
            quat = self._quat
        else:
            # (w, x, y, z) order matches Gf.Quatd constructor
            quat = Gf.Quatd(
                float(self._quat[0]),
                float(self._quat[1]),
                float(self._quat[2]),
                float(self._quat[3]),
            )
        return np.array(Gf.Matrix3d(Gf.Rotation(quat))).reshape(3, 3)

    def __save_rest_positions(self, positions: np.ndarray):
        """Store centered vertices before any rotation is applied.

        Parameters
        ----------
        positions : np.ndarray
            The original vertex positions of the mesh, used to reset to rest pose
            before applying new transforms during runtime.
        """

        self._rest_positions = positions.copy()
        if len(self._rest_positions) > 0:
            self._rest_positions -= self._rest_positions.mean(axis=0).copy()

    def transform(self):
        """Apply transformation to the mesh based on constitution type.
        Calls appropriate transformation method:

            - ``RigidBody``: transforms the view (transform matrix), not vertices
            - ``NeoHookean``/``Fabric`` (soft bodies): transforms vertices directly

        No-op if ``pos`` is origin and ``quat`` is identity.
        Raises ``ValueError``: If no constitution is set.
        """

        if self._constitution is None:
            err_str = (
                f"{self.__log_str_id}cannot transform mesh without a constitution. "
                "Pass constitution to the constructor or set self._constitution "
                "before calling transform()"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)

        if isinstance(self._constitution, RigidBodyConstitution):
            self.transform_view()
        else:
            self.transform_vertices()

    @call_once  # avoids doing accidentally 2x+ transforms
    def transform_vertices(self):
        """Transform mesh vertex positions by rotation and translation.
        Used for soft bodies (``NeoHookean``, ``Fabric``) where vertices are
        directly positioned in world frame.
        """

        if self.mesh is None:
            return

        positions = np.array(self.mesh.positions().view()).reshape(-1, 3)
        self.__save_rest_positions(positions)  # keep unrotated copy for runtime

        rot_matrix = self.__get_rotation_matrix()
        positions = (positions @ rot_matrix) + np.array(self._pos).reshape(1, 3)
        # pylint: disable=too-many-function-args
        # view is from IPC! (vs. np, needs indexing!)
        view(self.mesh.positions())[:] = positions.reshape(-1, 3, 1)  # bake into mesh

        omni.log.info(
            f"{self.__log_str_id}transformed vertices with "
            f"pos={self._pos}, quat={self._quat}"
        )

    @call_once
    def transform_view(self):
        """Transform the mesh view (transform matrix) by rotation and translation.
        Used for rigid bodies where the transform matrix is set instead
        of modifying individual vertex positions.
        """

        if self.mesh is None:
            return

        positions = np.array(self.mesh.positions().view()).reshape(-1, 3)
        self.__save_rest_positions(positions)  # keep unrotated copy for runtime

        rot_matrix = self.__get_rotation_matrix()
        trans_view = view(self.mesh.transforms())
        # Gf.Matrix3d uses row-vector convention (v' = v @ M),
        # libuipc transforms use column-vector convention (v' = R @ v + t).
        # Convert: R = M.T
        trans_view[0][:3, :3] = rot_matrix.T
        trans_view[0][:3, 3] = np.array(self._pos)

        omni.log.info(
            f"{self.__log_str_id}transformed view with "
            f"pos={self._pos}, quat={self._quat}"
        )

    @property
    def pos(self) -> np.ndarray:
        """Get position stored in this class.

        Returns
        -------
        np.ndarray or Gf.Vec3d
            The current position of the IPC mesh as a 3D vector. Can be either a
            ``numpy`` array or a ``Gf.Vec3d`` object, depending on how it
            was set during initialization.
        """
        return self._pos

    @property
    def quat(self) -> np.ndarray:
        """Get orientation quaternion stored in this class

        Returns
        -------
        np.ndarray or Gf.Quatd
            The current orientation of the IPC mesh as a quaternion ``(w, x, y, z)``.
            Can be either a ``numpy`` array or a ``Gf.Quatd`` object, depending on how it
            was set during initialization.
        """

        return self._quat

    def update_surrogate_mesh_from_usd(  # pylint: disable=arguments-differ
        # disabled variadic pylint warning for generalizability (i.e., libuipc
        # updates meshes w/ geo and constraints. Different libraries may
        # require different args for update)
        self,
        target_articulation: "Articulation",
        target_link_name: str,
        info: Animation.UpdateInfo,
        offset: np.ndarray = np.array((0.0, 0.0, 0.0)),
    ):
        """Update surrogate mesh data from USD mesh.

        Parameters
        ----------
        target_articulation : Articulation
            The articulation to which the ``IPCMesh`` is linked.
        target_link_name : str
            The name of the link in the articulation to which the ``IPCMesh`` is linked.
        info : Animation.UpdateInfo
            The update information from the animation.
        offset : np.ndarray, optional
            Optional offset to apply to the mesh position (default is zero).
        """

        self.__set_target_pose_from_articulation(
            target_articulation,
            target_link_name,
            offset,
        )

        geo_slots = info.geo_slots()
        geo = geo_slots[
            0  # use index 0, so that when you register the callback it always
            # points the passed object
        ].geometry()  # libuipc specific. Do not alter vertices directly, use geo

        if isinstance(self._constitution, RigidBodyConstitution):
            # Rigid bodies (AffineBody) use SoftTransformConstraint:
            #   - is_constrained on geo.instances()
            #   - aim_transform  on geo.instances() (4x4 matrix)
            # See libuipc docs: SoftTransformConstraint specification
            aim_transform = geo.instances().find("aim_transform")
            is_const = geo.instances().find("is_constrained")

            transform = np.eye(4, dtype=np.float64)
            # Gf row-vector M vs. libuipc column-vector w/ R = M.T
            transform[:3, :3] = self._target_rotation.T
            transform[:3, 3] = self._target_translation

            view(aim_transform)[0] = transform
            view(is_const)[0] = 1  # constrain instance to target transform

            omni.log.info(
                f"{self.__log_str_id}updated rigid body surrogate from USD with "
                f"translation={self._target_translation}, "
                f"quat={self._quat}"
            )
        else:
            # Soft bodies (NeoHookean, Fabric) use SoftPositionConstraint:
            #   - is_constrained on geo.vertices()
            #   - aim_position   on geo.vertices() (per-vertex 3D position)
            aim_pos = geo.vertices().find("aim_position")
            is_const = geo.vertices().find("is_constrained")
            view(aim_pos)[:] = self._pos.reshape(-1, 3, 1)
            view(is_const)[:] = 1  # constraint ipc vertices to target pose

            omni.log.info(f"{self.__log_str_id}updated soft body surrogate from USD")

    def apply_fixed_constraint(  # called from IPCWorld.register_fixed_constraint
        # callback, not part of SurrogateMesh interface
        self,
        info: Animation.UpdateInfo,
        init_transform: np.ndarray,
        usd_prim=None,
        vertices=None,
    ):
        """Constrain a body to its initial pose or a USD prim's world transform.
        Affine bodies are pinned via the instance transform; soft bodies
        (NeoHookean/Fabric) are pinned per vertex. For soft bodies, ``vertices``
        selects which vertices to pin: ``None`` pins all.
        Called by the animator callback registered in
        ``IPCWorld.register_fixed_constraint``.

        Parameters
        ----------
        info : Animation.UpdateInfo
            ``libuipc`` animator update info.
        init_transform : np.ndarray
            4x4 column-vector convention transform.
        usd_prim : Usd.Prim, optional
            USD prim (``Xformable``) to read world transform from
            (default ``init_transform`` is used).
        vertices : list or np.ndarray, optional
            Indices of vertices to pin for soft bodies (default is ``None``,  pins all).
        """

        if usd_prim is not None:
            if not hasattr(self, "_xform_cache"):
                # pylint: disable=attribute-defined-outside-init
                # disabled for caching
                self._xform_cache = UsdGeom.XformCache()
            self._xform_cache.SetTime(0)
            self._xform_cache.Clear()
            world_mtx = self._xform_cache.GetLocalToWorldTransform(usd_prim)
            transform = np.array(world_mtx, dtype=np.float64).reshape(4, 4).T
        else:
            transform = init_transform

        geo = info.geo_slots()[0].geometry()

        if isinstance(self._constitution, RigidBodyConstitution):
            # affine bodies: SoftTransformConstraint on the instance transform
            aim_transform = geo.instances().find("aim_transform")
            is_const = geo.instances().find("is_constrained")
            view(aim_transform)[0] = transform
            view(is_const)[0] = 1
        else:
            # soft bodies (NeoHookean/Fabric): SoftPositionConstraint per vertex
            aim_pos = geo.vertices().find("aim_position")
            is_const = geo.vertices().find("is_constrained")
            if not hasattr(self, "_fixed_aim_pos"):
                # pylint: disable=attribute-defined-outside-init
                # cache initial world positions so the pin holds them
                self._fixed_aim_pos = np.array(geo.positions().view()).reshape(-1, 3)
                self._fixed_init_inv = np.linalg.inv(transform)
            if usd_prim is None:
                target = self._fixed_aim_pos
            else:
                rel = transform @ self._fixed_init_inv  # world motion since t0
                target = self._fixed_aim_pos @ rel[:3, :3].T + rel[:3, 3]
            if vertices is None:
                idx = slice(None)  # pin all
            else:
                idx = np.asarray(vertices)
            view(is_const)[:] = 0
            view(aim_pos)[idx] = target[idx].reshape(-1, 3, 1)
            view(is_const)[idx] = 1

        omni.log.info(
            f"{self.__log_str_id}applied fixed constraint with "
            f"translation={transform[:3, 3]}"
        )

    def bind_vertices_to_prims(  # called from IPCWorld.register_vertex_prim_binding
        # callback, not part of SurrogateMesh interface
        self,
        info: Animation.UpdateInfo,
        prims: list,
        indices: list,
    ):
        """Bidirectional sync: USD prims <--> IPC vertices.
        Each step:

        1. Reads USD prim world positions and writes them as
           ``aim_position`` / ``is_constrained`` on the corresponding IPC
           vertices (USD drives IPC via soft constraint).
        2. Reads IPC vertex positions and writes them to USD prim
           translations (IPC drives USD).

        Called by the animator callback registered in
        ``IPCWorld.register_vertex_prim_binding``.


        Parameters
        ----------
        info : Animation.UpdateInfo
            ``libuipc`` animator update info.
        prims : list[Usd.Prim]
            USD prims (1:1 with ``indices``).
        indices : list[int]
            Vertex indices to bind.
        """

        geo = info.geo_slots()[0].geometry()
        aim_pos = geo.vertices().find("aim_position")
        is_const = geo.vertices().find("is_constrained")
        if not hasattr(self, "_xform_cache"):
            # pylint: disable=attribute-defined-outside-init
            # disabled for caching
            self._xform_cache = UsdGeom.XformCache()
        self._xform_cache.Clear()
        for idx, prim in zip(indices, prims):
            world_mtx = self._xform_cache.GetLocalToWorldTransform(prim)
            m = np.array(world_mtx, dtype=np.float64).reshape(4, 4)
            usd_pos = m[3, :3]
            view(aim_pos)[idx] = usd_pos.reshape(3, 1)
            view(is_const)[idx] = 1

    def get_geometry(self) -> "Geometry":
        """Get the IPC geometry for the current instance of IPC mesh.

        Returns
        -------
        Geometry
            The IPC geometry associated with this mesh instance.
        """

        geo_slot, _ = self.ipc_scene.geometries().find(self.mesh_id)
        return geo_slot.geometry()

    def __set_target_pose_from_articulation(
        self,
        target_articulation: "Articulation",
        target_link_name: str,
        offset: np.ndarray = np.array((0.0, 0.0, 0.0)),
    ):
        """Internal setting of the target pose for the IPC mesh based on the articulation
        and offset.
        Uses a cache to batch GPU---->CPU transfers: the first
        callback fetches all body poses in one ``.cpu()`` call, subsequent
        callbacks for the same articulation reuse the cached ``numpy`` arrays.
        ``IPCMesh._articulation_pose_cache.clear()`` is called on every ``IPCWorld`` step.

        Parameters
        ----------
        target_articulation : Articulation
            The articulation to which the ``IPCMesh`` is linked.
        target_link_name : str
            The name of the link in the articulation to which the ``IPCMesh`` is linked.
        offset : np.ndarray
            Offset to apply to the position (default is no offset).
        """

        art_id = id(target_articulation)

        if art_id not in IPCMesh._articulation_pose_cache:
            # single GPU---->CPU sync for ALL bodies (instead of per-link)
            all_pos = to_numpy(target_articulation.data.body_pos_w)
            all_quat_raw = to_numpy(target_articulation.data.body_quat_w)
            if all_pos.ndim == 3:
                all_pos = all_pos[0]
                all_quat_raw = all_quat_raw[0]
            all_pos = all_pos.astype(np.float64)
            all_quat = quat_to_wxyz(
                all_quat_raw,
                target_articulation.data,
            ).astype(np.float64)
            IPCMesh._articulation_pose_cache[art_id] = (all_pos, all_quat, {})

        all_pos, all_quat, body_indices = IPCMesh._articulation_pose_cache[art_id]

        if target_link_name not in body_indices:
            link_idx, _ = target_articulation.find_bodies(target_link_name)
            body_indices[target_link_name] = link_idx[0]

        link_idx = body_indices[target_link_name]
        target_pos = all_pos[link_idx]
        target_quat = all_quat[link_idx]

        omni.log.info(
            f"{self.__log_str_id}setting target pose from link '{target_link_name}' "
            f"with pos={target_pos}, quat={target_quat}, "
            f"|q|={np.linalg.norm(target_quat):.6f}, offset={offset}"
        )

        self.__set_target_pose(target_pos, target_quat, offset)

    def __set_target_pose(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        offset: np.ndarray = np.array((0.0, 0.0, 0.0)),
    ):
        """Set the target pose for the IPC mesh based on the position,
        quaternion, and offset.

        Parameters
        ----------
        target_pos : np.ndarray
            The target position.
        target_quat : np.ndarray
            The target orientation as a quaternion ``(w, x, y, z)``.
        offset : np.ndarray
            An optional offset to apply to the position (default is no offset).
        """

        # pylint: disable=used-before-assignment
        # TYPE_CHECKING workaround
        self._quat = Gf.Quatd(  # pylint: disable=no-member
            float(target_quat[0]),
            float(target_quat[1]),
            float(target_quat[2]),
            float(target_quat[3]),
        )
        rot_matx = self.__get_rotation_matrix()
        offset_rot = np.array(offset) @ rot_matx  # rotate offset into world frame

        # store rigid transf. (for rigid body update path)
        self._target_rotation = rot_matx
        self._target_translation = np.array(target_pos) + offset_rot

        # per-vertex pos (for soft body update path)
        # start from unrotated rest pos
        self._pos = self._rest_positions.copy()
        # Gf.Matrix3d uses row-vector convention: p_rotated = p @ M
        rot_pos = self._pos @ rot_matx  # apply current frame rotation
        self._pos = rot_pos + target_pos + offset_rot
