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

from uipc import view  # type: ignore

# import warnings are temporarily disabled (i.e., runs on remote machine)
from uipc.geometry import (  # type: ignore
    tetmesh,
    trimesh,
    label_surface,
    extract_surface,
    label_triangle_orient,
    flip_inward_triangles,
)
import wildmeshing as wm  # type: ignore
from pxr import Gf  # type: ignore
import numpy as np
from trimesh import Trimesh
from adi_sensors.tactile.surrogate_physics.interfaces import (
    SurrogateMesh,
    SurrogateObject,
)
from adi_sensors.utils import call_once, deprecated, log_str_id, omni
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh
from adi_sensors.tactile.surrogate_physics.ipc.mesh_settings import (
    MeshAlgorithm,
    AlgorithmResolution,
    WildmeshingResolution,
)
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    Constitution,
    RigidBodyConstitution,
)
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh


def import_ipc_object_from_msh(
    msh_file: str,
    constit: Constitution,
    pos: np.ndarray = None,
    quat: np.ndarray = None,
    scale: float = 1.0,
) -> "IPCObject":
    """Utility function to import an ``IPCObject`` from a ``.msh`` file.
    Creates an ``IPCMesh`` from the ``.msh`` file and wraps it in an
    ``IPCObject`` with the given constitution.

    Parameters
    ----------
    msh_file : str
        Path to the Gmsh ``.msh`` file.
    constit : Constitution
        Material constitution (``NeoHookean``, ``RigidBody``, ``Fabric``).
    pos : np.ndarray, optional
        Initial position offset. Defaults to origin.
    quat : np.ndarray, optional
        Initial orientation as quaternion ``(w, x, y, z)``.
    scale : float, optional
        Uniform scale for mesh vertices. Defaults to ``1.0``.

    Returns
    -------
    IPCObject
        The initialized ``IPCObject`` with the mesh loaded from the file.
    """

    ipc_mesh = IPCMesh(
        file_path=msh_file,
        pos=pos,
        quat=quat,
        constit=constit,
        scale=scale,
    )

    return IPCObject(
        usd_mesh=None,
        surrogate_mesh=ipc_mesh,
        constit=constit,
    )


class IPCObject(
    SurrogateObject
):  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    # too few public methods warning temporary disabled
    """IPCObject implementation of ``SurrogateObject`` for IPC simulation.
    Takes a usd mesh from Isaac Sim and creates a volumetric mesh (constitution-
    dependent!). Manages synchronization between the USD mesh and the surrogate
    physics mesh.

    Parameters
    ----------
    usd_mesh : USDMesh, optional
        The USD mesh representation of the object.
    surrogate_mesh : SurrogateMesh, optional
        The surrogate physics mesh representation of the object (default is ``None``,
        in which case it will be created from the USD mesh).
    constit : Constitution, optional
        The material constitution type (default is ``None``, but required if
        ``surrogate_mesh`` not provided).
    mesh_algo : MeshAlgorithm, optional
        The mesh generation algorithm to use (default is ``WILDMESHING``).
    mesh_res : AlgorithmResolution, optional
        The resolution settings for the mesh generation algorithm (default is ``wildmeshing``
        settings).

    NOTE
    ====
    This class supports constructor signatures:
        - ``IPCObject(usd_mesh)`` - Basic initialization (surrogate mesh created from USD)
        - ``IPCObject(surrogate_mesh)`` - Basic initialization (surrogate mesh already provided)
        - ``IPCObject(usd_mesh, surrogate_mesh)`` - Full initialization
        - ``IPCObject(usd_mesh, constit, mesh_algo, mesh_res)`` - With constitution

    Behavior:

    +----------+----------------+-------------------------------------------------+
    | usd_mesh | surrogate_mesh | Action                                          |
    +==========+================+=================================================+
    | provided | None           | Tetrahedralize USD to create surrogate mesh     |
    +----------+----------------+-------------------------------------------------+
    | provided | provided       | Use provided prim, sync from surrogate          |
    +----------+----------------+-------------------------------------------------+
    | None     | provided       | Create empty USDMesh from surrogate, then render|
    +----------+----------------+-------------------------------------------------+
    | None     | None           | ValueError (need at least one mesh)             |
    +----------+----------------+-------------------------------------------------+

    ``material_constitution`` must be provided
    """

    # instance attributes (for type checking)
    mesh_algorithm: MeshAlgorithm
    _tet_cache: dict = {}  # class-level: (mesh_hash, res_params) --> (verts, indices)

    # backward compatibility aliases
    MeshAlgorithm = MeshAlgorithm
    AlgorithmResolution = AlgorithmResolution
    WildmeshingResolution = WildmeshingResolution

    def __init__(
        self,
        usd_mesh: USDMesh = None,
        surrogate_mesh: SurrogateMesh = None,
        constit: Constitution = None,
        mesh_algo: MeshAlgorithm = MeshAlgorithm.WILDMESHING,
        mesh_res: AlgorithmResolution = None,
    ):  # pass USD mesh object
        """Initialize ``IPCObject`` given a USD mesh and/or surrogate mesh."""

        self.__log_str_id = log_str_id(IPCObject)

        if usd_mesh is None and surrogate_mesh is None:  # at least one mesh is required
            err_str = (
                f"{self.__log_str_id}either usd_mesh or surrogate_mesh must be provided"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)

        if constit is None:  # constitution is required
            err_str = f"{self.__log_str_id}constitution must be provided"
            omni.log.error(err_str)
            raise ValueError(err_str)

        if surrogate_mesh is None:
            self.surrogate_mesh = IPCMesh(
                constit=constit  # set constitution for transform (constitution-dependednt!)
            )  # initialize surrogate mesh with no mesh, fill it later in create_volumetric_mesh
        else:
            self.surrogate_mesh = surrogate_mesh
            # validate constitution matching if surrogate_mesh has a constitution
            mesh_constit = getattr(surrogate_mesh, "_constitution", None)
            if mesh_constit is not None:
                if not isinstance(mesh_constit, type(constit)):
                    err_str = (
                        f"{self.__log_str_id}constitution mismatch: IPCMesh has "
                        f"{type(surrogate_mesh._constitution).__name__} but IPCObject has "
                        f"{type(constit).__name__}"
                    )
                    omni.log.error(err_str)
                    raise ValueError(err_str)

        if usd_mesh is None:
            # create empty USD mesh, copying pos/quat from surrogate_mesh if available
            mesh_pos = getattr(surrogate_mesh, "_pos", None)
            mesh_quat = getattr(surrogate_mesh, "_quat", None)
            # convert Gf.Quatd/Gf.Quatf to array
            if mesh_quat is not None and hasattr(mesh_quat, "GetImaginary"):
                imag = mesh_quat.GetImaginary()
                mesh_quat = np.array([mesh_quat.GetReal(), imag[0], imag[1], imag[2]])
            usd_mesh = USDMesh(prim=None, pos=mesh_pos, quat=mesh_quat)

        super().__init__(usd_mesh, self.surrogate_mesh)

        self.mesh_algorithm = mesh_algo
        self.resolution = mesh_res if mesh_res else IPCObject.WildmeshingResolution()
        self.material_constitution = constit
        self.constitution_properties = None

        # if surrogate_mesh not provided, create it from USD mesh via tetrahedralization
        if surrogate_mesh is None:
            self.create_surrogate_mesh_from_usd(
                mesh_algo=mesh_algo, mesh_res=self.resolution
            )

        self.__prepare_ipc_mesh_for_isaac()
        self.usd_mesh.render_usd_mesh()
        self.skip_usd_update = False  # set True to skip per-frame USD sync
        self.self_collision = True  # False: no contact between the object's own faces

    def update_usd_mesh_from_surrogate(self):  # pylint: disable=arguments-differ
        """Update the USD mesh from the surrogate physics mesh data."""

        if self.skip_usd_update:
            return

        geom = self.surrogate_mesh.get_geometry()

        # for tetmeshes (3D), extract surface; for trimeshes (2D), mesh IS the surface (-->*)
        # for linemeshes (1D), gen tube around centerline
        if geom.dim() == 1:
            centerline = geom.positions().view().reshape(-1, 3)
            surf_pos_world = centerline  # already in world frame (soft body)
            tube_verts, _ = IPCObject.__generate_tube_from_centerline(
                centerline,
                self._cable_tube_radius,
                self._cable_tube_radial_subdivisions,
            )
            self.usd_mesh.render_usd_mesh(tube_verts)
        else:
            if geom.dim() == 3:
                if getattr(self, "_surf_idx", None) is None:
                    # extract_surface keeps the is_surf vertices, in order: cache them
                    # pylint: disable-next=attribute-defined-outside-init
                    self._surf_idx = np.flatnonzero(
                        np.asarray(geom.vertices().find("is_surf").view())
                    )
                surf_pos = geom.positions().view().reshape(-1, 3)[self._surf_idx]
            else:
                # trimesh - the mesh itself is the surface
                surf_pos = geom.positions().view().reshape(-1, 3)

            if isinstance(self.material_constitution, RigidBodyConstitution):
                # rigid bodies need to transform back to world frame
                trans = view(geom.transforms())
                rot = trans[0][:3, :3]
                surf_pos_world = (surf_pos @ rot.T) + trans[0][:3, 3]
            else:  # for soft bodies vertices are already in world frame
                surf_pos_world = surf_pos

            self.usd_mesh.render_usd_mesh(surf_pos_world)

        omni.log.info(f"{self.__log_str_id}updated USD mesh from surrogate")

    @call_once
    def create_surrogate_mesh_from_usd(  # pylint: disable=arguments-differ
        # disabled variadic pylint warning for generalizability (i.e., different
        # objects may require different args for mesh creation)
        self,
        mesh_algo: MeshAlgorithm = MeshAlgorithm.WILDMESHING,
        mesh_res: AlgorithmResolution = None,
    ):
        """Creates the surrogate mesh from USD (for instance volumetric for
        rigid and soft constitutions).
        Uses ``self.material_constitution`` set in constructor.

        Parameters
        ----------
        mesh_algo : MeshAlgorithm
            The mesh generation algorithm to use (default is ``MeshAlgorithm.WILDMESHING``).
        mesh_res : AlgorithmResolution
            The resolution settings for the mesh generation algorithm.
        """

        self.mesh_algorithm = mesh_algo  # pylint: disable=no-member
        self.resolution = mesh_res

        self.__create_volumetric_mesh()
        omni.log.info(
            f"{self.__log_str_id}created surrogate physics mesh from USD mesh with "
            f"{self.surrogate_mesh.mesh.vertices().size()} vertices"
        )

    # __transform_vertices, __transform_vertices moved to IPCMesh
    # call tansform in IPCMesh.transform() after tetrahedralization
    # before preparing IPC mesh for Isaac
    @deprecated("Use IPCMesh.transform() instead.")
    def __transform_vertices(self):  # pylint: disable=unused-private-member
        """Transform mesh vertex positions by rotation and translation."""

        # left for legacy call
        self.surrogate_mesh.transform()

    @call_once
    def __tetrahedralize(  # pylint: disable=too-many-locals
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Internal tetrahedralization of the USD mesh.

        Returns
        -------
        tuple (np.ndarray, np.ndarray)
            the vertices of the tetrahedralized mesh and the indices of the
            tetrahedralized mesh.
        """

        faces_attr = (
            self.usd_mesh.prim.GetFaceVertexIndicesAttr()
        )  # get surface mesh faces for wildmeshing lib
        faces = np.array(faces_attr.Get())
        triangles = faces.reshape(-1, 3)

        # normalize mesh to unit scale for caching
        pts = self.usd_mesh.mesh
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        scale = np.abs(centered).max()
        if scale > 0:
            normalized = centered / scale
        else:
            normalized = centered

        cache_key = (
            hash(normalized.astype(np.float32).tobytes()),
            hash(triangles.tobytes()),
            self.resolution.resolution,
            self.resolution.stop_quality,
            self.resolution.max_its,
            self.resolution.correct_surface_orientation,
            self.resolution.use_input_for_wm,
        )
        if cache_key in IPCObject._tet_cache:
            omni.log.info(
                f"{self.__log_str_id}reusing cached tetrahedralization for "
                f"{self.usd_mesh.prim.GetPath()}"
            )
            tv, ti = IPCObject._tet_cache[cache_key]
            # scale and translate cached result back to original mesh space
            return tv.copy() * scale + centroid, ti.copy()

        omni.log.info(
            f"{self.__log_str_id}wildmeshing tetrahedralization on "
            f"{len(self.usd_mesh.mesh)} vertices, "
            f"{len(triangles)} triangles"
        )

        if self.mesh_algorithm != MeshAlgorithm.WILDMESHING:
            err_str = (
                f"{self.__log_str_id}only wildmeshing meshing algorithm "
                + "is currently implemented"
            )
            omni.log.error(err_str)
            raise NotImplementedError(err_str)

        omni.log.info(
            f"{self.__log_str_id}starting wildmeshing for "
            f"{self.usd_mesh.prim.GetPath()} tetrahedralization..."
        )
        tetra_vert, tetra_indx = self._mesh_volume(pts, triangles, self.resolution)
        omni.log.info(
            f"{self.__log_str_id}completed wildmeshing for "
            f"{self.usd_mesh.prim.GetPath()} tetrahedralization"
        )
        omni.log.info(
            f"{self.__log_str_id}wildmeshing generated {len(tetra_vert)} vertices, "
            f"{len(tetra_indx)} tetrahedra"
        )

        IPCObject._tet_cache[cache_key] = (
            (
                ((tetra_vert - centroid) / scale).copy()
                if scale > 0
                else tetra_vert.copy()
            ),
            tetra_indx.copy(),
        )
        return tetra_vert, tetra_indx

    @staticmethod
    def _mesh_volume(vertices, triangles, resolution):
        """Tetrahedralize a surface using the in-memory TetWild API."""
        # TetWild repairs winding itself when filtering on the tracked surface.
        if resolution.correct_surface_orientation and resolution.use_input_for_wm:
            surface = Trimesh(vertices=vertices, faces=triangles.copy(), process=False)
            # Inward-wound cavity shells must stay inward relative to outer shells.
            surface.fix_normals(multibody=False)
            triangles = surface.faces

        options = {
            "input": ["surface"],
            "length_rel": resolution.resolution,
            "stop_energy": resolution.stop_quality,
            "max_iterations": resolution.max_its,
            "filter": "input" if resolution.use_input_for_wm else "tracked",
            "write_vtu": False,
        }
        outputs, _ = wm.tetwild(  # pylint: disable=no-member
            options,
            {
                "surface": {
                    "V": vertices,
                    "cells": {"triangle": {"connectivity": triangles}},
                }
            },
        )
        mesh = outputs["mesh"]
        tetrahedra = mesh["cells"].get("tetrahedron")
        if tetrahedra is None or tetrahedra["connectivity"].size == 0:
            raise ValueError("TetWild produced no interior tetrahedra")
        return mesh["V"], tetrahedra["connectivity"]

    @call_once
    def __create_volumetric_mesh(self):
        """Internal creation of volumetric mesh."""

        # tetrahedralize; affine bodies take the closed USD surface as is
        rigid = isinstance(self.material_constitution, RigidBodyConstitution)
        if rigid:
            tetra_vert = self.usd_mesh.mesh
            tetra_indx = np.array(self.usd_mesh.prim.GetFaceVertexIndicesAttr().Get())
        else:
            tetra_vert, tetra_indx = self.__tetrahedralize()

        # prepare ipc mesh for libuipc
        tetra_vert = np.ascontiguousarray(tetra_vert, dtype=np.float64)
        tetra_indx = np.ascontiguousarray(tetra_indx, dtype=np.int32).reshape(
            -1, 3 if rigid else 4
        )
        self.surrogate_mesh.mesh = (trimesh if rigid else tetmesh)(
            tetra_vert, tetra_indx
        )  # mesh w/ transformed vertices

        # sync pos/quat from USD mesh and apply constitution-aware transform
        # pylint: disable=protected-access
        # protected access used to sync USD/IPC pos/rot (**)
        self.surrogate_mesh._pos = self.usd_mesh.pos
        self.surrogate_mesh._quat = Gf.Quatd(  # pylint: disable=no-member
            self.usd_mesh.quat[0],
            self.usd_mesh.quat[1],
            self.usd_mesh.quat[2],
            self.usd_mesh.quat[3],
        )
        # pylint: enable=protected-access
        self.surrogate_mesh.transform()

        omni.log.info(
            f"{self.__log_str_id}created IPC volumetric mesh with {len(tetra_vert)} vertices, "
            f"{len(tetra_indx)} tetrahedra"
        )

    @staticmethod
    def __generate_tube_from_centerline(  # pylint: disable=too-many-locals
        # pylint warning for locals disabled for mesh generation function
        positions: np.ndarray,
        radius: float,
        n_radial: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Internal generation of a tube mesh around a centerline given a 1D mesh.

        Parameters
        ----------
        positions : np.ndarray
            The vertex positions of the centerline.
        radius : float
            The radius of the tube.
        n_radial : int
            The number of radial subdivisions around the tube circumference.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            A tuple containing the tube vertices and faces.
        """

        n = len(positions)

        tangents = np.gradient(positions, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

        # seed vector not parallel to tangent
        seed = np.where(np.abs(tangents[:, 0:1]) < 0.9, [[1, 0, 0]], [[0, 1, 0]])
        normals = np.cross(tangents, seed)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        # parallel transport: carry each normal along the centerline, so the rings
        # do not flip where the seed switches (twisted, pinched tube)
        normals = normals.tolist()  # plain floats: ~10x faster than numpy per node
        for i, (tx, ty, tz) in enumerate(tangents.tolist()[1:], 1):
            px, py, pz = normals[i - 1]
            dot = px * tx + py * ty + pz * tz
            cx, cy, cz = px - dot * tx, py - dot * ty, pz - dot * tz
            length = (cx * cx + cy * cy + cz * cz) ** 0.5
            if length > 1e-6:
                normals[i] = [cx / length, cy / length, cz / length]
        normals = np.array(normals)
        binormals = np.cross(tangents, normals)

        # ring of n_radial vertices at each centerline point
        angles = np.linspace(0, 2 * np.pi, n_radial, endpoint=False)
        offsets = radius * (
            np.cos(angles)[None, :, None] * normals[:, None, :]
            + np.sin(angles)[None, :, None] * binormals[:, None, :]
        )
        verts = (positions[:, None, :] + offsets).reshape(-1, 3)

        # quad-strip between adjacent rings → two triangles per quad
        row = np.arange(n - 1)[:, None] * n_radial
        col = np.arange(n_radial)[None, :]
        nxt = (col + 1) % n_radial
        q00, q01, q10, q11 = (
            row + col,
            row + nxt,
            row + n_radial + col,
            row + n_radial + nxt,
        )
        faces = (
            np.column_stack(
                [
                    q00.ravel(),
                    q01.ravel(),
                    q10.ravel(),
                    q01.ravel(),
                    q11.ravel(),
                    q10.ravel(),
                ]
            )
            .reshape(-1, 3)
            .astype(np.int32)
        )

        return verts, faces

    @call_once
    def __prepare_ipc_mesh_for_isaac(self):
        """Prepare the surrogate physics mesh before simulation starts."""

        label_surface(self.surrogate_mesh.mesh)
        # label_triangle_orient only works for tetmeshes (3D), not trimeshes (2D) (*<--)
        if self.surrogate_mesh.mesh.dim() == 3:
            label_triangle_orient(self.surrogate_mesh.mesh)
            # label_triangle_orient only marks orientation (+1/-1); it doesn't reorder
            # vertices, so inward-facing triangles must be flipped or extracted surfaces
            # end up with mixed winding (visible as flipped normals on some faces)
            self.surrogate_mesh.mesh = flip_inward_triangles(self.surrogate_mesh.mesh)

        # prepare ipc mesh for isaac
        # for linemeshes (1D), generate a tube
        if self.surrogate_mesh.mesh.dim() == 1:
            # store cable tube parameters
            self._cable_tube_radius = getattr(
                self.surrogate_mesh, "_tube_radius", 0.005
            )
            self._cable_tube_radial_subdivisions = getattr(
                self.surrogate_mesh, "_tube_radial_subdivisions", 8
            )
            centerline = self.surrogate_mesh.mesh.positions().view().reshape(-1, 3)
            tube_verts, tube_faces = IPCObject.__generate_tube_from_centerline(
                centerline,
                self._cable_tube_radius,
                self._cable_tube_radial_subdivisions,
            )
            surf_vert_world = tube_verts
            surf_indx = tube_faces
        else:
            # for tetmeshes, extract surface; for trimeshes, mesh IS(2D!!) the surface
            if self.surrogate_mesh.mesh.dim() == 3:
                surf = extract_surface(
                    self.surrogate_mesh.mesh
                )  # get surf mesh from libuipc (after tetrahedralization)
                surf_vert = surf.positions().view().reshape(-1, 3)
                surf_indx = surf.triangles().topo().view().reshape(-1, 3)
            else:
                # trimesh - the mesh itself is the surface
                surf_vert = self.surrogate_mesh.mesh.positions().view().reshape(-1, 3)
                surf_indx = (
                    self.surrogate_mesh.mesh.triangles().topo().view().reshape(-1, 3)
                )

            # transform surface vertices to world frame
            if isinstance(self.material_constitution, RigidBodyConstitution):
                # rigid bodies need to transform back to world frame
                # only view has been transformed for rigid bodies (**)
                # pylint: disable=protected-access
                rot = self.surrogate_mesh._IPCMesh__get_rotation_matrix()
                # pylint: enable=protected-access
                # Gf.Matrix3d row-vector convention: p_world = p_local @ M
                surf_vert_world = (surf_vert @ rot) + self.usd_mesh.pos
            else:
                surf_vert_world = (
                    surf_vert  # for soft bodies vertices are already in world frame
                )
        self.usd_mesh.mesh = surf_vert_world
        self.usd_mesh.prim.GetPointsAttr().Set(
            surf_vert_world.tolist()
        )  # update vertices in isaac (USD) mesh
        self.usd_mesh.prim.GetFaceVertexIndicesAttr().Set(
            surf_indx.flatten().tolist()
        )  # update faces
        self.usd_mesh.prim.GetFaceVertexCountsAttr().Set(
            [3] * len(surf_indx)  # USD mesh modified, needs rendering (2)
        )  # update faces counts
        omni.log.info(
            f"{self.__log_str_id}updated USD mesh with {len(surf_vert_world)} vertices, "
            f"{len(surf_indx)} faces from IPC mesh"
        )
