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

import numpy as np
import usdrt  # type: ignore
from pxr import Usd, UsdGeom, Gf, Vt  # type: ignore

try:
    import warp as wp  # type: ignore
except ImportError:
    wp = None

try:
    from isaaclab.sim import SimulationContext  # type: ignore
except ImportError:
    SimulationContext = None

# import warnings are temporarily disabled (i.e., runs on remote machine)
from adi_sensors.utils import log_str_id, omni, call_once


LOG_ID = "[usdmesh.import_usd_mesh_from_prim] "


def import_usd_mesh_from_prim(  # pylint: disable=too-many-locals
    # locals used for usd traversal
    source_prim_path: str,
    child_name: str,
    dest_prim_path: str = None,
    pos: np.ndarray = None,
    quat: np.ndarray = None,
    display_color: tuple = None,
    body_prim_name: str = None,
    local_offset: np.ndarray = None,
) -> "USDMesh":
    """Utility function to clone a mesh from the USD stage into a new
    prim and return a ``USDMesh``.

    Parameters
    ----------
    source_prim_path : str
        Parent prim path to search under.
    child_name : str
        Descendant prim name that holds the mesh geometry.
    dest_prim_path : str, optional
        Path for the cloned prim.
    pos : np.ndarray, optional
        World-frame position ``(3,)``.
    quat : np.ndarray, optional
        World-frame quaternion ``(w, x, y, z)`` ``(4,)``.
    display_color : tuple, optional
        Display color.
    body_prim_name : str, optional
        Rigid-body prim whose frame ``pos``/``quat`` refer to.
        Use when mesh child differs from the tracked body so points are expressed in
        body-local frame.
    local_offset : np.ndarray, optional
        Translation offset ``(3,)`` applied to mesh points in the body-local frame.

    Returns
    -------
    USDMesh
        The imported USD mesh wrapped in a ``USDMesh`` object.
    """

    # pylint: disable=no-member
    # no-memer warning disabled for usd (correct as is)
    trav = Usd.TraverseInstanceProxies()

    def find_prim(parent: Usd.Prim, name: str) -> Usd.Prim:
        """Return first descendant of ``parent`` whose name matches ``name``.

        Parameters
        ----------
        parent : Usd.Prim
            Parent prim to search under.
        name : str
            Name of descendant prim to find.

        Returns
        -------
        Usd.Prim
            The first descendant prim with the given name, or an invalid prim if not found.
        """

        for p in Usd.PrimRange(parent, trav):
            if p.GetName() == name:
                return p
        return Usd.Prim()

    def find_mesh_under(parent, name) -> tuple[Usd.Prim, UsdGeom.Mesh, Usd.Prim]:
        """Find descendant ``name`` containing a Mesh with ``points``.

        Parameters
        ----------
        parent : Usd.Prim
            Parent prim to search under.
        name : str
            Name of descendant prim to find that contains a Mesh with ``points``.

        Returns
        -------
        tuple[Usd.Prim, UsdGeom.Mesh, Usd.Prim]
            The descendant prim with the given name, the ``UsdGeom.Mesh`` if found, and
            the mesh prim. ``(Usd.Prim(), None, None)`` if not found.
        """

        for p in Usd.PrimRange(parent, trav):
            if p.GetName() != name:
                continue
            for mp in Usd.PrimRange(p, trav):
                if mp.IsA(UsdGeom.Mesh):
                    pts = UsdGeom.Mesh(mp).GetPointsAttr().Get()
                    if pts is not None and len(pts) > 0:
                        return p, UsdGeom.Mesh(mp), mp
        return Usd.Prim(), None, None

    stage = omni.usd.get_context().get_stage()
    parent = stage.GetPrimAtPath(source_prim_path)
    if not parent.IsValid():
        err_str = f"{LOG_ID}prim not found at '{source_prim_path}'"
        omni.log.error(err_str)
        raise ValueError(err_str)

    child, src_mesh, src_mesh_prim = find_mesh_under(parent, child_name)
    if src_mesh is None:
        err_str = (
            f"{LOG_ID}no mesh with points under '{child_name}' "
            f"in '{source_prim_path}'"
        )
        omni.log.error(err_str)
        raise ValueError(err_str)

    # resolve reference frame (body link if given, else child)
    xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    if body_prim_name and body_prim_name != child_name:
        ref_prim = find_prim(parent, body_prim_name)
        if ref_prim is None:
            err_str = (
                f"{LOG_ID}body_prim_name '{body_prim_name}' not found "
                f"under '{source_prim_path}'"
            )
            omni.log.error(err_str)
            raise ValueError(err_str)
    else:
        ref_prim = child

    # transform mesh points into the reference (body-local) frame
    mesh_world_xf = xf_cache.GetLocalToWorldTransform(src_mesh_prim)
    ref_world_xf = xf_cache.GetLocalToWorldTransform(ref_prim)
    rel_xf = mesh_world_xf * ref_world_xf.GetInverse()
    rel_rot = np.array(rel_xf.ExtractRotationMatrix()).reshape(3, 3)
    rel_trans = np.array(rel_xf.ExtractTranslation())

    raw_pts = np.array(src_mesh.GetPointsAttr().Get())
    pts_link_local = raw_pts @ rel_rot + rel_trans

    if local_offset is not None:
        pts_link_local = pts_link_local + np.asarray(local_offset, dtype=np.float64)

    # clone geometry into a new prim
    if dest_prim_path is None:
        dest_prim_path = f"/World/imported_{child_name}"

    dest = UsdGeom.Mesh.Define(stage, dest_prim_path)
    pts_vt = Vt.Vec3fArray([Gf.Vec3f(*row) for row in pts_link_local.tolist()])
    dest.GetPointsAttr().Set(pts_vt)
    dest.GetFaceVertexIndicesAttr().Set(src_mesh.GetFaceVertexIndicesAttr().Get())
    dest.GetFaceVertexCountsAttr().Set(src_mesh.GetFaceVertexCountsAttr().Get())
    if display_color is not None:
        UsdGeom.Gprim(dest).CreateDisplayColorAttr([display_color])

    return USDMesh(dest, pos=pos, quat=quat)


class USDMesh:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    # disabled too few public methods warning, usd mesh class is currently
    # just a wrapper for pose/prim/mesh of an isaac usd object
    """Wrapper class for USD object in Isaac Sim.

    Parameters
    ----------
    prim : UsdGeom.Mesh, optional
        Existing USD prim representing the mesh.
    pos : np.ndarray, optional
        Initial position of the mesh (default is origin).
    quat : np.ndarray, optional
        Initial orientation as a quaternion ``(w, x, y, z)`` (default is no rotation).
    prim_path : str, optional
        USD stage path for creating a new prim (used when ``prim`` is ``None``).
    vertices : np.ndarray, optional
        Vertex positions, shape ``(V, 3)``. Populates geometry on the prim.
    faces : np.ndarray, optional
        Triangle face indices, shape ``(F, 3)``. Must be provided with ``vertices``.

    NOTE
    ====
    This class supports multiple constructor patterns:

    +------+-----------+----------+-------+-------------------------------------+
    | prim | prim_path | vertices | faces | Action                              |
    +======+===========+==========+=======+=====================================+
    | given| ignored   | None     | None  | Wrap existing prim (reads points)   |
    +------+-----------+----------+-------+-------------------------------------+
    | given| ignored   | given    | given | Wrap prim, overwrite geometry       |
    +------+-----------+----------+-------+-------------------------------------+
    | None | given     | given    | given | Create prim at path, set geometry   |
    +------+-----------+----------+-------+-------------------------------------+
    | None | given     | None     | None  | Create empty prim (no geometry yet) |
    +------+-----------+----------+-------+-------------------------------------+
    | None | None      | given    | given | Create prim (auto path), set geom   |
    +------+-----------+----------+-------+-------------------------------------+
    | None | None      | None     | None  | Create empty prim (auto path)       |
    +------+-----------+----------+-------+-------------------------------------+

    Examples
    --------
    .. code-block:: python

        usd_mesh = USDMesh(prim, pos=pos, quat=quat)  # wrap existing prim

        usd_mesh = USDMesh(
            prim_path="/World/bunny",
            vertices=mesh.vertices, faces=mesh.faces,
            pos=np.array([0, 0, 1]), quat=np.array([1, 0, 0, 0]),
        )  # create from raw mesh data
        usd_mesh.set_smooth_normals()  # enable normals smoothing
    """

    _prim_counter = 0  # class-level counter for auto-generated prim paths
    _newton_viewer = None  # class-level cached Newton ViewerGL (or False if absent)
    _newton_mesh_counter = 0  # class-level counter for Newton mesh names

    def __init__(
        self,
        prim: UsdGeom.Mesh = None,  # pylint: disable=no-member
        pos: np.ndarray = None,
        quat: np.ndarray = None,
        prim_path: str = None,
        vertices: np.ndarray = None,
        faces: np.ndarray = None,
    ):
        """Initialize ``USDMesh`` given a prim, position, and orientation.
        Use ``prim_path`` if ``prim`` is ``None`` to create an empty prim at the given path.
        If ``vertices`` and ``faces`` are provided, populate the prim geometry."""

        self.__log_str_id = log_str_id(USDMesh)

        if pos is None:
            pos = np.array((0.0, 0.0, 0.0))
        if quat is None:
            quat = np.array((1.0, 0.0, 0.0, 0.0))

        if prim is None or (hasattr(prim, "IsValid") and not prim.IsValid()):
            stage = omni.usd.get_context().get_stage()
            if prim_path is None:
                prim_path = f"/World/usd_mesh_{USDMesh._prim_counter}"
                USDMesh._prim_counter += 1
            prim = UsdGeom.Mesh.Define(stage, prim_path)  # pylint: disable=no-member
            omni.log.warn(f"{self.__log_str_id}created empty USD prim at {prim_path}")
            self.prim = prim
            self.mesh = None  # empty prim has no points yet
        else:
            self.prim = prim
            self.mesh = np.array(self.prim.GetPointsAttr().Get())

        if vertices is not None and faces is not None:
            self.prim.GetPointsAttr().Set(vertices.tolist())
            self.prim.GetFaceVertexIndicesAttr().Set(faces.ravel().tolist())
            self.prim.GetFaceVertexCountsAttr().Set([3] * len(faces))
            self.mesh = np.array(vertices)

        self._pos = pos
        self._quat = (
            quat  # no changing pose once initialized other than w/ __set_usd_pose
        )
        self.stage = None
        self.fabric_prim = None
        self.__smooth_normals = False
        self.__fvi = None  # for caching
        self.__fvi_flat = None
        self.__npts = 0
        self._newton_mesh_name = None  # lazy: assigned on first Newton render
        self._newton_inst_name = None
        self._newton_color = None  # cached display color for Newton viewer

    @property
    def pos(self) -> np.ndarray:
        """Get position stored in this class (not necessarily
        the same as USD prim position if ``__set_usd_pose`` not used to update pose).

        Returns
        -------
        np.ndarray
            The current position of the USD mesh.
        """

        return self._pos

    @property
    def quat(self) -> np.ndarray:
        """Get orientation quaternion stored in this class (not necessarily
        the same as USD prim orientation if ``__set_usd_pose`` not used to update pose).

        Returns
        -------
        np.ndarray
            The current orientation of the USD mesh as a quaternion ``(w, x, y, z)``.
        """

        return self._quat

    def render_usd_mesh(self, new_mesh: np.ndarray = None):
        """Update the USD mesh points. Routes to either the Fabric/Kit path
        or the Newton GL viewer — they are mutually exclusive.

        Parameters
        ----------
        new_mesh : np.ndarray, optional
            New mesh points to update (default uses existing mesh data).
        """

        if new_mesh is not None:
            self.mesh = new_mesh

        if self.mesh is None:
            err_str = f"{self.__log_str_id}cannot render USD mesh: mesh data is None"
            omni.log.error(err_str)
            raise ValueError(err_str)

        # compute smooth normals on prim before fabric attachment
        if self.__smooth_normals:
            self.__update_normals(self.mesh)

        # resolve once which renderer to use
        if USDMesh._newton_viewer is None:
            USDMesh.__resolve_newton_viewer()

        if USDMesh._newton_viewer:
            self.__render_newton_viewer()
        else:
            self.__render_fabric()

    def __render_fabric(self):
        """Push mesh points via Fabric for the Kit visualizer."""
        if self.stage is None:
            self.stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        if self.fabric_prim is None:
            prim_candidate = self.stage.GetPrimAtPath(
                usdrt.Sdf.Path(str(self.prim.GetPath()))
            )
            # prim may not be in Fabric yet (newly created, not synced...). Wait until ready
            if not prim_candidate or not prim_candidate.HasAttribute("points"):
                return
            self.fabric_prim = prim_candidate

        if not self.fabric_prim.HasAttribute("Deformable"):  # enabling fabric
            self.fabric_prim.CreateAttribute(
                "Deformable", usdrt.Sdf.ValueTypeNames.PrimTypeTag, True
            )
            omni.log.info(
                f'{self.__log_str_id}set fabric attribute "Deformable" for '
                f"prim {self.prim.GetPath()}"
            )

        self.fabric_prim.GetAttribute("points").Set(
            usdrt.Vt.Vec3fArray(self.mesh.tolist())
        )

    @classmethod
    def __resolve_newton_viewer(cls):
        """Lazily find the Newton ViewerGL from ``SimulationContext`` visualizers."""

        if SimulationContext is None:
            cls._newton_viewer = False
            return
        sim = SimulationContext.instance()
        if sim is not None:
            for viz in getattr(sim, "visualizers", []):
                viewer = getattr(viz, "_viewer", None)
                if viewer is not None and hasattr(viewer, "log_mesh"):
                    cls._newton_viewer = viewer
                    return
        cls._newton_viewer = False  # no Newton viewer

    def __render_newton_viewer(self):
        """Push mesh geometry to the Newton GL viewer.

        Uses ``log_mesh``.
        """
        if self._newton_mesh_name is None:
            idx = USDMesh._newton_mesh_counter
            USDMesh._newton_mesh_counter += 1
            self._newton_mesh_name = f"/ipc/mesh_{idx}"
            self._newton_inst_name = f"/ipc/inst_{idx}"

        # read display color (retry each frame until authored)
        if self._newton_color is None:
            dc = self.prim.GetDisplayColorAttr().Get()
            if dc is not None and len(dc) > 0:
                c = dc[0]
                self._newton_color = wp.vec3(float(c[0]), float(c[1]), float(c[2]))

        fvi_raw = self.prim.GetFaceVertexIndicesAttr().Get()
        if fvi_raw is None or len(fvi_raw) == 0:
            return

        viewer = USDMesh._newton_viewer
        points = wp.array(np.asarray(self.mesh, dtype=np.float32), dtype=wp.vec3)
        indices = wp.array(np.array(fvi_raw, dtype=np.int32), dtype=wp.int32)
        viewer.log_mesh(
            self._newton_mesh_name,
            points,
            indices,
            backface_culling=False,
            hidden=True,
        )
        color = (
            self._newton_color
            if self._newton_color is not None
            else wp.vec3(0.8, 0.6, 0.3)
        )
        viewer.log_instances(
            self._newton_inst_name,
            self._newton_mesh_name,
            wp.array([wp.transform_identity()], dtype=wp.transform),
            wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3),
            wp.array([color], dtype=wp.vec3),
            wp.array([wp.vec4(0.5, 0.0, 0.0, 0.0)], dtype=wp.vec4),
        )

    @call_once
    def set_smooth_normals(self):
        """Enable smooth normals for this mesh. Must be called before the
        first ``render_usd_mesh()``.
        Normals recompute each frame in ``render_usd_mesh``."""

        # currently debugging, TODO check functionality
        # self.__smooth_normals = True
        # self.prim.GetSubdivisionSchemeAttr().Set("none")

    def __update_normals(self, pts: np.ndarray):
        """Recompute area-weighted vertex normals and set on the prim.
        Re-caches face indices if the vertex count changed (e.g. after wildmeshing)."""

        if self.__fvi is None or len(pts) != self.__npts:
            fvi = np.array(self.prim.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            self.__fvi = fvi
            self.__fvi_flat = fvi.ravel()
            self.__npts = len(pts)
            omni.log.info(
                f"{self.__log_str_id}smooth normals: cached {len(fvi)} faces, "
                f"{len(pts)} verts for {self.prim.GetPath()}"
            )

        fn = np.cross(
            pts[self.__fvi[:, 1]] - pts[self.__fvi[:, 0]],
            pts[self.__fvi[:, 2]] - pts[self.__fvi[:, 0]],
        )
        vn = np.zeros_like(pts)
        for i in range(3):
            np.add.at(vn, self.__fvi[:, i], fn)
        norms = np.linalg.norm(vn, axis=1, keepdims=True)
        vn /= np.where(norms == 0, 1.0, norms)

        normals_list = vn[self.__fvi_flat].tolist()
        self.prim.GetNormalsAttr().Set(normals_list)
        self.prim.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        self.prim.GetSubdivisionSchemeAttr().Set("none")
