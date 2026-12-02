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

from typing import Tuple, Optional
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from uipc.geometry import tetmesh, linemesh, label_surface  # type: ignore
from pxr import UsdGeom  # type: ignore
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    Constitution,
    load_constitution,
    CableConstitution,
)
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.mesh_settings import CableResolution
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh
from adi_sensors.utils import omni


# Disabling too-many-instance-attributes for dataclass as many fields are necessary
# pylint: disable=too-many-instance-attributes
@dataclass
class CableCfg:
    """Configuration dataclass for flexible cable model parameters.

    Parameters
    ----------
    length : float
        Length of the cable in meters.
    radius : float
        Radius of the cable in meters.
    material : str
        Material name for constitution.
    position : Tuple[float, float, float]
        Initial position of the cable centroid as a tuple of ``(x, y, z)`` coordinates in meters.
    orientation : Tuple[float, float, float, float]
        Initial orientation of the cable as a quaternion tuple ``(w, x, y, z)``.
    mesh_resolution : CableResolution
        Mesh resolution settings for tetrahedralization.
    """

    length: float
    radius: float
    material: str
    position: Tuple[float, float, float]
    orientation: Tuple[float, float, float, float]
    mesh_resolution: CableResolution = None

    def __post_init__(self):
        if self.mesh_resolution is None:
            self.mesh_resolution = CableResolution()


class VolumetricIpcCable:
    """Flexible cable model for IPC simulation.
    Supports both volumetric (``tetmesh``) and 1D (``linemesh``) representations
    depending on the constitution type:
    - ``NeoHookean``: tetrahedral volumetric cylinder mesh
    - ``Cable`` (``HookeanSpring`` + ``KirchhoffRodBending``): 1D edge/line mesh

    Parameters
    ----------
    cfg : CableCfg
        Configuration dataclass containing cable parameters.
    """

    def __init__(self, cfg: CableCfg):
        """Initialize the IPC cable given configuration data."""

        self._cfg = cfg

    def create_usd_cable(
        self, prim_path: str, color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> Optional["UsdGeom.Mesh"]:
        """Create a USD mesh primitive representing a cable with tessellated cylinder geometry.
        Generates a cable mesh by creating a tessellated cylinder and defining it
        as a USD Mesh primitive in the current stage. The cable is rendered with the specified
        ``color``. If Nvidia Omniverse is not available, a warning is logged.

        Parameters
        ----------
        prim_path : str
            The USD path where the cable primitive will be created (e.g., ``'/World/cable'``).
        color : Tuple[float, float, float], optional
            RGB color values for the cable, each in range ``[0.0, 1.0]``
            (default is ``(0.0, 0.0, 0.0)``).

        Returns
        -------
        UsdGeom.Mesh or None
            The created USD Mesh primitive if Omniverse is available, ``None`` otherwise.
        """
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            omni.log.warn("Cannot create USD cable: Omniverse stage not available.")
            return None
        cable_prim = UsdGeom.Mesh.Define(stage, prim_path)  # pylint: disable=no-member
        # disabled warning as UsdGeom.Mesh cannot be accessed by typechecker

        cable_prim.GetDisplayColorAttr().Set([color])

        return cable_prim

    def create_ipc_object(
        self, prim_path: Optional[str] = None, prim: Optional["UsdGeom.Mesh"] = None
    ) -> Optional["IPCObject"]:
        """Create an ``IPCobject`` from a USD mesh.
        This method initializes an ``IPCObject`` by either loading or creating a USD cable mesh,
        applying transformations, and configuring material properties. The ``IPCObject`` can be
        used for physics simulation with contact handling.
        Raises ``ValueError``: If both ``prim`` and ``prim_path`` are ``None``.

        Parameters
        ----------
        prim_path : str, optional
            The USD primitive path where the cable mesh should be created.
            Used only if ``prim`` is not provided. Defaults to ``None``.
        prim : UsdGeom.Mesh, optional
            An existing USD mesh primitive to use directly. If not provided,
            a new mesh will be created at ``prim_path``.

        Returns
        -------
        IPCObject
            An IPC object configured with the USD mesh, material constitution,
            and surrogate mesh for physics simulation.

        """

        if prim is None and prim_path is None:
            raise ValueError("Either prim or prim_path must be provided.")

        if prim is None:
            prim = self.create_usd_cable(prim_path)

        usd_mesh = USDMesh(
            prim,
            pos=np.array(self._cfg.position),
            quat=np.array(self._cfg.orientation),
        )
        # usd_mesh.mesh = self.__apply_transformations(usd_mesh.mesh)
        constit = load_constitution(self._cfg.material)
        surrogate_mesh = self.__create_surrogate_mesh(constit)

        ipc_object = IPCObject(
            usd_mesh=usd_mesh,
            constit=constit,
            surrogate_mesh=surrogate_mesh,
        )
        return ipc_object

    def __create_volumetric_mesh_cylinder(self) -> Tuple[np.ndarray, np.ndarray]:
        """Create a structured tetrahedral mesh of the cylinder, along Z and centered
        at the origin. Each slice is an axis vertex followed by a ring of
        ``radial_subdivisions`` vertices; each wedge between two slices is 3 tetrahedra.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            A tuple containing the vertices and tetrahedral elements of the cylinder mesh.
        """

        n_r = self._cfg.mesh_resolution.radial_subdivisions
        n_h = self._cfg.mesh_resolution.height_subdivisions

        theta = 2 * np.pi * np.arange(n_r) / n_r
        ring = self._cfg.radius * np.column_stack([np.cos(theta), np.sin(theta)])
        slice_xy = np.vstack([[0.0, 0.0], ring])  # axis vertex, then the ring
        z = np.linspace(-self._cfg.length / 2, self._cfg.length / 2, n_h + 1)
        cylinder_vertices = np.column_stack(
            [np.tile(slice_xy, (n_h + 1, 1)), np.repeat(z, n_r + 1)]
        )

        # wedge (c, a, b) on a slice and the same one on the next slice (+ step)
        step = n_r + 1
        c = np.zeros(n_r, dtype=int)
        a = np.arange(1, n_r + 1)
        b = np.roll(a, -1)
        wedges = np.concatenate(
            [
                np.column_stack([c, a, b, b + step]),
                np.column_stack([c, a, b + step, a + step]),
                np.column_stack([c, a + step, b + step, c + step]),
            ]
        )
        cylinder_elements = np.concatenate([wedges + i * step for i in range(n_h)])
        return cylinder_vertices, cylinder_elements

    def __create_surrogate_mesh(self, constit: Constitution = None) -> IPCMesh:
        """Create the ``IPCMesh`` surrogate physics mesh for the cable.
        For ``CableConstitution``, creates a 1D ``linemesh`` (centerline edges).
        For other constitutions (e.g., ``NeoHookean``), creates a volumetric
        tetrahedral cylinder mesh.

        Parameters
        ----------
        constit : Constitution
              The material constitution. Determines mesh type.

        Returns
        -------
        IPCMesh
            The created surrogate mesh for IPC simulation.
        """

        if isinstance(constit, CableConstitution):
            return self.__create_linemesh_cable()

        vertices, elements = self.__create_volumetric_mesh_cylinder()
        vertices = self.__apply_transformations(vertices)
        surrogate_mesh = IPCMesh()

        # prepare ipc mesh for libuipc
        vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        elements = np.ascontiguousarray(elements, dtype=np.int32).reshape(-1, 4)
        surrogate_mesh.mesh = tetmesh(vertices, elements)
        return surrogate_mesh

    def __create_linemesh_cable(self) -> IPCMesh:
        """Create a 1D ``linemesh`` for ``CableConstitution``.
        Generates a straight centerline with vertices along the cable length
        and edge connectivity between consecutive vertices.

        Returns
        -------
        IPCMesh
            Surrogate mesh containing a ``linemesh``.
        """

        n_verts = self._cfg.mesh_resolution.height_subdivisions + 1
        vertices = np.zeros((n_verts, 3), dtype=np.float64)
        for i in range(n_verts):
            # distribute vertices along Z axis, centered at origin
            vertices[i, 2] = i * self._cfg.length / (n_verts - 1) - self._cfg.length / 2

        # edge connectivity: [0,1], [1,2], ..., [n-2, n-1]
        edges = np.array([[i, i + 1] for i in range(n_verts - 1)], dtype=np.int32)

        # apply rotation and translation
        vertices = self.__apply_transformations(vertices)
        vertices = np.ascontiguousarray(vertices, dtype=np.float64)

        surrogate_mesh = IPCMesh()
        surrogate_mesh.mesh = linemesh(vertices, edges)
        label_surface(surrogate_mesh.mesh)

        # store tube params for USD visualization in ipcobject
        surrogate_mesh._tube_radius = (  # pylint: disable=protected-access
            self._cfg.radius
        )
        # disabled protected access warning for optimization
        surrogate_mesh._tube_radial_subdivisions = (  # pylint: disable=protected-access
            self._cfg.mesh_resolution.radial_subdivisions
        )

        return surrogate_mesh

    def __create_rotation_matrix(self) -> np.ndarray:
        """Create rotation matrix from cable orientation quaternion.

        Returns
        -------
        np.ndarray
            A 3x3 rotation matrix corresponding to the cable's orientation.
        """
        # (w,x,y,z) --> (x,y,z,w) for scipy
        return Rotation.from_quat(np.roll(self._cfg.orientation, -1)).as_matrix()

    def __apply_transformations(self, vertices: np.ndarray) -> np.ndarray:
        """Apply rotation and translation to ``vertices`` based on cable configuration.

        Parameters
        ----------
        vertices : np.ndarray
            The ``vertices`` to transform.

        Returns
        -------
        np.ndarray
            The transformed ``vertices``.
        """
        rot = self.__create_rotation_matrix()
        return (vertices @ rot.T) + np.array(self._cfg.position)
