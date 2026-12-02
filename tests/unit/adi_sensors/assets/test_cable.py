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

Unit tests for Cable asset.
"""

# pylint: disable=protected-access,redefined-outer-name
# disabling protected-access to allow testing of internal methods
# disabling redefined-outer-name as pytest fixtures are injected as parameters

import sys
from unittest.mock import patch, MagicMock
import pytest
import numpy as np

# mock modules before import cable module
sys.modules["uipc"] = MagicMock()
sys.modules["uipc.geometry"] = MagicMock()
sys.modules["pxr"] = MagicMock()

# pylint: disable=wrong-import-position
# import after mocking modules
from adi_sensors.assets.cable import CableCfg, VolumetricIpcCable  # type: ignore
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (  # type: ignore
    CableConstitution,
)
from adi_sensors.tactile.surrogate_physics.ipc.mesh_settings import CableResolution  # type: ignore


@pytest.fixture
def cable_cfg(request):
    """Fixture to create a ``CableCfg`` instance for testing."""

    params = {
        "length": 1.0,
        "radius": 0.05,
        "material": "TestMaterial",
        "position": (0.0, 0.0, 0.0),
        "orientation": (1.0, 0.0, 0.0, 0.0),
        "radial_subdivisions": 6,
        "height_subdivisions": 6,
    }

    if hasattr(request, "param"):
        params.update(request.param)

    return CableCfg(
        length=params["length"],
        radius=params["radius"],
        material=params["material"],
        position=params["position"],
        orientation=params["orientation"],
        mesh_resolution=CableResolution(
            radial_subdivisions=params["radial_subdivisions"],
            height_subdivisions=params["height_subdivisions"],
        ),
    )


class TestVolumetricIpcCable:
    """Test cases for ``VolumetricIpcCable`` class."""

    def test_initialization(self, cable_cfg):
        """Test that ``NeohookeanIpcCable`` initializes without error"""

        VolumetricIpcCable(cable_cfg)

    def test_create_volumetric_mesh_cylinder(self, cable_cfg):
        """Test that the tetrahedral mesh is created without error and with expected
        dimensions.
        """

        cable = VolumetricIpcCable(cable_cfg)
        vertices, elements = (
            cable._VolumetricIpcCable__create_volumetric_mesh_cylinder()
        )
        assert vertices.shape[1] == 3  # vertices are 3D points
        assert elements.shape[1] == 4  # elements are tetrahedra

    @pytest.mark.parametrize(
        "cable_cfg",
        [
            (
                {
                    "radius": 1.0,
                    "length": 1.0,
                    "radial_subdivisions": 10,
                    "height_subdivisions": 10,
                }
            ),
            (
                {
                    "radius": 2.0,
                    "length": 5.0,
                    "radial_subdivisions": 25,
                    "height_subdivisions": 100,
                }
            ),
            (
                {
                    "radius": 1e-3,
                    "length": 1e-3,
                    "radial_subdivisions": 50,
                    "height_subdivisions": 50,
                }
            ),
        ],
        indirect=["cable_cfg"],
    )
    def test_create_volumetric_mesh_cylinder_element_volume(self, cable_cfg):
        """Test that the tetrahedral elements have positive volume."""

        cable = VolumetricIpcCable(cable_cfg)
        vertices, elements = (
            cable._VolumetricIpcCable__create_volumetric_mesh_cylinder()
        )

        total = 0.0
        for elem in elements:
            v0, v1, v2, v3 = vertices[elem]
            # signed volume: the elements are positively oriented
            vol = np.dot(v1 - v0, np.cross(v2 - v0, v3 - v0)) / 6.0
            assert vol > 0.0
            total += vol

        # the tetrahedra fill the prism over the regular polygon of the ring
        n_r = cable_cfg.mesh_resolution.radial_subdivisions
        area = 0.5 * n_r * cable_cfg.radius**2 * np.sin(2 * np.pi / n_r)
        assert np.isclose(total, area * cable_cfg.length)

    @pytest.mark.parametrize(
        "cable_cfg,nominal_radius",
        [
            (
                {
                    "radius": 1.0,
                    "length": 1.0,
                    "radial_subdivisions": 10,
                    "height_subdivisions": 10,
                },
                1.0,
            ),
            (
                {
                    "radius": 0.5,
                    "length": 5.0,
                    "radial_subdivisions": 25,
                    "height_subdivisions": 100,
                },
                0.5,
            ),
            (
                {
                    "radius": 1e-3,
                    "length": 1e-3,
                    "radial_subdivisions": 50,
                    "height_subdivisions": 50,
                },
                1e-3,
            ),
        ],
        indirect=["cable_cfg"],
    )
    def test_create_volumetric_mesh_cylinder_surface_no_protrusions(  # pylint: disable=too-many-locals
        self, cable_cfg, nominal_radius
    ):
        """Test that the protrusion check logic validates vertices
        lying on a cylindrical surface with no protrusions beyond tolerance.
        Uses synthetic cylinder.
        """

        # gen. synthetic cylinder vertices w/ given radius
        n_slices = 5
        n_pts_per_slice = 12
        length = cable_cfg.length
        verts = []
        for i in range(n_slices):
            z = -length / 2 + i * length / (n_slices - 1)
            for j in range(n_pts_per_slice):
                theta = 2 * np.pi * j / n_pts_per_slice
                verts.append(
                    [nominal_radius * np.cos(theta), nominal_radius * np.sin(theta), z]
                )
            # add interior point
            verts.append([0.0, 0.0, z])
        vertices = np.array(verts)

        unique_z = np.unique(vertices[:, 2])
        tolerance = nominal_radius * 0.0001
        for z in unique_z:
            slice_points = vertices[np.isclose(vertices[:, 2], z)]
            distances = np.sqrt(slice_points[:, 0] ** 2 + slice_points[:, 1] ** 2)
            test_dist_idx = np.argwhere(distances >= nominal_radius).flatten()
            if len(test_dist_idx) > 0:
                assert abs(distances[test_dist_idx].max() - nominal_radius) < tolerance

    @pytest.mark.parametrize(
        "cable_cfg,expected_position",
        [
            ({"radius": 1.0, "length": 1.0, "position": (0, 0, 0)}, (0, 0, 0)),
            (
                {"radius": 0.5, "length": 5.0, "position": (-1, 2.5, 3.0)},
                (-1, 2.5, 3.0),
            ),
            (
                {"radius": 1e-3, "length": 1e-3, "position": (1e3, -1e3, 1e3)},
                (1e3, -1e3, 1e3),
            ),
        ],
        indirect=["cable_cfg"],
    )
    def test_apply_transformations_translation(self, cable_cfg, expected_position):
        """Test that the vertex transformations (translation) are applied correctly."""

        cable = VolumetricIpcCable(cable_cfg)

        # zero-centered vertices (centroid shift equals pos!)
        mock_vertices = np.array(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ]
        )

        with patch.object(
            cable, "_VolumetricIpcCable__create_rotation_matrix", return_value=np.eye(3)
        ):
            transformed_vertices = cable._VolumetricIpcCable__apply_transformations(
                mock_vertices
            )
            centroid = transformed_vertices.mean(axis=0)
            assert np.allclose(centroid, expected_position, atol=1e-10)

    @pytest.mark.parametrize(
        "cable_cfg,vertices_rotated",
        [
            (
                {"orientation": (1, 0, 0, 0)},
                np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),  # no rotation
            ),
            (
                {"orientation": (0.7071, 0, 0, 0.7071)},
                np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),  # 90 deg about Z
            ),
            (
                {"orientation": (0.7071, 0.7071, 0, 0)},
                np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),  # 90 deg about X
            ),
            (
                {"orientation": (0.7071, 0, 0.7071, 0)},
                np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),  # 90 deg about Y
            ),
        ],
        indirect=["cable_cfg"],
    )
    def test_apply_transformations_rotation_origin(self, cable_cfg, vertices_rotated):
        """Test that the vertex transformations (rotation) are applied correctly.
        Vertices are centered about origin for this test.
        """

        vertices = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        cable = VolumetricIpcCable(cable_cfg)
        transformed_vertices = cable._VolumetricIpcCable__apply_transformations(
            vertices
        )
        print(transformed_vertices)
        assert np.allclose(transformed_vertices, vertices_rotated, atol=1e-6)

    @pytest.mark.parametrize(
        "cable_cfg,vertices_rotated",
        [
            (
                {"orientation": (1, 0, 0, 0)},
                np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]]),  # no rotation
            ),
            (
                {"orientation": (0.7071, 0, 0, 0.7071)},
                np.array([[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),  # 90 deg about Z
            ),
            (
                {"orientation": (0.7071, 0.7071, 0, 0)},
                np.array([[1.0, 0.0, 1.0], [1.0, 0.0, -1.0]]),  # 90 deg about X
            ),
            (
                {"orientation": (0.7071, 0, 0.7071, 0)},
                np.array([[0.0, 1.0, -1.0], [0.0, -1.0, -1.0]]),  # 90 deg about Y
            ),
        ],
        indirect=["cable_cfg"],
    )
    def test_apply_transformations_rotation_offset(self, cable_cfg, vertices_rotated):
        """Test that the vertex transformations (rotation) are applied correctly.
        Vertices are offset from origin (unit distance from origin) for this test.
        """
        vertices = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]])
        cable = VolumetricIpcCable(cable_cfg)
        transformed_vertices = cable._VolumetricIpcCable__apply_transformations(
            vertices
        )
        print(transformed_vertices)
        assert np.allclose(transformed_vertices, vertices_rotated, atol=1e-6)

    @patch("adi_sensors.assets.cable.IPCObject")
    @patch("adi_sensors.assets.cable.USDMesh")
    @patch("adi_sensors.assets.cable.load_constitution")
    @patch.object(VolumetricIpcCable, "create_usd_cable")
    @patch.object(VolumetricIpcCable, "_VolumetricIpcCable__create_surrogate_mesh")
    def test_create_ipc_object_logical_flow(
        self,
        mock_create_surrogate,
        mock_create_usd,
        mock_load_constitution,
        mock_usd_mesh,
        mock_ipc_object,
        cable_cfg,
    ):
        """Test the logical flow of ``create_ipc_object`` method."""

        cable = VolumetricIpcCable(cable_cfg)

        # assign return value to mocked objects/methods
        prim_path = "/test/cable"
        mock_create_usd.return_value = "mock_prim"

        mock_usd_mesh_instance = mock_usd_mesh.return_value
        mock_usd_mesh_instance.mesh = np.array([[1, 2, 3], [4, 5, 6]])

        mock_surrogate_mesh = "mock_surrogate"
        mock_create_surrogate.return_value = mock_surrogate_mesh

        mock_constitution = "mock_constitution"
        mock_load_constitution.return_value = mock_constitution

        # call the method under test and check logical flow
        result = cable.create_ipc_object(prim_path=prim_path)

        mock_create_usd.assert_called_once_with(prim_path)
        mock_create_surrogate.assert_called_once()
        mock_load_constitution.assert_called_once_with(cable_cfg.material)
        mock_ipc_object.assert_called_once_with(
            usd_mesh=mock_usd_mesh_instance,
            constit=mock_constitution,
            surrogate_mesh=mock_surrogate_mesh,
        )

        # verify the method returns the IPCObject instance
        assert result == mock_ipc_object.return_value

    @patch("adi_sensors.assets.cable.tetmesh")
    @patch("adi_sensors.assets.cable.IPCMesh")
    @patch.object(
        VolumetricIpcCable, "_VolumetricIpcCable__create_volumetric_mesh_cylinder"
    )
    @patch.object(VolumetricIpcCable, "_VolumetricIpcCable__apply_transformations")
    def test_create_surrogate_mesh_logical_flow(  # pylint: disable=too-many-locals
        self,
        mock_apply_transforms,
        mock_create_volumetric,
        mock_ipc_mesh,
        mock_tetmesh,
        cable_cfg,
    ):
        """Test the logical flow of ``_create_surrogate_mesh`` method.

        Verify:
            ``create_volumetric_mesh_cylinder`` is called
            ``apply_transformations`` is applied to ``vertices``
            ``tetmesh`` is called with ``vertices``, ``elements`` and assigned to
            ``surrogate_mesh.mesh``
        """

        cable = VolumetricIpcCable(cable_cfg)

        # set up mock return values
        original_vertices = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64
        )
        elements = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32)
        mock_create_volumetric.return_value = (original_vertices, elements)

        transformed_vertices = np.array(
            [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype=np.float64
        )
        mock_apply_transforms.return_value = transformed_vertices

        mock_tetmesh_instance = "mock_tetmesh"
        mock_tetmesh.return_value = mock_tetmesh_instance

        mock_surrogate_mesh = mock_ipc_mesh.return_value

        # call the method under test & verify logical flow
        result = cable._VolumetricIpcCable__create_surrogate_mesh()

        mock_create_volumetric.assert_called_once()
        mock_apply_transforms.assert_called_once_with(original_vertices)

        expected_vertices = np.ascontiguousarray(transformed_vertices, dtype=np.float64)
        expected_elements = np.ascontiguousarray(elements, dtype=np.int32).reshape(
            -1, 4
        )

        mock_tetmesh.assert_called_once()
        call_args = mock_tetmesh.call_args[0]
        np.testing.assert_array_equal(call_args[0], expected_vertices)
        np.testing.assert_array_equal(call_args[1], expected_elements)

        assert mock_surrogate_mesh.mesh == mock_tetmesh_instance
        assert result == mock_surrogate_mesh

    def test_create_ipc_object_error(self, cable_cfg):
        """Test error when both ``prim`` and ``prim_path`` are ``None``."""

        cable = VolumetricIpcCable(cable_cfg)

        with pytest.raises(
            ValueError, match="Either prim or prim_path must be provided"
        ):
            cable.create_ipc_object(prim_path=None, prim=None)

    @patch("adi_sensors.assets.cable.omni")
    @patch("adi_sensors.assets.cable.UsdGeom")
    def test_create_usd_cable(self, mock_usdgeom, mock_omni, cable_cfg):
        """Test ``create_usd_cable`` method."""

        cable = VolumetricIpcCable(cable_cfg)

        # mock the USD stage, mesh creation
        mock_stage = mock_omni.usd.get_context.return_value.get_stage.return_value
        mock_mesh = mock_usdgeom.Mesh.Define.return_value

        result = cable.create_usd_cable("/test/path", (1, 0, 0))

        mock_usdgeom.Mesh.Define.assert_called_once_with(mock_stage, "/test/path")
        mock_mesh.GetDisplayColorAttr.return_value.Set.assert_called_once_with(
            [(1, 0, 0)]
        )
        assert result == mock_mesh

    @patch("adi_sensors.assets.cable.label_surface")
    @patch("adi_sensors.assets.cable.linemesh")
    @patch("adi_sensors.assets.cable.IPCMesh")
    @patch.object(VolumetricIpcCable, "_VolumetricIpcCable__apply_transformations")
    def test_create_linemesh_cable(
        self,
        mock_apply_transforms,
        mock_ipc_mesh,
        mock_linemesh,
        mock_label_surface,
        cable_cfg,
    ):
        """Test ``__create_linemesh_cable`` creates a 1D ``linemesh`` with correct structure."""

        cable = VolumetricIpcCable(cable_cfg)
        n_verts = cable_cfg.mesh_resolution.height_subdivisions + 1

        # mock apply_transformations to return vertices unchanged
        mock_apply_transforms.side_effect = lambda v: v

        mock_surrogate = mock_ipc_mesh.return_value
        mock_linemesh.return_value = "mock_linemesh"

        result = cable._VolumetricIpcCable__create_linemesh_cable()

        # verify apply_transformations was called with correct shape
        call_args = mock_apply_transforms.call_args[0][0]
        assert call_args.shape == (n_verts, 3)

        # verify linemesh was called with vertices and edges
        mock_linemesh.assert_called_once()
        lm_verts, lm_edges = mock_linemesh.call_args[0]
        assert lm_verts.shape == (n_verts, 3)
        assert lm_edges.shape == (n_verts - 1, 2)

        # edges should be consecutive pairs
        for i in range(n_verts - 1):
            assert lm_edges[i, 0] == i
            assert lm_edges[i, 1] == i + 1

        mock_label_surface.assert_called_once_with(mock_surrogate.mesh)

        # tube params stored on surrogate mesh
        assert mock_surrogate._tube_radius == cable_cfg.radius
        assert (
            mock_surrogate._tube_radial_subdivisions
            == cable_cfg.mesh_resolution.radial_subdivisions
        )
        assert result == mock_surrogate

    @patch.object(VolumetricIpcCable, "_VolumetricIpcCable__create_linemesh_cable")
    def test_create_surrogate_mesh_cable_constitution(
        self, mock_create_linemesh, cable_cfg
    ):
        """Test ``__create_surrogate_mesh`` dispatches to ``linemesh`` for ``CableConstitution``."""

        cable = VolumetricIpcCable(cable_cfg)
        mock_cable_constit = MagicMock(spec=CableConstitution)
        mock_create_linemesh.return_value = "mock_linemesh_result"

        result = cable._VolumetricIpcCable__create_surrogate_mesh(mock_cable_constit)

        mock_create_linemesh.assert_called_once()
        assert result == "mock_linemesh_result"
