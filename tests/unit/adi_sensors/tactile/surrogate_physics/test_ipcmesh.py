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

Unit tests for ``IPCMesh``.
"""

from unittest.mock import MagicMock, Mock, patch
import tempfile
import os
import struct
import numpy as np
import pytest
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh  # type: ignore


class TestIPCMesh:
    """Test cases for ``IPCMesh``."""

    def test_init_defaults(self):
        """Test ``IPCMesh`` default init."""

        mesh = IPCMesh()

        assert mesh.mesh is None
        assert mesh.constraints is None
        assert mesh.ipc_scene is None

    def test_init_with_values(self):
        """Test ``IPCMesh`` init with values."""

        mock_mesh = MagicMock()
        mock_constraints = MagicMock()
        mock_scene = MagicMock()
        mock_scene_object = MagicMock()
        pos = np.array([1.0, 2.0, 3.0])
        quat = np.array([0.995, 0.0, 0.0, 0.1])

        mesh = IPCMesh(
            ipc_mesh=mock_mesh,
            ipc_constraints=mock_constraints,
            ipc_scene=mock_scene,
            ipc_scene_object=mock_scene_object,
            pos=pos,
            quat=quat,
        )

        assert mesh.mesh == mock_mesh
        assert mesh.constraints == mock_constraints
        assert mesh.ipc_scene == mock_scene
        assert mesh.ipc_scene_object == mock_scene_object
        assert np.allclose(mesh.pos, pos)
        assert np.allclose(mesh.quat, quat)

    def test_quat_property(self):
        """Test ``quat`` property getter."""

        quat = np.array([0.9, 0.1, 0.2, 0.3])
        mesh = IPCMesh(quat=quat)

        retrieved_quat = mesh.quat
        assert np.allclose(retrieved_quat, quat)

    # many local variables needed for mocking
    def test_update_surrogate_mesh_from_usd(self):  # pylint: disable=too-many-locals
        """Test ``update_surrogate_mesh_from_usd`` method."""

        mesh = IPCMesh()

        # mock dependencies
        mock_articulation = Mock()
        mock_articulation.find_bodies.return_value = ([0], ["test_link"])
        mock_articulation.data.body_pos_w = np.array(
            [[[1.0, 2.0, 3.0]]]
        )  # 3D array: [batch, body, xyz]
        mock_articulation.data.body_quat_w = np.array(
            [[[1.0, 0.0, 0.0, 0.0]]]
        )  # 3D array: [batch, body, quat] identity in Isaac Lab (w,x,y,z)
        mock_info = Mock()
        mock_info.dt = 0.01

        # mock the ipc_scene_object and geometry
        mock_geo_slot = Mock()
        mock_geometry = Mock()
        mock_vertices = Mock()
        mock_aim_pos = Mock()
        mock_is_const = Mock()

        mock_geo_slot.geometry.return_value = mock_geometry
        mock_geometry.vertices.return_value = mock_vertices
        mock_vertices.find.side_effect = lambda attr: (
            mock_aim_pos if attr == "aim_position" else mock_is_const
        )

        # make geo_slots() return a list-like mock
        mock_geo_slot_from_info = Mock()
        mock_geo_slot_from_info.geometry.return_value = mock_geometry
        mock_info.geo_slots.return_value = [mock_geo_slot_from_info]

        mesh.ipc_scene = Mock()
        mesh.ipc_scene_object = [mock_geo_slot]

        # mock the mesh object to avoid NoneType error
        mock_mesh = Mock()
        # pylint: disable=no-member
        mock_mesh.positions.return_value.view.return_value = np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        )
        mesh.mesh = mock_mesh

        # mock positions from articulation
        mock_positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.view"
        ) as mock_view, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"
        ) as mock_omni, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.Gf"
        ) as mock_gf:

            # setup view mock to support item assignment
            mock_view_obj = np.zeros(
                (2, 3, 1)
            )  # use actual array to support assignment
            mock_view.return_value = mock_view_obj

            # setup Gf mock classes for quaternion and matrix types
            class MockQuatd:  # pylint: disable=too-few-public-methods
                """Stub Quatd type for isinstance checks."""

                def __init__(self, *args):
                    pass

            class MockQuatf:  # pylint: disable=too-few-public-methods
                """Stub Quatf type for isinstance checks."""

                def __init__(self, *args):
                    pass

            mock_gf.Quatd = MockQuatd
            mock_gf.Quatf = MockQuatf
            # mock Rotation and Matrix3d used by _get_rotation_matrix
            mock_matrix3d = Mock()
            mock_matrix3d.__array__ = Mock(return_value=np.eye(3))
            mock_gf.Matrix3d.return_value = mock_matrix3d
            mock_gf.Rotation.return_value = Mock()

            # setup _pos and _rest_positions to have some test data
            mesh._pos = mock_positions  # pylint: disable=protected-access
            mesh._rest_positions = (  # pylint: disable=protected-access
                mock_positions.copy()
            )
            # protected access needed to set up test

            mesh.update_surrogate_mesh_from_usd(
                target_articulation=mock_articulation,
                target_link_name="test_link",
                info=mock_info,
            )

            # verify calls were made
            mock_geometry.vertices.assert_called()
            mock_omni.log.info.assert_called()

    def test_get_geometry(self):
        """Test ``get_geometry`` method."""

        mesh = IPCMesh()

        # mock the scene and geometry slot
        mock_geo_slot = Mock()
        mock_geometry = Mock()
        mock_geo_slot.geometry.return_value = mock_geometry

        mesh.ipc_scene = Mock()
        mesh.ipc_scene.geometries.return_value.find.return_value = (mock_geo_slot, None)

        result = mesh.get_geometry()

        assert result == mock_geometry
        mesh.ipc_scene.geometries.assert_called_once()
        mesh.ipc_scene.geometries.return_value.find.assert_called_once_with(
            mesh.mesh_id
        )

    def test_mesh_properties_from_init(self):
        """Test that mesh properties are properly set from initialization."""

        mock_ipc_mesh = Mock()
        pos = np.array([10.0, 20.0, 30.0])
        quat = np.array([0.5, 0.5, 0.5, 0.5])

        mesh = IPCMesh(ipc_mesh=mock_ipc_mesh, pos=pos, quat=quat)

        # test the mesh property
        assert mesh.mesh == mock_ipc_mesh

        # test that _pos and _quat are set correctly
        assert np.allclose(mesh._pos, pos)  # pylint: disable=protected-access
        assert np.allclose(mesh._quat, quat)  # pylint: disable=protected-access

    def test_cannot_provide_both_file_path_and_ipc_mesh(self):
        """Test that providing both ``file_path`` and ``ipc_mesh`` raises ``ValueError``."""

        with pytest.raises(ValueError, match="cannot provide both"):
            IPCMesh(file_path="test.msh", ipc_mesh=Mock())

    @patch(
        "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.IPCMesh._IPCMesh__load_from_msh_file"
    )
    def test_init_with_file_path(self, mock_load):
        """Test ``IPCMesh`` initialization with ``file_path`` calls ``__load_from_msh_file``."""
        mock_load.return_value = Mock()

        IPCMesh(file_path="test.msh")

        mock_load.assert_called_once_with("test.msh", recenter_mesh=True)

    # pylint: disable=protected-access
    # protected access needed to mock internal method
    def test_parse_msh_ascii(self):
        """Test ``_parse_msh_ascii`` parses ASCII MSH 2.2 format."""

        mesh = IPCMesh()
        content = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
3
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.5 1.0 0.0
$EndNodes
$Elements
1
1 2 0 1 2 3
$EndElements
"""
        vertices, elements = mesh._IPCMesh__parse_msh_ascii(content, elem_type=2)
        assert vertices.shape == (3, 3)
        assert elements.shape == (1, 3)

    def test_load_from_msh_file_missing_header(self):
        """Test ``__load_from_msh_file`` raises error for missing header."""

        mesh = IPCMesh()
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".msh", delete=False) as f:
            f.write(b"invalid content")
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="missing.*MeshFormat"):
                mesh._IPCMesh__load_from_msh_file(temp_path)
        finally:
            os.unlink(temp_path)

    def test_parse_msh_binary(self):
        """Test ``_parse_msh_binary`` parses binary MSH format."""

        mesh = IPCMesh()
        # Build minimal binary MSH content
        content = b"$MeshFormat\n2.2 1 8\n"
        content += struct.pack("<i", 1)  # endian check
        content += b"\n$EndMeshFormat\n"
        content += b"$Nodes\n2\n"
        # 2 nodes: id(int32) + x,y,z(float64 each)
        content += struct.pack("<iddd", 1, 0.0, 0.0, 0.0)
        content += struct.pack("<iddd", 2, 1.0, 0.0, 0.0)
        content += b"$EndNodes\n"
        content += b"$Elements\n1\n"
        # element header: type=4(tet), count=1, tags=0
        content += struct.pack("<iii", 4, 1, 0)
        # element: id + 4 node indices
        content += struct.pack("<iiiii", 1, 1, 2, 1, 2)
        content += b"$EndElements\n"

        vertices, elements = mesh._IPCMesh__parse_msh_binary(
            content, target_elem_type=4
        )
        assert vertices.shape == (2, 3)
        assert len(elements) == 1

    # pylint: disable=protected-access
    # protected access needed to test internal func.
    def test_get_rotation_matrix_array_quat(self):
        """Test ``__get_rotation_matrix`` with array quaternion (else branch)."""

        class _Quatd:  # pylint: disable=too-few-public-methods
            """Stub type for ``isinstance`` + construction."""

            def __init__(self, *args):
                pass

        quat = np.array([1.0, 0.0, 0.0, 0.0])
        mesh = IPCMesh(quat=quat)

        mock_mat = Mock(__array__=Mock(return_value=np.eye(3)))
        with patch("adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.Gf") as mock_gf:
            mock_gf.Quatd = _Quatd
            mock_gf.Quatf = type("Quatf", (), {"__init__": lambda s, *a: None})
            mock_gf.Matrix3d.return_value = mock_mat
            mock_gf.Rotation.return_value = Mock()

            result = mesh._IPCMesh__get_rotation_matrix()
            assert result.shape == (3, 3)

    def test_transform_raises_without_constitution(self):
        """Test ``transform()`` raises ``ValueError`` when no constitution is set."""

        mesh = IPCMesh(ipc_mesh=Mock())
        with pytest.raises(ValueError, match="cannot transform mesh without"):
            mesh.transform()

    def test_transform_calls_transform_view_for_rigid(self):
        """Test ``transform()`` to ``transform_view`` w/ ``RigidBodyConstitution``."""

        class _Rigid:  # pylint: disable=too-few-public-methods
            """Stub that ``isinstance`` can check against."""

        with patch.object(IPCMesh, "transform"):
            mesh = IPCMesh(ipc_mesh=Mock(), constit=_Rigid())

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.RigidBodyConstitution",
            _Rigid,
        ), patch.object(mesh, "transform_view") as mock_tv:
            mesh.transform()
            mock_tv.assert_called_once()

    def test_transform_calls_transform_vertices_for_soft(self):
        """Test ``transform()`` to ``transform_vertices`` for non-rigid."""

        with patch.object(IPCMesh, "transform"):
            mesh = IPCMesh(ipc_mesh=Mock(), constit=Mock())

        with patch.object(mesh, "transform_vertices") as mock_tv:
            mesh.transform()
            mock_tv.assert_called_once()

    def _make_gf_stubs(self, mock_gf):
        """Configure ``mock_gf`` with real stub types so ``isinstance()`` works."""
        mock_gf.Quatd = type("Quatd", (), {"__init__": lambda s, *a: None})
        mock_gf.Quatf = type("Quatf", (), {"__init__": lambda s, *a: None})
        mock_mat = Mock(__array__=Mock(return_value=np.eye(3)))
        mock_gf.Matrix3d.return_value = mock_mat
        mock_gf.Rotation.return_value = Mock()

    def test_transform_vertices(self):
        """Test ``transform_vertices`` applies rotation and translation."""

        positions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.Gf"
        ) as mock_gf, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.view"
        ) as mock_view, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"
        ):
            self._make_gf_stubs(mock_gf)
            mock_ipc_mesh = Mock()
            # pylint: disable=too-many-function-args
            # reshape to (N, 3, 1) to simulate the view() output shape
            reshaped = positions.reshape(-1, 3, 1)
            # pylint: enable=too-many-function-args
            # pylint: disable=no-member
            mock_ipc_mesh.positions.return_value.view.return_value = reshaped
            # pylint: enable=no-member
            mock_view.return_value = np.zeros((2, 3, 1))

            with patch.object(IPCMesh, "transform"):
                mesh = IPCMesh(
                    ipc_mesh=mock_ipc_mesh,
                    pos=np.array([10.0, 20.0, 30.0]),
                    constit=Mock(),
                )
            mesh.transform_vertices()
            assert mesh._rest_positions is not None

    def test_transform_view(self):
        """Test ``transform_view`` sets rotation and translation."""

        pos = np.array([5.0, 6.0, 7.0])
        positions = np.array(  # pylint: disable=too-many-function-args
            [[1.0, 0.0, 0.0]]
        ).reshape(-1, 3, 1)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.Gf"
        ) as mock_gf, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.view"
        ) as mock_view, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"
        ):
            self._make_gf_stubs(mock_gf)
            mock_ipc_mesh = Mock()
            # pylint: disable=no-member
            mock_ipc_mesh.positions.return_value.view.return_value = positions
            # pylint: enable=no-member
            trans_arr = np.zeros((1, 4, 4))
            mock_view.return_value = trans_arr

            with patch.object(IPCMesh, "transform"):
                mesh = IPCMesh(ipc_mesh=mock_ipc_mesh, pos=pos, constit=Mock())
            mesh.transform_view()

            assert mesh._rest_positions is not None
            np.testing.assert_array_equal(trans_arr[0][:3, 3], pos)

    def test_init_with_constitution_and_mesh_calls_transform(self):
        """Test that init with constitution and mesh triggers ``transform``."""

        with patch.object(IPCMesh, "transform") as mock_transform:
            IPCMesh(ipc_mesh=Mock(), constit=Mock())
            mock_transform.assert_called_once()


class TestIPCMeshWarningPaths:
    """Test ``IPCMesh`` warning/edge-case paths in ``__init__``."""

    def test_pos_without_constitution_warns(self):
        """Test warning when ``pos`` provided without constitution."""
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"
        ) as mock_omni:
            IPCMesh(ipc_mesh=Mock(), pos=np.array([1, 2, 3]))
            mock_omni.log.warn.assert_called()

    def test_file_path_without_constitution_warns(self):
        """Test warning when ``file_path`` provided without constitution."""
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"
        ) as mock_omni, patch.object(
            IPCMesh, "_IPCMesh__load_from_msh_file", return_value=Mock()
        ):
            IPCMesh(file_path="test.msh")
            mock_omni.log.warn.assert_called()

    def test_file_path_with_constitution_warns(self):
        """Test warning when both ``file_path`` and constitution provided."""
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"
        ) as mock_omni, patch.object(
            IPCMesh, "_IPCMesh__load_from_msh_file", return_value=Mock()
        ), patch.object(
            IPCMesh, "transform"
        ):
            IPCMesh(file_path="test.msh", constit=Mock())
            mock_omni.log.warn.assert_called()


class TestIPCMeshLoadMshFile:
    """Test ``__load_from_msh_file`` branches."""

    def test_file_not_found_raises(self):
        """Test ``FileNotFoundError`` for missing ``.msh`` file."""
        mesh = IPCMesh()
        with pytest.raises(FileNotFoundError, match="not found"):
            # pylint: disable=protected-access
            # disabled protected-access to test internal method
            mesh._IPCMesh__load_from_msh_file("/nonexistent/file.msh")

    def test_no_elements_raises(self):
        """Test ``ValueError`` when no elements found in ``.msh`` file."""
        mesh = IPCMesh()
        content = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
2
1 0.0 0.0 0.0
2 1.0 0.0 0.0
$EndNodes
$Elements
1
1 1 0 1 2
$EndElements
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".msh", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="no tetrahedra"):
                # pylint: disable=protected-access
                mesh._IPCMesh__load_from_msh_file(temp_path)
        finally:
            os.unlink(temp_path)


class TestIPCMeshApplyFixedConstraint:
    """Test ``apply_fixed_constraint`` method."""

    def test_apply_fixed_constraint_no_prim(self):
        """Test ``apply_fixed_constraint`` with no ``usd_prim`` (static)."""
        mesh = IPCMesh()
        mock_info = Mock()
        mock_geo = Mock()
        mock_info.geo_slots.return_value = [Mock()]
        mock_info.geo_slots.return_value[0].geometry.return_value = mock_geo
        mock_aim = Mock()
        mock_is_const = Mock()
        mock_geo.instances.return_value.find.side_effect = lambda attr: (
            mock_aim if attr == "aim_transform" else mock_is_const
        )

        init_transform = np.eye(4)
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.view"
        ) as mock_view, patch("adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"):
            mock_view.return_value = MagicMock()
            mock_geo.positions.return_value.view.return_value = np.zeros((3, 3))
            mesh.apply_fixed_constraint(mock_info, init_transform)

    def test_apply_fixed_constraint_with_prim(self):
        """Test ``apply_fixed_constraint`` with ``usd_prim`` (tracking)."""
        mesh = IPCMesh()
        mock_info = Mock()
        mock_geo = Mock()
        mock_info.geo_slots.return_value = [Mock()]
        mock_info.geo_slots.return_value[0].geometry.return_value = mock_geo
        mock_aim = Mock()
        mock_is_const = Mock()
        mock_geo.instances.return_value.find.side_effect = lambda attr: (
            mock_aim if attr == "aim_transform" else mock_is_const
        )

        mock_prim = Mock()
        init_transform = np.eye(4)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.view"
        ) as mock_view, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.omni"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.UsdGeom"
        ) as mock_usd_geom:
            mock_view.return_value = MagicMock()
            mock_geo.positions.return_value.view.return_value = np.zeros((3, 3))
            mock_xf_cache = Mock()
            mock_xf_cache.GetLocalToWorldTransform.return_value = np.eye(4)
            mock_usd_geom.XformCache.return_value = mock_xf_cache

            mesh.apply_fixed_constraint(mock_info, init_transform, usd_prim=mock_prim)


class TestIPCMeshBindVertices:  # pylint: disable=too-few-public-methods
    """Test ``bind_vertices_to_prims`` method."""

    def test_bind_vertices_to_prims(self):
        """Test ``bind_vertices_to_prims`` sets ``aim_position``."""
        mesh = IPCMesh()
        mock_info = Mock()
        mock_geo = Mock()
        mock_info.geo_slots.return_value = [Mock()]
        mock_info.geo_slots.return_value[0].geometry.return_value = mock_geo
        mock_aim = Mock()
        mock_is_const = Mock()
        mock_geo.vertices.return_value.find.side_effect = lambda attr: (
            mock_aim if attr == "aim_position" else mock_is_const
        )

        mock_prim = Mock()
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.view"
        ) as mock_view, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.UsdGeom"
        ) as mock_usd_geom:
            mock_view.return_value = np.zeros((5, 3, 1))
            mock_xf_cache = Mock()
            mock_xf_cache.GetLocalToWorldTransform.return_value = np.eye(4).reshape(
                4, 4
            )
            mock_usd_geom.XformCache.return_value = mock_xf_cache

            mesh.bind_vertices_to_prims(mock_info, [mock_prim], [0])


class TestIPCMeshTactilePatches:
    """Test the ``tactile`` physical-group patch-id parsing helpers."""

    # pylint: disable=protected-access
    # protected access needed to test internal parsing helpers

    def test_parse_tactile_patch_map_no_section(self):
        """No ``$PhysicalNames`` section returns an empty map."""

        mesh = IPCMesh()
        assert mesh._IPCMesh__parse_tactile_patch_map(b"nothing here") == {}

    def test_parse_tactile_patch_map_filters_non_tactile(self):
        """Only groups whose name starts with ``tactile`` are kept"""
        mesh = IPCMesh()
        raw = (
            b'$PhysicalNames\n2\n2 5 "tactile_0"\n2 6 "backplate"\n'
            b"$EndPhysicalNames\n"
        )
        assert mesh._IPCMesh__parse_tactile_patch_map(raw) == {5: 1}

    def test_tactile_tags_none_without_group(self):
        """No tactile group yields ``None`` (callers treat all tactile)"""

        mesh = IPCMesh()
        assert mesh._IPCMesh__parse_msh_tactile_tags(b"no groups", False, 4) is None

    def test_tactile_tags_ascii(self):
        """ASCII elements mark the vertices of matching triangles."""
        mesh = IPCMesh()
        content = (
            b'$PhysicalNames\n1\n2 5 "tactile"\n$EndPhysicalNames\n'
            b"$Elements\n2\n1 2 1 5 1 2 3\n2 2 1 6 1 2 4\n$EndElements\n"
        )
        patch_id = mesh._IPCMesh__parse_msh_tactile_tags(content, False, 4)
        assert patch_id.tolist() == [1, 1, 1, 0]

    def test_tactile_tags_binary(self):
        """Binary elements mark the vertices of matching triangles."""

        mesh = IPCMesh()
        content = b'$PhysicalNames\n1\n2 7 "tactile"\n$EndPhysicalNames\n'
        content += b"$Elements\n1\n"
        content += struct.pack("<iii", 2, 1, 1)  # type=triangle, count=1, tags=1
        content += struct.pack("<i", 1)  # element id
        content += struct.pack("<i", 7)  # physical tag (tactile)
        content += struct.pack("<iii", 1, 2, 3)  # node ids
        content += b"$EndElements\n"
        patch_id = mesh._IPCMesh__parse_msh_tactile_tags(content, True, 4)
        assert patch_id.tolist() == [1, 1, 1, 0]

    def test_attach_patch_id_none_is_noop(self):
        """``None`` patch id does not create a vertex attribute."""

        mesh = IPCMesh()
        mock_mesh = Mock()
        mesh._IPCMesh__attach_patch_id(mock_mesh, None)
        mock_mesh.vertices.return_value.create.assert_not_called()

    def test_attach_patch_id_writes_attribute(self):
        """A patch id array is written into the created vertex attribute"""

        mesh = IPCMesh()
        mock_mesh = Mock()
        pv = np.zeros(3, dtype=np.int32)
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.view"
        ) as mock_view:
            mock_view.return_value = pv
            mesh._IPCMesh__attach_patch_id(mock_mesh, np.array([1, 0, 1]))
        assert pv.tolist() == [1, 0, 1]
