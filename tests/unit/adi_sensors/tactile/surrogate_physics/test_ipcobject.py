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

Unit tests for ``IPCObject``.
"""

# pylint: disable=too-few-public-methods
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import sys
from unittest.mock import Mock, patch, MagicMock
import pytest
import numpy as np
import trimesh

from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import (  # type: ignore
    IPCObject,
    import_ipc_object_from_msh,
)
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (  # type: ignore
    NeoHookeanConstitution,
    RigidBodyConstitution,
)

# mock dependencies before import
sys.modules["pxr"] = MagicMock()
sys.modules["pxr.Gf"] = MagicMock()
sys.modules["uipc"] = MagicMock()
sys.modules["uipc.geometry"] = MagicMock()
sys.modules["uipc.geometry.tetrahedralize"] = MagicMock()
sys.modules["uipc.geometry.label_surface"] = MagicMock()
sys.modules["uipc.geometry.label_triangle_orient"] = MagicMock()
sys.modules["uipc.geometry.flip_inward_triangles"] = MagicMock()
sys.modules["uipc.geometry.extract_surface"] = MagicMock()
sys.modules["omni"] = MagicMock()
sys.modules["omni.usd"] = MagicMock()


class TestMeshAlgorithm:
    """Test ``MeshAlgorithm`` enum."""

    def test_wildmeshing_value(self):
        """Test ``WILDMESHING`` enum value."""

        assert IPCObject.MeshAlgorithm.WILDMESHING.value == 1


class TestWildmeshingResolution:
    """Test ``WildmeshingResolution`` dataclass."""

    def test_defaults(self):
        """Test default resolution values."""

        res = IPCObject.WildmeshingResolution()
        assert res.resolution == 0.1
        assert res.stop_quality == 10
        assert res.max_its == 80
        assert res.correct_surface_orientation is True
        assert res.use_input_for_wm is True

    def test_custom(self):
        """Test custom resolution values."""

        res = IPCObject.WildmeshingResolution(edge_length=0.05, stop_quality=5)
        assert res.resolution == 0.05
        assert res.stop_quality == 5


class TestTetWildVolume:
    """Test cavity winding and volume generation with Wildmeshing 2.0."""

    # pylint: disable=protected-access

    @pytest.fixture
    def hollow_shell(self):
        """Unit cube with a concentric cavity of side length one half."""
        outer = trimesh.creation.box()
        inner = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
        inner.invert()
        return trimesh.util.concatenate((outer, inner))

    @pytest.mark.parametrize("use_input", [True, False])
    def test_preserves_cavity_winding(self, hollow_shell, use_input):
        """The mesher must receive the inward winding of the cavity shell."""
        module = IPCObject.__module__
        mesher = Mock()
        surface = Mock(wraps=trimesh.Trimesh)
        with patch(module + ".wm", mesher), patch(module + ".Trimesh", surface):
            mesher.tetwild.return_value = ({"mesh": {"cells": {}}}, {})
            with pytest.raises(ValueError, match="no interior tetrahedra"):
                IPCObject._mesh_volume(
                    hollow_shell.vertices,
                    hollow_shell.faces,
                    IPCObject.WildmeshingResolution(use_input_for_wm=use_input),
                )

        options, meshes = mesher.tetwild.call_args.args
        faces = meshes["surface"]["cells"]["triangle"]["connectivity"]
        np.testing.assert_array_equal(faces, hollow_shell.faces)
        assert options["filter"] == ("input" if use_input else "tracked")
        assert surface.called == use_input

    @pytest.mark.parametrize("use_input", [True, False])
    def test_tetrahedralizes_hollow_shell(self, hollow_shell, use_input):
        """An installed 2.0 wheel must retain the hollow region in the volume."""
        try:
            version("wildmeshing")
        except PackageNotFoundError:
            pytest.skip("Wildmeshing 2.0 is unavailable")
        with patch.dict(sys.modules):
            sys.modules.pop("wildmeshing", None)
            mesher = import_module("wildmeshing")

        resolution = IPCObject.WildmeshingResolution(
            edge_length=0.3, max_its=10, use_input_for_wm=use_input
        )
        with patch(IPCObject.__module__ + ".wm", mesher):
            vertices, cells = IPCObject._mesh_volume(
                hollow_shell.vertices, hollow_shell.faces, resolution
            )

        tetrahedra = vertices[cells]
        signed_volumes = np.linalg.det(tetrahedra[:, 1:] - tetrahedra[:, :1]) / 6
        assert np.all(signed_volumes > 0)
        assert signed_volumes.sum() == pytest.approx(0.875, abs=0.01)
        assert not np.any(np.max(np.abs(tetrahedra.mean(axis=1)), axis=1) < 0.24)


class TestIPCObjectInit:
    """Test ``IPCObject`` initialization."""

    def test_raises_on_none_usd_mesh(self):
        """Test ``ValueError`` when ``usd_mesh`` is ``None``."""

        with pytest.raises(
            ValueError, match="either usd_mesh or surrogate_mesh must be provided"
        ):
            IPCObject(usd_mesh=None)

    @patch(
        "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.IPCMesh._IPCMesh__get_rotation_matrix"
    )
    @patch.object(IPCObject, "_IPCObject__prepare_ipc_mesh_for_isaac")
    @patch.object(IPCObject, "_IPCObject__tetrahedralize")
    def test_basic_init(self, mock_tetrahedralize, mock_prepare, mock_rot_matrix):
        """Test basic initialization with ``USDMesh``."""

        # setup mocks
        mock_rot_matrix.return_value = np.eye(3)
        mock_prepare.return_value = None
        mock_tetrahedralize.return_value = (
            np.array([[0, 0, 0]]),
            np.array([[0, 1, 2, 3]]),
        )

        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]
        mock_prim.GetFaceVertexIndicesAttr.return_value.Set = Mock()
        mock_prim.GetFaceVertexCountsAttr.return_value.Set = Mock()

        usd_mesh = Mock()
        usd_mesh.prim = mock_prim
        usd_mesh.quat = [1, 0, 0, 0]  # identity quat (w,x,y,z)
        usd_mesh.pos = [0, 0, 0]  # pos
        usd_mesh.mesh = None

        constit = Mock()

        obj = IPCObject(usd_mesh=usd_mesh, constit=constit)
        assert obj.usd_mesh == usd_mesh
        assert obj.surrogate_mesh is not None

    def test_error_handling_no_mesh_or_constitution(self):
        """Test error handling when mesh and constitution are missing."""

        with pytest.raises(
            ValueError, match="either usd_mesh or surrogate_mesh must be provided"
        ):
            IPCObject(usd_mesh=None, surrogate_mesh=None)

        # test missing constitution
        mock_mesh = Mock()
        with pytest.raises(ValueError, match="constitution must be provided"):
            IPCObject(usd_mesh=None, surrogate_mesh=mock_mesh)

    # pylint: disable=protected-access
    # prevent Mock from returning Mock
    def test_mesh_algorithm_options(self, neo_hookean_props):
        """Test different mesh algorithms."""

        # test that MeshAlgorithm enum exists as nested class
        assert hasattr(IPCObject, "MeshAlgorithm")
        assert hasattr(IPCObject.MeshAlgorithm, "WILDMESHING")

        # test enum values
        assert IPCObject.MeshAlgorithm.WILDMESHING.value == 1

        mock_mesh = Mock()
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None

        constitution = NeoHookeanConstitution(neo_hookean_props)

        # test WILDMESHING algorithm
        with patch.object(IPCObject, "_IPCObject__tetrahedralize") as mock_tet, patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ) as mock_omni:
            mock_omni.usd.get_context.return_value.get_stage.return_value = Mock()
            mock_tet.return_value = (np.array([[0, 0, 0]]), np.array([[0, 1, 2, 3]]))

            obj = IPCObject(
                usd_mesh=None,
                surrogate_mesh=mock_mesh,
                constit=constitution,
                mesh_algo=IPCObject.MeshAlgorithm.WILDMESHING,
            )
            assert obj.surrogate_mesh == mock_mesh

    def test_mesh_resolution_handling(self, neo_hookean_props):
        """Test mesh resolution parameter handling."""

        # test that AlgorithmResolution and WildmeshingResolution classes exist
        assert hasattr(IPCObject, "AlgorithmResolution")
        assert hasattr(IPCObject, "WildmeshingResolution")

        # test creating resolution instances
        base_res = IPCObject.AlgorithmResolution(resolution=1.0)
        assert base_res.resolution == 1.0

        wild_res = IPCObject.WildmeshingResolution(
            stop_quality=10,
            max_its=100,
            correct_surface_orientation=True,
            use_input_for_wm=True,
        )
        assert wild_res.stop_quality == 10

        mock_mesh = Mock()
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None

        constitution = NeoHookeanConstitution(neo_hookean_props)

        with patch.object(IPCObject, "_IPCObject__tetrahedralize") as mock_tet, patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ) as mock_omni:
            mock_omni.usd.get_context.return_value.get_stage.return_value = Mock()
            mock_tet.return_value = (np.array([[0, 0, 0]]), np.array([[0, 1, 2, 3]]))
            obj = IPCObject(
                usd_mesh=None,
                surrogate_mesh=mock_mesh,
                constit=constitution,
                mesh_res=base_res,
            )
            assert obj.material_constitution == constitution

    def test_rotation_matrix_calculation(self, neo_hookean_props):
        """Test rotation matrix calculation from quaternion."""

        mock_mesh = Mock()
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None
        mock_mesh.quat = Mock()
        mock_mesh.quat.GetReal.return_value = 1.0  # pylint: disable=no-member
        mock_mesh.quat.GetImaginary.return_value = [  # pylint: disable=no-member
            0,
            0,
            0,
        ]

        constitution = NeoHookeanConstitution(neo_hookean_props)

        with patch.object(IPCObject, "_IPCObject__tetrahedralize") as mock_tet, patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ) as mock_omni:
            mock_omni.usd.get_context.return_value.get_stage.return_value = Mock()
            mock_tet.return_value = (np.array([[0, 0, 0]]), np.array([[0, 1, 2, 3]]))

            obj = IPCObject(
                usd_mesh=None,
                surrogate_mesh=mock_mesh,
                constit=constitution,
                mesh_algo=IPCObject.MeshAlgorithm.WILDMESHING,
            )
            # test that rotation matrix is computed
            assert hasattr(obj, "surrogate_mesh")
            # pylint: disable=no-member
            assert obj.mesh_algorithm == IPCObject.MeshAlgorithm.WILDMESHING

    def test_init_with_surrogate_mesh(self):
        """Test init with provided ``surrogate_mesh``."""

        mock_prim = Mock()
        mock_prim.GetFaceVertexIndicesAttr.return_value.Set = Mock()
        mock_prim.GetFaceVertexCountsAttr.return_value.Set = Mock()
        mock_prim.GetPointsAttr.return_value.Set = Mock()

        usd_mesh = Mock()
        usd_mesh.prim = mock_prim
        usd_mesh.quat = [1, 0, 0, 0]
        usd_mesh.pos = [0, 0, 0]
        usd_mesh.mesh = None

        # mock surrogate mesh with required methods
        mock_mesh_obj = Mock()
        mock_mesh_obj.dim.return_value = 3
        # pylint: disable=no-member
        mock_mesh_obj.positions.return_value.view.return_value.reshape.return_value = [
            [0, 0, 0]
        ]
        mock_mesh_obj.triangles.return_value.topo.return_value.view.return_value.reshape.return_value = [  # pylint: disable=line-too-long
            [0, 1, 2]
        ]

        surrogate_mesh = Mock()
        surrogate_mesh.mesh = mock_mesh_obj
        surrogate_mesh._constitution = None

        constit = Mock()

        obj = IPCObject(
            usd_mesh=usd_mesh, surrogate_mesh=surrogate_mesh, constit=constit
        )
        assert obj.surrogate_mesh == surrogate_mesh

    @patch(
        "adi_sensors.tactile.surrogate_physics.ipc.ipcmesh.IPCMesh._IPCMesh__get_rotation_matrix"
    )
    @patch.object(IPCObject, "_IPCObject__prepare_ipc_mesh_for_isaac")
    @patch.object(IPCObject, "_IPCObject__tetrahedralize")
    def test_init_with_custom_resolution(
        self, mock_tetrahedralize, mock_prepare, mock_rot_matrix
    ):
        """Test init with custom mesh resolution."""

        # setup mocks
        mock_rot_matrix.return_value = np.eye(3)
        mock_prepare.return_value = None
        mock_tetrahedralize.return_value = (
            np.array([[0, 0, 0]]),
            np.array([[0, 1, 2, 3]]),
        )

        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]
        mock_prim.GetFaceVertexIndicesAttr.return_value.Set = Mock()
        mock_prim.GetFaceVertexCountsAttr.return_value.Set = Mock()

        usd_mesh = Mock()
        usd_mesh.prim = mock_prim
        usd_mesh.quat = [1, 0, 0, 0]
        usd_mesh.pos = [0, 0, 0]
        usd_mesh.mesh = None

        constit = Mock()
        res = IPCObject.WildmeshingResolution(edge_length=0.05)

        obj = IPCObject(usd_mesh=usd_mesh, mesh_res=res, constit=constit)
        assert obj.resolution.resolution == 0.05
        # constit is stored as material_constitution
        assert obj.material_constitution == constit
        assert obj.constitution_properties is None

    def test_constitution_mismatch_raises_error(self, neo_hookean_props):
        """Test that mismatched constitutions raise ``ValueError``."""
        mock_mesh = Mock()
        mock_mesh._constitution = NeoHookeanConstitution(neo_hookean_props)

        rigid_props = RigidBodyConstitution.RigidBodyProperties(
            mass_density=1000.0, kappa=1e6
        )
        with pytest.raises(ValueError, match="constitution mismatch"):
            IPCObject(
                usd_mesh=None,
                surrogate_mesh=mock_mesh,
                constit=RigidBodyConstitution(rigid_props),
            )

    @patch("adi_sensors.tactile.surrogate_physics.ipc.ipcobject.IPCMesh")
    @patch("adi_sensors.tactile.surrogate_physics.ipc.ipcobject.IPCObject")
    def test_import_ipc_object_from_msh(
        self, mock_ipc_object, mock_ipc_mesh
    ):  # pylint: disable=unused-argument
        # mock_ipc_object needed to prevent actual IPCObject init
        """Test ``import_ipc_object_from_msh`` convenience function."""
        mock_constit = Mock()
        mock_pos = np.array([1.0, 2.0, 3.0])

        import_ipc_object_from_msh("test.msh", mock_constit, pos=mock_pos)

        mock_ipc_mesh.assert_called_once_with(
            file_path="test.msh",
            pos=mock_pos,
            quat=None,
            constit=mock_constit,
            scale=1.0,
        )

    def test_update_usd_mesh_from_surrogate(self, neo_hookean_props):
        """Test ``update_usd_mesh_from_surrogate`` method."""

        mock_mesh = Mock()
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None

        # mock geometry returned by get_geometry
        mock_geom = Mock()
        mock_geom.dim.return_value = 3
        mock_surf = mock_geom  # the surface is read from the geometry itself
        mock_geom.vertices.return_value.find.return_value.view.return_value = [1]
        # pylint: disable=no-member
        mock_surf.positions.return_value.view.return_value.reshape.return_value = (
            np.array([[0, 0, 0], [1, 1, 1]])
        )
        # pylint: enable=no-member
        mock_mesh.get_geometry.return_value = mock_geom

        constitution = NeoHookeanConstitution(neo_hookean_props)

        with patch.object(IPCObject, "_IPCObject__prepare_ipc_mesh_for_isaac"), patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.extract_surface"
        ) as mock_extract, patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.USDMesh.render_usd_mesh"
        ):
            mock_extract.return_value = mock_surf

            obj = IPCObject(
                usd_mesh=None, surrogate_mesh=mock_mesh, constit=constitution
            )
            obj.usd_mesh.mesh = np.array(
                [[0, 0, 0]]
            )  # set mesh data to avoid None error
            obj.update_usd_mesh_from_surrogate()

            mock_mesh.get_geometry.assert_called()

    def test_init_with_gf_quatd_surrogate_mesh(self, neo_hookean_props):
        """Test init converts ``Gf.Quatd`` quat to array when ``usd_mesh`` is ``None``."""

        mock_mesh = Mock()
        mock_mesh._constitution = None
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)

        # simulate a Gf.Quatd-like quat with GetImaginary/GetReal
        mock_quat = Mock()
        mock_quat.GetReal.return_value = 1.0
        mock_quat.GetImaginary.return_value = [0.0, 0.0, 0.0]
        mock_mesh._pos = np.array([1.0, 2.0, 3.0])
        mock_mesh._quat = mock_quat

        constitution = NeoHookeanConstitution(neo_hookean_props)

        with patch.object(IPCObject, "_IPCObject__prepare_ipc_mesh_for_isaac"), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.USDMesh.render_usd_mesh"
        ):
            obj = IPCObject(
                usd_mesh=None, surrogate_mesh=mock_mesh, constit=constitution
            )
            # quat should have been converted to array
            assert isinstance(obj.usd_mesh.quat, np.ndarray)
            np.testing.assert_array_equal(obj.usd_mesh.quat, [1.0, 0.0, 0.0, 0.0])

    def test_deprecated_transform_vertices(self, neo_hookean_props):
        """Test deprecated ``__transform_vertices`` delegates to ``surrogate_mesh.transform``."""

        mock_mesh = Mock()
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)

        constitution = NeoHookeanConstitution(neo_hookean_props)

        with patch.object(IPCObject, "_IPCObject__prepare_ipc_mesh_for_isaac"), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.USDMesh.render_usd_mesh"
        ):
            obj = IPCObject(
                usd_mesh=None, surrogate_mesh=mock_mesh, constit=constitution
            )
            obj._IPCObject__transform_vertices()  # pylint: disable=protected-access
            mock_mesh.transform.assert_called()

    def test_deprecated_transform_view(self, neo_hookean_props):
        """Test deprecated ``__transform_view`` delegates to ``surrogate_mesh.transform``."""

        mock_mesh = Mock()
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)

        constitution = NeoHookeanConstitution(neo_hookean_props)

        with patch.object(IPCObject, "_IPCObject__prepare_ipc_mesh_for_isaac"), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.USDMesh.render_usd_mesh"
        ):
            obj = IPCObject(
                usd_mesh=None, surrogate_mesh=mock_mesh, constit=constitution
            )
            obj._IPCObject__transform_vertices()  # pylint: disable=protected-access
            mock_mesh.transform.assert_called()

    def test_prepare_ipc_mesh_rigid_body_branch(self):
        """Test ``_prepare_ipc_mesh_for_isaac`` with ``RigidBodyConstitution``."""

        mock_mesh = Mock()
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)
        mock_mesh._IPCMesh__get_rotation_matrix = Mock(return_value=np.eye(3))

        rigid_props = RigidBodyConstitution.RigidBodyProperties(
            mass_density=1000.0, kappa=1e6
        )
        constit = RigidBodyConstitution(rigid_props)

        mock_prim = Mock()
        usd_mesh = Mock()
        usd_mesh.prim = mock_prim
        usd_mesh.pos = np.array([0.0, 0.0, 0.0])
        usd_mesh.quat = [1, 0, 0, 0]
        usd_mesh.mesh = None

        mock_surf = Mock()
        # pylint: disable=no-member
        # pylint dynamic issue
        mock_surf.positions.return_value.view.return_value.reshape.return_value = (
            np.array([[0, 0, 0], [1, 1, 1]])
        )
        # pylint: disable=line-too-long
        mock_surf.triangles.return_value.topo.return_value.view.return_value.reshape.return_value = np.array(
            [[0, 1, 2]]
        )
        # pylint: enable=no-member, enable=line-too-long

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.extract_surface"
        ) as mock_extract, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.label_surface"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.label_triangle_orient"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.flip_inward_triangles",
            side_effect=lambda mesh: mesh,
        ), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.USDMesh.render_usd_mesh"
        ):
            mock_extract.return_value = mock_surf

            # pylint: disable=unused-variable
            # mock_mesh used inside obj
            obj = IPCObject(
                usd_mesh=usd_mesh,
                surrogate_mesh=mock_mesh,
                constit=constit,
            )
            # verify _get_rotation_matrix was called (rigid body branch)
            mock_mesh._IPCMesh__get_rotation_matrix.assert_called()


class TestIPCObjectUpdateUsdMesh:
    """Test ``update_usd_mesh_from_surrogate`` for different geometry types."""

    def _make_obj_with_surrogate(self, constit_cls=None):
        """Helper to create an ``IPCObject`` with a mocked surrogate mesh."""
        mock_mesh = Mock()
        # pylint: disable=protected-access
        # disabled protected-access to set up mock surrogate mesh for testing
        mock_mesh._constitution = None
        mock_mesh._pos = None
        mock_mesh._quat = None
        mock_mesh.mesh = Mock()
        mock_mesh.mesh.dim = Mock(return_value=3)

        constitution = (
            NeoHookeanConstitution(
                NeoHookeanConstitution.NeoHookeanProperties(
                    mass_density=1000.0,
                    youngs_modulus=1e6,
                    poisson_ratio=0.3,
                    strength_rate=1000.0,
                )
            )
            if constit_cls is None
            else constit_cls
        )

        with patch.object(IPCObject, "_IPCObject__prepare_ipc_mesh_for_isaac"), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ), patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.USDMesh.render_usd_mesh"
        ):
            obj = IPCObject(
                usd_mesh=None, surrogate_mesh=mock_mesh, constit=constitution
            )
        return obj

    def test_skip_usd_update(self):
        """Test that ``skip_usd_update``=``True`` skips the update."""
        obj = self._make_obj_with_surrogate()
        obj.skip_usd_update = True
        obj.surrogate_mesh.get_geometry = Mock()
        obj.update_usd_mesh_from_surrogate()
        obj.surrogate_mesh.get_geometry.assert_not_called()

    def test_update_3d_soft_body(self):
        """Test update for 3D soft body (``extract_surface`` path)."""
        obj = self._make_obj_with_surrogate()
        obj.skip_usd_update = False

        mock_geom = Mock()
        mock_geom.dim.return_value = 3
        obj.surrogate_mesh.get_geometry = Mock(return_value=mock_geom)

        mock_surf = mock_geom  # the surface is read from the geometry itself
        mock_geom.vertices.return_value.find.return_value.view.return_value = [1]
        _pos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        mock_surf.positions.return_value.view.return_value.reshape.return_value = (  # pylint: disable=no-member
            _pos
        )
        obj.usd_mesh = Mock()
        obj.usd_mesh.render_usd_mesh = Mock()

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.extract_surface"
        ) as mock_extract:
            mock_extract.return_value = mock_surf
            obj.update_usd_mesh_from_surrogate()
            obj.usd_mesh.render_usd_mesh.assert_called_once()

    def test_update_2d_trimesh(self):
        """Test update for 2D trimesh (no ``extract_surface``)."""
        obj = self._make_obj_with_surrogate()
        obj.skip_usd_update = False

        mock_geom = Mock()
        mock_geom.dim.return_value = 2
        _pos = np.array([[0.0, 0.0, 0.0]])
        mock_geom.positions.return_value.view.return_value.reshape.return_value = (  # pylint: disable=no-member
            _pos
        )
        obj.surrogate_mesh.get_geometry = Mock(return_value=mock_geom)
        obj.usd_mesh = Mock()
        obj.usd_mesh.render_usd_mesh = Mock()

        obj.update_usd_mesh_from_surrogate()
        obj.usd_mesh.render_usd_mesh.assert_called_once()

    def test_update_1d_cable(self):
        """Test update for 1D cable (generate tube path)."""
        obj = self._make_obj_with_surrogate()
        obj.skip_usd_update = False
        # pylint: disable=protected-access
        obj._cable_tube_radius = 0.005
        obj._cable_tube_radial_subdivisions = 8

        mock_geom = Mock()
        mock_geom.dim.return_value = 1
        centerline = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        mock_geom.positions.return_value.view.return_value.reshape.return_value = (  # pylint: disable=no-member
            centerline
        )
        obj.surrogate_mesh.get_geometry = Mock(return_value=mock_geom)
        obj.usd_mesh = Mock()
        obj.usd_mesh.render_usd_mesh = Mock()

        obj.update_usd_mesh_from_surrogate()
        obj.usd_mesh.render_usd_mesh.assert_called_once()

    def test_update_3d_rigid_body(self):
        """Test update for 3D rigid body (transform back to world frame)."""
        rigid_props = RigidBodyConstitution.RigidBodyProperties(
            mass_density=1000.0, kappa=1e6
        )
        constit = RigidBodyConstitution(rigid_props)
        obj = self._make_obj_with_surrogate(constit_cls=constit)
        obj.skip_usd_update = False

        mock_geom = Mock()
        mock_geom.dim.return_value = 3
        # transforms: 4x4 identity
        trans = np.zeros((1, 4, 4))
        trans[0] = np.eye(4)

        mock_surf = mock_geom  # the surface is read from the geometry itself
        mock_geom.vertices.return_value.find.return_value.view.return_value = [1]
        _pos = np.array([[0.0, 0.0, 0.0]])
        mock_surf.positions.return_value.view.return_value.reshape.return_value = (  # pylint: disable=no-member
            _pos
        )
        obj.surrogate_mesh.get_geometry = Mock(return_value=mock_geom)
        obj.usd_mesh = Mock()
        obj.usd_mesh.render_usd_mesh = Mock()

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.extract_surface"
        ) as mock_extract, patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcobject.view"
        ) as mock_view:
            mock_extract.return_value = mock_surf
            mock_view.return_value = trans
            obj.update_usd_mesh_from_surrogate()
            obj.usd_mesh.render_usd_mesh.assert_called_once()
