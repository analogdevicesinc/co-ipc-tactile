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

Unit tests for ``USDMesh``.
"""

# Disabled for tests as interfaces implemented as per UML spec
# pylint: disable=too-few-public-methods

# Disabling to allow unit testing of Interfaces
# pylint: disable=abstract-class-instantiated

import sys
from unittest.mock import patch, Mock, MagicMock
import numpy as np
import pytest  # pylint: disable=unused-import

sys.modules["pxr"] = MagicMock()
sys.modules["pxr.Usd"] = MagicMock()
sys.modules["pxr.UsdGeom"] = MagicMock()
sys.modules["pxr.Gf"] = MagicMock()
sys.modules["pxr.Vt"] = MagicMock()
sys.modules["usdrt"] = MagicMock()
sys.modules["omni"] = MagicMock()
sys.modules["omni.usd"] = MagicMock()

# pylint: disable=wrong-import-position
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import (  # type: ignore
    USDMesh,
    import_usd_mesh_from_prim,
)


class TestUSDMesh:
    """Test cases for ``USDMesh`` class."""

    def test_usdmesh_with_custom_pose(self):
        """Test ``USDMesh`` initialization with custom ``pos`` and ``quat``."""
        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]
        mock_prim.GetAttribute.return_value = None

        usd_mesh = USDMesh(mock_prim, pos=(1.0, 2.0, 3.0), quat=(1.0, 0.1, 0.2, 0.3))

        assert usd_mesh.pos == (1.0, 2.0, 3.0)
        assert usd_mesh.quat == (1.0, 0.1, 0.2, 0.3)

    def test_render_usd_mesh(self):
        """Test ``USDMesh`` ``render_usd_mesh`` method."""
        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]

        usd_mesh = USDMesh(mock_prim)
        usd_mesh.stage = Mock()
        usd_mesh.fabric_prim = Mock()
        usd_mesh.fabric_prim.HasAttribute.return_value = False
        usd_mesh.render_usd_mesh(np.array([[1, 2, 3], [2, 3, 4]]))

        usd_mesh.fabric_prim.CreateAttribute.assert_called()

    def test_invalid_prim_creation(self):
        """Test ``USDMesh`` creation with invalid prim."""

        mock_invalid_prim = Mock()
        mock_invalid_prim.IsValid.return_value = False

        with patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni"
        ) as mock_omni, patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.UsdGeom"
        ) as mock_usd_geom:

            mock_stage = MagicMock()
            mock_omni.usd.get_context.return_value.get_stage.return_value = mock_stage
            mock_prim = MagicMock()
            mock_usd_geom.Mesh.Define.return_value = mock_prim

            usd_mesh = USDMesh(mock_invalid_prim)
            assert usd_mesh.prim == mock_prim
            assert usd_mesh.mesh is None

    def test_render_usd_mesh_error_handling(self):
        """Test ``USDMesh`` error handling when mesh is ``None``."""

        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]

        usd_mesh = USDMesh(mock_prim)
        usd_mesh.mesh = None

        with pytest.raises(
            ValueError, match="cannot render USD mesh: mesh data is None"
        ):
            usd_mesh.render_usd_mesh()

    def test_fabric_attribute_handling(self):
        """Test fabric prim attribute creation and handling."""

        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]

        usd_mesh = USDMesh(mock_prim)
        usd_mesh.stage = Mock()
        usd_mesh.fabric_prim = Mock()

        # test both HasAttribute cases
        usd_mesh.fabric_prim.HasAttribute.return_value = True
        usd_mesh.render_usd_mesh(np.array([[1, 2, 3]]))

        usd_mesh.fabric_prim.HasAttribute.return_value = False
        usd_mesh.render_usd_mesh(np.array([[1, 2, 3]]))
        usd_mesh.fabric_prim.CreateAttribute.assert_called()


class TestUSDMeshNewtonViewer:
    """Tests for the Newton viewer render path in ``USDMesh``."""

    def setup_method(self):
        """Reset Newton viewer class state before each test."""
        USDMesh._newton_viewer = None  # pylint: disable=protected-access
        # using protected access to reset class
        # variable state

    def teardown_method(self):
        """Reset Newton viewer class state after each test."""
        USDMesh._newton_viewer = None  # pylint: disable=protected-access

    def _make_prim(self, fvi=None, color=None):
        """Return a mock prim."""

        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]
        mock_prim.GetDisplayColorAttr.return_value.Get.return_value = color
        mock_prim.GetFaceVertexIndicesAttr.return_value.Get.return_value = fvi
        return mock_prim

    def test_resolve_newton_viewer_finds_viewer(self):
        """Test ``__resolve_newton_viewer`` sets ``_newton_viewer`` when a viewer
        with ``log_mesh`` is found."""
        mock_viewer = Mock(spec=["log_mesh", "log_instances"])
        mock_viz = Mock()
        # pylint: disable=protected-access
        mock_viz._viewer = mock_viewer
        mock_sim = Mock()
        mock_sim.visualizers = [mock_viz]

        with patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.SimulationContext"
        ) as mock_sc:
            mock_sc.instance.return_value = mock_sim
            usd_mesh = USDMesh(self._make_prim(fvi=[]))
            # _newton_viewer is None -> __resolve_newton_viewer runs and finds the viewer
            usd_mesh.render_usd_mesh(np.array([[1, 2, 3]]))

        assert USDMesh._newton_viewer is mock_viewer

    def test_resolve_newton_viewer_no_viewer_in_sim(self):
        """Test ``__resolve_newton_viewer`` sets ``_newton_viewer``=``False``
        when w/out no viewer."""
        mock_viz = Mock()
        # pylint: disable=protected-access
        mock_viz._viewer = None  # no viewer attribute
        mock_sim = Mock()
        mock_sim.visualizers = [mock_viz]

        with patch(
            "adi_sensors.tactile.surrogate_physics.usd.usdmesh.SimulationContext"
        ) as mock_sc:
            mock_sc.instance.return_value = mock_sim
            usd_mesh = USDMesh(self._make_prim(fvi=[]))
            usd_mesh.stage = Mock()
            usd_mesh.fabric_prim = Mock()
            usd_mesh.fabric_prim.HasAttribute.return_value = True
            usd_mesh.render_usd_mesh(np.array([[1, 2, 3]]))

        assert USDMesh._newton_viewer is False

    def test_render_newton_viewer_early_return_on_empty_fvi(self):
        """Test ``__render_newton_viewer`` returns early when face vertex indices are empty."""
        mock_viewer = Mock()
        USDMesh._newton_viewer = mock_viewer  # pylint: disable=protected-access

        usd_mesh = USDMesh(self._make_prim(fvi=[]))
        usd_mesh.render_usd_mesh(np.array([[1, 2, 3]]))

        # log_mesh should NOT be called because fvi is empty
        mock_viewer.log_mesh.assert_not_called()

    def test_render_newton_viewer_calls_log_mesh_and_log_instances(self):
        """Test ``__render_newton_viewer`` calls ``log_mesh`` and ``log_instances``
        with real ``fvi``."""
        mock_viewer = Mock()
        USDMesh._newton_viewer = mock_viewer  # pylint: disable=protected-access

        prim = self._make_prim(fvi=[0, 1, 2])

        with patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.wp") as mock_wp:
            usd_mesh = USDMesh(prim)
            # pylint: disable=protected-access
            usd_mesh._newton_mesh_name = None
            usd_mesh._newton_color = None
            usd_mesh.render_usd_mesh(np.array([[1, 2, 3], [4, 5, 6]]))

        mock_viewer.log_mesh.assert_called_once()
        mock_viewer.log_instances.assert_called_once()
        assert mock_wp.array.called


class TestImportUsdMeshFromPrim:
    """Test ``import_usd_mesh_from_prim`` function."""

    # pylint: disable=too-many-locals
    def _setup_stage_mocks(self):
        """Set up common mocks for ``import_usd_mesh_from_prim`` tests."""
        mock_stage = MagicMock()
        mock_parent = MagicMock()
        mock_parent.IsValid.return_value = True

        # child prim with a mesh descendant
        mock_mesh_prim = MagicMock()
        mock_mesh_prim.IsA.return_value = True
        mock_mesh_prim.GetName.return_value = "mesh_geo"

        mock_child = MagicMock()
        mock_child.GetName.return_value = "child_link"

        # build prim range iteration
        mock_stage.GetPrimAtPath.return_value = mock_parent

        return mock_stage, mock_parent, mock_child, mock_mesh_prim

    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.UsdGeom")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Usd")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Gf")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Vt")
    def test_invalid_parent_prim_raises(
        self, _vt, _gf, _mock_usd, _usd_geom, mock_omni
    ):
        """Test ``ValueError`` when parent prim is invalid."""
        mock_stage = MagicMock()
        mock_omni.usd.get_context.return_value.get_stage.return_value = mock_stage

        invalid_prim = MagicMock()
        invalid_prim.IsValid.return_value = False
        mock_stage.GetPrimAtPath.return_value = invalid_prim

        with pytest.raises(ValueError, match="prim not found"):
            import_usd_mesh_from_prim("/World/missing", "child")

    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.UsdGeom")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Usd")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Gf")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Vt")
    def test_no_mesh_under_child_raises(self, _vt, _gf, mock_usd, _usd_geom, mock_omni):
        """Test ``ValueError`` when no mesh found under child."""
        mock_stage = MagicMock()
        mock_omni.usd.get_context.return_value.get_stage.return_value = mock_stage

        mock_parent = MagicMock()
        mock_parent.IsValid.return_value = True
        mock_stage.GetPrimAtPath.return_value = mock_parent

        # PrimRange returns no matching child
        mock_usd.PrimRange.return_value = []

        with pytest.raises(ValueError, match="no mesh with points"):
            import_usd_mesh_from_prim("/World/robot", "nonexistent_link")

    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.UsdGeom")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Usd")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Gf")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Vt")
    def test_successful_import(
        self, mock_vt, mock_gf, mock_usd, mock_usd_geom, mock_omni
    ):
        """Test successful mesh import."""
        mock_stage = MagicMock()
        mock_omni.usd.get_context.return_value.get_stage.return_value = mock_stage

        mock_parent = MagicMock()
        mock_parent.IsValid.return_value = True
        mock_stage.GetPrimAtPath.return_value = mock_parent

        # child prim
        mock_child = MagicMock()
        mock_child.GetName.return_value = "child_link"

        # mesh prim
        mock_mesh_prim = MagicMock()
        mock_mesh_prim.GetName.return_value = "mesh_geo"
        mock_mesh_prim.IsA.return_value = True

        # pts
        pts = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        mock_mesh_obj = MagicMock()
        mock_mesh_obj.GetPointsAttr.return_value.Get.return_value = pts
        mock_mesh_obj.GetFaceVertexIndicesAttr.return_value.Get.return_value = [0, 1, 2]
        mock_mesh_obj.GetFaceVertexCountsAttr.return_value.Get.return_value = [3]
        mock_usd_geom.Mesh.return_value = mock_mesh_obj

        # make find_mesh_under find something: PrimRange for find_mesh_under
        # outer loop: child matches name
        mock_child.IsA.return_value = False

        # inner loop: mesh prim under child
        def prim_range_side_effect(parent, _trav=None):
            if parent is mock_parent:
                return [mock_child]
            if parent is mock_child:
                return [mock_mesh_prim]
            return []

        mock_usd.PrimRange.side_effect = prim_range_side_effect

        # xform cache
        mock_xf_cache = MagicMock()
        mock_rel_xf = MagicMock()
        mock_rel_xf.ExtractRotationMatrix.return_value = np.eye(3)
        mock_rel_xf.ExtractTranslation.return_value = np.zeros(3)

        mock_xf_identity = MagicMock()
        mock_xf_identity.__mul__ = MagicMock(return_value=mock_rel_xf)
        mock_xf_identity.GetInverse.return_value = MagicMock()
        mock_xf_cache.GetLocalToWorldTransform.return_value = mock_xf_identity
        mock_usd_geom.XformCache.return_value = mock_xf_cache

        # dest mesh
        mock_dest = MagicMock()
        mock_usd_geom.Mesh.Define.return_value = mock_dest

        # Vt.Vec3fArray
        mock_vt.Vec3fArray.return_value = pts

        # Gf.Vec3f
        mock_gf.Vec3f.side_effect = lambda *a: list(a)

        pos = np.array([1.0, 2.0, 3.0])
        result = import_usd_mesh_from_prim(
            "/World/robot",
            "child_link",
            pos=pos,
            display_color=(1, 0, 0),
        )
        assert isinstance(result, USDMesh)

    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.omni")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.UsdGeom")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Usd")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Gf")
    @patch("adi_sensors.tactile.surrogate_physics.usd.usdmesh.Vt")
    def test_import_with_body_prim_name(
        self, mock_vt, mock_gf, mock_usd, mock_usd_geom, mock_omni
    ):
        """Test import with ``body_prim_name`` for reference frame."""
        mock_stage = MagicMock()
        mock_omni.usd.get_context.return_value.get_stage.return_value = mock_stage

        mock_parent = MagicMock()
        mock_parent.IsValid.return_value = True
        mock_stage.GetPrimAtPath.return_value = mock_parent

        mock_child = MagicMock()
        mock_child.GetName.return_value = "child_link"

        mock_body = MagicMock()
        mock_body.GetName.return_value = "body_link"

        mock_mesh_prim = MagicMock()
        mock_mesh_prim.GetName.return_value = "mesh_geo"
        mock_mesh_prim.IsA.return_value = True

        pts = [[0, 0, 0]]
        mock_mesh_obj = MagicMock()
        mock_mesh_obj.GetPointsAttr.return_value.Get.return_value = pts
        mock_mesh_obj.GetFaceVertexIndicesAttr.return_value.Get.return_value = [0]
        mock_mesh_obj.GetFaceVertexCountsAttr.return_value.Get.return_value = [1]
        mock_usd_geom.Mesh.return_value = mock_mesh_obj

        def prim_range_side_effect(parent, _trav=None):
            if parent is mock_parent:
                return [mock_body, mock_child]
            if parent is mock_child:
                return [mock_mesh_prim]
            return []

        mock_usd.PrimRange.side_effect = prim_range_side_effect

        mock_rel_xf = MagicMock()
        mock_rel_xf.ExtractRotationMatrix.return_value = np.eye(3)
        mock_rel_xf.ExtractTranslation.return_value = np.zeros(3)

        mock_xf_identity = MagicMock()
        mock_xf_identity.__mul__ = MagicMock(return_value=mock_rel_xf)
        mock_xf_identity.GetInverse.return_value = MagicMock()
        mock_xf_cache = MagicMock()
        mock_xf_cache.GetLocalToWorldTransform.return_value = mock_xf_identity
        mock_usd_geom.XformCache.return_value = mock_xf_cache

        mock_dest = MagicMock()
        mock_usd_geom.Mesh.Define.return_value = mock_dest
        mock_vt.Vec3fArray.return_value = pts
        mock_gf.Vec3f.side_effect = lambda *a: list(a)

        result = import_usd_mesh_from_prim(
            "/World/robot",
            "child_link",
            body_prim_name="body_link",
            local_offset=np.array([0.01, 0.0, 0.0]),
        )
        assert isinstance(result, USDMesh)


class TestUSDMeshProperties:
    """Test ``USDMesh`` property accessors."""

    def test_pos_property(self):
        """Test ``pos`` property getter."""
        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]

        usd_mesh = USDMesh(mock_prim, pos=(5.0, 6.0, 7.0))
        assert usd_mesh.pos == (5.0, 6.0, 7.0)

    def test_quat_property(self):
        """Test ``quat`` property getter."""
        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]

        usd_mesh = USDMesh(mock_prim, quat=(0.5, 0.5, 0.5, 0.5))
        assert usd_mesh.quat == (0.5, 0.5, 0.5, 0.5)

    def test_render_initializes_stage(self):
        """Test ``render_usd_mesh`` initializes stage and fabric on first call."""
        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [[0, 0, 0]]

        usd_mesh = USDMesh(mock_prim)
        assert usd_mesh.stage is None
        usd_mesh.stage = Mock()
        usd_mesh.fabric_prim = Mock()
        usd_mesh.fabric_prim.HasAttribute.return_value = True

        usd_mesh.render_usd_mesh(np.array([[1, 2, 3]]))
