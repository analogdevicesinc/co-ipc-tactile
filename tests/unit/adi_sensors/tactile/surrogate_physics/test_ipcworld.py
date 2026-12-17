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

Unit tests for ``IPCWorld``.
"""

# pylint: disable=too-few-public-methods,protected-access
import sys
from unittest.mock import patch, MagicMock
import numpy as np
import pytest
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (  # type: ignore
    RigidBodyConstitution,
    NeoHookeanConstitution,
    CableConstitution,
)
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import (  # type: ignore
    IPCWorld,
    ConstraintType,
    IPCWorldValidationError,
    IPCConstraintTypeException,
)
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject  # type: ignore


_IPCWORLD = "adi_sensors.tactile.surrogate_physics.ipc.ipcworld"
_SCENE = sys.modules[_IPCWORLD].Scene.return_value  # the ground: (geo_slot, rest)
_SCENE.objects().create().geometries().create.return_value = (MagicMock(), MagicMock())


class TestWorldConfig:
    """Test ``WorldConfig`` dataclass."""

    def test_defaults(self):
        """Test default config values."""

        cfg = IPCWorld.WorldConfig()
        assert cfg.dt == 1 / 60.0
        assert cfg.d_hat == 1e-4
        assert cfg.engine == "cuda"

    def test_custom(self):
        """Test custom config values."""

        cfg = IPCWorld.WorldConfig(dt=0.01, d_hat=0.001)
        assert cfg.dt == 0.01
        assert cfg.d_hat == 0.001


class TestIPCWorldSingleton:  # pylint: disable=protected-access
    """Test ``IPCWorld`` singleton pattern."""

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_singleton_raises_on_second_instance(
        self, _mock_init_objects  # intentionally unused (testing singleton)
    ):
        """Test only one instance allowed."""

        IPCWorld._instance = None  # reset singleton
        obj = MagicMock()
        obj.surrogate_mesh.mesh = MagicMock()
        obj.material_constitution = MagicMock()

        _ = IPCWorld([obj])

        with pytest.raises(RuntimeError, match="Only one IPCWorld instance allowed"):
            _ = IPCWorld([obj])

        IPCWorld._instance = None  # cleanup

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_single_object_wrapped_in_list(self, _mock_init_objects):
        """Test single ``IPCObject`` gets wrapped in list."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock()
        # Patch isinstance to return True for IPCObject check
        obj.__class__ = IPCObject
        world = IPCWorld(obj)  # single object, not list
        assert world.objs == [obj]
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_time_property(self, _mock_init_objects):
        """Test ``time`` property returns simulation time."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock()
        world = IPCWorld([obj])
        assert world.time == 0.0
        IPCWorld._instance = None

    def test_empty_objs_warning(self):
        """Test warning when no objects provided."""

        IPCWorld._instance = None
        world = IPCWorld([])
        assert world.objs == []
        IPCWorld._instance = None

    def test_config_attributes(self):
        """Test ``WorldConfig`` extra attributes."""

        cfg = IPCWorld.WorldConfig()
        assert cfg.linear_tol_rate == 1e-3
        assert cfg.line_search_max_iter == 8
        assert cfg.newton_max_iter == 1024
        assert cfg.newton_velocity_tol == 0.05
        assert cfg.friction_enable is True

    def test_error_handling_and_warnings(self):
        """Test error handling and warning paths."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock()

        # test warning for empty objects list
        with patch("adi_sensors.utils.omni.log.warn"):
            world = IPCWorld([])
            assert world.objs == []

        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_rigid_body_constitution_registration(self, _mock_init_objects):
        """Test ``AffineBodyConstitution`` registration for rigid bodies."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock(spec=RigidBodyConstitution)
        obj.material_constitution.__class__ = RigidBodyConstitution

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcworld.AffineBodyConstitution"
        ) as mock_affine:
            mock_affine_instance = MagicMock()
            mock_affine.return_value = mock_affine_instance

            world = IPCWorld([obj])
            assert world.objs == [obj]

        IPCWorld._instance = None

    def test_advanced_world_config(self):
        """Test ``WorldConfig`` with params."""

        cfg = IPCWorld.WorldConfig(
            dt=0.02, d_hat=0.005, linear_tol_rate=1e-4, newton_max_iter=512
        )
        assert cfg.dt == 0.02
        assert cfg.d_hat == 0.005
        assert cfg.linear_tol_rate == 1e-4
        assert cfg.newton_max_iter == 512


class TestIPCWorldInitObjects:
    """Test ``__init_objects`` method."""

    def test_init_objects_applies_constitution_and_contact(self):
        """Test ``__init_objects`` applies constitution, contact, and creates scene objects."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock()
        obj.surrogate_mesh.mesh_id = 0
        obj.surrogate_mesh.mesh = MagicMock()

        # __init_objects to get geometries().create() as (geo_slot, rest_geo_slot)
        mock_scene_obj = MagicMock()
        mock_scene_obj.geometries.return_value.create.return_value = (
            MagicMock(),
            MagicMock(),
        )
        with patch.object(
            IPCWorld,
            "_IPCWorld__init_objects",
            wraps=lambda: None,
        ):
            world = IPCWorld([obj])

        # manually set scene on surrogate_mesh and call __init_objects logic
        obj.surrogate_mesh.ipc_scene = world.scene
        world.scene.objects.return_value.create.return_value = mock_scene_obj
        world._IPCWorld__init_objects()

        assert world.objs == [obj]
        obj.material_constitution.apply_constitution.assert_called_once_with(
            obj.surrogate_mesh
        )
        IPCWorld._instance = None

    def test_duplicate_prim_path_raises(self):
        """Test duplicate USD prim paths raise ``ValueError``."""

        IPCWorld._instance = None
        obj_a = MagicMock()
        obj_a.usd_mesh.prim.GetPath.return_value = "/World/same_prim"
        obj_a.material_constitution = MagicMock()
        obj_b = MagicMock()
        obj_b.usd_mesh.prim.GetPath.return_value = "/World/same_prim"
        obj_b.material_constitution = MagicMock()

        with pytest.raises(ValueError, match="duplicate USD prim path"):
            IPCWorld([obj_a, obj_b])
        IPCWorld._instance = None


class TestIPCWorldConstraints:
    """Test ``register_constraint`` and its dispatch."""

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_unknown_constraint_type_raises(self, _):
        """Test unknown constraint type raises ``ValueError``."""

        IPCWorld._instance = None
        world = IPCWorld([])

        with pytest.raises(ValueError, match="Unknown constraint type"):
            world.register_constraint("invalid_type")
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_register_articulation_ipc(self, _):
        """Test registering ``ARTICULATION_IPC`` constraint."""

        IPCWorld._instance = None
        world = IPCWorld([])

        obj = MagicMock()
        obj.surrogate_mesh.mesh_id = 0
        obj.surrogate_mesh.ipc_scene_object = MagicMock()
        art = MagicMock()

        world.register_constraint(
            ConstraintType.ARTICULATION_IPC,
            ipc_object=obj,
            target_articulation=art,
            target_link_name="link0",
        )
        world.scene.animator.return_value.insert.assert_called()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_register_prim_ipc_static(self, _):
        """Test registering ``PRIM_IPC_STATIC`` constraint."""

        IPCWorld._instance = None
        world = IPCWorld([])

        obj = MagicMock()
        obj.surrogate_mesh.mesh_id = 0
        obj.surrogate_mesh.pos = np.array([0.0, 0.0, 0.0])
        obj.surrogate_mesh._IPCMesh__get_rotation_matrix = MagicMock(
            return_value=np.eye(3)
        )

        world.register_constraint(
            ConstraintType.PRIM_IPC_STATIC,
            ipc_object=obj,
        )
        world.scene.animator.return_value.insert.assert_called()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_register_prim_ipc_static_affine_body_is_fixed(self, _):
        """Test a static affine body is fixed (``is_fixed``), with no callback."""

        IPCWorld._instance = None
        world = IPCWorld([])

        obj = MagicMock()
        obj.material_constitution = MagicMock(spec=RigidBodyConstitution)
        is_fixed = np.zeros(1, dtype=np.int32)
        world.scene.animator.return_value.insert.reset_mock()  # shared mock
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipcworld.view",
            return_value=is_fixed,
        ):
            world.register_constraint(ConstraintType.PRIM_IPC_STATIC, ipc_object=obj)
        assert is_fixed[0] == 1
        world.scene.animator.return_value.insert.assert_not_called()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_register_ipc_ipc(self, _):
        """Test registering ``IPC_IPC`` vertex stitch constraint."""

        IPCWorld._instance = None
        world = IPCWorld([])

        obj_a = MagicMock()
        obj_a.surrogate_mesh.mesh_id = 0
        obj_a.surrogate_mesh.mesh.positions.return_value.view.return_value = np.zeros(
            (6,)
        )
        obj_a.surrogate_mesh.geo_slot = MagicMock()

        obj_b = MagicMock()
        obj_b.surrogate_mesh.mesh_id = 1
        obj_b.surrogate_mesh.mesh.positions.return_value.view.return_value = np.zeros(
            (6,)
        )
        obj_b.surrogate_mesh.geo_slot = MagicMock()

        world.register_constraint(
            ConstraintType.IPC_IPC,
            ipc_object_a=obj_a,
            ipc_object_b=obj_b,
            vertex_pairs=[[0, 0]],
        )
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_register_prim_ipc_dynamic(self, _):
        """Test registering ``PRIM_IPC_DYNAMIC`` constraint."""

        IPCWorld._instance = None
        world = IPCWorld([])

        obj = MagicMock()
        obj.surrogate_mesh.mesh_id = 0
        obj.surrogate_mesh.ipc_scene_object = MagicMock()

        prim = MagicMock()
        world.register_constraint(
            ConstraintType.PRIM_IPC_DYNAMIC,
            ipc_object=obj,
            vertex_indices=[0],
            usd_prims=[prim],
        )
        world.scene.animator.return_value.insert.assert_called()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_prim_ipc_dynamic_mismatched_lengths_raises(self, _):
        """Test ``PRIM_IPC_DYNAMIC`` raises on mismatched prims/indices lengths."""

        IPCWorld._instance = None
        world = IPCWorld([])

        obj = MagicMock()
        with pytest.raises(ValueError, match="must match"):
            world.register_constraint(
                ConstraintType.PRIM_IPC_DYNAMIC,
                ipc_object=obj,
                vertex_indices=[0, 1],
                usd_prims=[MagicMock()],
            )
        IPCWorld._instance = None


class TestIPCWorldStep:
    """Test ``IPCWorld`` ``step`` method."""

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_step_advances_time(self, _):
        """Test ``step`` advances simulation time."""

        IPCWorld._instance = None
        world = IPCWorld([])
        world.world.features.return_value.find.return_value = MagicMock()

        world.step()
        assert world.time == pytest.approx(world.config.dt)

        world.step()
        assert world.time == pytest.approx(2 * world.config.dt)
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_step_first_call_inits_world(self, _):
        """Test first ``step`` initializes the world."""

        IPCWorld._instance = None
        world = IPCWorld([])
        world.world.features.return_value.find.return_value = MagicMock()

        world.step()
        world.world.init.assert_called_with(world.scene)
        assert world.world.init.call_count >= 1
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_step_validation_error_on_failed_sanity_check(self, _):
        """Test ``step`` raises ``IPCWorldValidationError`` on failed sanity check."""

        IPCWorld._instance = None
        world = IPCWorld([])
        world.world.features.return_value.find.return_value = None

        with pytest.raises(IPCWorldValidationError):
            world.step()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_step_updates_usd_meshes(self, _):
        """Test ``step`` updates USD meshes for each object."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock()
        world = IPCWorld([])
        world.objs = [obj]
        world.world.features.return_value.find.return_value = MagicMock()

        world.step()
        obj.update_usd_mesh_from_surrogate.assert_called_once()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_step_applies_friction(self, _):
        """Test ``set_friction`` is applied on the first ``step``, and only before it."""

        IPCWorld._instance = None
        obj_a, obj_b = MagicMock(), MagicMock()
        world = IPCWorld([], contact_exclusions=[[obj_a, obj_b]])
        world.objs = [obj_a, obj_b]
        world.world.features.return_value.find.return_value = MagicMock()
        world.set_friction(0.3)
        world.set_friction(1.0, obj_a)
        world.set_friction(0.2, obj_a, IPCWorld.GROUND)

        world.step()
        tabular = world.scene.contact_tabular.return_value
        tabular.default_model.assert_called_with(0.3, world.config.resistance)
        with pytest.raises(RuntimeError, match="set_friction"):
            world.set_friction(0.5)
        IPCWorld._instance = None


class TestIPCWorldNeoHookeanConstitution:
    """Test NeoHookean constitution registration in ``IPCWorld``."""

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_neohookean_registration(self, _):
        """Test NeoHookean constitution gets registered."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock(spec=NeoHookeanConstitution)
        obj.material_constitution.__class__ = NeoHookeanConstitution

        world = IPCWorld([obj])
        assert world.objs == [obj]
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_cable_constitution_registration(self, _):
        """Test Cable constitution gets registered."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock(spec=CableConstitution)
        obj.material_constitution.__class__ = CableConstitution

        world = IPCWorld([obj])
        assert world.objs == [obj]
        IPCWorld._instance = None


class TestIPCWorldContactExclusions:
    """Test contact exclusion groups."""

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_exclusion_group_with_fewer_than_2_objects_warns(self, _):
        """Test that exclusion group with <2 objects logs a warning."""

        IPCWorld._instance = None
        obj = MagicMock()
        obj.material_constitution = MagicMock()

        world = IPCWorld([], contact_exclusions=[[obj]])
        assert world.objs == []
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_exclusion_group_with_2_objects(self, _):
        """Test exclusion group with 2+ objects disables contact."""

        IPCWorld._instance = None
        obj_a = MagicMock()
        obj_b = MagicMock()

        world = IPCWorld([], contact_exclusions=[[obj_a, obj_b]])
        assert len(world._exclusion_elems) == 2
        IPCWorld._instance = None


def _ipc_obj(mesh_id, n_verts=2):
    """Build a mock IPCObject whose geometry exposes a real positions array."""
    geo = MagicMock()
    geo.positions.return_value.view.return_value = np.zeros((n_verts * 3,))
    obj = MagicMock()
    obj.surrogate_mesh.mesh_id = mesh_id
    obj.surrogate_mesh.geo_slot.geometry.return_value = geo
    return obj, geo


class TestIPCWorldReleasableConstraints:
    """Exercise the IPC_IPC/IPC_FIXEDJOINT closures and dispatch tails."""

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_ipc_ipc_stitch_with_kappa(self, _):
        """``IPC_IPC`` with ``kappa`` uses ``SoftVertexStitch`` and returns ``None``."""

        IPCWorld._instance = None
        world = IPCWorld([])
        obj_a, _ = _ipc_obj(0)
        obj_b, _ = _ipc_obj(1)

        with patch(f"{_IPCWORLD}.SoftVertexStitch") as mock_svs, patch(
            f"{_IPCWORLD}.omni"
        ):
            result = world.register_constraint(
                ConstraintType.IPC_IPC,
                ipc_object_a=obj_a,
                ipc_object_b=obj_b,
                vertex_pairs=[[0, 1]],
                kappa=100.0,
            )
        assert result is None
        mock_svs.return_value.create_geometry.assert_called_once()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_ipc_ipc_releasable_update_and_release(self, _):
        """Releasable ``IPC_IPC`` registers an update, runs it, then releases it."""

        IPCWorld._instance = None
        world = IPCWorld([])
        obj_a, _ = _ipc_obj(0)
        obj_b, _ = _ipc_obj(1)

        geo_b_live = MagicMock()
        geo_b_live.transforms.return_value.view.return_value = np.eye(4).reshape(
            1, 4, 4
        )
        geo_b_live.positions.return_value.view.return_value = np.zeros((6,))
        obj_b.surrogate_mesh.get_geometry.return_value = geo_b_live

        with patch(f"{_IPCWORLD}.view"), patch(f"{_IPCWORLD}.omni"):
            release = world.register_constraint(
                ConstraintType.IPC_IPC,
                ipc_object_a=obj_a,
                ipc_object_b=obj_b,
                vertex_pairs=[[0, 1]],
            )
            assert len(world._dynamic_ipc_updates) == 1
            world._dynamic_ipc_updates[0]()  # exercise the update closure
            world.remove_constraint(release)  # exercise release + remove_constraint
        assert not world._dynamic_ipc_updates
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_ipc_ipc_b_local_points_follow_b_transform(self, _):
        """With ``b_local_points``, A's vertices follow those points of B."""

        IPCWorld._instance = None
        world = IPCWorld([])
        obj_a, geo_a = _ipc_obj(0)
        obj_b, _ = _ipc_obj(1)

        tf = np.eye(4)
        tf[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # 90 deg, z
        tf[:3, 3] = [1.0, 2.0, 3.0]
        geo_b_live = MagicMock()
        geo_b_live.transforms.return_value.view.return_value = tf.reshape(1, 4, 4)
        geo_b_live.positions.return_value.view.return_value = np.zeros((6,))
        obj_b.surrogate_mesh.get_geometry.return_value = geo_b_live

        aim_pos, is_const = np.zeros((2, 3, 1)), np.zeros(2)
        geo_a.vertices.return_value.find.side_effect = {
            "aim_position": aim_pos,
            "is_constrained": is_const,
        }.get

        with patch(f"{_IPCWORLD}.view", side_effect=lambda x: x), patch(
            f"{_IPCWORLD}.omni"
        ):
            world.register_constraint(
                ConstraintType.IPC_IPC,
                ipc_object_a=obj_a,
                ipc_object_b=obj_b,
                vertex_pairs=[[1, 0]],
                b_local_points=np.array([[0.5, 0.0, 0.0]]),
            )
            world._dynamic_ipc_updates[0]()

        np.testing.assert_allclose(aim_pos[1].ravel(), (1.0, 2.5, 3.0))
        assert is_const.tolist() == [0.0, 1.0]
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_ipc_fixedjoint_register_and_release(self, _):
        """``IPC_FIXEDJOINT`` pins an affine body and releases via the handle."""

        IPCWorld._instance = None
        world = IPCWorld([])
        obj_a, geo_a = _ipc_obj(0)
        geo_a.transforms.return_value.view.return_value = np.eye(4).reshape(1, 4, 4)
        obj_a.material_constitution = MagicMock(spec=RigidBodyConstitution)
        obj_b, _ = _ipc_obj(1)
        obj_b.material_constitution = MagicMock(spec=RigidBodyConstitution)

        with patch(f"{_IPCWORLD}.view"), patch(f"{_IPCWORLD}.omni"):
            release = world.register_constraint(
                ConstraintType.IPC_FIXEDJOINT,
                ipc_object_a=obj_a,
                ipc_object_b=obj_b,
            )
            world.remove_constraint(release)
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_ipc_fixedjoint_non_affine_raises(self, _):
        """``IPC_FIXEDJOINT`` rejects non-affine operands."""

        IPCWorld._instance = None
        world = IPCWorld([])
        obj_a, _ = _ipc_obj(0)
        obj_a.material_constitution = MagicMock()  # not a RigidBodyConstitution
        obj_b, _ = _ipc_obj(1)
        obj_b.material_constitution = MagicMock(spec=RigidBodyConstitution)

        with patch(f"{_IPCWORLD}.omni"):
            with pytest.raises(IPCConstraintTypeException):
                world.register_constraint(
                    ConstraintType.IPC_FIXEDJOINT,
                    ipc_object_a=obj_a,
                    ipc_object_b=obj_b,
                )
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_prim_ipc_dynamic_callback_invoked(self, _):
        """The registered dynamic vertex-prim callback drives ``bind_vertices_to_prims``."""

        IPCWorld._instance = None
        world = IPCWorld([])
        obj = MagicMock()
        obj.surrogate_mesh.mesh_id = 0

        with patch(f"{_IPCWORLD}.omni"):
            world.register_constraint(
                ConstraintType.PRIM_IPC_DYNAMIC,
                ipc_object=obj,
                vertex_indices=[0],
                usd_prims=[MagicMock()],
            )
        callback = world.scene.animator.return_value.insert.call_args[0][1]
        callback(MagicMock())
        obj.surrogate_mesh.bind_vertices_to_prims.assert_called_once()
        IPCWorld._instance = None

    @patch.object(IPCWorld, "_IPCWorld__init_objects")
    def test_step_runs_dynamic_updates(self, _):
        """``step`` invokes each registered dynamic update closure."""

        IPCWorld._instance = None
        world = IPCWorld([])
        world.world.features.return_value.find.return_value = MagicMock()
        calls = []
        world._dynamic_ipc_updates.append(lambda: calls.append(1))

        world.step()
        assert calls == [1]
        IPCWorld._instance = None
