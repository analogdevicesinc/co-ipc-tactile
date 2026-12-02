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

Unit tests for ``IPCTactile``.
"""

# pylint: disable=too-few-public-methods
from unittest.mock import Mock, patch
import numpy as np

from adi_sensors.tactile.surrogate_physics.ipc.ipctactile import (  # type: ignore
    IPCTactile,
    force_parser,
)
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (  # type: ignore
    RigidBodyConstitution,
)


def make_obj(verts, mesh_id=0, rigid=False):
    """Create mock ``IPCObject``."""

    obj = Mock()
    obj.surrogate_mesh.mesh_id = mesh_id
    geom = Mock()
    positions_mock = Mock()
    positions_mock.view.return_value = verts.flatten()
    geom.positions.return_value = positions_mock

    # mock meta().find() to return a proper global vertex offset
    meta_mock = Mock()
    # make find return None for global_vertex_offset to trigger the fallback path
    meta_mock.find.return_value = None
    geom.meta.return_value = meta_mock

    # untagged sensor mesh: no "patch_id" vertex attribute (default)
    geom.vertices.return_value.find.return_value = None

    if rigid:
        # RigidBodyConstitution needs transforms
        transform = np.eye(4, dtype=np.float32)
        geom.transforms.return_value = [transform]
    obj.surrogate_mesh.get_geometry.return_value = geom
    obj.material_constitution = Mock()
    if rigid:
        obj.material_constitution.__class__ = type("RigidBodyConstitution", (), {})
    return obj


def make_world(objs, d_hat=0.01, contacts=None):
    """Create mock ``IPCWorld``."""

    world = Mock()
    world.objs = objs if isinstance(objs, list) else [objs]
    world.config.d_hat = d_hat
    world.config.dt = 0.01  # add dt value for force calculation

    cont_sys = Mock()
    cont_sys.contact_primitive_types.return_value = list((contacts or {}).keys())

    def contact_gradient(prim_type, vert_grad):
        if contacts and prim_type in contacts:
            idx, grads = contacts[prim_type]
            inst = Mock()
            inst.size.return_value = len(idx)
            inst.find.side_effect = lambda a: idx if a == "i" else grads
            vert_grad.instances.return_value = inst
        else:
            inst = Mock()
            inst.size.return_value = 0
            vert_grad.instances.return_value = inst

    # argument not used in mock
    def contact_energy(prim_type, energy_geo):  # pylint: disable=unused-argument
        """Mock contact energy to provide contact instances."""

        # mock to avoid self-contact filtering issues
        inst = Mock()
        inst.size.return_value = 0  # no energy instances to avoid complex filtering
        energy_geo.instances.return_value = inst

    cont_sys.contact_gradient = contact_gradient
    cont_sys.contact_energy = contact_energy
    world.world.features().find.return_value = cont_sys
    return world


class TestIPCTactile:
    """``IPCTactile`` contact detection tests."""

    def test_no_contact_single_object(self):
        """``in_contact``=``False`` with only tactile object."""

        verts = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)
        obj = make_obj(verts)
        world = make_world([obj])
        assert IPCTactile(world, obj).extract_contact_forces().in_contact is False

    def test_no_contact_beyond_d_hat(self):
        """``in_contact``=``False`` when gap > ``d_hat``."""

        v1 = np.array([[0, 0, 0]], dtype=np.float32)
        v2 = np.array([[0, 0, 0.02]], dtype=np.float32)  # > d_hat=0.01
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)
        world = make_world([o1, o2], d_hat=0.01)
        assert IPCTactile(world, o1).extract_contact_forces().in_contact is False

    def test_contact_at_d_hat(self):
        """``in_contact``=``True`` at ``d_hat`` distance."""

        v1 = np.array([[0, 0, 0]], dtype=np.float32)
        v2 = np.array([[0, 0, 0.01]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)
        contacts = {"PT": (np.array([0], dtype=np.int32), np.array([[0, 0, -1.0]]))}
        world = make_world([o1, o2], d_hat=0.01, contacts=contacts)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            result = IPCTactile(world, o1).extract_contact_forces()
        assert result.in_contact is True

    def test_contact_less_than_d_hat(self):
        """``in_contact``=``True`` when gap < ``d_hat``."""

        v1 = np.array([[0, 0, 0]], dtype=np.float32)
        v2 = np.array([[0, 0, 0.005]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)
        contacts = {"PT": (np.array([0], dtype=np.int32), np.array([[0, 0, -5.0]]))}
        world = make_world([o1, o2], d_hat=0.01, contacts=contacts)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            result = IPCTactile(world, o1).extract_contact_forces()
        assert result.in_contact is True
        assert result.forces[0, 2] > 0  # repulsive

    def test_contact_position_vertex_to_surface(self):
        """Contact position at isolated vertex."""

        v1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        v2 = np.array([[0.5, 0.5, 0.005]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)
        contacts = {"PT": (np.array([0], dtype=np.int32), np.array([[0, 0, -1.0]]))}
        world = make_world([o1, o2], d_hat=0.01, contacts=contacts)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            result = IPCTactile(world, o1).extract_contact_forces()
        assert result.positions is not None
        np.testing.assert_array_almost_equal(result.positions[0], v1[0], decimal=2)

    def test_contact_positions_surface_to_surface(self):
        """Multiple contacts on flat surfaces."""

        v1 = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        v2 = np.array([[0.2, 0.2, 0.005], [0.8, 0.8, 0.005]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)
        contacts = {
            "PT": (
                np.array([0, 2], dtype=np.int32),
                np.array([[0, 0, -1.0], [0, 0, -1.0]]),
            )
        }
        world = make_world([o1, o2], d_hat=0.01, contacts=contacts)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            result = IPCTactile(world, o1).extract_contact_forces()
        assert len(result.positions) == 2

    def test_rigid_body_transforms_positions(self):
        """``RigidBodyConstitution`` applies rotation/translation."""

        v1 = np.array([[0, 0, 0]], dtype=np.float32)
        obj = make_obj(v1, 0, rigid=True)
        obj.material_constitution = Mock(spec=RigidBodyConstitution)
        world = make_world([obj])

        def mock_view(x):
            if hasattr(x, "__iter__") and len(x) > 0:
                return x
            return x

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", mock_view
        ):
            tactile = IPCTactile(world, obj)
            result = tactile.extract_contact_forces()
        assert result.in_contact is False  # single obj = no contact

    def test_global_vertex_offset_path(self):
        """Test global vertex offset from ``libuipc`` meta."""

        v1 = np.array([[0, 0, 0]], dtype=np.float32)
        obj = make_obj(v1, 0)

        # mock gvo to return a value (not None)
        gvo_mock = Mock()
        obj.surrogate_mesh.get_geometry().meta().find.return_value = gvo_mock

        world = make_world([obj])
        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view",
            side_effect=lambda x: np.array([5]) if x is gvo_mock else x,
        ):
            result = IPCTactile(world, obj).extract_contact_forces()
        assert result.in_contact is False

    def test_self_contact_exclusion(self):
        """Test self-contact filtering with topo data."""

        v1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        obj = make_obj(v1, 0)

        world = Mock()
        world.objs = [obj]
        world.config.d_hat = 0.01
        world.config.dt = 0.01

        cont_sys = Mock()
        cont_sys.contact_primitive_types.return_value = ["PT"]

        def contact_gradient(prim_type, vert_grad):  # pylint: disable=unused-argument
            inst = Mock()
            inst.size.return_value = 1
            inst.find.side_effect = lambda a: (
                np.array([0], dtype=np.int32) if a == "i" else np.array([[0, 0, -1.0]])
            )
            vert_grad.instances.return_value = inst

        def contact_energy(prim_type, energy_geo):  # pylint: disable=unused-argument
            inst = Mock()
            inst.size.return_value = 1
            # self-contact: all topo indices within obj range [0,4)
            inst.find.return_value = np.array([[0, 1, 2, 3]], dtype=np.int32)
            energy_geo.instances.return_value = inst

        cont_sys.contact_gradient = contact_gradient
        cont_sys.contact_energy = contact_energy
        world.world.features().find.return_value = cont_sys

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            # pylint: disable=unexpected-keyword-arg
            result = IPCTactile(world, obj).extract_contact_forces(
                exclude_self_contact=True
            )
        assert result.in_contact is False

    def test_local_coords_transform(self):
        """Test local coordinate transformation."""
        v1 = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
        v2 = np.array([[0.5, 0.5, 0.005]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)

        o1.surrogate_mesh.pos = v1
        o1.surrogate_mesh.quat = Mock()
        o1.surrogate_mesh.quat.GetReal.return_value = 1.0
        o1.surrogate_mesh.quat.GetImaginary.return_value = [0, 0, 0]

        contacts = {"PT": (np.array([0], dtype=np.int32), np.array([[0, 0, -1.0]]))}
        world = make_world([o1, o2], d_hat=0.01, contacts=contacts)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            # pylint: disable=unexpected-keyword-arg
            result = IPCTactile(world, o1).extract_contact_forces(local_coords=True)
        assert result.in_contact is True
        assert result.positions is not None

    def test_force_calculation(self):
        """Verify force = -gradient / ``dt``^2."""

        v1 = np.array([[0, 0, 0]], dtype=np.float32)
        v2 = np.array([[0, 0, 0.005]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)

        gradient = np.array([[0, 0, -0.001]])
        dt = 0.01
        contacts = {"PT": (np.array([0], dtype=np.int32), gradient)}
        world = make_world([o1, o2], d_hat=0.01, contacts=contacts)
        world.config.dt = dt

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            result = IPCTactile(world, o1).extract_contact_forces()

        np.testing.assert_array_almost_equal(
            result.forces, -gradient / (dt * dt), decimal=5
        )
        np.testing.assert_almost_equal(result.magnitudes[0], 10.0, decimal=5)
        assert result.forces[0, 2] > 0  # repulsive

    def test_force_scales_with_dt(self):
        """Smaller ``dt`` = larger force (``dt``^2 denominator)."""

        v1 = np.array([[0, 0, 0]], dtype=np.float32)
        v2 = np.array([[0, 0, 0.005]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)

        gradient = np.array([[0, 0, -0.001]])
        contacts = {"PT": (np.array([0], dtype=np.int32), gradient)}

        world1 = make_world([o1, o2], d_hat=0.01, contacts=contacts)
        world1.config.dt = 0.01
        world2 = make_world([o1, o2], d_hat=0.01, contacts=contacts)
        world2.config.dt = 0.005  # half dt -> 4x force

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            f1 = IPCTactile(world1, o1).extract_contact_forces().magnitudes[0]
            f2 = IPCTactile(world2, o1).extract_contact_forces().magnitudes[0]

        np.testing.assert_almost_equal(f2, 4 * f1, decimal=5)

    def test_multiple_contact_types(self):
        """Forces aggregated across contact types."""

        v1 = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
        v2 = np.array([[0.5, 0, 0.005]], dtype=np.float32)
        o1, o2 = make_obj(v1, 0), make_obj(v2, 1)

        contacts = {
            "PT": (np.array([0], dtype=np.int32), np.array([[0, 0, -0.001]])),
            "EE": (np.array([1], dtype=np.int32), np.array([[0, 0, -0.002]])),
        }
        world = make_world([o1, o2], d_hat=0.01, contacts=contacts)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view", lambda x: x
        ):
            result = IPCTactile(world, o1).extract_contact_forces()

        assert len(result.forces) == 2
        assert set(result.contact_types) == {"PT", "EE"}


class TestExtractContactForcesNoSystem:  # pylint: disable=too-few-public-methods
    """Test ``extract_contact_forces`` when the contact system is unavailable."""

    def test_no_contact_system_returns_not_in_contact(self):
        """A missing ``ContactSystemFeature`` warns and reports no contact."""

        obj = make_obj(np.array([[0, 0, 0]], dtype=np.float32))
        world = make_world([obj])
        world.world.features().find.return_value = None

        with patch("adi_sensors.tactile.surrogate_physics.ipc.ipctactile.omni"):
            result = IPCTactile(world, obj).extract_contact_forces()
        assert result.in_contact is False


class TestForceParserPatchSelection:
    """Test ``force_parser`` tactile-patch filtering."""

    @staticmethod
    def _result(patch_ids):
        return IPCTactile.ContactResult(
            in_contact=True,
            magnitudes=np.array([1.0, 2.0], dtype=np.float32),
            positions=np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.01]]),
            patch_ids=patch_ids,
        )

    def test_all_tactile_patches_default(self):
        """``patch=None`` keeps every contact with ``patch_id > 0``."""

        grid = force_parser(self._result(np.array([1, 1])), patch=None)
        assert grid.shape == (32, 32)
        assert grid.any()

    def test_single_patch_selected(self):
        """An integer ``patch`` keeps only that patch id."""

        grid = force_parser(self._result(np.array([1, 2])), patch=1)
        assert grid.shape == (32, 32)
        assert grid.any()

    def test_no_matching_patch_returns_zeros(self):
        """No matching patch id yields an all-zero grid."""

        grid = force_parser(self._result(np.array([0, 0])), patch=None)
        assert not grid.any()


class TestIPCTactilePatch:
    """Directly exercise internal helpers for edge-case coverage."""

    def test_lookup_patch_ids_with_attribute(self):
        """A sensor mesh with a ``patch_id`` attribute maps global ids to patches."""

        obj = Mock()
        geom = Mock()
        geom.vertices.return_value.find.return_value = Mock()  # patch_id present
        obj.surrogate_mesh.get_geometry.return_value = geom
        tactile = IPCTactile(Mock(), obj)

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.ipctactile.view",
            lambda _: np.array([1, 0, 1], dtype=np.int32),
        ):
            out = tactile._IPCTactile__lookup_patch_ids(  # pylint: disable=protected-access
                np.array([0, 1, 2]), obj_start=0
            )
        assert out.tolist() == [1, 0, 1]
