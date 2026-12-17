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

# pylint: disable=protected-access

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np
import pytest

from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    NeoHookeanConstitution,
)
from adi_sensors.tactile.surrogate_physics.usd import usdinterface
from adi_sensors.tactile.surrogate_physics.usd.usdinterface import (
    UIPCInterface,
    apply_api,
    decompose_world_transform,
    get_api_instance_names,
    ipc_prim_path,
    order_points_along_path,
    resample_polyline,
)


@pytest.fixture(name="interface")
def _interface_fixture(monkeypatch):
    """A fresh UIPCInterface (it's a singleton) with a mock world and two mock sensors."""
    monkeypatch.delattr(UIPCInterface, "_instance", raising=False)
    interface = UIPCInterface()
    interface._ipc_world = MagicMock()
    interface._tactiles = [(MagicMock(), MagicMock()), (MagicMock(), MagicMock())]
    return interface


def test_step_sends_each_sensors_contacts_to_its_viz(interface):
    """Every step, each sensor's local-frame contacts go to its own TactileViz."""
    interface.step_ipc_world()

    for tactile, viz in interface._tactiles:
        tactile.extract_contact_forces.assert_called_once_with(local_coords=True)
        viz.update.assert_called_once_with(tactile.extract_contact_forces.return_value)


def test_step_reads_contacts_after_world_step(interface):
    """Contacts are read from the freshly stepped world."""
    tactile, viz = interface._tactiles[0]
    order = MagicMock()
    order.attach_mock(interface._ipc_world.step, "step")
    order.attach_mock(tactile.extract_contact_forces, "extract")
    order.attach_mock(viz.update, "update")

    interface.step_ipc_world()

    assert order.mock_calls == [
        call.step(),
        call.extract(local_coords=True),
        call.update(tactile.extract_contact_forces.return_value),
    ]


def test_step_without_world_produces_no_output(interface):
    """Before the IPC world exists, stepping reads no contacts."""
    interface._ipc_world = None

    interface.step_ipc_world()

    for tactile, viz in interface._tactiles:
        tactile.extract_contact_forces.assert_not_called()
        viz.update.assert_not_called()


def test_close_destroys_viz_and_stops_output(interface):
    """Closing the world closes every window and later steps produce no output."""
    sensors = list(interface._tactiles)

    interface.close_ipc_world()
    interface.step_ipc_world()

    assert not interface._tactiles
    for tactile, viz in sensors:
        viz.destroy.assert_called_once()
        tactile.extract_contact_forces.assert_not_called()


def _prim(path, type_token=None):
    """A mock prim at ``path`` whose constraint ``c0`` has the given type token."""
    prim = MagicMock(name=path)
    prim.GetPath.return_value = path
    prim.GetAttribute.return_value.Get.return_value = type_token
    return prim


def _ipc_object(prim):
    """A mock IPC object backed by ``prim``."""
    obj = MagicMock()
    obj.usd_mesh.prim.GetPrim.return_value = prim
    return obj


def test_ipc_prim_path_is_next_to_the_prim():
    """The IPC mesh prim sits beside its source prim, prefixed with ``ipc_``."""
    prim = MagicMock()
    prim.GetParent.return_value.GetPath.return_value = "/World/robot"
    prim.GetName.return_value = "pad"

    assert ipc_prim_path(prim) == "/World/robot/ipc_pad"


def test_order_points_along_path_recovers_a_shuffled_curve():
    """A shuffled helix comes back in curve order, from either end."""
    t = np.linspace(0, 4 * np.pi, 120)
    curve = np.c_[np.cos(t), np.sin(t), 0.1 * t]
    shuffled = curve[np.random.default_rng(0).permutation(len(curve))]

    ordered = order_points_along_path(shuffled)

    assert np.allclose(ordered, curve) or np.allclose(ordered, curve[::-1])


def test_resample_polyline_keeps_endpoints_and_min_step():
    """Resampling keeps both endpoints and spaces the points at least ``min_step`` apart."""
    line = np.c_[np.linspace(0, 1, 50), np.zeros(50), np.zeros(50)]

    out = resample_polyline(line, min_step=0.1)

    assert np.allclose(out[0], line[0]) and np.allclose(out[-1], line[-1])
    assert np.all(np.linalg.norm(np.diff(out, axis=0), axis=1) >= 0.1 - 1e-12)


def test_hand_over_copies_every_constraint_and_disables_source(interface, monkeypatch):
    """Each constraint instance and the collision filter are copied, then the source is disabled."""
    monkeypatch.setattr(usdinterface, "get_api_instance_names", lambda *_: ["c0", "c1"])
    copy_api = MagicMock()
    rebind = MagicMock()
    interface._UIPCInterface__copy_applied_api = copy_api
    interface._UIPCInterface__rebind_material = rebind
    src, dst = MagicMock(), MagicMock()

    interface._UIPCInterface__hand_over(src, dst)

    rebind.assert_called_once_with(src_prim=src, dst_prim=dst)
    assert copy_api.call_args_list == [
        call(src, dst, schema_identifier="IPCConstraintAPI", instance_name="c0"),
        call(src, dst, schema_identifier="IPCConstraintAPI", instance_name="c1"),
        call(src, dst, schema_identifier="IPCCollisionFilterAPI"),
    ]
    src.SetActive.assert_called_once_with(False)


def test_filter_lists_group_each_object_with_its_targets(interface):
    """An object with filter targets forms one exclusion group with them."""
    prim_a, prim_b = _prim("/a"), _prim("/b")
    prim_b.HasAPI.return_value = False
    prim_a.GetRelationship.return_value.GetTargets.return_value = ["/b"]
    obj_a, obj_b = _ipc_object(prim_a), _ipc_object(prim_b)
    obj_a.usd_mesh.prim.GetPrim.return_value.GetPath.return_value = "/a"
    obj_b.usd_mesh.prim.GetPrim.return_value.GetPath.return_value = "/b"

    groups = interface._UIPCInterface__get_ipc_filter_lists([obj_a, obj_b])

    assert groups == [[obj_a, obj_b]]


def test_filter_lists_reject_a_dangling_target(interface):
    """A filter target that is no IPC object raises a ValueError naming the prim."""
    prim_a = _prim("/a")
    prim_a.GetRelationship.return_value.GetTargets.return_value = ["/missing"]

    with pytest.raises(ValueError, match="dangling"):
        interface._UIPCInterface__get_ipc_filter_lists([_ipc_object(prim_a)])


def test_register_constraints_dispatches_by_type(interface, monkeypatch):
    """The authored type picks the registration function and its release handle is kept."""
    monkeypatch.setattr(
        usdinterface, "get_api_instance_names", lambda *_: ["c0", "c1", "c2"]
    )
    prim = _prim("/a")
    prim.GetAttribute.return_value.Get.side_effect = [
        "PRIM_IPC_STATIC",
        "None",  # schema default: nothing to register
        "IPC_FIXEDJOINT",
    ]
    static, fixed = MagicMock(), MagicMock(return_value=None)
    monkeypatch.setattr(usdinterface, "register_prim_ipc_static", static)
    monkeypatch.setattr(usdinterface, "register_ipc_fixedjoint", fixed)

    interface._UIPCInterface__register_constraints([_ipc_object(prim)], MagicMock())

    static.assert_called_once()
    fixed.assert_called_once()
    assert interface._constraint_release_handles == [static.return_value]


def test_register_constraints_rejects_an_unknown_type(interface, monkeypatch):
    """An unsupported type token raises a ValueError naming the constraint."""
    monkeypatch.setattr(usdinterface, "get_api_instance_names", lambda *_: ["c0"])
    prim = _prim("/a", type_token="NOT_A_TYPE")

    with pytest.raises(ValueError, match="unsupported type"):
        interface._UIPCInterface__register_constraints([_ipc_object(prim)], MagicMock())


def test_get_api_instance_names_lists_the_instances_of_one_schema(monkeypatch):
    """Only instances of the asked multiple-apply schema are returned."""
    monkeypatch.setattr(
        usdinterface.Usd.SchemaRegistry,
        "GetTypeNameAndInstance",
        lambda schema: tuple((schema.split(":") + [""])[:2]),
        raising=False,
    )
    prim = MagicMock()
    prim.GetAppliedSchemas.return_value = [
        "IPCObjectAPI",
        "IPCConstraintAPI:c0",
        "IPCConstraintAPI:c1",
        "IPCCollisionFilterAPI",
    ]

    assert get_api_instance_names(prim, "IPCConstraintAPI") == ["c0", "c1"]


@pytest.mark.parametrize("instance_name", [None, "c0"])
def test_apply_api_applies_what_the_source_has(instance_name):
    """The API (or its named instance) is applied to the destination if authored."""
    src, dst = MagicMock(), MagicMock()
    kwargs = {"schemaIdentifier": "IPCConstraintAPI"}
    if instance_name:
        kwargs["instanceName"] = instance_name

    assert apply_api(src, dst, "IPCConstraintAPI", instance_name)
    dst.ApplyAPI.assert_called_once_with(**kwargs)

    src.HasAPI.return_value = False
    dst.reset_mock()
    assert not apply_api(src, dst, "IPCConstraintAPI", instance_name)
    dst.ApplyAPI.assert_not_called()


def test_decompose_world_transform(monkeypatch):
    """Position, scale and quaternion (wxyz) come from the prim's world transform."""
    transform = MagicMock()
    transform.GetTranslation.return_value = [1.0, 2.0, 3.0]
    transform.GetScale.return_value = [2.0, 2.0, 2.0]
    quat = SimpleNamespace(GetReal=lambda: 0.5, GetImaginary=lambda: [0.1, 0.2, 0.3])
    transform.GetRotation.return_value.GetQuat.return_value = quat
    monkeypatch.setattr(
        usdinterface, "Gf", SimpleNamespace(Transform=lambda _m: transform)
    )
    monkeypatch.setattr(usdinterface, "UsdGeom", MagicMock())
    monkeypatch.setattr(usdinterface, "Usd", MagicMock())

    position, scale, rotation = decompose_world_transform(MagicMock())

    assert np.array_equal(position, [1, 2, 3])
    assert np.array_equal(scale, [2, 2, 2])
    assert np.array_equal(rotation, [0.5, 0.1, 0.2, 0.3])


def _authored(**attributes):
    """A mock prim whose attributes read as ``attributes`` (``None`` when missing)."""
    prim = MagicMock()
    prim.GetAttribute.side_effect = lambda name: MagicMock(
        Get=lambda: attributes.get(name)
    )
    return prim


def _property(name, value):
    return SimpleNamespace(
        GetName=lambda: name, GetBaseName=lambda: name.split(":")[-1], Get=lambda: value
    )


def test_prim_constitution_is_built_from_the_authored_properties(interface):
    """The model's properties and the mass density become its constitution."""
    prim = _authored(**{"ipc:constitutive_model": "NeoHookean"})
    prim.GetAuthoredPropertiesInNamespace.return_value = [
        _property("ipc:mass_density", 1000.0),
        _property("ipc:neo_hookean:youngs_modulus", 1e5),
        _property("ipc:neo_hookean:poisson_ratio", 0.45),
        _property("ipc:neo_hookean:strength_rate", 1e3),
        _property("ipc:rigid_body:kappa", 1.0),  # another model's: ignored
    ]

    constitution = interface._UIPCInterface__get_prim_constitution(prim)

    assert isinstance(constitution, NeoHookeanConstitution)
    assert constitution.properties.youngs_modulus == 1e5
    assert constitution.properties.mass_density == 1000.0


def test_prim_constitution_rejects_an_unknown_model(interface):
    """An unknown ``ipc:constitutive_model`` raises a ValueError."""
    prim = _authored(**{"ipc:constitutive_model": "Plasma"})

    with pytest.raises(ValueError, match="unknown"):
        interface._UIPCInterface__get_prim_constitution(prim)


def test_rebind_material_binds_the_source_material(interface, monkeypatch):
    """The source prim's bound material is bound to the destination prim."""
    shade = MagicMock()
    binding = shade.MaterialBindingAPI.return_value
    binding.ComputeBoundMaterial.return_value = ("material", None)
    monkeypatch.setattr(usdinterface, "UsdShade", shade)

    interface._UIPCInterface__rebind_material(MagicMock(), MagicMock())

    binding.Bind.assert_called_once_with("material")

    binding.reset_mock()
    binding.ComputeBoundMaterial.return_value = (None, None)
    interface._UIPCInterface__rebind_material(MagicMock(), MagicMock())
    binding.Bind.assert_not_called()


def test_copy_applied_api_copies_each_schema_property(interface, monkeypatch):
    """Each property of the schema is copied, with the instance name filled in."""
    monkeypatch.setattr(usdinterface, "apply_api", lambda *_: True)
    prim_def = MagicMock()
    prim_def.GetPropertyNames.return_value = [
        "ipc:constraint:__INSTANCE_NAME__:type",
        "ipc:constraint:__INSTANCE_NAME__:targets",
    ]
    usd = MagicMock()
    usd.SchemaRegistry.return_value.FindAppliedAPIPrimDefinition.return_value = prim_def
    monkeypatch.setattr(usdinterface, "Usd", usd)
    copy_property = MagicMock()
    interface._UIPCInterface__copy_property = copy_property
    src, dst = MagicMock(), MagicMock()

    interface._UIPCInterface__copy_applied_api(src, dst, "IPCConstraintAPI", "c0")

    assert copy_property.call_args_list == [
        call(src, dst, "ipc:constraint:c0:type"),
        call(src, dst, "ipc:constraint:c0:targets"),
    ]


def test_copy_applied_api_skips_what_the_source_lacks(interface, monkeypatch):
    """Nothing is copied when the source has no such API."""
    monkeypatch.setattr(usdinterface, "apply_api", lambda *_: False)
    copy_property = MagicMock()
    interface._UIPCInterface__copy_property = copy_property

    interface._UIPCInterface__copy_applied_api(MagicMock(), MagicMock(), "X")

    copy_property.assert_not_called()


def test_copy_applied_api_rejects_an_unknown_schema(interface, monkeypatch):
    """A schema without a definition raises a ValueError."""
    monkeypatch.setattr(usdinterface, "apply_api", lambda *_: True)
    usd = MagicMock()
    usd.SchemaRegistry.return_value.FindAppliedAPIPrimDefinition.return_value = None
    monkeypatch.setattr(usdinterface, "Usd", usd)

    with pytest.raises(ValueError, match="Unknown applied API schema"):
        interface._UIPCInterface__copy_applied_api(MagicMock(), MagicMock(), "X")


# pylint: disable=invalid-name,missing-function-docstring
class _Relationship:  # stands in for ``Usd.Relationship`` in ``isinstance``
    def __init__(self, targets):
        self._targets = list(targets)

    def IsAuthored(self):
        return True

    def GetTargets(self):
        return list(self._targets)


# pylint: enable=invalid-name,missing-function-docstring


def _copy_setup(monkeypatch, src_prop):
    usd = MagicMock()
    usd.Relationship = _Relationship
    monkeypatch.setattr(usdinterface, "Usd", usd)
    monkeypatch.setattr(usdinterface, "Sdf", SimpleNamespace(Path=lambda p: p))
    src = MagicMock()
    src.GetProperty.return_value = src_prop
    return src, MagicMock()


def test_copy_property_retargets_ipc_objects(interface, monkeypatch):
    """A relationship to an IPC-ized prim is copied pointing at its IPC mesh prim."""
    src, dst = _copy_setup(monkeypatch, _Relationship(["/W/b"]))
    target = src.GetStage.return_value.GetPrimAtPath.return_value
    target.GetParent.return_value.GetPath.return_value = "/W"
    target.GetName.return_value = "b"
    dst.CreateRelationship.return_value.GetTargets.return_value = ["/W/ipc_b"]

    interface._UIPCInterface__copy_property(src, dst, "ipc:filter:targets")

    dst.CreateRelationship.return_value.SetTargets.assert_called_once_with(["/W/ipc_b"])


def test_copy_property_rejects_a_lost_relationship(interface, monkeypatch):
    """Targets that do not read back raise a RuntimeError."""
    src, dst = _copy_setup(monkeypatch, _Relationship(["/W/b"]))
    dst.CreateRelationship.return_value.GetTargets.return_value = []

    with pytest.raises(RuntimeError, match="Failed to copy relationship"):
        interface._UIPCInterface__copy_property(src, dst, "ipc:filter:targets")


@pytest.mark.parametrize("stored", [True, False])
def test_copy_property_copies_attributes(interface, monkeypatch, stored):
    """An attribute is recreated on the destination; a failed set raises."""
    prop = MagicMock()
    prop.IsAuthored.return_value = True
    src, dst = _copy_setup(monkeypatch, prop)
    dst.CreateAttribute.return_value.Set.return_value = stored

    if stored:
        interface._UIPCInterface__copy_property(src, dst, "ipc:mass_density")
        dst.CreateAttribute.return_value.Set.assert_called_once_with(
            src.GetAttribute.return_value.Get.return_value
        )
    else:
        with pytest.raises(RuntimeError, match="Failed to copy attribute"):
            interface._UIPCInterface__copy_property(src, dst, "ipc:mass_density")


def test_copy_property_skips_unauthored_properties(interface, monkeypatch):
    """A property that is not authored on the source is left out."""
    prop = MagicMock()
    prop.IsAuthored.return_value = False
    src, dst = _copy_setup(monkeypatch, prop)

    interface._UIPCInterface__copy_property(src, dst, "ipc:mass_density")

    dst.CreateAttribute.assert_not_called()
    dst.CreateRelationship.assert_not_called()


class _Stage:  # pylint: disable=too-few-public-methods
    """Stands in for ``Usd.Stage`` in ``isinstance``."""


def test_initialize_builds_the_world_from_the_stage(interface, monkeypatch):
    """Objects, world, sensors and constraints are built from the env's stage."""
    usd = MagicMock()
    usd.Stage = _Stage
    monkeypatch.setattr(usdinterface, "Usd", usd)
    world_cls, tactile_cls = MagicMock(), MagicMock()
    monkeypatch.setattr(usdinterface, "IPCWorld", world_cls)
    monkeypatch.setattr(usdinterface, "IPCTactile", tactile_cls)
    objects = [MagicMock()]
    interface._UIPCInterface__get_ipc_objects = MagicMock(return_value=objects)
    interface._UIPCInterface__get_ipc_filter_lists = MagicMock(return_value=[["g"]])
    interface._UIPCInterface__register_constraints = MagicMock()
    viz = MagicMock()
    interface._tactiles = [(objects[0], viz)]
    env, config = MagicMock(), MagicMock()
    env.sim.stage = _Stage()

    interface.initialize_ipc_world(env, None, config)

    world_cls.assert_called_once_with(
        config=config, objs=objects, contact_exclusions=[["g"]]
    )
    assert interface._tactiles == [(tactile_cls.return_value, viz)]
    interface._UIPCInterface__register_constraints.assert_called_once_with(
        objects, env.scene
    )


def test_initialize_rejects_a_foreign_stage(interface, monkeypatch):
    """An env without a USD stage raises a RuntimeError."""
    usd = MagicMock()
    usd.Stage = _Stage
    monkeypatch.setattr(usdinterface, "Usd", usd)
    env = MagicMock()
    env.sim.stage = object()

    with pytest.raises(RuntimeError, match="Usd.Stage"):
        interface.initialize_ipc_world(env, None, MagicMock())


def _scene_prim(attributes):
    """An IPC prim in a mock stage, with the given authored attributes."""
    prim = _authored(**attributes)
    prim.HasAPI.return_value = True
    prim.GetPath.return_value = "/W/pad"
    prim.GetName.return_value = "pad"
    prim.GetParent.return_value.GetPath.return_value = "/W"
    return prim


def _parse_setup(interface, monkeypatch, prim, scale=(1.0, 1.0, 1.0)):
    """Make the interface parse a stage that holds only ``prim``."""
    usd = MagicMock()
    usd.PrimRange.return_value = [prim]
    monkeypatch.setattr(usdinterface, "Usd", usd)
    monkeypatch.setattr(usdinterface, "UsdGeom", MagicMock())
    monkeypatch.setattr(
        usdinterface,
        "decompose_world_transform",
        lambda _p: (np.zeros(3), np.array(scale), np.array([1.0, 0, 0, 0])),
    )
    usd_mesh = MagicMock()
    usd_mesh.mesh = np.ones((3, 3))
    import_mesh = MagicMock(return_value=usd_mesh)
    monkeypatch.setattr(usdinterface, "import_usd_mesh_from_prim", import_mesh)
    for name in ("IPCObject", "IPCMesh", "TactileViz"):
        monkeypatch.setattr(usdinterface, name, MagicMock())
    interface._UIPCInterface__get_prim_constitution = MagicMock()
    interface._UIPCInterface__hand_over = MagicMock()
    return usd_mesh, import_mesh


def test_parsing_a_prim_builds_an_ipc_object_and_its_sensor(interface, monkeypatch):
    """A tactile prim becomes an IPC object with a pad plot, scaled to its world size."""
    prim = _scene_prim(
        {
            "ipc:tactile:enabled": True,
            "ipc:tactile:size": (0.015, 0.034),
            "ipc:tactile:position_axes": (1, 2),
        }
    )
    usd_mesh, import_mesh = _parse_setup(interface, monkeypatch, prim, scale=(2, 2, 2))
    interface._tactiles = []

    objects = interface._UIPCInterface__get_ipc_objects(MagicMock())

    assert objects == [usdinterface.IPCObject.return_value]
    assert import_mesh.call_args.kwargs["dest_prim_path"] == "/W/ipc_pad"
    assert np.array_equal(usd_mesh.mesh, np.full((3, 3), 2.0))
    interface._UIPCInterface__hand_over.assert_called_once_with(
        prim, usd_mesh.prim.GetPrim.return_value
    )
    usdinterface.TactileViz.assert_called_once_with(
        0.015, 0.034, title="/W/pad", position_axes=(1, 2)
    )
    assert interface._tactiles == [(objects[0], usdinterface.TactileViz.return_value)]


def test_parsing_a_prim_with_a_mesh_file_loads_it(interface, monkeypatch, tmp_path):
    """An ``ipc:meshFile`` becomes the surrogate mesh, placed at the parent's pose."""
    mesh_file = tmp_path / "pad.msh"
    mesh_file.write_text("mesh")
    prim = _scene_prim({"ipc:meshFile": SimpleNamespace(resolvedPath=str(mesh_file))})
    _parse_setup(interface, monkeypatch, prim)

    interface._UIPCInterface__get_ipc_objects(MagicMock())

    kwargs = usdinterface.IPCMesh.call_args.kwargs
    assert kwargs["file_path"] == str(mesh_file)
    assert not kwargs["recenter_mesh"]
    assert usdinterface.IPCObject.call_args.kwargs["surrogate_mesh"] is (
        usdinterface.IPCMesh.return_value
    )


def test_parsing_a_missing_mesh_file_is_rejected(interface, monkeypatch, tmp_path):
    """A mesh file that does not exist raises a FileNotFoundError."""
    missing = SimpleNamespace(resolvedPath=str(tmp_path / "gone.msh"))
    prim = _scene_prim({"ipc:meshFile": missing})
    _parse_setup(interface, monkeypatch, prim)

    with pytest.raises(FileNotFoundError, match="gone.msh"):
        interface._UIPCInterface__get_ipc_objects(MagicMock())


def test_parsing_a_cable_prim_builds_a_cable(interface, monkeypatch):
    """A prim marked ``ipc:is_cable`` goes through the cable builder."""
    prim = _scene_prim({"ipc:is_cable": True})
    _parse_setup(interface, monkeypatch, prim)
    cable = MagicMock()
    interface._UIPCInterface__make_cable = MagicMock(return_value=cable)

    assert interface._UIPCInterface__get_ipc_objects(MagicMock()) == [cable]


def _cable_setup(monkeypatch, points, thickness=0.001):
    """Mock the USD and LibUIPC calls that ``__make_cable`` makes."""
    geom = MagicMock()
    geom.Mesh.return_value.GetPointsAttr.return_value.Get.return_value = points
    geom.XformCache.return_value.GetLocalToWorldTransform.return_value = np.eye(4)
    monkeypatch.setattr(usdinterface, "UsdGeom", geom)
    monkeypatch.setattr(usdinterface, "Usd", MagicMock())
    for name in ("linemesh", "label_surface", "IPCMesh", "IPCObject", "USDMesh"):
        monkeypatch.setattr(usdinterface, name, MagicMock())
    constitution = MagicMock()
    constitution.properties.thickness = thickness
    return constitution


def test_make_cable_builds_a_resampled_centerline(interface, monkeypatch):
    """The points are ordered along the path, resampled and joined into a line mesh."""
    line = np.c_[np.linspace(0, 0.1, 30), np.zeros(30), np.zeros(30)]
    shuffled = line[np.random.default_rng(1).permutation(30)]
    constitution = _cable_setup(monkeypatch, shuffled)
    interface._UIPCInterface__hand_over = MagicMock()
    prim = MagicMock()

    cable = interface._UIPCInterface__make_cable(prim, constitution)

    verts, edges = usdinterface.linemesh.call_args.args
    assert np.allclose(verts[:, 1:], 0) and np.all(np.diff(verts[:, 0]) > 0)
    assert np.all(np.linalg.norm(np.diff(verts, axis=0), axis=1) >= 0.004 - 1e-12)
    assert edges.tolist() == [[i, i + 1] for i in range(len(verts) - 1)]
    assert usdinterface.IPCMesh.return_value._tube_radius == 0.001
    interface._UIPCInterface__hand_over.assert_called_once()
    assert cable is usdinterface.IPCObject.return_value


def test_make_cable_rejections(interface, monkeypatch):
    """A cable needs a thickness and at least two centerline points."""
    constitution = _cable_setup(monkeypatch, np.zeros((5, 3)), thickness=None)
    with pytest.raises(ValueError, match="no 'thickness'"):
        interface._UIPCInterface__make_cable(MagicMock(), constitution)

    constitution = _cable_setup(monkeypatch, np.zeros((1, 3)))
    with pytest.raises(ValueError, match="at least 2"):
        interface._UIPCInterface__make_cable(MagicMock(), constitution)
