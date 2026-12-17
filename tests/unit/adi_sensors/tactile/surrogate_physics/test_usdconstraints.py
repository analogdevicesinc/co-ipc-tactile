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
from unittest.mock import MagicMock

import numpy as np
import pytest

from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    NeoHookeanConstitution,
    RigidBodyConstitution,
)
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import ConstraintType
from adi_sensors.tactile.surrogate_physics.usd import usdconstraints
from adi_sensors.tactile.surrogate_physics.usd.usdconstraints import (
    EnvArticulationView,
    boundary_stitch_indices,
    match_targets_to_vertices,
    register_ipc_fixedjoint,
    register_ipc_ipc,
    register_prim_ipc_articulation,
    register_prim_ipc_dynamic,
    register_prim_ipc_static,
    resolve_articulation_link_path,
    resolve_ipc_ipc_targets,
    rigid_world_to_local,
    stitch_marker_vertex_pairs,
    surface_triangles_with_mesh_indices,
    world_vertex_positions,
)


def _at(monkeypatch, positions):
    """Make ``UsdGeom`` report ``positions[prim]`` as each prim's world translation."""

    def xformable(prim):
        transform = MagicMock()
        world = transform.ComputeLocalToWorldTransform.return_value
        world.ExtractTranslation.return_value = positions[prim]
        return transform

    monkeypatch.setattr(usdconstraints, "UsdGeom", SimpleNamespace(Xformable=xformable))


def _rigid_object(tf):
    """A mock rigid IPC object whose rest vertices are unit axes under transform ``tf``."""
    obj = MagicMock()
    obj.material_constitution = MagicMock(spec=RigidBodyConstitution)
    mesh = obj.surrogate_mesh.mesh
    mesh.positions.return_value.view.return_value = np.eye(3)
    mesh.transforms.return_value.view.return_value = [tf]
    return obj


def _transform():
    """A 90 degree rotation about z plus a translation."""
    tf = np.eye(4)
    tf[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    tf[:3, 3] = [1.0, 2.0, 3.0]
    return tf


def test_boundary_stitch_indices_are_the_nearest_vertex_and_its_ring():
    """The nearest vertex and the vertices sharing a triangle with it, sorted."""
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 0], [6, 5, 0]], float)
    triangles = np.array([[0, 1, 2], [3, 4, 3]])

    assert boundary_stitch_indices(positions, triangles, np.array([0.1, 0, 0])) == [
        0,
        1,
        2,
    ]
    assert boundary_stitch_indices(positions, triangles, np.array([5.9, 5, 0])) == [
        3,
        4,
    ]


def test_boundary_stitch_indices_of_a_vertex_without_triangles():
    """A vertex in no triangle is stitched on its own."""
    positions = np.array([[0, 0, 0], [9, 9, 9]], float)

    assert boundary_stitch_indices(positions, np.zeros((0, 3), int), positions[1]) == [
        1
    ]


def test_match_targets_to_vertices_minimises_total_distance(monkeypatch):
    """Both targets are assigned one-to-one, with the smallest summed distance."""
    near, far = "near", "far"
    _at(monkeypatch, {near: np.array([0.0, 0, 0]), far: np.array([10.0, 0, 0])})
    vertices = np.array([[4.0, 0, 0], [12.0, 0, 0]])

    assert match_targets_to_vertices(vertices, [far, near]) == [near, far]


def test_rigid_world_to_local_inverts_world_vertex_positions():
    """Local coordinates map back onto the rigid body's world vertices."""
    obj = _rigid_object(_transform())

    world = world_vertex_positions(obj)

    assert np.allclose(world[0], [1.0, 3.0, 3.0])  # x axis: rotated, then shifted
    assert np.allclose(rigid_world_to_local(obj, world), np.eye(3))


def test_stitch_pairs_to_a_rigid_body_anchor_a_ring_at_the_marker(monkeypatch):
    """Without kappa, a ring on A pins to local points of rigid B around the marker."""
    marker, usd_prim = MagicMock(), MagicMock()
    marker.GetAttribute.return_value.Get.return_value = 0.0
    marker_pos = np.array([1.0, 2.0, 3.0])
    _at(monkeypatch, {marker: marker_pos})
    obj_b = _rigid_object(_transform())
    pos_a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    tris_a = np.array([[0, 1, 2]])

    pairs, local_points, kappa = stitch_marker_vertex_pairs(
        marker, usd_prim, "c0", pos_a, tris_a, obj_b, True, None
    )

    assert pairs == [[0, 0], [1, 0], [2, 0]]
    assert kappa is None
    world = marker_pos + (pos_a - pos_a.mean(axis=0))  # the ring centred on the marker
    assert np.allclose(np.array(local_points), rigid_world_to_local(obj_b, world))


def test_stitch_pairs_between_soft_bodies_pick_the_nearest_vertex(monkeypatch):
    """With a positive marker kappa, each A vertex pairs with the closest B vertex."""
    marker, usd_prim = MagicMock(), MagicMock()
    marker.GetAttribute.return_value.Get.return_value = 7.0
    _at(monkeypatch, {marker: np.zeros(3)})
    pos_b = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    monkeypatch.setattr(usdconstraints, "world_vertex_positions", lambda _o: pos_b)
    monkeypatch.setattr(
        usdconstraints,
        "surface_triangles_with_mesh_indices",
        lambda _o: np.array([[0, 1, 2]]),
    )
    pos_a = np.array([[0, 0.09, 0], [0, 0, 0.09]])
    tris_a = np.array([[0, 1, 1]])

    pairs, local_points, kappa = stitch_marker_vertex_pairs(
        marker, usd_prim, "c0", pos_a, tris_a, MagicMock(), False, None
    )

    assert pairs == [[0, 1], [1, 2]]
    assert not local_points
    assert kappa == 7.0


def test_stitch_marker_without_the_schema_is_rejected():
    """A marker lacking ``IPCVertexStitchAPI`` raises a ValueError naming it."""
    marker = MagicMock()
    marker.HasAPI.return_value = False

    with pytest.raises(ValueError, match="IPCVertexStitchAPI"):
        stitch_marker_vertex_pairs(
            marker,
            MagicMock(),
            "c0",
            np.zeros((1, 3)),
            np.zeros((0, 3), int),
            None,
            False,
            None,
        )


def test_static_constraint_with_two_targets_is_rejected():
    """A ``PRIM_IPC_STATIC`` constraint takes at most one target."""
    usd_prim = MagicMock()
    usd_prim.GetRelationship.return_value.GetTargets.return_value = ["/a", "/b"]

    with pytest.raises(ValueError, match="register_prim_ipc_static.*multiple targets"):
        register_prim_ipc_static(MagicMock(), MagicMock(), usd_prim, "c0")


def _constraint_prim(targets, valid=True):
    """A mock prim whose constraint ``c0`` targets ``targets`` (resolving to mock prims)."""
    usd_prim = MagicMock()
    usd_prim.GetRelationship.return_value.GetTargets.return_value = targets
    target_prim = MagicMock()
    target_prim.IsValid.return_value = valid
    usd_prim.GetStage.return_value.GetPrimAtPath.return_value = target_prim
    return usd_prim, target_prim


def _object_for(prim, constitution=None):
    """A mock IPC object backed by ``prim``."""
    obj = MagicMock()
    obj.usd_mesh.prim.GetPrim.return_value = prim
    obj.material_constitution = constitution
    return obj


def test_static_constraint_without_target_pins_in_place():
    """No target: the body is pinned at its initial pose."""
    usd_prim, _ = _constraint_prim([])
    world, obj = MagicMock(), MagicMock()

    out = register_prim_ipc_static(world, obj, usd_prim, "c0")

    world.register_constraint.assert_called_once_with(
        ConstraintType.PRIM_IPC_STATIC, ipc_object=obj
    )
    assert out is world.register_constraint.return_value


def test_static_constraint_tracks_its_target_prim():
    """One target: the body follows that prim."""
    usd_prim, target = _constraint_prim(["/t"])
    world, obj = MagicMock(), MagicMock()

    register_prim_ipc_static(world, obj, usd_prim, "c0")

    world.register_constraint.assert_called_once_with(
        ConstraintType.PRIM_IPC_STATIC, ipc_object=obj, usd_prim=target
    )


def test_static_constraint_with_invalid_target_is_rejected():
    """A target that resolves to no prim raises a ValueError."""
    usd_prim, _ = _constraint_prim(["/t"], valid=False)

    with pytest.raises(ValueError, match="invalid target"):
        register_prim_ipc_static(MagicMock(), MagicMock(), usd_prim, "c0")


@pytest.mark.parametrize(
    "constitution, targets, valid, message",
    [
        (RigidBodyConstitution, ["/t"], True, "requires a NeoHookean"),
        (NeoHookeanConstitution, [], True, "no authored"),
        (NeoHookeanConstitution, ["/t"], False, "dangling target"),
        (NeoHookeanConstitution, ["/t"] * 5, True, "only 4 mesh vertices"),
    ],
)
def test_dynamic_constraint_rejections(constitution, targets, valid, message):
    """Each way a dynamic constraint can be authored wrongly raises a ValueError."""
    usd_prim, _ = _constraint_prim(targets, valid)
    obj = _object_for(MagicMock(), MagicMock(spec=constitution))
    obj.surrogate_mesh.mesh.positions.return_value.view.return_value = np.zeros((4, 3))

    with pytest.raises(ValueError, match=message):
        register_prim_ipc_dynamic(MagicMock(), obj, usd_prim, "c0")


def test_dynamic_constraint_binds_evenly_spaced_vertices(monkeypatch):
    """Targets bind to vertices spread evenly over the mesh, in matched order."""
    usd_prim, _ = _constraint_prim(["/t0", "/t1"])
    obj = _object_for(MagicMock(), MagicMock(spec=NeoHookeanConstitution))
    obj.surrogate_mesh.mesh.positions.return_value.view.return_value = np.zeros((9, 3))
    matched = ["m0", "m1"]
    monkeypatch.setattr(usdconstraints, "match_targets_to_vertices", lambda *_: matched)
    world = MagicMock()

    register_prim_ipc_dynamic(world, obj, usd_prim, "c0")

    world.register_constraint.assert_called_once_with(
        ConstraintType.PRIM_IPC_DYNAMIC,
        ipc_object=obj,
        vertex_indices=[0, 8],
        usd_prims=matched,
    )


@pytest.mark.parametrize(
    "targets, valid, in_world, message",
    [
        ([], True, True, "exactly one"),
        (["/t"], False, True, "dangling target"),
        (["/t"], True, False, "not part of the IPC world"),
    ],
)
def test_fixedjoint_rejections(targets, valid, in_world, message):
    """A joint needs exactly one valid target that is an IPC object."""
    usd_prim, target = _constraint_prim(targets, valid)
    world = MagicMock()
    world.objs = [_object_for(target)] if in_world else []

    with pytest.raises(ValueError, match=message):
        register_ipc_fixedjoint(world, MagicMock(), usd_prim, "c0", set())


def test_fixedjoint_registers_each_pair_once():
    """A pair authored on both bodies is welded by the first registration only."""
    usd_prim, target = _constraint_prim(["/t"])
    world, obj = MagicMock(), MagicMock()
    target_obj = _object_for(target)
    world.objs = [target_obj]
    done = set()

    first = register_ipc_fixedjoint(world, obj, usd_prim, "c0", done)
    second = register_ipc_fixedjoint(world, obj, usd_prim, "c0", done)

    world.register_constraint.assert_called_once_with(
        ConstraintType.IPC_FIXEDJOINT, ipc_object_a=obj, ipc_object_b=target_obj
    )
    assert first is world.register_constraint.return_value and second is None


def test_ipc_ipc_constraint_collects_pairs_from_every_marker(monkeypatch):
    """Pairs and local points of all markers are registered in one constraint."""
    markers, obj_b, obj = ["m0", "m1"], _object_for(MagicMock()), MagicMock()
    obj_b.material_constitution = MagicMock(spec=RigidBodyConstitution)
    monkeypatch.setattr(
        usdconstraints, "resolve_ipc_ipc_targets", lambda *_: (markers, obj_b)
    )
    monkeypatch.setattr(usdconstraints, "world_vertex_positions", lambda _o: None)
    monkeypatch.setattr(
        usdconstraints, "surface_triangles_with_mesh_indices", lambda _o: None
    )
    results = iter([([[0, 0]], [np.zeros(3)], None), ([[1, 0]], [np.ones(3)], None)])
    monkeypatch.setattr(
        usdconstraints, "stitch_marker_vertex_pairs", lambda *_: next(results)
    )
    world = MagicMock()

    register_ipc_ipc(world, obj, MagicMock(), "c0", [])

    kwargs = world.register_constraint.call_args.kwargs
    assert kwargs["vertex_pairs"] == [[0, 0], [1, 0]]
    assert kwargs["kappa"] is None
    assert np.array_equal(kwargs["b_local_points"], [[0, 0, 0], [1, 1, 1]])


def test_ipc_ipc_constraint_between_soft_bodies_has_no_local_points(monkeypatch):
    """Without rigid anchors no local points are passed on."""
    obj_b = _object_for(MagicMock())
    monkeypatch.setattr(
        usdconstraints, "resolve_ipc_ipc_targets", lambda *_: (["m0"], obj_b)
    )
    monkeypatch.setattr(usdconstraints, "world_vertex_positions", lambda _o: None)
    monkeypatch.setattr(
        usdconstraints, "surface_triangles_with_mesh_indices", lambda _o: None
    )
    monkeypatch.setattr(
        usdconstraints, "stitch_marker_vertex_pairs", lambda *_: ([[0, 3]], [], 5.0)
    )
    world = MagicMock()

    register_ipc_ipc(world, MagicMock(), MagicMock(), "c0", [])

    kwargs = world.register_constraint.call_args.kwargs
    assert kwargs["kappa"] == 5.0 and kwargs["b_local_points"] is None


def _stage_with(prims):
    """A mock usd prim whose stage resolves ``prims`` (path -> prim)."""
    usd_prim = MagicMock()
    usd_prim.GetStage.return_value.GetPrimAtPath.side_effect = lambda path: prims[path]
    return usd_prim


def test_ipc_ipc_targets_split_into_markers_and_the_other_object():
    """Targets that are IPC objects are 'B'; the rest are stitch markers."""
    other, marker = MagicMock(), MagicMock()
    usd_prim = _stage_with({"/b": other, "/m": marker})
    usd_prim.GetRelationship.return_value.GetTargets.return_value = ["/b", "/m"]
    obj_b = _object_for(other)

    markers, found = resolve_ipc_ipc_targets(usd_prim, "c0", [obj_b])

    assert markers == [marker] and found is obj_b


@pytest.mark.parametrize(
    "targets, others, message",
    [
        ([], 0, "no authored"),
        (["/m"], 0, "exactly one target"),
        (["/b1", "/b2", "/m"], 2, "exactly one target"),
        (["/b"], 1, "no stitch-marker"),
    ],
)
def test_ipc_ipc_targets_rejections(targets, others, message):
    """A constraint needs exactly one other IPC object and at least one marker."""
    prims = {path: MagicMock() for path in ("/b", "/b1", "/b2", "/m")}
    usd_prim = _stage_with(prims)
    usd_prim.GetRelationship.return_value.GetTargets.return_value = targets
    objects = [_object_for(prims[t]) for t in targets if t != "/m"][:others]

    with pytest.raises(ValueError, match=message):
        resolve_ipc_ipc_targets(usd_prim, "c0", objects)


def test_ipc_ipc_target_cannot_be_the_prim_itself():
    """An object cannot be stitched to itself."""
    usd_prim = _stage_with({"/self": None, "/m": MagicMock()})
    usd_prim.GetStage.return_value.GetPrimAtPath.side_effect = lambda path: (
        usd_prim if path == "/self" else MagicMock()
    )
    usd_prim.GetRelationship.return_value.GetTargets.return_value = ["/self", "/m"]

    with pytest.raises(ValueError, match="cannot target itself"):
        resolve_ipc_ipc_targets(usd_prim, "c0", [_object_for(usd_prim)])


def _scene():
    """A mock scene with the Isaac Lab env namespace."""
    scene = MagicMock()
    scene.env_regex_ns = "/World/envs/env_[^/]+"
    return scene


def test_articulation_link_path_resolves_the_prims_own_env():
    """``{ENV_REGEX_NS}`` and ``.*`` take the env index from the prim's own path."""
    usd_prim = MagicMock()
    usd_prim.GetPath.return_value = "/World/envs/env_3/Robot/pad"
    attribute = usd_prim.GetAttribute.return_value

    attribute.Get.return_value = "{ENV_REGEX_NS}/Robot/wrist"
    assert resolve_articulation_link_path(usd_prim, "c0", _scene()) == (
        "/World/envs/env_3/Robot/wrist",
        "3",
    )
    attribute.Get.return_value = "/World/envs/env_.*/Robot/hand"
    assert resolve_articulation_link_path(usd_prim, "c0", _scene()) == (
        "/World/envs/env_3/Robot/hand",
        "3",
    )


def test_articulation_link_path_relative_to_the_prim(monkeypatch):
    """A relative template is made absolute against the prim's own path."""
    usd_prim = MagicMock()
    usd_prim.GetPath.return_value = "/World/envs/env_1/Robot/pad"
    usd_prim.GetAttribute.return_value.Get.return_value = "../wrist"
    monkeypatch.setattr(
        usdconstraints,
        "Sdf",
        SimpleNamespace(
            Path=lambda p: SimpleNamespace(MakeAbsolutePath=lambda base: f"{base}/{p}")
        ),
    )

    path, env = resolve_articulation_link_path(usd_prim, "c0", _scene())

    assert path == "/World/envs/env_1/Robot/pad/../wrist" and env == "1"


@pytest.mark.parametrize(
    "template, path, message",
    [
        (None, "/World/envs/env_0/pad", "no 'articulationLinkPath'"),
        ("/x/link", "/elsewhere/pad", "env namespace"),
    ],
)
def test_articulation_link_path_rejections(template, path, message):
    """A missing template or a prim outside the env namespace raises a ValueError."""
    usd_prim = MagicMock()
    usd_prim.GetPath.return_value = path
    usd_prim.GetAttribute.return_value.Get.return_value = template

    with pytest.raises(ValueError, match=message):
        resolve_articulation_link_path(usd_prim, "c0", _scene())


def _articulation_setup(monkeypatch, body_names=("link",)):
    """A scene with one multi-env articulation and a resolved link ``.../link``."""
    usd_prim, link_prim = _constraint_prim([])
    link_prim.GetName.return_value = "link"
    monkeypatch.setattr(
        usdconstraints,
        "resolve_articulation_link_path",
        lambda *_: ("/World/envs/env_2/Robot/link", "2"),
    )
    articulation = MagicMock()
    articulation.cfg.prim_path = "/World/envs/env_[^/]+/Robot"
    articulation.body_names = list(body_names)
    scene = _scene()
    scene.articulations = {"robot": articulation}
    usd_prim.GetAttribute.return_value.Get.return_value = None  # no offset
    return usd_prim, scene, articulation


def test_articulation_constraint_follows_the_link_of_its_own_env(monkeypatch):
    """The constraint reads the env slice of the articulation that owns the link."""
    usd_prim, scene, articulation = _articulation_setup(monkeypatch)
    world, obj = MagicMock(), MagicMock()

    register_prim_ipc_articulation(world, obj, usd_prim, "c0", scene)

    kwargs = world.register_constraint.call_args.kwargs
    assert world.register_constraint.call_args.args == (
        ConstraintType.ARTICULATION_IPC,
    )
    assert isinstance(kwargs["target_articulation"], EnvArticulationView)
    assert kwargs["target_link_name"] == "link"
    assert np.array_equal(kwargs["offset"], np.zeros(3))
    assert kwargs["target_articulation"]._articulation is articulation


def test_articulation_constraint_rejections(monkeypatch):
    """A link missing from the articulation, or from every articulation, is rejected."""
    usd_prim, scene, _ = _articulation_setup(monkeypatch, body_names=("other",))
    with pytest.raises(ValueError, match="body_names"):
        register_prim_ipc_articulation(MagicMock(), MagicMock(), usd_prim, "c0", scene)

    scene.articulations = {}
    with pytest.raises(ValueError, match="doesn't match any known articulation"):
        register_prim_ipc_articulation(MagicMock(), MagicMock(), usd_prim, "c0", scene)

    usd_prim.GetStage.return_value.GetPrimAtPath.return_value.IsValid.return_value = (
        False
    )
    with pytest.raises(ValueError, match="dangling articulationLinkPath"):
        register_prim_ipc_articulation(MagicMock(), MagicMock(), usd_prim, "c0", scene)


def test_env_articulation_view_slices_one_env():
    """Only the chosen env's body poses are exposed; everything else passes through."""
    articulation = MagicMock()
    articulation.data.body_pos_w = np.arange(12).reshape(4, 3)
    articulation.data.body_quat_w = np.arange(16).reshape(4, 4)

    view = EnvArticulationView(articulation, 2)

    assert np.array_equal(view.data.body_pos_w, [[6, 7, 8]])
    assert np.array_equal(view.data.body_quat_w, [[8, 9, 10, 11]])
    assert view.data.other is articulation.data.other
    assert view.find_bodies("a") is articulation.find_bodies.return_value
    assert view.body_names is articulation.body_names


def test_surface_triangles_map_back_to_the_mesh_vertices(monkeypatch):
    """A tetrahedral mesh's surface triangles are expressed in the mesh's own indices."""
    mesh_pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [9, 9, 9]], float)
    surface = MagicMock()
    surface.positions.return_value.view.return_value = mesh_pos[[3, 1, 2]]
    surface.triangles.return_value.topo.return_value.view.return_value = [0, 1, 2]
    monkeypatch.setattr(usdconstraints, "extract_surface", lambda _m: surface)
    obj = MagicMock()
    obj.surrogate_mesh.mesh.dim.return_value = 3
    obj.surrogate_mesh.mesh.positions.return_value.view.return_value = mesh_pos

    assert np.array_equal(surface_triangles_with_mesh_indices(obj), [[3, 1, 2]])


def test_surface_triangles_of_a_triangle_mesh_are_its_own():
    """A 2D triangle mesh already is its surface."""
    obj = MagicMock()
    obj.surrogate_mesh.mesh.dim.return_value = 2
    obj.surrogate_mesh.mesh.triangles.return_value.topo.return_value.view.return_value = [
        0,
        1,
        2,
    ]

    assert np.array_equal(surface_triangles_with_mesh_indices(obj), [[0, 1, 2]])
