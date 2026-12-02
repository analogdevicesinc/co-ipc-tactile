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

import io
import urllib.request
from pathlib import Path

import numpy as np
import trimesh  # type: ignore
from scipy.spatial.transform import Rotation  # type: ignore
import usdrt  # type: ignore
from uipc.geometry import linemesh, label_surface  # type: ignore
from uipc import view  # type: ignore
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # type: ignore

from adi_sensors.tactile.surrogate_physics.ipc.constitutions import load_constitution
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import ConstraintType
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh
from adi_sensors.utils import to_numpy, quat_to_wxyz, omni

ASSETS_DIR = Path(__file__).parent / "assets"
BUNNY_URL = "https://graphics.stanford.edu/~mdfisher/Data/Meshes/bunny.obj"

# cable meshes: the datacenter rj45 cable and the automotive twisted pair
ETH = "/World/ethernet/harness/"
AUTO = "/World/automotive/harness/"
ETHERNET = {
    "cable": f"{ETH}rj45_cable_path_1_001/Mesh_010",
    "connectors": (  # tail (from the rack), head (its copy at the other end)
        f"{ETH}rj45_connector_1/Object_64_006",
        f"{ETH}rj45_connector_2/Object_64_006",
    ),
    "rot": (0.0, 0.0, 180.0),  # as in the datacenter runner
    "offset_mm": (0.0, -0.8, -2.0),
}
AUTOMOTIVE = {
    "cables": (f"{AUTO}cable_1/cable_1", f"{AUTO}cable_2/cable_2"),
    "connectors": (
        f"{AUTO}at2ps_connector/AT06_2S_BODY_1/AT06_2S_BODY_1",
        f"{AUTO}at2ps_connector_2/AT06_2S_BODY_1_001/AT06_2S_BODY_1_003",
    ),
    "groups": (f"{AUTO}at2ps_connector", f"{AUTO}at2ps_connector_2"),
    # msh axes -> each body's own axes (the settled connectors lie tilted, so the
    # world rotation is taken from the prim at build time, see make_automotive)
    "aligns": (
        np.eye(3),
        np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
    ),
    "colors": ((0.0, 0.0, 0.0), (0.35, 0.0, 0.0)),  # cable_1 black, cable_2 red
}


def nodes(geom):
    """Surrogate mesh node positions as an (n, 3) array."""

    return np.array(geom.positions().view()).reshape(-1, 3)


def set_nodes(geom, pts):
    """Write (n, 3) node positions back into a surrogate mesh."""

    view(geom.positions())[:] = pts.reshape(-1, 3, 1)  # pylint: disable=E1121


def get_prim(path):
    """Prim on the current stage."""

    return omni.usd.get_context().get_stage().GetPrimAtPath(path)


def world_xform(prim):
    """Prim's local-to-world transform at the default time."""

    return UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)


def world_pose(prim):
    """Prim world (translation, quaternion wxyz) as numpy arrays."""

    m = world_xform(prim)
    q = m.ExtractRotationQuat()
    return np.array(m.ExtractTranslation()), np.array([q.GetReal(), *q.GetImaginary()])


def prim_points(prim, world=True):
    """A Mesh prim's points, (n, 3), in world (or in its own frame)."""

    pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    if world:
        xf = world_xform(prim)
        pts = np.array([xf.Transform(Gf.Vec3d(*q)) for q in pts])
    return pts


def hide_surrogate(obj):
    """A detailed USD prim stands in for the IPC surrogate: neither draw nor sync it."""

    obj.skip_usd_update = True
    UsdGeom.Imageable(obj.usd_mesh.prim).MakeInvisible()


def msh_body(
    msh, constitution, pos, quat=(1.0, 0.0, 0.0, 0.0), scale=1.0, recenter=False
):
    """IPC body from a pre-tetrahedralized ``assets/*.msh`` at a pose (quat wxyz);
    the detailed USD prim stands in for it."""

    constit = load_constitution(constitution)
    mesh = IPCMesh(
        file_path=str(ASSETS_DIR / msh),
        pos=tuple(pos),
        quat=tuple(quat),
        scale=scale,
        constit=constit,
        recenter_mesh=recenter,
    )
    obj = IPCObject(surrogate_mesh=mesh, constit=constit)
    hide_surrogate(obj)
    return obj


def surface_body(prim_path, verts, faces, pos, color, constitution):
    """IPC body from a closed surface, volume-meshed (wildmeshing) unless rigid;
    IPC drives its USD mesh, spawned at ``pos`` unrotated."""

    usd_mesh = USDMesh(
        prim_path=prim_path,
        vertices=verts,
        faces=faces,
        pos=np.array(pos),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),  # (w, x, y, z)
    )
    usd_mesh.prim.GetDisplayColorAttr().Set([color])
    return IPCObject(
        usd_mesh=usd_mesh,
        constit=load_constitution(constitution),
        mesh_res=IPCObject.WildmeshingResolution(edge_length=0.3),
    )


def make_tactile_pad(robot, link_name, offset):
    """Create a tactile pad for the specified robot link."""

    idx = robot.find_bodies(link_name)[0][0]
    quat = quat_to_wxyz(to_numpy(robot.data.body_quat_w)[0, idx], robot.data)
    pos = to_numpy(robot.data.body_pos_w)[0, idx] + Rotation.from_quat(
        np.roll(quat, -1)
    ).apply(offset)
    return msh_body(
        "tactile_sensor_flat.msh", "tactile_sensor_pad", pos, quat, recenter=True
    )


def make_cable(prim_path, radius, kappa, bending_stiffness, mass_density):
    """IPC-ize a saved 1D cable centerline mesh prim. ``kappa`` (axial) and
    ``bending_stiffness`` are moduli (Pa), the rod bends with EI = k * pi * r^4 / 4."""

    prim = get_prim(prim_path)
    verts = prim_points(prim)
    constit = load_constitution("pvc_cable_hookeanspring_kirchhoff")
    constit.properties.thickness = radius
    constit.properties.kappa = kappa
    constit.properties.bending_stiffness = bending_stiffness
    constit.properties.mass_density = mass_density
    # resampling
    s = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(verts, axis=0), axis=1))]
    )
    s_new = np.linspace(0.0, s[-1], max(2, int(s[-1] / (4.0 * radius))))
    verts = np.ascontiguousarray(
        np.column_stack([np.interp(s_new, s, verts[:, k]) for k in range(3)])
    )
    edges = np.array([[i, i + 1] for i in range(len(verts) - 1)], dtype=np.int32)
    mesh = IPCMesh()
    mesh.mesh = linemesh(verts, edges)
    label_surface(mesh.mesh)
    mesh._tube_radius = radius  # pylint: disable=protected-access
    UsdGeom.Imageable(prim).MakeInvisible()  # the ipc tube shows
    return IPCObject(surrogate_mesh=mesh, constit=constit)


def color_cable(cable, rgb=None):
    """Colour an IPC tube, or dress it in the ethernet asset's rj45_cable material."""

    if rgb is not None:
        cable.usd_mesh.prim.GetDisplayColorAttr().Set([rgb])
        return
    mat = UsdShade.Material(get_prim("/World/ethernet/_materials/rj45_cable"))
    UsdShade.MaterialBindingAPI(cable.usd_mesh.prim).Bind(mat)


def make_connector(
    prim_path,
    msh,
    rot_deg=(0.0, 0.0, 0.0),
    offset_mm=(0.0, 0.0, 0.0),
    scale=1.0,
    world_align=False,
):
    """IPC-ize a pre-tetrahedralized rigid (wood) .msh at a USD prim's world pose
    (``world_align``: in world axes, bbox-fit to the prim's world points; the
    table top is fit this way too)."""

    prim = get_prim(prim_path)
    if world_align:
        obj = msh_body(msh, "wood", (0.0, 0.0, 0.0), scale=scale)
    else:
        obj = msh_body(msh, "wood", *world_pose(prim), scale=scale)
    mesh = obj.surrogate_mesh
    # correct msh orientation/scaling
    usd_pts = prim_points(prim, world=world_align)
    flip = Rotation.from_euler("xyz", rot_deg, degrees=True).as_matrix()
    # pylint: disable=protected-access
    mesh._rest_positions = mesh._rest_positions @ flip  # rest pose follows the msh
    # pylint: enable=protected-access
    verts = nodes(mesh.mesh)
    verts = (verts - verts.mean(0)) @ flip + verts.mean(0)  # flip about the centroid
    shift = (usd_pts.min(0) + usd_pts.max(0)) / 2 - (verts.min(0) + verts.max(0)) / 2
    shift = shift + np.array(offset_mm) / 1000.0  # manual nudge (mm)
    set_nodes(mesh.mesh, verts + shift)
    return obj


def make_ethernet():
    """The datacenter cat6 cable and its two rj45 connectors."""

    # cat6: 8 x 24 awg copper in pvc, ~40 g/m; stiff axially, floppy in bending
    cable = make_cable(
        ETHERNET["cable"],
        radius=0.0023,
        kappa=1e8,  # ~1e-5 strain under a connector; 1e10+ stalls the PCG
        bending_stiffness=2e6,  # EI ~ 4e-5 N m^2
        mass_density=2400,
    )
    conns = [
        make_connector(
            p,
            "rj45_connector_coarse.msh",
            rot_deg=ETHERNET["rot"],
            offset_mm=ETHERNET["offset_mm"],
        )
        for p in ETHERNET["connectors"]
    ]
    color_cable(cable)
    return cable, conns


def make_automotive():
    """The automotive twisted pair and its two at2ps connectors."""

    wires = [
        # 0.75 mm2 stranded copper in pvc, ~9 g/m; stiff axially, floppy in bending
        make_cable(
            p,
            radius=0.001,
            kappa=1e8,
            bending_stiffness=2e4,  # limp, so the stitched
            mass_density=1330,  # ends follow the connector without bowing out
        )
        for p in AUTOMOTIVE["cables"]
    ]
    conns = []
    for p, align in zip(AUTOMOTIVE["connectors"], AUTOMOTIVE["aligns"]):
        r_prim = np.array(world_xform(get_prim(p))).T[:3, :3]
        r_prim = r_prim / np.linalg.norm(r_prim, axis=0)  # drop the mm scale
        rot = Rotation.from_matrix((r_prim @ align).T).as_euler("xyz", degrees=True)
        conns.append(
            make_connector(p, "auto_connector_coarse.msh", rot, world_align=True)
        )
    for wire, rgb in zip(wires, AUTOMOTIVE["colors"]):
        color_cable(wire, rgb)
    return wires, conns


def gear_surface(
    radius, width, teeth=12, tooth_depth=0.25
):  # pylint: disable=too-many-locals
    """Closed triangle surface of a spur gear (star-shaped outline, extruded in z)."""

    n = 4 * teeth
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    r = np.where((np.arange(n) // 2) % 2 == 0, radius, radius * (1.0 - tooth_depth))
    ring = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    verts = np.vstack(
        [
            [[0.0, 0.0, -width / 2], [0.0, 0.0, width / 2]],
            np.column_stack([ring, np.full(n, -width / 2)]),
            np.column_stack([ring, np.full(n, width / 2)]),
        ]
    )
    faces = []
    for i in range(n):
        j = (i + 1) % n
        lo_i, lo_j, hi_i, hi_j = 2 + i, 2 + j, 2 + n + i, 2 + n + j
        faces += [
            [0, lo_j, lo_i],
            [1, hi_i, hi_j],
            [lo_i, lo_j, hi_j],
            [lo_i, hi_j, hi_i],
        ]
    return verts, np.array(faces, dtype=np.int32)


def bind_brass(prim, path):
    """Bind a polished brass UsdPreviewSurface to a prim."""

    stage = prim.GetStage()
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    for name, kind, value in (
        ("diffuseColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.78, 0.57, 0.11)),
        ("specularColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.99, 0.87, 0.55)),
        ("metallic", Sdf.ValueTypeNames.Float, 1.0),
        ("roughness", Sdf.ValueTypeNames.Float, 0.3),
    ):
        shader.CreateInput(name, kind).Set(value)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def make_gear(pos, radius=0.02, width=0.02, prim_path="/World/gear"):
    """Rigid (wood) spur gear lying flat, in brass; IPC drives its USD mesh."""

    verts, faces = gear_surface(radius, width)
    gear = surface_body(prim_path, verts, faces, pos, (0.78, 0.57, 0.11), "wood")
    bind_brass(gear.usd_mesh.prim.GetPrim(), f"{prim_path}_brass")
    return gear


def cap_holes(surface):
    """Close each hole of a surface with a triangle fan around its centroid."""

    edges = surface.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)  # directed half-edges
    twin = {tuple(e) for e in edges}
    nxt = {a: b for a, b in edges if (b, a) not in twin}  # open half-edge a -> b
    verts, faces = list(surface.vertices), list(surface.faces)
    while nxt:
        loop = [next(iter(nxt))]
        while nxt[loop[-1]] != loop[0]:
            loop.append(nxt[loop[-1]])
        for a in loop:
            del nxt[a]
        verts.append(surface.vertices[loop].mean(0))
        faces += [[b, a, len(verts) - 1] for a, b in zip(loop, loop[1:] + loop[:1])]
    return trimesh.Trimesh(verts, faces, process=False)


def make_bunny(pos_xy, size, table_top, prim_path="/World/bunny"):
    """Soft (rubber) Stanford bunny from its surface mesh, standing on the table."""

    with urllib.request.urlopen(BUNNY_URL) as resp:
        surface = trimesh.load(io.BytesIO(resp.read()), file_type="obj", force="mesh")
    surface = cap_holes(surface)  # the scan has 4 holes: watertight for tetwild
    surface.vertices = surface.vertices[:, [0, 2, 1]] * [1.0, -1.0, 1.0]  # y-up -> z-up
    surface.vertices -= surface.centroid
    surface.apply_scale(size / surface.extents.max())
    # 1 mm: settles ~4.7 mm from the old 5 mm gap; kept clear of the tet bulge
    pos = (*pos_xy, table_top + 0.001 - surface.bounds[0][2])
    bunny = surface_body(
        prim_path, surface.vertices, surface.faces, pos, (1.0, 0.3, 0.3), "soft_bunny"
    )
    bunny.usd_mesh.set_smooth_normals()
    return bunny


def to_world(pts, t):
    """Lift local node positions into world by a 4x4 (column-vector) transform."""

    return pts @ t[:3, :3].T + t[:3, 3]


def body_xform(obj):
    """Rigid body's live 4x4 (column-vector) transform; identity for soft bodies."""

    return np.array(view(obj.surrogate_mesh.get_geometry().transforms())[0])


def live_points(obj):
    """Body nodes in world from the live geometry."""

    return to_world(nodes(obj.surrogate_mesh.get_geometry()), body_xform(obj))


def bind_rigid_meshes(bound):
    """Rigidly bind each detailed prim to its IPC body, ``(prim_path, body)`` pairs."""

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    rt_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
    followers = []
    for p, obj in bound:
        prim = get_prim(p)
        w0 = cache.GetLocalToWorldTransform(prim)
        parent_inv = cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
        # move in Fabric (vs. USD)
        rt_prim = rt_stage.GetPrimAtPath(usdrt.Sdf.Path(p))
        op = usdrt.Rt.Xformable(rt_prim).CreateFabricHierarchyLocalMatrixAttr()
        followers.append((op, w0, parent_inv, obj, np.linalg.inv(body_xform(obj))))
    sync_rigid_meshes(followers)  # set at original pose
    return followers


def sync_rigid_meshes(followers):
    """Move each bound prim with its IPC body (rest -> live delta; Gf is row-vector)."""

    for op, w0, parent_inv, obj, t0_inv in followers:
        delta = Gf.Matrix4d((body_xform(obj) @ t0_inv).T.tolist())
        m = w0 * delta * parent_inv
        op.Set(usdrt.Gf.Matrix4d(*(m[i][j] for i in range(4) for j in range(4))))


def stitch_cable_to_connector(ipc_world, cable, connector, end, depth):
    """Pin one cable end (head or tail) in the connector: the connector nodes nearest
    the end vertex and the one ``depth`` segments in are moved onto them and tied.
    """

    i_end, i_inner = (-1, -1 - depth) if end == "tail" else (0, depth)
    cv = nodes(cable.surrogate_mesh.get_geometry())  # scene copy the solver/stitch
    # scene copy the rigid body steps from
    conn_geo = connector.surrogate_mesh.get_geometry()
    t = body_xform(connector)
    body = nodes(conn_geo)
    nv = to_world(body, t)  # rigid-body verts in world frame
    a, b = (
        int(np.argmin(np.linalg.norm(nv - cv[i], axis=1))) for i in (i_inner, i_end)
    )
    body[[a, b]] = (cv[[i_inner, i_end]] - t[:3, 3]) @ t[:3, :3]  # world ---> body
    # move nodes onto the cable ends
    set_nodes(conn_geo, body)
    ipc_world.register_constraint(
        ConstraintType.IPC_IPC,
        ipc_object_a=cable,
        ipc_object_b=connector,
        vertex_pairs=[[i_inner, a], [i_end, b]],
        kappa=1e6,
    )


def stitch_cables(ipc_world, cables, conns, depth):
    """Stitch both ends of each cable into the nearer of the two connectors."""

    centroids = [live_points(c).mean(0) for c in conns]
    for cable in cables:
        verts = live_points(cable)
        head, tail = (
            int(np.argmin([np.linalg.norm(v - c) for c in centroids]))
            for v in (verts[0], verts[-1])
        )
        if head == tail:  # a wire spans both connectors
            tail = 1 - head
        stitch_cable_to_connector(ipc_world, cable, conns[head], "head", depth)
        stitch_cable_to_connector(ipc_world, cable, conns[tail], "tail", depth)
