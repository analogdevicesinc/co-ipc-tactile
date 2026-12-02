# Cables

An IPC cable, added to the world, free or with its ends constrained to a prim or an IPC object.
Example: `../scripts/cable_constraints.py` (imports there): the rj45 cable of `demo/` with its
two connectors by default (`make_ethernet()`, `stitch_cables()` in `demo/builders.py`), a free
cable with `--free`, a cable constrained to a connector with `--connector`.

Ask for: length, radius, resolution, material, pose, what each end attaches to.

## Create the cable

```python
cfg = CableCfg(
    length=0.5,
    radius=0.004,
    material="pvc_cable_hookeanspring_kirchhoff",  # default_constitutions.yaml
    position=(0.0, 0.0, 0.4),  # centroid
    orientation=(1.0, 0.0, 0.0, 0.0),  # (w, x, y, z), cable along local +z
    mesh_resolution=CableResolution(radial_subdivisions=8, height_subdivisions=20),
)
cable = VolumetricIpcCable(cfg).create_ipc_object(prim_path="/World/cable")
```

- `Cable` material: 1D `linemesh`, `height_subdivisions + 1` vertices, rendered as a tube;
- `NeoHookean` material: tet cylinder, heavier, vertices not ordered along the length;
- segments longer than ~4x `thickness`, i.e.
  `height_subdivisions <= length / (4 * thickness) - 1`, otherwise the sanity check fails.

Curved cable (e.g. a U-shape): sample the centreline every ~`4 * thickness`, then

```python
edges = np.array([[i, i + 1] for i in range(len(verts) - 1)], dtype=np.int32)
mesh = IPCMesh()
mesh.mesh = linemesh(np.ascontiguousarray(verts, dtype=np.float64), edges)
label_surface(mesh.mesh)
constit = load_constitution("pvc_cable_hookeanspring_kirchhoff")
cable = IPCObject(surrogate_mesh=mesh, constit=constit)
```

## Add it to the world

```python
ipc_world = IPCWorld([cable, connector],
                     config=IPCWorld.WorldConfig(dt=dt, d_hat=1e-3, resistance=1e9),
                     contact_exclusions=[[cable, connector]])
```

Or `ipc_world.add(cable)` before the first step. Vertices:
`np.array(cable.surrogate_mesh.mesh.positions().view()).reshape(-1, 3)`; `0` and `-1` are the ends.

## Constrain to a prim

```python
ipc_world.register_constraint(
    ConstraintType.PRIM_IPC_DYNAMIC,
    ipc_object=cable,
    vertex_indices=[0, 1],  # 2 per end keeps it straight
    usd_prims=[pin_0, pin_1],  # 1:1 with vertex_indices
)
```

Place the prims at the vertices' initial positions; moving them drags the end. `Cable` and
`NeoHookean` only, use `PRIM_IPC_STATIC` for rigid bodies.

## Constrain to an IPC object

```python
handle = ipc_world.register_constraint(
    ConstraintType.IPC_IPC,
    ipc_object_a=cable,  # follows b
    ipc_object_b=connector,
    vertex_pairs=[[-1, anchor_idx]],  # tet vertex of b if rigid
    kappa=None,  # None: releasable pin, float: SoftVertexStitch
)
ipc_world.remove_constraint(handle)  # release, kappa=None only
```

Coinciding constrained vertices need `contact_exclusions`, otherwise the first step fails.
`PRIM_IPC_STATIC` fixes a rigid object, `IPC_FIXEDJOINT` welds two rigid objects.

## Tuning

`pvc_cable_hookeanspring_kirchhoff` is the material of the ethernet cable in `demo/`;
`make_cable()` in `demo/builders.py` tunes it on `constit.properties`: `thickness` (radius),
`kappa` for stretch, `bending_stiffness` for bending, `mass_density` (see `materials.md`).
