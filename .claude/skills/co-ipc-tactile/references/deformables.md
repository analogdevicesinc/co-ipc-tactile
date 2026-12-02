# Deformables

A soft body (e.g. the rubber Stanford bunny) from a surface mesh. Example:
`../scripts/deformable.py` (imports there).

Ask for: mesh (`.obj` / `.stl` / USD prim / `.msh`), size, material or stiffness, pose.

## Load the surface

```python
mesh = trimesh.load(path, force="mesh")
mesh.vertices -= mesh.centroid  # centred, USDMesh applies pos / quat
mesh.apply_scale(size / mesh.extents.max())  # metres
```

Stanford bunny: `https://graphics.stanford.edu/~mdfisher/Data/Meshes/bunny.obj`.

## Create the object

```python
usd_mesh = USDMesh(prim_path="/World/bunny", vertices=mesh.vertices, faces=mesh.faces,
                   pos=pos, quat=quat)  # (w, x, y, z)
usd_mesh.set_smooth_normals()
constit = load_constitution("soft_bunny")  # NeoHookean, E = 1e5 Pa
bunny = IPCObject(usd_mesh=usd_mesh, constit=constit,
                  mesh_res=IPCObject.WildmeshingResolution(edge_length=0.3))
```

- no `surrogate_mesh`: `IPCObject` tetrahedralises the USD surface with wildmeshing;
- `edge_length` is relative to the bbox: larger is coarser and faster, `0.3` for a bunny;
- existing USD prim: `USDMesh(prim, pos=..., quat=...)`;
- pre-built tets: `import_ipc_object_from_msh(msh_file, constit, pos, quat, scale)`, see
  `docs/src/guides/IMPORTING_MESH.md`.

## Material

`NeoHookean` from the YAML (`soft_bunny`, `soft_rubber`, `pvc`, ...) or tuned in code:

```python
constit.properties.youngs_modulus = 5e4  # softer
```

Lower `youngs_modulus` is softer; `poisson_ratio` < 0.5 (rubber ~0.45). New materials: see
`materials.md`.

## Add it to the world

```python
ipc_world = IPCWorld([bunny, *others],
                     config=IPCWorld.WorldConfig(dt=dt, d_hat=1e-3, resistance=1e9))
```

Live vertices (after `ipc_world.step()`):
`np.array(bunny.surrogate_mesh.get_geometry().positions().view()).reshape(-1, 3)`;
`surrogate_mesh.mesh` is the rest copy.

Optional:

- grasp it with tactile pads (`tactile.md`), the pads report the contact on the soft body;
- pin it: `PRIM_IPC_DYNAMIC` with `vertex_indices` / `usd_prims` (as for cables).

## Pitfalls

- bunny below `z=0` or inside another mesh: `IPCWorldValidationError`, start it above the ground;
- wildmeshing slow or failing: larger `edge_length`, or decimate the surface first;
- jelly-like or unstable: raise `youngs_modulus` or lower `dt`.
