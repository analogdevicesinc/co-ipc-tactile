# Tactile sensor

An IPC pad that follows a link of any articulation and reports contact force / pressure.
Example: `../scripts/tactile_on_link.py` (Franka fingers, imports there); `demo/runner.py` does
the same on the Robotiq.

Ask for: robot, link name (`robot.body_names`), pad size, offset in the link frame.

## Build the pad

Read the link pose after `reset()` and one step (`link_pose_world()` in the example), then

```python
constit = load_constitution("tactile_sensor_pad")  # soft NeoHookean
usd_mesh = USDMesh(prim, pos=pad_pos, quat=link_quat)  # (w, x, y, z)
mesh = IPCMesh(ipc_mesh=tetmesh(verts, elems), pos=pad_pos, quat=link_quat, constit=constit)
pad = IPCObject(usd_mesh=usd_mesh, constit=constit, surrogate_mesh=mesh)
```

- `verts` centred at the origin, `IPCMesh` applies `pos` / `quat`;
- `pad_pos = link_pos + R(link_quat) @ offset`, same offset as the constraint;
- from a `.msh` instead: `IPCMesh(file_path=..., pos, quat, constit=...)`; see
  `docs/src/guides/IMPORTING_MESH.md`.

## Attach it to the link

```python
compute_mesh_d_hat(pad.surrogate_mesh.mesh, max_d_hat=1e-3)
ipc_world = IPCWorld([pad, *others], config=IPCWorld.WorldConfig(dt=dt, d_hat=1e-3, resistance=1e9))
ipc_world.register_constraint(
    ConstraintType.ARTICULATION_IPC,
    ipc_object=pad,
    target_articulation=robot,
    target_link_name="panda_leftfinger",  # any name in robot.body_names
    offset=np.array([0.0, 0.0, 0.038]),  # link frame
)
```

The pad only touches IPC objects in the same world, not PhysX / Newton bodies.

## Read force and pressure

```python
tactile = IPCTactile(ipc_world, pad)
contact = tactile.extract_contact_forces(local_coords=True)  # after ipc_world.step()
if contact.in_contact:
    print(contact.magnitudes.sum(), contact.forces.sum(axis=0))
```

`ContactResult`: `in_contact`, `magnitudes`, `forces`, `positions` (pad frame with
`local_coords=True`), `contact_types`, `patch_ids`. `normal_only=True` drops friction.

There is no pressure API: bin `normal_only=True` magnitudes over the face and divide by the taxel
area (`pressure_map()` in the example). `force_parser` returns a normalised 0-4095 grid, not Pa.

## Visualise

```python
viz = TactileViz(mesh_width=0.025, mesh_height=0.035, position_axes=(0, 2),
                 title="left pad", show_contour=True, show_vectors=True)
viz.update(contact)  # each frame
```

`position_axes=(col, row)` are the pad axes spanning the sensing face. Skip with `--headless`.

## Pitfalls

- pad inside another mesh or below `z=0`: `IPCWorldValidationError`;
- wrong link name: `IndexError` from `find_bodies`;
- no contact: other body not in IPC, or offset on the wrong side of the finger.
