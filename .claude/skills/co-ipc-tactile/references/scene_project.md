# Scene project

A full scene in its own repo: `InteractiveScene`, controllers, IPC objects built from the scene's
USD prims. In-repo example: `demo/` (runner, scene cfg, builders, controllers, assets).

```text
src/
├── scene_builder/
│   ├── scene_cfg.py   # InteractiveSceneCfg: robot, table, assets, cameras
│   └── runner.py      # app, sim, scene, ipc world, loop
├── ipc/builders.py    # make_*(): USD prim / .msh ---> IPCObject
├── controllers/       # ik, gripper, task
└── msh/               # tet meshes (pads, connectors, cache)
```

Run with `python src/scene_builder/runner.py` (venv active).

## Isaac Lab and backend

Use the Isaac Lab the user has (`pip show isaaclab`), it can be 3.x. Newton
needs 3.x; helpers in `../scripts/backend.py`:

- `simulation_cfg(dt)`: Newton (`NewtonCfg` / `MJWarpSolverCfg`) when the app has loaded
  `newton` (`newton_loaded()`, a `sys.modules` check), else PhysX; no flag, do not ask the user;
- `is_newton(sim_cfg)`: later decisions read the backend off the cfg;
- `apply_newton_pd_gains()`: explicit PD gains (Franka values, retune for other robots);
- `create_newton_dummy_joint()`: scenes without a robot.

Newton launch: `--experience isaacsim.exp.full.newton.kit --viz kit`. Poses on 3.x:

```python
idx = robot.find_bodies(link_name)[0][0]
pos = to_numpy(robot.data.body_pos_w)[0, idx]
quat = quat_to_wxyz(to_numpy(robot.data.body_quat_w)[0, idx], robot.data)  # (w, x, y, z)
```

`*_index` writers (`set_joint_position_target_index`, ...) are 3.x only;
`set_joint_position_target` works on both.

## Runner

1. `AppLauncher`, then imports;
2. sim, `InteractiveScene`, `sim.reset()`, default joint state, `robot.reset()`;
3. IPC objects from the builders (pads at the current link poses);
4. `IPCWorld(objs, config, contact_exclusions)`, excluding pairs that start in contact;
5. `IPCTactile` per pad; constraints: `PRIM_IPC_STATIC` (supports), `ARTICULATION_IPC` (pads),
   `IPC_IPC` (cable ends), `IPC_FIXEDJOINT` (grasped rigid object);
6. hide surrogates a USD prim already shows (`MakeInvisible()`, `skip_usd_update = True`);
7. controllers, `TactileViz`;
8. loop:

```python
while simulation_app.is_running():
    controller.step(dt)
    scene.write_data_to_sim()
    sim.step()
    ipc_world.step()
    scene.update(dt)
    viz.update(tactile.extract_contact_forces(local_coords=True, exclude_self_contact=True))
```

## Builders

Each returns an `IPCObject`:

| Builder | From | Calls |
|---|---|---|
| pad | `.msh` + link pose | `IPCMesh(file_path=..., pos, quat, constit=...)` |
| cable | USD centreline | resample every ~`4 * radius`, `linemesh`, `label_surface` |
| support | world-space tet `.msh` | `IPCMesh(..., recenter_mesh=False)`, rigid, `PRIM_IPC_STATIC` |
| connector | `.msh` fit to a prim's bbox | `IPCMesh(..., recenter_mesh=False)`, rigid |

`_tube_radius`, `_rest_positions` and `_exclusion_elems` (per-pair friction on
`contact_tabular()`) are private: do not add new uses, say so if the user needs one.
