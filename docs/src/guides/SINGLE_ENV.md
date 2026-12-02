<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="../static/logo/coipctactile_logo_tiny.png">
</picture>

# Isaac Lab simulation

A minimal, ordered recipe for standing up a new single-environment Isaac Lab
simulation with IPC tactile sensing. This mirrors the structure of the demo —
see [`demo/runner.py`](https://github.com/analogdevicesinc/co-ipc-tactile/tree/main/demo/runner.py)
for a full working script (with an `InteractiveScene` instead of a bare articulation).

## Launch the app

The Isaac Lab app must be launched **before** importing any `isaaclab.*` or USD
modules.

```python
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
```

## Create the simulation context and scene

```python
from isaaclab import sim as sim_utils

dt = 1 / 60.0
isaac_sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt))
isaac_sim.set_camera_view(eye=(1.0, 2.0, 1.0), target=(0.0, 0.0, 0.0))
```

`simulation_cfg(dt)` in `.claude/skills/co-ipc-tactile/scripts/backend.py` returns a
Newton `SimulationCfg` when the app has loaded Newton, PhysX otherwise.

## Add a robot / articulation

```python
from isaaclab.assets import Articulation
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

cfg_robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/Robot")
robot = Articulation(cfg=cfg_robot)
```

## Prepare the simulation loop

`reset()` initializes the stage; `update()` must be called once before stepping.

```python
isaac_sim.reset()
robot.update(dt)
```

## Build IPC objects and the IPC world

Create your IPC objects (see the
[Adding a USD mesh as an IPC tactile object](IMPORTING_MESH.md) guide),
then the world:

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import IPCWorld

ipc_world = IPCWorld(
    [my_ipc_object],
    config=IPCWorld.WorldConfig(dt=dt, d_hat=1e-3, resistance=1e9, log_level="info"),
)
```

## Register constraints

Anchor objects to the robot or the world:

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import ConstraintType
import numpy as np

ipc_world.register_constraint(
    ConstraintType.ARTICULATION_IPC,
    ipc_object=my_ipc_object,
    target_articulation=robot,
    target_link_name="panda_leftfinger",
    offset=np.array([0.0, 0.0, 0.038]),
)
```

## Run the main loop

The pattern each frame is: update control targets --> step Isaac physics -->
update articulation buffers --> step IPC --> read tactile.

```python
while simulation_app.is_running():
    # 1. set control targets (e.g. IK, joint goals) for this step
    #    controller.pre_isaac_step(...)

    # 2. advance Isaac physics (PhysX or Newton)
    isaac_sim.step()

    # 3. refresh articulation state
    robot.update(dt)

    # 4. advance the IPC simulation
    ipc_world.step()

    # 5. (optional) read tactile output
    #    contact = tactile.extract_contact_forces(local_coords=True)

simulation_app.close()
```

## Summary

1. Launch the app (`AppLauncher`).
2. Create the `SimulationContext` and scene.
3. Add the `Articulation`.
4. `reset()` then `update()`.
5. Build IPC objects and the `IPCWorld`.
6. `register_constraint` to attach them.
7. Loop: control --> `isaac_sim.step()` --> `robot.update()` --> `ipc_world.step()` --> read tactile.
