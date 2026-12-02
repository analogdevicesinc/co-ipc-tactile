<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/src/static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="../docs/src/static/logo/coipctactile_logo_tiny.png">
</picture>

# Demo

This folder contains a demo showcasing tactile- and IPC-related capabilities of this repository.

We are utilizing in this demo a Franka FR3 with a Robotiq 2F-85 gripper and an IPC tactile pad on
each finger, on a table, with two cables, a rigid gear and a soft (rubber) Stanford bunny.

The cables are a datacenter rj45 cable, with an rj45 connector at each end, and an
automotive twisted pair, both wires stitched into the two at2ps connectors. The robot grasps and
lifts each cable by a connector and lets it drop, does the same with the gear, then the
Stanford bunny. With `--tactile`, both pads report contact forces in a live heatmap.

> **Run:** `python demo/runner.py --tactile [OPTIONS]` (Isaac Lab 3.x, venv active).
> The gripper closes until the pads touch, so object widths are not hard-coded.
>
> It launches the Kit UI with `isaacsim.exp.full.newton.kit` by default, so it runs on Newton.
> Pass another `--experience` to run on PhysX (the backend follows the loaded app, no flag).

## Flags

In addition to the Isaac Lab `AppLauncher` flags (`--headless`, `--info`, ...):

| Flag | Description |
|------|-------------|
| `--all` | Spawn everything (default): cables, gear, Stanford bunny |
| `--cables` | Only the cables: grasp, lift and drop each one |
| `--gear` | Only the gear: grasp, lift and drop |
| `--stanford` | Only the Stanford bunny: lift and drop |
| `--tactile` | Show the live tactile pad plots (contact force heatmaps) |

## Layout

```text
demo/
├── runner.py               # app, sim, scene, IPC world, controllers, loop
├── scene_cfg.py            # InteractiveSceneCfg: table, robot, cables; positions
├── spawners.py             # table and Franka spawners
├── builders.py             # make_*(): USD prim / .msh / surface mesh ---> IPCObject; stitches
├── controllers/
│   ├── diff_ik_controller.py
│   ├── gripper_controller.py
│   └── picker.py           # grasp / lift / drop and squeeze sequence
└── assets/                 # table, Franka + Robotiq, cables with connectors, .msh meshes
```

## What to verify

- Each connector and the gear follow the gripper up and fall back on the table when released.
- The cable ends stay in their connectors; the automotive pair stays twisted.
- The cables deform; the bunny squashes between the pads and recovers.
- Both heatmaps show contact while an object is gripped.
