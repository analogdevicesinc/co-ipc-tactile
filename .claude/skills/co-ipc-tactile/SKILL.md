---
name: co-ipc-tactile
description: >-
  Install and use CO-IPC-Tactile (ADI IPC tactile sensing for Isaac Sim / Isaac Lab).
  Use when the user wants to set up the venv, Isaac Sim / Isaac Lab, build LibUIPC, install
  the package or run the unit tests; attach an IPC tactile pad to a link of any articulation
  and read contact force or pressure; create an IPC cable (rj45 with its connectors, or of
  a given length and radius, free or constrained to a connector); create a deformable (soft
  body) from any surface mesh; list, add or tune materials (constitutions); or structure a
  scene project on PhysX or Newton.
---

# CO-IPC-Tactile

CO-IPC-Tactile co-simulates [LibUIPC](https://github.com/spiriMirror/libuipc) alongside Isaac
Sim physics and extracts contact forces on tactile meshes. Package: `adi_sensors`
(`src/adi_sensors/`).

Read only the reference that matches the request:

| Request | Reference |
|---|---|
| install and verify | `references/install.md` |
| tactile pad on a link of any articulation, force / pressure | `references/tactile.md` |
| cable, end constraints | `references/cables.md` |
| deformable (soft body from a mesh) | `references/deformables.md` |
| materials (constitutions) | `references/materials.md` |
| scene project, Newton | `references/scene_project.md` |

Examples (Newton when the app has loaded it, PhysX otherwise, see `scripts/backend.py`):

- `scripts/tactile_on_link.py`: tactile pads on articulation links (Franka fingers by default,
  Robotiq in `demo/`), prints force and pressure;
- `scripts/cable_constraints.py`: by default the rj45 cable of `demo/` with its two ethernet
  connectors; `--free`: a cable of a given `--length` / `--radius` (same material, tunable);
  `--connector`: that cable pinned to a prim (`PRIM_IPC_DYNAMIC`) and constrained to a rigid
  connector (`IPC_IPC`);
- `scripts/deformable.py`: NeoHookean soft body from any surface mesh (`--mesh`, Stanford
  bunny by default), resting on the ground;
- `scripts/backend.py`: backend selection and Newton helpers;
- `demo/` (repo root): a full scene project (`InteractiveScene`, builders, controllers),
  see `references/scene_project.md`.

Start from the closest example. Do not invent APIs: everything used must exist in
`src/adi_sensors/`, `scripts/` or `demo/`; read the source when unsure about a signature.

## Guardrails

- Linux + NVIDIA GPU only (LibUIPC is CUDA-only); one Python for venv, Isaac Sim and LibUIPC.
- Isaac Lab: `requirements.txt` pins `3.0.0` (PhysX and Newton). Use the version the user has,
  never bump it.
- Read robot poses through `adi_sensors.utils.to_numpy` / `quat_to_wxyz(q, robot.data)`: Isaac
  Lab 3.x returns `warp` arrays and `(x, y, z, w)` quaternions.
- Run with the venv's `python`; create the `AppLauncher` before any Isaac import.
- One `IPCWorld` per process; add every `IPCObject` before the first `ipc_world.step()`.
- Loop: targets -> `write_data_to_sim()` -> `sim.step()` -> `robot.update(dt)` /
  `scene.update(dt)` -> `ipc_world.step()` -> `extract_contact_forces()`.
- `IPCWorldValidationError` on the first step: meshes intersect (each other, themselves or
  `z=0`). Move them apart before touching solver parameters.
- Do not change `src/adi_sensors/` to make a user script work.
- Anything else: [docs](https://analogdevicesinc.github.io/co-ipc-tactile) (`docs/src/`).
