<picture>
  <source media="(prefers-color-scheme: dark)" srcset="static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="static/logo/coipctactile_logo_tiny.png">
</picture>

# Introduction

CO-IPC-Tactile is Analog Devices' high-fidelity tactile simulation for
robotics, developed in NVIDIA Isaac Sim / Isaac Lab.
It can generate physically accurate contact forces and simulate deformable
objects and the interactions of contacts and forces within them for different
tactile use cases currently being developed.

## Problem statement

The development of such a simulated tactile sensor was started because of the
following two observed limitations in existing simulations:

- **Accurate tactile for the data center use case.** Connector insertion, cable
  routing and harnessing need high-precision *and deformable* contacts, which
  were not available as existing capabilities with NVIDIA Isaac Sim / Isaac Lab.
- **General-purpose physics engines under-report contacts.** PhysX (and others, like MuJoCo)
  under-report contacts as an optimization strategy, which is not compatible
  with the requirements of a (simulated) tactile sensor.

## IPC surrogate physics co-simulation

CO-IPC-Tactile runs an
[Incremental Potential Contact (IPC)](https://ipc-sim.github.io/) solver (via
[LibUIPC](https://github.com/spiriMirror/libuipc)) **alongside** Isaac Sim's
PhysX (or Newton) step. Each timestep:

1. **Isaac Sim** advances scene and robot dynamics/kinematics (PhysX rigid-body step).
2. **IPC** solves high-fidelity, deformable, intersection-free contacts.
3. **USD update** writes the deformed meshes and boundary conditions back.
4. **Isaac Lab** reads out tactile signals for policy training / teleop.

This results in highly accurate contact and contact forces (that are also
intersection-free, inversion-free, which might be important for some use cases).
The implementation of IPC we are utilizing is furthermore GPU-accelerated and thus
significantly faster than approaches with similar accuracy (namely approaches based
on Finite Element Analysis).

See [Contact Model](CONTACT_MODEL.md) for a comparison of our approach with existing ones
in terms of contact output, and [IPC & LibUIPC](IPC.md) for the solver details.

## Observed performance

- Physically accurate normal **and** frictional contact forces (barrier-energy based).
- Deformable material constitutions: `NeoHookean` solids, `Fabric` shells,
  `Cable` rods (Kirchhoff bending), and `RigidBody`.
- Automatic volumetric meshing of imported USD surfaces.
- Tactile read-out via a small Python API and 2D visualization.

## Key building blocks

| Class | Role |
|-------|------|
| `IPCWorld` | Drives the simulation; add objects, register constraints, `step()` |
| `IPCObject` | An IPC-simulated body created from a USD mesh + a constitution |
| `IPCMesh` | The surrogate (tet / tri / line) mesh backing an object |
| `constitutions` | Material models (`NeoHookean`, `Fabric`, `Cable`, `RigidBody`) |
| `IPCTactile` / `ContactResult` | Extract contact forces from an object |
| `TactileViz` | 2D force-grid visualization of a `ContactResult` |

## Demo

The demo covers cables with connectors, a rigid gear and a deformable body.
See the [Demo](demos.rst) page (`demo/README.md` in the repository).

## Next steps

- [Installation](INSTALL.md)
- [IPC & LibUIPC](IPC.md)
- [Contact Model](CONTACT_MODEL.md)
- How-to: [Adding a USD mesh as an IPC tactile object](guides/IMPORTING_MESH.md)
- How-to: [Setting up a new single-environment simulation](guides/SINGLE_ENV.md)
