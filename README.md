<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://adamseewald.cc/images/adi_coipctactile_logo_dark.gif">
  <img src="https://adamseewald.cc/images/adi_coipctactile_logo.gif" width="600"
       alt="Analog Devices CO-IPC-Tactile logo">
</picture>
</p>

<p align="center">
<a href="https://github.com/analogdevicesinc/co-ipc-tactile/actions/workflows/ci.yml">
<img src="https://github.com/analogdevicesinc/co-ipc-tactile/actions/workflows/ci.yml/badge.svg" alt="CI">
</a>
<a href="https://github.com/analogdevicesinc/co-ipc-tactile/actions/workflows/docs.yml">
<img src="https://github.com/analogdevicesinc/co-ipc-tactile/actions/workflows/docs.yml/badge.svg" alt="Docs">
</a>
</p>

<p align="center">
<a href="https://analogdevicesinc.github.io/co-ipc-tactile">
<img alt="GitHub Pages" src="https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg">
</a>
<a href="https://docs.isaacsim.omniverse.nvidia.com/6.2.0/">
<img alt="Isaac Sim 6.2.0" src="https://img.shields.io/badge/Isaac_Sim-6.2.0-76b900">
</a>
<a href="https://isaac-sim.github.io/IsaacLab/v3.0.0/">
<img alt="Isaac Lab 3.0.0" src="https://img.shields.io/badge/Isaac_Lab-3.0.0-76b900">
</a>
<img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-blue.svg">
</p>

<p align="center">
<a href="https://analogdevicesinc.github.io/co-ipc-tactile"><b>Documentation</b></a> ·
<a href="docs/src/INSTALL.md">Installation</a> ·
<a href="demo/README.md"><b>Demo</b></a> ·
<a href="docs/src/CONTACT_MODEL.md">Contact model</a>
</p>

---

[Analog Devices, Inc.](https://www.analog.com) tactile sensing for NVIDIA Isaac Sim, using IPC
surrogate physics for contact force extraction and visualization
and for cables and deformables.

## Contents

- [Mission](#mission)
- [Getting Started](#getting-started)
  - [**Demo**](#demo)
  - [Claude Code Skill](#claude-code-skill)
  - [Installation](#installation)
- [Getting Started As a Developer](#getting-started-as-a-developer)
- [Citation](#citation)

# Mission

This repository contains CO-IPC-Tactile, Analog Devices' custom implementation of a tactile
sensor for NVIDIA Isaac Sim.

CO-IPC-Tactile uses an
[Incremental Potential Contact (IPC)](https://ipc-sim.github.io/file/IPC-paper-350ppi.pdf)
surrogate physics solver, co-simulated alongside
[NVIDIA PhysX](https://nvidia-omniverse.github.io/PhysX/physx/5.4.2/index.html) or [Newton](https://github.com/newton-physics/newton)
to model material constitutions
and extract physically accurate contact forces, overcoming the limited contact resolution and
fidelity of PhysX's penalty-based contact model or Newton's hydroelastic contact model.

<table>
<tr>
<td align="center">
  <b>Material Properties</b><br>
  <img src="docs/src/static/img/gear.gif" width="250"/>
</td>
<td align="center">
  <b>Cables</b><br>
  <img src="docs/src/static/img/cables.gif" width="250"/>
</td>
<td align="center" >
  <b>Deformable Bodies</b><br>
  <img src="docs/src/static/img/stanford.gif" width="250"/>
</td>
</tr>
<tr>
<td valign="top" >
  <ul>
    <li>Hookean, affine, shell, spring...</li>
    <li>Configurable density, modulus...</li>
    <li>Automatic volumetric meshing</li>
  </ul>
</td>
<td valign="top">
  <ul>
    <li>1D rod with Kirchhoff bending</li>
    <li>Hookean spring constitutions</li>
    <li>Arc-length parametrization</li>
  </ul>
</td>
<td valign="top">
  <ul>
    <li>Physically accurate contacts</li>
    <li>Tactile output for training</li>
    <li>Accurate normal/frictional force</li>
  </ul>
</td>
</tr>
</table>

# Getting Started

The simulation utilizes an external surrogate physics solver called
[LibUIPC](https://github.com/spiriMirror/libuipc),
based on IPC to simulate contacts and forces.

## Demo

> [!TIP]
> The `demo/` directory contains end-to-end demos: a Franka + Robotiq gripper with
> tactile pads grasps cables with connectors (cables), a gear (affine or rigid bodies) and
> a soft mesh (Neo-Hookean bodies).
>
> See [demo/README.md](demo/README.md) for the CLI flags, the layout and the verification steps.

## Claude Code Skill

The repository ships a [Claude Code](https://claude.com/claude-code) skill in
[`.claude/skills/co-ipc-tactile/`](.claude/skills/co-ipc-tactile/SKILL.md). It guides you
through the install and through the main API workflows.

Open Claude Code at the repository root. The skill is picked up automatically when a request
matches it, or invoke it by name:

```text
/co-ipc-tactile install CO-IPC-Tactile on this machine and verify it
/co-ipc-tactile attach a tactile pad to a link of my robot and print the contact force
/co-ipc-tactile create an rj45 cable with its two connectors, or a free 0.5 m cable
/co-ipc-tactile create a NeoHookean soft body from a surface mesh (e.g. the Stanford bunny)
/co-ipc-tactile list the available materials and add a stiffer cable material
```

| Workflow  | What the skill covers                                                         |
| --------- | ----------------------------------------------------------------------------- |
| Install   | venv, Isaac Sim / Isaac Lab (Python packages), LibUIPC build, verification    |
| Tactile   | pad on an articulation link (`ARTICULATION_IPC`), force/pressure, `TactileViz` |
| Cables    | rj45 cable with connectors, free `CableCfg` cable, end constraints            |
| Deformable | soft body from a surface mesh (wildmeshing), e.g. the Stanford bunny         |
| Materials | listing, adding and tuning entries in `default_constitutions.yaml`            |
| Scene     | runner / builders project layout, PhysX or Newton (Isaac Lab 3.x)             |

Example scripts the skill builds on are in `.claude/skills/co-ipc-tactile/scripts/` and run
through Isaac Lab, on Newton when launched with a Newton experience and PhysX otherwise, e.g.
`python .claude/skills/co-ipc-tactile/scripts/tactile_on_link.py`.
For anything the skill does not cover, see the
[documentation](https://analogdevicesinc.github.io/co-ipc-tactile).

## Installation

Tested on Linux with **Isaac Sim 6.2.0**, **Isaac Lab v3.0.0** (Python 3.12), CUDA and
**LibUIPC** `v0.0.29`. The steps are:

1. Create a Python 3.12 venv and clone the repo
2. Install Isaac Sim and Isaac Lab (Python packages, `requirements.txt`); skip this
   if you already have them
3. Clone, compile and install LibUIPC `v0.0.29`
4. Install this package and its runtime dependencies: `pip install -e .`

The commands for each step, the LibUIPC prerequisites and troubleshooting are in the
[installation guide](docs/src/INSTALL.md).

Classes implemented in this repo can then be imported with:

```python
import adi_sensors.tactile as adi_tactile
```

# Getting Started As a Developer

First, follow the `Getting Started` instructions above, then install the pre-commit hooks with
`pre-commit install`. The hooks run linting and [Black](https://pypi.org/project/black/)
formatting on Python code. More information can be found on Black in its
[documentation](https://black.readthedocs.io/en/stable/).

## Building the Documentation

The docs are [Sphinx](https://www.sphinx-doc.org)-based with the ADI Harmonic theme (source in
`docs/src`). Build the HTML with:

```bash
pip install sphinx myst-parser \
    https://github.com/analogdevicesinc/doctools/releases/download/latest/adi-doctools.tar.gz
sphinx-apidoc --implicit-namespaces -o docs/src/api src/adi_sensors --separate --force
sphinx-build -b html docs/src docs/html
```

Then open `docs/html/index.html`. Re-run the last two commands after code changes.

# Citation

If you use this repository in your work, please cite it as:

```bibtex
@misc{analogdevices2026coipctactile,
  author       = {{Analog Devices, Inc.}},
  title        = {{CO-IPC-Tactile: COntact-rich IPC-based Tactile simulator}},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/analogdevicesinc/co-ipc-tactile}
}
```

Include the commit hash or release tag you used for reproducibility.
