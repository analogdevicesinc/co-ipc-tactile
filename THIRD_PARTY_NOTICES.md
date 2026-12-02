<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="docs/src/static/logo/coipctactile_logo_tiny.png">
</picture>

# Third-party notices

CO-IPC-Tactile is Copyright (c) 2026 Analog Devices, Inc. It uses the third-party
components below, which remain the property of their owners and are used under their
own licenses. Franka, Franka Research 3, Robotiq, NVIDIA, Isaac Sim and Omniverse are
trademarks of their respective owners; their use here does not imply endorsement.

## Isaac Lab and LibUIPC

Installed by the user (Isaac Lab with `pip`, LibUIPC compiled from source), not
modified and not redistributed; their license files are in their repositories.

| Component | Version | License | Source |
| --- | --- | --- | --- |
| LibUIPC | `v0.0.29` | Apache-2.0 (see its `LICENSE`, `NOTICE`) | <https://github.com/spiriMirror/libuipc> |
| Isaac Lab | v3.0.0 | BSD-3-Clause; `isaaclab_mimic` Apache-2.0 | <https://github.com/isaac-sim/IsaacLab> |

LibUIPC is built by the user (see `docs/src/INSTALL.md`) and pulls its own dependencies
through vcpkg / its `external/` folder, under their own licenses (Eigen MPL-2.0, muda,
METIS, GKlib, TBB, OpenVDB Apache-2.0, fmt, spdlog, nlohmann_json, magic_enum, cpptrace
MIT, libigl MPL-2.0, pybind11, blosc, urdfdom BSD, OpenUSD Tomorrow Open Source
Technology License, ...).

## NVIDIA Isaac Sim and Omniverse

Isaac Sim 6.2.0, installed by the user (`isaacsim` from pypi.nvidia.com), not
redistributed. The Isaac Sim source is Apache-2.0; the Omniverse Kit SDK, extensions
(`omni.*`, `usdrt`, `pxr`), and the NVIDIA 3D models, materials (e.g. `OmniPBR.mdl`)
and textures are under the
[NVIDIA Isaac Sim Additional Software and Materials License](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/).

## Python packages

Installed by the user with `pip`, not redistributed.

| Package | License | Used for |
| --- | --- | --- |
| [wildmeshing](https://github.com/wildmeshing/wildmeshing-python) | MPL-2.0; bundles TetWild/TriWild/libigl MPL-2.0, geogram/pybind11/CLI11 BSD, TBB Apache-2.0, LM6/gzstream LGPL, others MIT/zlib | tetrahedralizing surface meshes |
| [trimesh](https://github.com/mikedh/trimesh) | MIT | mesh I/O and processing |
| [PyTorch](https://github.com/pytorch/pytorch), torchvision | BSD-3-Clause | tensors (Isaac Lab) |
| [torchmetrics](https://github.com/Lightning-AI/torchmetrics) | Apache-2.0 | metrics |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org), [scikit-image](https://scikit-image.org) | BSD-3-Clause | numerics, filtering |
| [Pillow](https://python-pillow.org) | MIT-CMU (HPND) | tactile images |
| [PyYAML](https://pyyaml.org) | MIT | material (constitution) tables |
| [NVIDIA Warp](https://github.com/NVIDIA/warp) | Apache-2.0 | GPU mesh updates |

Development only (not needed at runtime): pytest, pytest-cov, pytest-mock,
pylint-pytest, black, pre-commit (MIT), coverage, diff-cover (Apache-2.0),
pylint (GPL-2.0, used as a tool only).

## Demo assets (`demo/assets/`)

The demo assets are Copyright (c) 2026 Analog Devices, Inc., except for:

### Franka Research 3 (`fr3_robotiq_2f_85_rerig.usda`, `fr3_*` prims)

- Source: [franka_description](https://github.com/frankarobotics/franka_description)
  (URDF and `meshes/robots/fr3`), imported with the Isaac Sim URDF importer
- Copyright (c) 2023 Franka Robotics GmbH
- License: Apache License 2.0, see [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)
- Modified by Analog Devices, Inc.: converted to USD, combined with the gripper,
  re-rigged, and tuned (joint drives, masses, collision settings, simplified collision
  meshes)

### Robotiq 2F-85 (`fr3_robotiq_2f_85_rerig.usda`, `robotiq_*` prims)

- Source: Robotiq 2F-85 Isaac Sim asset, published by Robotiq in
  [isaacsim_assets](https://github.com/robotiq/isaacsim_assets)
  (`grippers/Robotiq_2F_85`, commit `646e8a5`) and distributed with NVIDIA Isaac Sim
- Geometry (CAD meshes) and mass properties: Copyright (c) 2026, ROBOTIQ, BSD 3-Clause
  License, see [licenses/BSD-3-Clause-Robotiq.txt](licenses/BSD-3-Clause-Robotiq.txt)
- Materials and parts of the rig: derived from the Robotiq 2F-85 asset of the NVIDIA
  Isaac Sim / SimReady asset library, original author NVIDIA Corporation, Creative Commons
  Attribution 4.0 International, see [licenses/CC-BY-4.0.txt](licenses/CC-BY-4.0.txt)
- Modified by Analog Devices, Inc.: combined with the arm and re-rigged (mimic joints,
  fingertips merged into the inner fingers, joint frames and limits)

### Stanford Bunny (downloaded at runtime by `demo/builders.py`, not redistributed)

- Source: [The Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/),
  Stanford University Computer Graphics Laboratory; mirror by M. Fisher
- Terms: free use with acknowledgement of the source
