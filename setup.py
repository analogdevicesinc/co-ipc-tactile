"""
Copyright (c) 2026 Analog Devices, Inc. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from pathlib import Path

from setuptools import find_namespace_packages, setup

README = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")
VERSION = (Path(__file__).parent / "version.txt").read_text(encoding="utf-8").strip()

setup(
    name="adi-co-ipc-tactile",
    version=VERSION,
    python_requires=">=3.12",
    description='ADI CO-IPC-Tactile or "COntact-rich IPC-based tactile simulator" is '
    "the Analog Devices, Inc. tactile sensing for NVIDIA Isaac Sim, using IPC "
    "surrogate physics for contact force extraction and visualization and for "
    "cables and deformables.",
    license="Apache-2.0",
    author="Analog Devices, Inc.",
    author_email="adam.seewald@analog.com",
    long_description=README,
    long_description_content_type="text/markdown",
    package_dir={"": "src"},  # <-- tell setuptools that code lives in src/
    packages=find_namespace_packages(where="src", include=["adi_sensors*"]),
    # ship data files (e.g. default_constitutions.yaml, the ipc_schema Kit extension)
    package_data={"": ["*.yaml", "*.toml", "*.json", "*.usda"]},
    # runtime; Isaac Sim / Isaac Lab / PyTorch: requirements.txt, LibUIPC: compiled
    install_requires=[
        "numpy>=2",
        "scipy>=1.11.0",
        "pillow>=12.3.0",
        "pyyaml",
        "trimesh>=4.6.8",  # Isaac Lab v3.0.0 floor
        "wildmeshing==0.4.1",  # wm.Tetrahedralizer, removed in 2.0
    ],
)
