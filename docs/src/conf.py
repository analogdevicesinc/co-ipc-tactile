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

import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))

# pylint: disable=invalid-name, redefined-builtin, unused-argument, missing-function-docstring
# documentation specific constructs, ignore (some) pylint warnings
repository = "co-ipc-tactile"
project = "CO-IPC-Tactile"
copyright = "2026, Analog Devices, Inc"
author = "Analog Devices, Inc."
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_parser",
    "adi_doctools",  # ADI Harmonic theme
]

autosummary_generate = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False

myst_heading_anchors = 3
myst_enable_extensions = ["dollarmath", "colon_fence"]

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

autodoc_mock_imports = [
    "omni",
    "pxr",
    "usdrt",
    "warp",
    "isaaclab",
    "isaacsim",
    "numpy",
    "scipy",
    "PIL",
    "torch",
    "uipc",
    "trimesh",
    "wildmeshing",
]

exclude_patterns = [
    "api/modules.rst",
    "api/adi_sensors.rst",
    "api/adi_sensors.tactile.rst",
    "api/adi_sensors.tactile.surrogate_physics.rst",
    "api/adi_sensors.tactile.surrogate_physics.ipc.rst",
    "api/adi_sensors.tactile.surrogate_physics.ipc.constitutions.rst",
    "api/adi_sensors.tactile.surrogate_physics.usd.rst",
    "api/adi_sensors.assets.rst",
]

html_theme = "harmonic"
html_static_path = ["static"]
html_css_files = ["custom.css"]


def _strip_license(app, what, name, obj, options, lines):
    if what == "module" and lines and lines[0].lstrip().startswith("Copyright"):
        del lines[:]


def setup(app):
    app.connect("autodoc-process-docstring", _strip_license)
