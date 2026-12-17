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

Shared fixtures for ``surrogate_physics`` tests.
"""

import sys
from unittest.mock import MagicMock
import pytest

# Mock external dependencies before importing any modules
sys.modules["pxr"] = MagicMock()
sys.modules["usdrt"] = MagicMock()
sys.modules["isaaclab"] = MagicMock()
sys.modules["isaaclab.assets"] = MagicMock()
sys.modules["isaaclab.assets.articulation"] = MagicMock()
sys.modules["isaaclab.envs"] = MagicMock()
sys.modules["isaaclab.scene"] = MagicMock()
sys.modules["pyuipc"] = MagicMock()
sys.modules["pyuipc.core"] = MagicMock()
sys.modules["uipc"] = MagicMock()
sys.modules["uipc.core"] = MagicMock()
sys.modules["uipc.geometry"] = MagicMock()
sys.modules["uipc.geometry.tetmesh"] = MagicMock()
sys.modules["uipc.constitution"] = MagicMock()
sys.modules["wildmeshing"] = MagicMock()
# pylint: disable=duplicate-code
sys.modules["omni"] = MagicMock()
sys.modules["omni.ui"] = MagicMock()
sys.modules["PIL"] = MagicMock()
sys.modules["PIL.Image"] = MagicMock()
sys.modules["PIL.ImageDraw"] = MagicMock()
sys.modules["PIL.ImageFont"] = MagicMock()

# pylint: disable=wrong-import-position
try:
    # pylint: disable=line-too-long
    from adi_sensors.tactile.surrogate_physics.ipc.constitutions.constitutions import (  # type: ignore
        NeoHookeanConstitution,
    )

    HAS_CONSTITUTION_DEPS = True
except ImportError:
    HAS_CONSTITUTION_DEPS = False

    # pylint: disable=too-few-public-methods
    # create mock class to prevent NameError in tests
    class NeoHookeanConstitution:  # type: ignore
        """Mock ``NeoHookeanConstitution`` class."""

        class NeoHookeanProperties:  # type: ignore
            """Mock ``NeoHookeanProperties`` class."""

            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        def __init__(self, props):
            self.properties = props

        def apply_constitution(self, mesh):
            """Mock ``apply_constitution`` method."""
            pass  # pylint: disable=unnecessary-pass


@pytest.fixture
def neo_hookean_props() -> NeoHookeanConstitution.NeoHookeanProperties:
    """Fixture providing standard NeoHookean constitution properties for tests."""

    return NeoHookeanConstitution.NeoHookeanProperties(
        mass_density=1000.0,
        youngs_modulus=1e6,
        poisson_ratio=0.3,
        strength_rate=1000.0,
    )
