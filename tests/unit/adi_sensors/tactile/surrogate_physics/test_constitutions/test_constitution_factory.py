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

Unit tests for ``ipc`` constitution factory.
"""

from unittest.mock import patch
import pytest

try:
    from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (  # type: ignore
        load_constitution,
        NeoHookeanConstitution,
        RigidBodyConstitution,
        FabricConstitution,
        CableConstitution,
    )

    # pylint: disable=line-too-long
    from adi_sensors.tactile.surrogate_physics.ipc.constitutions.constitution_factory import (  # type: ignore
        load_constitutions_yaml,
    )

    HAS_UIPC = True
except ImportError:
    HAS_UIPC = False


# too-few-public-methods not relevant as unit test
# pylint: disable=too-few-public-methods
class TestLoadConstitution:
    """Test cases for ``load_constitution`` function."""

    @pytest.mark.skipif(not HAS_UIPC, reason="UIPC dependencies not available")
    def test_load_pvc(self):
        """Test loading PVC constitution."""
        expected_properties = load_constitutions_yaml()["pvc"]["properties"]

        # ensure all properties are floats
        for key, value in expected_properties.items():
            expected_properties[key] = float(value)

        constit = load_constitution("pvc")

        assert isinstance(constit, NeoHookeanConstitution)
        assert constit.properties.mass_density == expected_properties["mass_density"]
        assert (
            constit.properties.youngs_modulus == expected_properties["youngs_modulus"]
        )
        assert constit.properties.poisson_ratio == expected_properties["poisson_ratio"]
        assert constit.properties.strength_rate == expected_properties["strength_rate"]

    @pytest.mark.skipif(not HAS_UIPC, reason="UIPC dependencies not available")
    def test_load_rigidbody_constitution(self):
        """Test loading rigid body constitution by mocking the YAML data."""

        # mock YAML data that includes a rigid body material
        mock_yaml_data = {
            "test_rigid": {
                "constitutive_model": "RigidBody",
                "properties": {"mass_density": 1000.0, "kappa": 1e6},
            }
        }

        with patch(
            # pylint: disable=line-too-long
            "adi_sensors.tactile.surrogate_physics.ipc.constitutions.constitution_factory.load_constitutions_yaml"
        ) as mock_yaml:
            mock_yaml.return_value = mock_yaml_data

            constit = load_constitution("test_rigid")

            assert isinstance(constit, RigidBodyConstitution)
            assert constit.properties.mass_density == 1000.0

    @pytest.mark.skipif(not HAS_UIPC, reason="UIPC dependencies not available")
    def test_load_fabric_constitution(self):
        """Test loading Fabric constitution by mocking the YAML data."""

        mock_yaml_data = {
            "test_fabric": {
                "constitutive_model": "Fabric",
                "properties": {
                    "mass_density": 800.0,
                    "youngs_modulus": 1e5,
                    "poisson_ratio": 0.4,
                    "thickness": 0.001,
                    "bending_stiffness": 1e-6,
                },
            }
        }

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.constitutions."
            "constitution_factory.load_constitutions_yaml"
        ) as mock_yaml:
            mock_yaml.return_value = mock_yaml_data
            constit = load_constitution("test_fabric")
            assert isinstance(constit, FabricConstitution)

    @pytest.mark.skipif(not HAS_UIPC, reason="UIPC dependencies not available")
    def test_load_cable_constitution(self):
        """Test loading Cable constitution by mocking the YAML data."""

        mock_yaml_data = {
            "test_cable": {
                "constitutive_model": "Cable",
                "properties": {
                    "mass_density": 1330.0,
                    "kappa": 40e6,
                    "thickness": 0.015,
                    "bending_stiffness": 1e5,
                    "strength_rate": 1000.0,
                },
            }
        }

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.constitutions."
            "constitution_factory.load_constitutions_yaml"
        ) as mock_yaml:
            mock_yaml.return_value = mock_yaml_data
            constit = load_constitution("test_cable")
            assert isinstance(constit, CableConstitution)

    @pytest.mark.skipif(not HAS_UIPC, reason="UIPC dependencies not available")
    def test_load_unknown_constitution_raises(self):
        """Test that loading an unknown constitution raises ``ValueError``."""

        mock_yaml_data = {
            "test_unknown": {
                "constitutive_model": "UnknownModel",
                "properties": {},
            }
        }

        with patch(
            "adi_sensors.tactile.surrogate_physics.ipc.constitutions."
            "constitution_factory.load_constitutions_yaml"
        ) as mock_yaml:
            mock_yaml.return_value = mock_yaml_data
            with pytest.raises(ValueError, match="Unknown constitutive model"):
                load_constitution("test_unknown")
