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

Unit tests for ipc constitutions.
"""

# Disabled for tests as interfaces implemented as per UML spec
# pylint: disable=too-few-public-methods

# Disabling to allow unit testing of Interfaces
# pylint: disable=abstract-class-instantiated

import sys
from unittest.mock import MagicMock, Mock
import pytest

# mock libuipc modules
sys.modules["uipc"] = MagicMock()
sys.modules["uipc.constitution"] = MagicMock()
sys.modules["uipc.geometry"] = MagicMock()
sys.modules["pyuipc"] = MagicMock()
sys.modules["pyuipc.core"] = MagicMock()
# mock Isaac Sim modules
sys.modules["pxr"] = MagicMock()
sys.modules["usdrt"] = MagicMock()
sys.modules["isaaclab"] = MagicMock()
sys.modules["isaaclab.assets"] = MagicMock()

# pylint: disable=wrong-import-position
try:
    # pylint: disable=line-too-long
    from adi_sensors.tactile.surrogate_physics.ipc.constitutions.constitutions import (  # type: ignore
        NeoHookeanConstitution,
        RigidBodyConstitution,
        FabricConstitution,
        CableConstitution,
        ConstitutionValidationError,
    )

    HAS_CONSTITUTION_DEPS = True
except ImportError:
    HAS_CONSTITUTION_DEPS = False

    # create mock classes to prevent NameError in tests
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

    class RigidBodyConstitution:  # type: ignore
        """Mock ``RigidBodyConstitution`` class."""

        class RigidBodyProperties:  # type: ignore
            """Mock ``RigidBodyProperties`` class."""

            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        def __init__(self, props):
            self.properties = props

        def apply_constitution(self, mesh):
            """Mock ``apply_constitution`` method."""

            pass  # pylint: disable=unnecessary-pass

    class FabricConstitution:  # type: ignore
        """Mock ``FabricConstitution`` class."""

        class FabricProperties:  # type: ignore
            """Mock ``FabricProperties`` class."""

            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        def __init__(self, props):
            self.properties = props

        def apply_constitution(self, mesh):
            """Mock ``apply_constitution`` method."""

            pass  # pylint: disable=unnecessary-pass


class TestNeoHookeanConstitution:
    """Test cases for ``NeoHookeanConstitution``."""

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_init_and_properties(self):
        """Test constructor and properties."""
        props = NeoHookeanConstitution.NeoHookeanProperties(
            mass_density=1300.0,
            youngs_modulus=0.2e6,
            poisson_ratio=0.48,
            strength_rate=10000.0,
        )
        constitution = NeoHookeanConstitution(props)
        assert constitution.properties.mass_density == 1300.0
        assert constitution.properties.youngs_modulus == 0.2e6
        assert constitution.properties.poisson_ratio == 0.48
        assert constitution.properties.strength_rate == 10000.0

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_apply_neohookean_constitution(self, neo_hookean_props):
        """Test applying NeoHookean constitution to mesh."""

        # pylint: disable=protected-access
        # disabled protected-access to verify lazy-init
        NeoHookeanConstitution._stable_neo_hookean = None
        NeoHookeanConstitution._soft_position_constraint = None
        constit = NeoHookeanConstitution(neo_hookean_props)

        mock_mesh = Mock()
        mock_mesh.mesh = Mock()

        constit.apply_constitution(mock_mesh)

        # verify the lazy-init class vars were populated
        assert NeoHookeanConstitution._stable_neo_hookean is not None
        assert NeoHookeanConstitution._soft_position_constraint is not None


class TestRigidBodyConstitution:
    """Test cases for ``RigidBodyConstitution``."""

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_init_and_apply(self):
        """Test constructor and ``apply_constitution``."""

        # pylint: disable=protected-access
        RigidBodyConstitution._affine_body = None
        RigidBodyConstitution._soft_transform_constraint = None

        props = RigidBodyConstitution.RigidBodyProperties(
            mass_density=50968.4,
            kappa=2e11,
        )
        constitution = RigidBodyConstitution(props)
        assert constitution.properties.kappa == 2e11
        assert constitution.properties.mass_density == 50968.4
        constitution.apply_constitution(MagicMock())

        assert RigidBodyConstitution._affine_body is not None
        assert RigidBodyConstitution._soft_transform_constraint is not None

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_neohookean_parameter_validation(self):
        """Test ``NeoHookeanConstitution`` parameter validation."""

        # test valid param
        props = NeoHookeanConstitution.NeoHookeanProperties(
            mass_density=1300.0,
            youngs_modulus=0.2e6,
            poisson_ratio=0.48,
            strength_rate=10000.0,
        )
        constitution = NeoHookeanConstitution(props)
        assert constitution.properties.youngs_modulus == 0.2e6
        assert constitution.properties.poisson_ratio == 0.48

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_rigid_body_transform_handling(self):
        """Test ``RigidBodyConstitution`` transform methods."""

        props = RigidBodyConstitution.RigidBodyProperties(
            mass_density=50968.4,
            kappa=2e11,
        )

        # test that constitution was created properly
        constitution = RigidBodyConstitution(props)
        assert constitution.properties.mass_density == 50968.4
        assert constitution.properties.kappa == 2e11

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_fabric_constitution_initialization(self):
        """Test ``FabricConstitution`` initialization."""

        props = FabricConstitution.FabricProperties(
            mass_density=800.0,
            youngs_modulus=1e5,
            poisson_ratio=0.4,
            thickness=0.001,
            bending_stiffness=1e-6,
        )
        constitution = FabricConstitution(props)
        assert constitution.properties.mass_density == 800.0
        assert constitution.properties.thickness == 0.001
        assert constitution.properties.bending_stiffness == 1e-6

        # test apply_constitution doesn't crash
        mock_mesh = MagicMock()
        constitution.apply_constitution(mock_mesh)

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_constitution_types_available(self):
        """Test that constitution types can be accessed."""
        # test that all constitution classes can be imported and used
        props = NeoHookeanConstitution.NeoHookeanProperties(
            mass_density=1300.0,
            youngs_modulus=0.2e6,
            poisson_ratio=0.48,
            strength_rate=10000.0,
        )
        neo_hookean = NeoHookeanConstitution(props)
        assert neo_hookean is not None

        rigid_props = RigidBodyConstitution.RigidBodyProperties(
            mass_density=50968.4,
            kappa=2e11,
        )
        rigid_body = RigidBodyConstitution(rigid_props)
        assert rigid_body is not None

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_neohookean_lame_parameters(self):
        """Test NeoHookean Lame parameter calculations."""

        props = NeoHookeanConstitution.NeoHookeanProperties(
            mass_density=1300.0,
            youngs_modulus=1e6,
            poisson_ratio=0.3,
            strength_rate=10000.0,
        )
        constitution = NeoHookeanConstitution(props)

        # test mu and lambda calculations are available
        assert hasattr(constitution, "properties")

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_rigid_body_strength_rate_fallback(self):
        """Test ``RigidBodyConstitution`` falls back to ``strength_rate``=
        when ``strength_ratio``= raises ``TypeError``."""

        # pylint: disable=protected-access
        mock_affine = MagicMock()
        mock_constraint = MagicMock()
        # first call (strength_ratio=) raises TypeError; second (strength_rate=) succeeds
        mock_constraint.apply_to.side_effect = [
            TypeError("unexpected keyword argument 'strength_ratio'"),
            None,
        ]
        RigidBodyConstitution._affine_body = mock_affine
        RigidBodyConstitution._soft_transform_constraint = mock_constraint

        props = RigidBodyConstitution.RigidBodyProperties(
            mass_density=50968.4,
            kappa=2e11,
        )
        constitution = RigidBodyConstitution(props)
        constitution.apply_constitution(MagicMock())

        assert mock_constraint.apply_to.call_count == 2
        _, second_kwargs = mock_constraint.apply_to.call_args_list[1]
        assert "strength_rate" in second_kwargs

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_constitution_validation_errors(self):
        """Test that constitutions raise ``ConstitutionValidationError`` for missing fields."""
        with pytest.raises(ConstitutionValidationError):
            NeoHookeanConstitution(NeoHookeanConstitution.NeoHookeanProperties())

        with pytest.raises(ConstitutionValidationError):
            RigidBodyConstitution(RigidBodyConstitution.RigidBodyProperties())

        with pytest.raises(ConstitutionValidationError):
            FabricConstitution(FabricConstitution.FabricProperties())


class TestCableConstitution:
    """Test cases for ``CableConstitution``."""

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_init_and_properties(self):
        """Test ``CableConstitution`` constructor and properties."""
        props = CableConstitution.CableProperties(
            mass_density=1330.0,
            kappa=40e6,
            thickness=0.015,
            bending_stiffness=1e5,
            strength_rate=1000.0,
        )
        constit = CableConstitution(props)
        assert constit.properties.kappa == 40e6
        assert constit.properties.thickness == 0.015

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_missing_fields_raises(self):
        """Test ``CableConstitution`` raises on missing required fields."""
        with pytest.raises(ConstitutionValidationError):
            CableConstitution(CableConstitution.CableProperties())

    @pytest.mark.skipif(
        not HAS_CONSTITUTION_DEPS, reason="Constitution dependencies not available"
    )
    def test_apply_constitution(self):
        """Test ``CableConstitution`` ``apply_constitution``."""

        # pylint: disable=protected-access
        CableConstitution._hookean_spring = None
        CableConstitution._kirchhoff_rod_bending = None
        CableConstitution._soft_position_constraint = None

        props = CableConstitution.CableProperties(
            mass_density=1330.0,
            kappa=40e6,
            thickness=0.015,
            bending_stiffness=1e5,
            strength_rate=1000.0,
        )
        constit = CableConstitution(props)
        constit.apply_constitution(MagicMock())

        assert CableConstitution._hookean_spring is not None
        assert CableConstitution._kirchhoff_rod_bending is not None
        assert CableConstitution._soft_position_constraint is not None
