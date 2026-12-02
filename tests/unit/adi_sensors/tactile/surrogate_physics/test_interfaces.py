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

Unit tests for surrogate physics interfaces.
"""

# pylint: disable=too-few-public-methods
# pylint: disable=abstract-class-instantiated
# disabled for tests as interfaces implemented as per UML spec
# disabling to allow unit testing of Interfaces

import sys
from unittest.mock import Mock, MagicMock
from abc import ABC
import pytest

sys.modules["pxr"] = MagicMock()
sys.modules["usdrt"] = MagicMock()
# pylint: disable=wrong-import-position
# relative imports must appear after sys.modules mocks
from adi_sensors.tactile.surrogate_physics.interfaces import (  # type: ignore
    SurrogateMesh,
    SurrogateWorld,
    SurrogateObject,
    SurrogateTactile,
    Constitution,
)
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh  # type: ignore


class ConcreteMesh(SurrogateMesh):
    """Concrete implementation of ``SurrogateMesh`` for testing."""

    def update_surrogate_mesh_from_usd(
        self, *args, **kwargs
    ):  # pylint: disable=unused-argument
        # variadics used for generalizability
        """Update surrogate mesh from USD mesh."""

        return "surrogate_updated"


class ConcreteWorld(SurrogateWorld):
    """Concrete implementation of ``SurrogateWorld`` for testing."""

    def step(self):
        """Advance the simulation by one step."""

        return "stepped"


class ConcreteObject(SurrogateObject):
    """Concrete implementation of ``SurrogateObject`` for testing."""

    def __init__(self, material_properties=None):
        """Initialize ``ConcreteObject`` with ``USDMesh`` and material properties."""

        mock_prim = Mock()
        mock_prim.GetPointsAttr.return_value.Get.return_value = [
            [0, 0, 0],
            [1, 1, 1],
        ]  # sim. isaac USD prim
        super().__init__(USDMesh(mock_prim))
        self.material_properties = material_properties

    def create_surrogate_mesh_from_usd(
        self, *args, **kwargs
    ):  # pylint: disable=unused-argument
        """Create surrogate mesh from USD mesh."""

        return "mesh_created"

    def update_usd_mesh_from_surrogate(
        self, *args, **kwargs
    ):  # pylint: disable=unused-argument
        """Update USD mesh from surrogate mesh."""

        return "usd_updated"


class ConcreteTactile(SurrogateTactile):
    """Concrete implementation of ``SurrogateTactile`` for testing."""

    def extract_contact_forces(self):
        """Extract contact forces from tactile sensor."""

        return [1.0, 2.0, 3.0]


class TestSurrogateMesh:
    """Test cases for ``SurrogateMesh`` abstract base class."""

    def test_cannot_instantiate_abstract_class(self):
        """Test that ``SurrogateMesh`` cannot be instantiated directly."""

        with pytest.raises(TypeError):
            SurrogateMesh()

    def test_concrete_implementation_requires_all_abstract_methods(self):
        """Test that concrete implementations must implement all abstract methods."""

        class IncompleteMesh(SurrogateMesh):
            """Implementation missing all abstract methods."""

        with pytest.raises(TypeError):
            IncompleteMesh()

    def test_complete_implementation_can_be_instantiated(self):
        """Test that complete implementations can be instantiated."""

        mesh = ConcreteMesh()
        assert mesh.update_surrogate_mesh_from_usd() == "surrogate_updated"


class TestSurrogateWorld:
    """Test cases for ``SurrogateWorld`` abstract base class."""

    def test_cannot_instantiate_abstract_class(self):
        """Test that ``SurrogateWorld`` cannot be instantiated directly."""

        mock_obj = Mock(spec=ConcreteObject)
        with pytest.raises(TypeError):
            SurrogateWorld(mock_obj)

    def test_concrete_implementation_with_step_method(self):
        """Test that concrete implementations with ``step`` method work."""

        mock_obj = Mock(spec=ConcreteObject)
        world = ConcreteWorld(mock_obj)
        assert world.step() == "stepped"
        assert hasattr(world, "objs")

    def test_constructor_accepts_surrogate_object(self):
        """Test that constructor properly accepts ``SurrogateObject``."""

        mock_obj = Mock(spec=SurrogateObject)
        world = ConcreteWorld(mock_obj)
        assert hasattr(world, "objs")


class TestSurrogateObject:
    """Test cases for ``SurrogateObject`` abstract base class."""

    def test_concrete_implementation_requires_all_abstract_methods(self):
        """Test that concrete implementations must implement all abstract methods."""

        class IncompleteObject(SurrogateObject):
            """Implementation missing all abstract methods."""

        class PartialObject(SurrogateObject):
            """Implementation missing some abstract methods."""

            def update_usd_mesh_from_surrogate(self, *args, **kwargs):
                """Update USD mesh from surrogate mesh."""

        with pytest.raises(TypeError):
            mock_prim = Mock()
            mock_prim.GetPointsAttr.return_value.Get.return_value = []
            IncompleteObject(USDMesh(mock_prim))

        with pytest.raises(TypeError):
            mock_prim = Mock()
            mock_prim.GetPointsAttr.return_value.Get.return_value = []
            PartialObject(USDMesh(mock_prim))

    def test_concrete_implementation_can_be_instantiated(self):
        """Test that concrete implementations can be instantiated."""

        obj = ConcreteObject({"density": 1.0})
        assert obj.material_properties == {"density": 1.0}
        assert obj.update_usd_mesh_from_surrogate() == "usd_updated"
        assert obj.create_surrogate_mesh_from_usd() == "mesh_created"

    def test_is_abstract_base_class(self):
        """Test that ``SurrogateObject`` is properly configured as ``ABC``."""

        assert issubclass(SurrogateObject, ABC)


class TestSurrogateTactile:
    """Test cases for ``SurrogateTactile`` abstract base class."""

    def test_cannot_instantiate_abstract_class(self):
        """Test that ``SurrogateTactile`` cannot be instantiated directly."""
        with pytest.raises(TypeError):
            SurrogateTactile()

    def test_concrete_implementation_requires_extract_contact_forces(self):
        """Test that implementations must provide ``extract_contact_forces`` method."""

        class IncompleteTactile(SurrogateTactile):
            """Implementation missing abstract methods"""

        with pytest.raises(TypeError):
            IncompleteTactile()

    def test_concrete_implementation_with_extract_method(self):
        """Test that complete implementations work correctly."""

        sensor = ConcreteTactile()
        forces = sensor.extract_contact_forces()
        assert forces == [1.0, 2.0, 3.0]


class TestInterfaceInheritance:
    """Test cases for interface inheritance relationships."""

    def test_all_classes_inherit_from_abc(self):
        """Test that all interface classes inherit from ``ABC``."""

        assert issubclass(SurrogateMesh, ABC)
        assert issubclass(SurrogateWorld, ABC)
        assert issubclass(SurrogateObject, ABC)
        assert issubclass(SurrogateTactile, ABC)

    # pylint: disable=unused-argument
    def test_interfaces_can_be_used_as_type_hints(self):
        """Test that interfaces work properly as type hints."""

        def process_mesh(_: SurrogateMesh) -> str:
            return "processed"

        def process_world(_: SurrogateWorld) -> str:
            return "processed"

        def process_object(_: SurrogateObject) -> str:
            return "processed"

        def process_tactile(_: SurrogateTactile) -> str:
            return "processed"

        assert process_mesh(ConcreteMesh()) == "processed"
        assert process_world(ConcreteWorld(ConcreteMesh())) == "processed"
        assert process_object(ConcreteObject()) == "processed"
        assert process_tactile(ConcreteTactile()) == "processed"


class TestConstitution:
    """Test ``Constitution`` ``ABC``."""

    def test_cannot_instantiate_abstract(self):
        """Test that ``Constitution`` cannot be instantiated directly."""

        with pytest.raises(TypeError):
            Constitution(properties=None)

    def test_constitution_properties_dataclass(self):
        """Test that ``ConstitutionProperties`` dataclass works correctly."""

        props = Constitution.ConstitutionProperties(mass_density=1000.0)
        assert props.mass_density == 1000.0

    def test_concrete_implementation(self):
        """Test concrete implementation of ``Constitution``."""

        class ConcreteConstitution(Constitution):
            """Concrete implementation of ``Constitution`` for testing."""

            def apply_constitution(self, mesh):
                """Apply constitution to the given mesh."""

                return f"applied to {mesh}"

        props = Constitution.ConstitutionProperties(mass_density=500.0)
        const = ConcreteConstitution(properties=props)
        assert const.properties.mass_density == 500.0
        assert const.apply_constitution("my_mesh") == "applied to my_mesh"
