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

from typing import TYPE_CHECKING, List, Union

from abc import ABC, abstractmethod
from dataclasses import dataclass

if TYPE_CHECKING:
    from adi_sensors.tactile.surrogate_physics.usd.usdmesh import USDMesh


class SurrogateMesh(ABC):  # pylint: disable=too-few-public-methods
    """Abstract base class for surrogate physics simulation meshes.
    Implements helper methods to transform between surrogate physics mesh and USD.

    Parameters
    ----------
    mesh : object, optional
        The surrogate physics mesh data (e.g., vertices).
    *args
        Additional positional arguments for solver-specific configuration.
    **kwargs
        Additional keyword arguments for solver-specific configuration.
    """

    def __init__(
        self, mesh=None, *args, **kwargs
    ):  # pylint: disable=keyword-arg-before-vararg,unused-argument
        # variadic pylint warnings disabled (used for generalizability)
        """Initialize ``SurrogateMesh`` with optional mesh data."""
        self.mesh = mesh  # vertices of the surrogate physics mesh

    @abstractmethod
    def update_surrogate_mesh_from_usd(
        self, *args, **kwargs
    ):  # for different object implementation (var. args)
        """Update the surrogate physics mesh data from the USD mesh."""


# UML spec defines single public method
class SurrogateWorld(ABC):  # pylint: disable=too-few-public-methods
    """Abstract base class for wrapping surrogate physics simulation environments.
    This class is meant to contain the surrogate physics simulation environment and
    related logic such as stepping the simulation forward. Concrete implementations should
    contain surrogate physics engine specific logic (e.g., ``libuipc``).

    Parameters
    ----------
    objs : Union[SurrogateObject, List[SurrogateObject]]
        Single or list of surrogate objects to be simulated.
    *args
        Additional positional arguments for solver-specific configuration.
    **kwargs
        Additional keyword arguments for solver-specific configuration.
    """

    def __init__(
        self,
        objs: Union["SurrogateObject", List["SurrogateObject"]],
        *args,
        **kwargs,
    ):  # pylint: disable=unused-argument
        """Initialize ``SurrogateWorld``."""
        self.objs = objs

    @abstractmethod
    def step(self):
        """Advance the surrogate physics simulation by one time step."""


class SurrogateObject(ABC):  # pylint: disable=too-few-public-methods
    """Abstract base class for wrapping surrogate physics simulation objects.
    This class to contain USD & surrogate mesh for simulation objects.
    Concrete implementations should contain object-specific data and logic such as
    material property definition.

    Parameters
    ----------
    usd_mesh : USDMesh, optional
        The USD mesh representing the object in the simulation.
    surrogate_mesh : SurrogateMesh, optional
        The surrogate physics mesh for the object (default is ``None``, can be filled
        during surrogate mesh creation from the USD mesh).
    *args
        Additional positional arguments for solver-specific configuration.
    **kwargs
        Additional keyword arguments for solver-specific configuration.
    """

    def __init__(
        self,
        usd_mesh: "USDMesh" = None,
        surrogate_mesh: SurrogateMesh = None,
        *args,
        **kwargs,
    ):  # pylint: disable=keyword-arg-before-vararg,unused-argument
        """Initialize ``SurrogateObject`` given a USD mesh and an optional surrogate mesh."""
        self.usd_mesh = usd_mesh  # vertices (np.array) of the USD mesh
        self.surrogate_mesh = (
            surrogate_mesh  # fill surrogate mesh during tetrahedralization
        )

    @abstractmethod
    def create_surrogate_mesh_from_usd(
        self, *args, **kwargs
    ):  # for different object implementation (var. args)
        """Create the surrogate physics mesh from the USD."""

    @abstractmethod
    def update_usd_mesh_from_surrogate(
        self, *args, **kwargs
    ):  # for different object implementation (var. args)
        """Update the USD mesh from the surrogate physics mesh data."""


class SurrogateTactile(ABC):  # pylint: disable=too-few-public-methods
    """Abstract base class for surrogate physics simulation tactile sensors.
    Concrete implementations should contain surrogate physics engine specific logic
    to extract contact forces.
    """

    @abstractmethod
    def extract_contact_forces(self) -> object:
        # return type based on a contact force structure (solver specific)
        """Retrieve contact forces from the surrogate physics tactile sensor.

        Returns
        -------
        contact_forces
            Contact forces extracted from the surrogate physics tactile sensor.
        """


class Constitution(ABC):  # pylint: disable=too-few-public-methods
    """IPC Constitution base class interface.
    This is an abstract base class for IPC Constitutions.
    All IPC Constitutions should inherit from this class and implement
    ``apply_constitution`` to a surrogate mesh.

    Parameters
    ----------
    properties : ConstitutionProperties
        The material constitution properties.
    """

    @dataclass
    class ConstitutionProperties:
        """Material constitution properties struct.

        Parameters
        ----------
        mass_density : float
            Mass density of the material.
        """

        mass_density: float = None

    def __init__(self, properties: ConstitutionProperties):
        """Initialize material constitution given constitution properties."""
        self.properties = properties

    @abstractmethod
    def apply_constitution(self, mesh: SurrogateMesh):
        """Apply constitution to the given surrogate mesh.

        Parameters
        ----------
        mesh : SurrogateMesh
            The surrogate mesh to which the constitution will be applied.
        """
