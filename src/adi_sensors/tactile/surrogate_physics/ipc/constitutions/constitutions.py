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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from uipc.constitution import (  # type: ignore
    StableNeoHookean,
    SoftPositionConstraint,
    SoftTransformConstraint,
    ElasticModuli,
    AffineBodyConstitution,
    NeoHookeanShell,
    DiscreteShellBending,
    HookeanSpring,
    KirchhoffRodBending,
)

try:
    from uipc.constitution import ElasticModuli2D  # type: ignore
except ImportError:
    ElasticModuli2D = (
        ElasticModuli  # older libuipc uses ElasticModuli for both 3D and 2D
    )

# import warnings are temporarily disabled (i.e., runs on remote machine)
from adi_sensors.tactile.surrogate_physics.interfaces import Constitution
from adi_sensors.utils import log_str_id, omni

if TYPE_CHECKING:
    from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh


class ConstitutionValidationError(Exception):
    """Exception raised when constitution properties are missing or invalid.
    Occurs when required fields are not provided to a constitution's
    ``Properties`` dataclass. Check the error message for the list of missing fields
    and an example of correct usage.
    """


class NeoHookeanConstitution(Constitution):  # pylint: disable=too-few-public-methods
    """Neo-Hookean constitution simulations of soft-body meshes.
    Suitable for soft, deformable objects that can be approximated as a single body.

    Parameters
    ----------
    properties : NeoHookeanProperties
        Properties for the Neo-Hookean constitution.
    """

    _stable_neo_hookean = None  # shared across instances
    _soft_position_constraint = None

    @dataclass
    class NeoHookeanProperties(Constitution.ConstitutionProperties):
        """Properties for Neo-Hookean constitution.

        Parameters
        ----------
        mass_density : float
            Mass density of the material (kg/m^3).
        youngs_modulus : float
            Young's modulus of the material.
        poisson_ratio : float
            Poisson's ratio of the material.
        strength_rate : float
            Strength rate for the soft position constraint.
        """

        youngs_modulus: float = None
        poisson_ratio: float = None
        strength_rate: float = None

    def __init__(self, properties: NeoHookeanProperties):
        super().__init__(properties)

        self.__log_str_id = log_str_id(NeoHookeanConstitution)
        required = ["mass_density", "youngs_modulus", "poisson_ratio", "strength_rate"]
        missing = [f for f in required if getattr(properties, f, None) is None]
        if missing:
            err_msg = (
                f"{self.__log_str_id}NeoHookeanProperties missing required fields: {missing}.\n"
                f"Example: NeoHookeanProperties(mass_density=1000.0, youngs_modulus=1e6, "
                f"poisson_ratio=0.3, strength_rate=1e6)"
            )
            omni.log.error(err_msg)
            raise ConstitutionValidationError(err_msg)
        self.properties = properties

    def apply_constitution(self, mesh: "IPCMesh"):
        """Apply Neo-Hookean constitution to the given ``IPCMesh``.

        Parameters
        ----------
        mesh : IPCMesh
            The ``IPCMesh`` to which the constitution will be applied.
        """

        if NeoHookeanConstitution._stable_neo_hookean is None:
            NeoHookeanConstitution._stable_neo_hookean = StableNeoHookean()

        if NeoHookeanConstitution._soft_position_constraint is None:
            NeoHookeanConstitution._soft_position_constraint = SoftPositionConstraint()

        moduli = ElasticModuli.youngs_poisson(
            self.properties.youngs_modulus,
            self.properties.poisson_ratio,
        )
        NeoHookeanConstitution._stable_neo_hookean.apply_to(
            mesh.mesh,
            moduli,
            mass_density=self.properties.mass_density,
        )  # apply soft body

        NeoHookeanConstitution._soft_position_constraint.apply_to(
            mesh.mesh,
            strength_rate=self.properties.strength_rate,
        )  # constraint for dynamic control (scale to material, e.g., gel...)
        omni.log.info(
            f"{self.__log_str_id}applied soft material with "
            f"E={self.properties.youngs_modulus}, "
            f"nu={self.properties.poisson_ratio}, "
            f"density={self.properties.mass_density}"
        )


class RigidBodyConstitution(Constitution):  # pylint: disable=too-few-public-methods
    # RigidBodyConstitution/ AffineBodyConstitution name already in uipc
    """Affine body constitution simulations of rigid-body meshes.
    Suitable for rigid objects that can be approximated as a single body.

    Parameters
    ----------
    properties : RigidBodyProperties
        Properties for the Affine Body constitution.
    """

    _affine_body = None  # shared across instances
    _soft_transform_constraint = None

    @dataclass
    class RigidBodyProperties(Constitution.ConstitutionProperties):
        """Properties for Affine Body constitution.

        Parameters
        ----------
        mass_density : float
            Mass density of the rigid body.
        kappa : float
            Bulk modulus of the rigid body.
        strength_ratio : tuple
            ``(position, rotation)`` strength ratios for ``SoftTransformConstraint``.
            Controls how strongly the rigid body follows the target transform.
            Typical range ``[0, 100]``. (default is ``(100.0, 100.0)``).
        """

        kappa: float = None
        strength_ratio: tuple = (100.0, 100.0)

    def __init__(self, properties: RigidBodyProperties):
        super().__init__(properties)

        self.__log_str_id = log_str_id(RigidBodyConstitution)
        required = ["mass_density", "kappa"]
        missing = [f for f in required if getattr(properties, f, None) is None]
        if missing:
            err_msg = (
                f"{self.__log_str_id}RigidBodyProperties missing required fields: {missing}.\n"
                f"Example: RigidBodyProperties(mass_density=1000.0, kappa=1e6)"
            )
            omni.log.error(err_msg)
            raise ConstitutionValidationError(err_msg)
        self.properties = properties

    def apply_constitution(self, mesh: "IPCMesh"):
        """Apply Affine Body constitution to the given ``IPCMesh``.

        Parameters
        ----------
        mesh : IPCMesh
            The ``IPCMesh`` to which the constitution will be applied.
        """

        if RigidBodyConstitution._affine_body is None:
            RigidBodyConstitution._affine_body = AffineBodyConstitution()

        if RigidBodyConstitution._soft_transform_constraint is None:
            RigidBodyConstitution._soft_transform_constraint = SoftTransformConstraint()

        RigidBodyConstitution._affine_body.apply_to(
            mesh.mesh, self.properties.kappa, self.properties.mass_density
        )  # apply rigid body

        try:
            RigidBodyConstitution._soft_transform_constraint.apply_to(
                mesh.mesh,
                strength_ratio=np.array(self.properties.strength_ratio).reshape(-1, 1),
            )
        except TypeError as err:
            # older libuipc names the kwarg strength_rate; only fall back when the
            # TypeError is about the strength_ratio kwarg, else re-raise unrelated ones
            if "strength_ratio" not in str(err):
                raise
            RigidBodyConstitution._soft_transform_constraint.apply_to(
                mesh.mesh,
                strength_rate=np.array(self.properties.strength_ratio).reshape(-1, 1),
            )
        # constraint for dynamic control (SoftTransformConstraint for affine bodies)
        omni.log.info(
            f"{self.__log_str_id}applied hard material with "
            f"kappa={self.properties.kappa}, "
            f"density={self.properties.mass_density}, "
            f"strength_ratio={self.properties.strength_ratio}"
        )


class FabricConstitution(Constitution):  # pylint: disable=too-few-public-methods
    """Fabric/cloth constitution using ``NeoHookeanShell`` + ``DiscreteShellBending``.
    Suitable for thin shell/fabric-like objects such as carpets, cloth, etc.
    Uses triangle meshes (``trimesh``) rather than tet meshes.

    Parameters
    ----------
    properties : FabricProperties
        Properties for the fabric constitution.
    """

    _neo_hookean_shell = None  # shared across instances
    _discrete_shell_bending = None

    @dataclass
    class FabricProperties(Constitution.ConstitutionProperties):
        """Properties for fabric constitution.

        Parameters
        ----------
        mass_density : float
            Mass density of the material (kg/m^3).
        youngs_modulus : float
            Young's modulus of the material (Pa). Typical cloth: 10k(!)Pa--5MPa.
        poisson_ratio : float
            Poisson's ratio of the material. Typical: 0.3--0.49.
        thickness : float
            Thickness of the fabric (m). Typical cloth is: 0.001--0.01.
        bending_stiffness : float
            Bending stiffness for the shell. Higher mesn stiffer bending. Typical: .01--100.
        """

        youngs_modulus: float = None
        poisson_ratio: float = None
        thickness: float = None
        bending_stiffness: float = None

    def __init__(self, properties: FabricProperties):
        super().__init__(properties)

        self.__log_str_id = log_str_id(FabricConstitution)
        required = [
            "mass_density",
            "youngs_modulus",
            "poisson_ratio",
            "thickness",
            "bending_stiffness",
        ]
        missing = [f for f in required if getattr(properties, f, None) is None]
        if missing:
            err_msg = (
                f"{self.__log_str_id}FabricProperties missing required fields: {missing}.\n"
                f"Example: FabricProperties(mass_density=1000.0, youngs_modulus=1e5, "
                f"poisson_ratio=0.4, thickness=0.001, bending_stiffness=1.0)"
            )
            omni.log.error(err_msg)
            raise ConstitutionValidationError(err_msg)
        self.properties = properties

    def apply_constitution(self, mesh: "IPCMesh"):
        """Apply fabric constitution to the given ``IPCMesh``.

        Parameters:
            mesh (IPCMesh): The ``IPCMesh`` to which the constitution will be applied.

        NOTE
        ----
        The mesh should be a triangle mesh (``trimesh``), not a tetrahedral mesh (!!!).
        """

        if FabricConstitution._neo_hookean_shell is None:
            FabricConstitution._neo_hookean_shell = NeoHookeanShell()

        if FabricConstitution._discrete_shell_bending is None:
            FabricConstitution._discrete_shell_bending = DiscreteShellBending()

        moduli = ElasticModuli2D.youngs_poisson(
            self.properties.youngs_modulus,
            self.properties.poisson_ratio,
        )
        FabricConstitution._neo_hookean_shell.apply_to(
            mesh.mesh,
            moduli=moduli,
            mass_density=self.properties.mass_density,
            thickness=self.properties.thickness,
        )

        FabricConstitution._discrete_shell_bending.apply_to(
            mesh.mesh,
            bending_stiffness=self.properties.bending_stiffness,
        )

        omni.log.info(
            f"{self.__log_str_id}applied fabric material with "
            f"E={self.properties.youngs_modulus}, "
            f"nu={self.properties.poisson_ratio}, "
            f"thickness={self.properties.thickness}, "
            f"bending_stiffness={self.properties.bending_stiffness}, "
            f"density={self.properties.mass_density}"
        )


class CableConstitution(Constitution):  # pylint: disable=too-few-public-methods
    """Cable constitution using ``HookeanSpring`` + ``KirchhoffRodBending``.
    Suitable for thin, flexible 1D objects such as cables, ropes, rods, etc.
    1D cable/rod objects modeled as edge (line) meshes.
    Uses ``linemesh`` from ``libuipc``.

    Parameters
    ----------
    properties : CableProperties
        Properties for the cable constitution.
    """

    _hookean_spring = None  # shared across instances
    _kirchhoff_rod_bending = None
    _soft_position_constraint = None

    @dataclass
    class CableProperties(Constitution.ConstitutionProperties):
        """Properties for cable constitution.

        Parameters
        ----------
        mass_density : float
            Mass density of the cable material (kg/m^3).
        kappa : float
            Spring stiffness (Pa). Controls stretching/compression resistance.
            Typical: 40 MPa for stiff cables.
        thickness : float
            Cross-section thickness of the cable (m). Controls inertia.
        bending_stiffness : float
            Bending stiffness for ``KirchhoffRodBending`` (Pa).
            Higher means stiffer bending. Typical: 1e3--1e6.
        strength_rate : float
            Strength rate for the soft position constraint.
        """

        kappa: float = None
        thickness: float = None
        bending_stiffness: float = None
        strength_rate: float = None

    def __init__(self, properties: CableProperties):
        super().__init__(properties)

        self.__log_str_id = log_str_id(CableConstitution)
        required = [
            "mass_density",
            "kappa",
            "thickness",
            "bending_stiffness",
            "strength_rate",
        ]
        missing = [f for f in required if getattr(properties, f, None) is None]
        if missing:
            err_msg = (
                f"{self.__log_str_id}CableProperties missing required fields: {missing}.\n"
                f"Example: CableProperties(mass_density=1330.0, kappa=40e6, "
                f"thickness=0.015, bending_stiffness=1e5, strength_rate=1000.0)"
            )
            omni.log.error(err_msg)
            raise ConstitutionValidationError(err_msg)
        self.properties = properties

    def apply_constitution(self, mesh: "IPCMesh"):
        """Apply cable constitution to the given ``IPCMesh``.

        Parameters
        ----------
        mesh : IPCMesh
            The ``IPCMesh`` to which the constitution will be applied.

        NOTE
        ----
        The mesh should be a line mesh (``linemesh``), not a tetrahedral
        or triangle mesh. Uses 1D simplicial complex (edges).
        """

        if CableConstitution._hookean_spring is None:
            CableConstitution._hookean_spring = HookeanSpring()

        if CableConstitution._kirchhoff_rod_bending is None:
            CableConstitution._kirchhoff_rod_bending = KirchhoffRodBending()

        if CableConstitution._soft_position_constraint is None:
            CableConstitution._soft_position_constraint = SoftPositionConstraint()

        CableConstitution._hookean_spring.apply_to(
            mesh.mesh,
            self.properties.kappa,
            mass_density=self.properties.mass_density,
            thickness=self.properties.thickness,
        )

        CableConstitution._kirchhoff_rod_bending.apply_to(
            mesh.mesh,
            self.properties.bending_stiffness,
        )

        CableConstitution._soft_position_constraint.apply_to(
            mesh.mesh,
            strength_rate=self.properties.strength_rate,
        )

        omni.log.info(
            f"{self.__log_str_id}applied cable material with "
            f"kappa={self.properties.kappa}, "
            f"thickness={self.properties.thickness}, "
            f"bending_stiffness={self.properties.bending_stiffness}, "
            f"strength_rate={self.properties.strength_rate}, "
            f"density={self.properties.mass_density}"
        )
