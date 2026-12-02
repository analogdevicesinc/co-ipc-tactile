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
import yaml

from adi_sensors.tactile.surrogate_physics.interfaces import Constitution
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    NeoHookeanConstitution,
    RigidBodyConstitution,
    FabricConstitution,
    CableConstitution,
)

DEFAULT_CONSTITUTIONS = "default_constitutions.yaml"


def load_constitutions_yaml() -> dict:
    """Load default constitutions from YAML file.

    Returns
    -------
    dict
        A dictionary containing the default constitutions loaded from the YAML file.
    """

    param_file_path = Path(__file__).parent.absolute().joinpath(DEFAULT_CONSTITUTIONS)
    with open(param_file_path, "r", encoding="utf-8") as file:
        default_constitutions = yaml.safe_load(file)
    return default_constitutions


def load_constitution(material: str) -> Constitution:
    """Load constitution from a YAML file.

    Parameters
    ----------
    material : str
        The name of the material whose constitution is to be loaded.

    Returns
    -------
    Constitution
        The loaded constitution object.
    """

    default_constitutions = load_constitutions_yaml()

    assert (
        material in default_constitutions
    ), f"'{material}' not found in default constitutions."

    mat_info = default_constitutions[material]

    # convert "properties" to numerical values
    for key, value in mat_info["properties"].items():
        mat_info["properties"][key] = float(value)

    if mat_info["constitutive_model"] == "NeoHookean":
        props = NeoHookeanConstitution.NeoHookeanProperties(**mat_info["properties"])
        constit = NeoHookeanConstitution(props)
    elif mat_info["constitutive_model"] == "RigidBody":
        props = RigidBodyConstitution.RigidBodyProperties(**mat_info["properties"])
        constit = RigidBodyConstitution(props)
    elif mat_info["constitutive_model"] == "Fabric":
        props = FabricConstitution.FabricProperties(**mat_info["properties"])
        constit = FabricConstitution(props)
    elif mat_info["constitutive_model"] == "Cable":
        props = CableConstitution.CableProperties(**mat_info["properties"])
        constit = CableConstitution(props)
    else:
        raise ValueError(
            f"Unknown constitutive model: {mat_info['constitutive_model'] }"
        )
    return constit
