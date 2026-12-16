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
from pathlib import Path

# pylint: disable=import-error,no-name-in-module,no-member
import omni.kit.commands  # type: ignore
from pxr import Sdf, Usd, UsdGeom


def _get_mesh_prims(prims: list[Usd.Prim]) -> list[Usd.Prim]:
    # dedupe by path since ancestor/descendant selections can yield the same mesh twice
    seen = set()
    mesh_prims = []
    for top_prim in prims:
        for prim in Usd.PrimRange(top_prim):
            if prim.IsA(UsdGeom.Mesh) and prim.GetPath() not in seen:  # type: ignore
                seen.add(prim.GetPath())
                mesh_prims.append(prim)
    return mesh_prims


def _next_instance_name(prim: Usd.Prim, api_name: str, prefix: str = "instance") -> str:
    """Generate an instance name for 'api_name' on 'prim' that is unique among its
    existing instances."""
    existing = set()
    for schema in prim.GetAppliedSchemas():
        type_name, instance_name = Usd.SchemaRegistry.GetTypeNameAndInstance(schema)
        if type_name == api_name:
            existing.add(instance_name)

    index = 0
    while f"{prefix}_{index}" in existing:
        index += 1
    return f"{prefix}_{index}"


# pylint: disable=c-extension-no-member
class ApplyIPCObjectAPICommand(omni.kit.commands.Command):
    """Command to apply the IPCObjectAPI schema to mesh prims and manage its presets."""

    PRESETS_FILE = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ipcMaterialPresets.usda"
    )
    PRESETS_PRIM = "/_class_IPCPresetProfiles"

    def __init__(self, prims: list[Usd.Prim], variant: str = "base"):
        self._prims = prims
        self._variant = variant
        self._mesh_prims: list[Usd.Prim] = []
        self._prior_references: list[Sdf.ReferenceListOp | None] = []

    def do(self):
        """Apply the IPCObjectAPI schema to the mesh prims and set the selected variant."""
        self._mesh_prims = _get_mesh_prims(self._prims)
        self._prior_references = [
            prim.GetMetadata("references") for prim in self._mesh_prims
        ]
        for prim in self._mesh_prims:
            prim.GetReferences().ClearReferences()
        ApplyIPCAPICommand(self._mesh_prims, "IPCObjectAPI").do()
        for prim in self._mesh_prims:
            relative_path = self._get_relative_path_to_preset(prim)
            prim.GetReferences().AddReference(
                relative_path or self.PRESETS_FILE, self.PRESETS_PRIM
            )
            prim.GetVariantSet("ipcPresets").SetVariantSelection(self._variant)

    def undo(self):
        """Undo the application of the IPCObjectAPI schema and restore
        each mesh prim's references to what they were before do()."""
        ApplyIPCAPICommand(self._mesh_prims, "IPCObjectAPI").undo()
        for prim, prior in zip(self._mesh_prims, self._prior_references):
            if prior is None:
                prim.GetReferences().ClearReferences()
            else:
                prim.SetMetadata("references", prior)

    def _get_relative_path_to_preset(self, prim: Usd.Prim) -> str | None:
        """
        Get the path of the preset file relative to the prim's edit layer.

        If the edit layer path cannot be determined or the relative path cannot be computed,
        None is returned and the absolute path will be used.

        Example of when this might happen is if the stage is has not yet been saved before
        applying the preset.
        """
        edit_layer_path = prim.GetStage().GetEditTarget().GetLayer().realPath
        if not edit_layer_path:
            return None
        preset_path = Path(self.PRESETS_FILE)
        edit_layer_dir = Path(edit_layer_path).parent
        try:
            relative_path = preset_path.relative_to(edit_layer_dir, walk_up=True)
        except ValueError:
            return None
        return str(relative_path)


class ApplyIPCAPICommand(omni.kit.commands.Command):
    """Command to apply or remove a specified IPC API schema to mesh prims."""

    def __init__(self, prims: list[Usd.Prim], api_name: str, require_mesh: bool = True):
        self._api_name = api_name
        self._prims = prims
        self._require_mesh = require_mesh
        self._is_multiple_apply = Usd.SchemaRegistry.IsMultipleApplyAPISchema(api_name)
        self._applied_instances: list[tuple[Usd.Prim, str]] = []

    def _target_prims(self) -> list[Usd.Prim]:
        # some APIs (e.g. IPCVertexStitchAPI) apply to plain marker prims
        return _get_mesh_prims(self._prims) if self._require_mesh else list(self._prims)

    def do(self):
        """Apply the specified IPC API schema to the target prims.

        Multiple-apply schemas (e.g. IPCConstraintAPI) get a fresh, non-colliding instance
        name each time, so re-running this command on the same prim adds another constraint
        next to the existing one.
        """
        self._applied_instances = []
        for prim in self._target_prims():
            if self._is_multiple_apply:
                instance_name = _next_instance_name(prim, self._api_name)
                prim.ApplyAPI(self._api_name, instance_name)
                self._applied_instances.append((prim, instance_name))
            else:
                prim.ApplyAPI(self._api_name)

    def undo(self):
        """Remove the specified IPC API schema from the target prims."""
        if self._is_multiple_apply:
            for prim, instance_name in self._applied_instances:
                prim.RemoveAPI(self._api_name, instance_name)
        else:
            for prim in self._target_prims():
                prim.RemoveAPI(self._api_name)
