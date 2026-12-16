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

# pylint: disable=c-extension-no-member,no-member
import os

import omni.ext  # type: ignore
import omni.kit.commands  # type: ignore
from pxr import Plug, Usd

# pylint: disable=import-error
from .ipc_commands import (
    ApplyIPCObjectAPICommand,
    ApplyIPCAPICommand,
)


class IPCSchemaExtension(omni.ext.IExt):
    """
    Extension class for managing the IPCObjectAPI schema and
    its associated menu items in the PhysX UI.
    """

    _ipc_menu_dict = None

    def on_startup(self, ext_id: str):
        """Called on extension startup. Registers the IPCObjectAPI schema."""
        _ = ext_id

        plugin_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "ipc_usd_api"
        )
        Plug.Registry().RegisterPlugins(plugin_path)
        if not Usd.SchemaRegistry().IsAppliedAPISchema("IPCObjectAPI"):
            raise RuntimeError("IPCObjectAPI schema is not applied.")

        omni.kit.commands.register(ApplyIPCObjectAPICommand)
        omni.kit.commands.register(ApplyIPCAPICommand)

        self._register_physics_menu()

    def _get_preset_variants(self):
        stage = Usd.Stage.Open(ApplyIPCObjectAPICommand.PRESETS_FILE)
        prim = stage.GetPrimAtPath(ApplyIPCObjectAPICommand.PRESETS_PRIM)
        return [
            name
            for name in prim.GetVariantSet("ipcPresets").GetVariantNames()
            if name != "base"
        ]

    def _register_physics_menu(self):
        try:
            # pylint: disable=import-outside-toplevel
            from omni.physxui import PhysicsMenu  # type: ignore
        except ImportError:
            return

        preset_menu_items = [
            {
                "name": preset.replace("_", " ").title(),
                "show_fn": [lambda payload: len(payload.get("prim_list", [])) > 0],
                "onclick_fn": lambda payload, preset=preset: omni.kit.commands.execute(
                    "ApplyIPCObjectAPI",
                    prims=payload.get("prim_list", []),
                    variant=preset,
                ),
            }
            for preset in self._get_preset_variants()
        ]

        IPCSchemaExtension._ipc_menu_dict = {
            "name": {
                "IPC": [
                    {
                        "name": "IPC Base Object",
                        "show_fn": [
                            lambda payload: len(payload.get("prim_list", [])) > 0
                        ],
                        "onclick_fn": lambda payload: omni.kit.commands.execute(
                            "ApplyIPCObjectAPI",
                            prims=payload.get("prim_list", []),
                        ),
                    },
                    {
                        "name": "IPC Constraint",
                        "show_fn": [
                            lambda payload: len(payload.get("prim_list", [])) > 0
                        ],
                        "onclick_fn": lambda payload: omni.kit.commands.execute(
                            "ApplyIPCAPI",
                            prims=payload.get("prim_list", []),
                            api_name="IPCConstraintAPI",
                        ),
                    },
                    {
                        "name": "IPC Collision Filter",
                        "show_fn": [
                            lambda payload: len(payload.get("prim_list", [])) > 0
                        ],
                        "onclick_fn": lambda payload: omni.kit.commands.execute(
                            "ApplyIPCAPI",
                            prims=payload.get("prim_list", []),
                            api_name="IPCCollisionFilterAPI",
                        ),
                    },
                    {
                        "name": "IPC Vertex Stitch Marker",
                        "show_fn": [
                            lambda payload: len(payload.get("prim_list", [])) > 0
                        ],
                        "onclick_fn": lambda payload: omni.kit.commands.execute(
                            "ApplyIPCAPI",
                            prims=payload.get("prim_list", []),
                            api_name="IPCVertexStitchAPI",
                            require_mesh=False,
                        ),
                    },
                    {
                        "name": {"Presets": preset_menu_items},
                    },
                ]
            },
        }
        PhysicsMenu.add_context_menu("Add", IPCSchemaExtension._ipc_menu_dict)

    def on_shutdown(self):
        """Called on extension shutdown."""
        omni.kit.commands.unregister(ApplyIPCObjectAPICommand)
        omni.kit.commands.unregister(ApplyIPCAPICommand)

        if IPCSchemaExtension._ipc_menu_dict is None:
            return

        # pylint: disable=import-outside-toplevel,import-error,no-name-in-module
        from omni.physxui import PhysicsMenu  # type: ignore

        PhysicsMenu.remove_context_menu("Add", IPCSchemaExtension._ipc_menu_dict)
        IPCSchemaExtension._ipc_menu_dict = None
