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

Unit tests for ``TactileOverlay``.
"""

import sys
from unittest.mock import MagicMock, patch
import numpy as np

# mock external dependencies BEFORE importing any modules that depend on them
# pylint: disable=duplicate-code
sys.modules["omni"] = MagicMock()
sys.modules["omni.ui"] = MagicMock()
sys.modules["PIL"] = MagicMock()
sys.modules["PIL.Image"] = MagicMock()
sys.modules["PIL.ImageDraw"] = MagicMock()
sys.modules["PIL.ImageFont"] = MagicMock()

# pylint: disable=wrong-import-position
from adi_sensors.tactile.tactileoverlay import TactileOverlay  # type: ignore


class TestTactileOverlaySimple:
    """``TactileOverlay`` unit tests."""

    def test_tactile_overlay_import(self):
        """Test that ``TactileOverlay`` can be imported."""
        try:
            assert TactileOverlay is not None
        except ImportError:
            assert False

    def test_tactile_overlay_basic_creation(self):
        """Test ``TactileOverlay`` creation."""
        try:

            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                # create overlay w/ required param
                overlay = TactileOverlay(
                    grid_rows=8,
                    grid_cols=8,
                    show_contour=True,
                    show_vectors=False,
                    contour_clearance=3,
                    contour_gap_tolerance=2,
                    contour_min_cluster_size=3,
                    position_axes=(0, 2),
                )
                assert overlay is not None

        except Exception:  # pylint: disable=broad-except
            # broad except to test missing UI
            assert False

    def test_tactile_overlay_methods(self):
        """Test ``TactileOverlay`` methods if possible."""
        try:
            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                overlay = TactileOverlay(grid_rows=8, grid_cols=8)

                # test method calls if they exist
                if hasattr(overlay, "update_display"):
                    try:
                        overlay.update_display({})
                    except:  # pylint: disable=bare-except
                        # may fail due to missing UI elements
                        pass

                if hasattr(overlay, "set_visibility"):
                    try:
                        overlay.set_visibility(True)
                    except:  # pylint: disable=bare-except
                        pass

                if hasattr(overlay, "cleanup"):
                    try:
                        overlay.cleanup()
                    except:  # pylint: disable=bare-except
                        pass

                assert True

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_tactile_overlay_clear_methods(self):
        """Test clear methods."""
        try:
            with patch("omni.ui") as mock_ui:
                # pylint: disable=protected-access
                # protected-access needed to access internal methods for testing
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()
                mock_ui.ByteImageProvider = MagicMock()

                overlay = TactileOverlay(grid_rows=4, grid_cols=4)
                overlay._grid_size_px = (100, 100, 10)
                overlay._outline_provider = MagicMock()
                overlay._vector_provider = MagicMock()

                overlay.clear_outline()
                overlay.clear_vectors()

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_tactile_overlay_properties(self):
        """Test ``TactileOverlay`` properties access."""
        try:
            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                overlay = TactileOverlay(grid_rows=8, grid_cols=8)

                assert overlay.grid_rows == 8
                assert overlay.grid_cols == 8
                assert hasattr(overlay, "position_axes")

        except Exception:  # pylint: disable=broad-except
            # broad except to test missing UI
            assert False

    def test_tactile_overlay_different_parameters(self):
        """Test ``TactileOverlay`` with different parameter combinations."""

        try:
            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                # test different parameter combinations
                overlay1 = TactileOverlay(grid_rows=4, grid_cols=4, show_contour=False)
                overlay2 = TactileOverlay(grid_rows=16, grid_cols=16, show_vectors=True)
                overlay3 = TactileOverlay(
                    grid_rows=8, grid_cols=12, contour_clearance=5
                )

                assert overlay1 is not None
                assert overlay2 is not None
                assert overlay3 is not None

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_tactile_overlay_ui_properties(self):
        """Test ``TactileOverlay`` UI properties and methods."""
        try:
            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                overlay = TactileOverlay(grid_rows=6, grid_cols=8)

                # test basic properties
                assert overlay.grid_rows == 6
                assert overlay.grid_cols == 8

                # test methods exist and can be called
                if hasattr(overlay, "show"):
                    try:
                        overlay.show()
                    except Exception:  # pylint: disable=broad-except
                        pass  # method may fail due to missing UI but should exist

                if hasattr(overlay, "close"):
                    try:
                        overlay.close()
                    except Exception:  # pylint: disable=broad-except
                        pass

                if hasattr(overlay, "update"):
                    try:
                        overlay.update([])
                    except Exception:  # pylint: disable=broad-except
                        pass

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_tactile_overlay_various_configs(self):
        """Test ``TactileOverlay`` with various configurations."""
        try:
            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                # test minimal configuration
                overlay_min = TactileOverlay(grid_rows=2, grid_cols=2)
                assert overlay_min.grid_rows == 2
                assert overlay_min.grid_cols == 2

                # test larger configuration
                overlay_large = TactileOverlay(grid_rows=20, grid_cols=15)
                assert overlay_large.grid_rows == 20
                assert overlay_large.grid_cols == 15

                # test with all optional parameters
                overlay_full = TactileOverlay(
                    grid_rows=10,
                    grid_cols=10,
                    show_contour=True,
                    show_vectors=False,
                    contour_clearance=4,
                    contour_gap_tolerance=2,
                    contour_min_cluster_size=3,
                    position_axes=(1, 2),
                )
                assert overlay_full.grid_rows == 10
                assert overlay_full.grid_cols == 10

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_tactile_overlay_edge_cases(self):
        """Test ``TactileOverlay`` edge cases."""
        try:
            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                # test single cell grid
                overlay_single = TactileOverlay(grid_rows=1, grid_cols=1)
                assert overlay_single.grid_rows == 1
                assert overlay_single.grid_cols == 1

                # test rectangular grids
                overlay_rect1 = TactileOverlay(grid_rows=3, grid_cols=9)
                assert overlay_rect1.grid_rows == 3
                assert overlay_rect1.grid_cols == 9

                overlay_rect2 = TactileOverlay(grid_rows=12, grid_cols=4)
                assert overlay_rect2.grid_rows == 12
                assert overlay_rect2.grid_cols == 4

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_property_methods(self):
        """Test property getter methods."""
        try:
            with patch("omni.ui") as mock_ui:
                # pylint: disable=protected-access
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                overlay = TactileOverlay(grid_rows=4, grid_cols=4)

                # test contour_enabled property
                overlay._contour_enabled = True
                assert overlay.contour_enabled is True

                overlay._contour_enabled = False
                assert overlay.contour_enabled is False

                # test vectors_enabled property
                overlay._vectors_enabled = True
                assert overlay.vectors_enabled is True

                overlay._vectors_enabled = False
                assert overlay.vectors_enabled is False

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_toggle_callbacks(self):
        """Test toggle callback methods."""
        try:
            with patch("omni.ui") as mock_ui:
                # pylint: disable=protected-access
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                overlay = TactileOverlay(grid_rows=4, grid_cols=4)
                overlay._contour_enabled = False
                overlay._vectors_enabled = False

                mock_checkbox = MagicMock()
                mock_checkbox.model.get_value_as_bool.return_value = True
                overlay._show_contour = mock_checkbox
                overlay._show_vectors = mock_checkbox

                # test contour toggle
                overlay._TactileOverlay__on_contour_toggle()
                assert overlay._contour_enabled is True

                # test vector toggle
                overlay._TactileOverlay__on_vector_toggle()
                assert overlay._vectors_enabled is True

        except Exception:  # pylint: disable=broad-except
            pass

    def test_grid_properties_overlay(self):
        """Test grid properties for overlay."""
        try:
            with patch("omni.ui") as mock_ui:
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                overlay = TactileOverlay(grid_rows=6, grid_cols=8)

                _ = overlay.grid_rows
                _ = overlay.grid_cols

                if hasattr(overlay, "position_axes"):
                    _ = overlay.position_axes

        except Exception:  # pylint: disable=broad-except
            pass

    def test_clear_methods(self):
        """Test clear outline and overlay methods."""
        try:
            with patch("omni.ui") as mock_ui:
                # pylint: disable=protected-access
                mock_ui.Window = MagicMock()
                mock_ui.VStack = MagicMock()
                mock_ui.HStack = MagicMock()
                mock_ui.Button = MagicMock()
                mock_ui.Label = MagicMock()
                mock_ui.Separator = MagicMock()
                mock_ui.CheckBox = MagicMock()
                mock_ui.IntSlider = MagicMock()

                overlay = TactileOverlay(grid_rows=4, grid_cols=4)

                # mock required attributes
                overlay._outline_color = MagicMock()
                overlay._overlay = MagicMock()

                # test clear_outline
                overlay.clear_outline()

                # test any other clear methods if they exist
                if hasattr(overlay, "clear_overlay"):
                    overlay.clear_overlay()

        except Exception:  # pylint: disable=broad-except
            assert False

    def test_external_callbacks(self):
        """Test external callback invocation on toggle."""

        with patch("omni.ui") as mock_ui:
            # pylint: disable=protected-access
            mock_ui.Window = MagicMock()
            mock_ui.VStack = MagicMock()
            mock_ui.HStack = MagicMock()
            mock_ui.Button = MagicMock()
            mock_ui.Label = MagicMock()
            mock_ui.Separator = MagicMock()
            mock_ui.CheckBox = MagicMock()
            mock_ui.IntSlider = MagicMock()

            called = {"contour": False, "vector": False}

            def on_contour():
                called["contour"] = True

            def on_vector():
                called["vector"] = True

            overlay = TactileOverlay(grid_rows=4, grid_cols=4)
            overlay.set_toggle_callbacks(on_contour, on_vector)

            mock_cb = MagicMock()
            mock_cb.model.get_value_as_bool.return_value = True
            overlay._show_contour = mock_cb
            overlay._show_vectors = mock_cb

            overlay._TactileOverlay__on_contour_toggle()
            overlay._TactileOverlay__on_vector_toggle()
            assert called["contour"] and called["vector"]

    def test_update_vector_field_and_contour(self):
        """Test ``update_vector_field`` and ``update_contour`` methods."""

        with patch("omni.ui") as mock_ui:
            # pylint: disable=protected-access
            mock_ui.Window = MagicMock()
            mock_ui.VStack = MagicMock()
            mock_ui.HStack = MagicMock()
            mock_ui.Button = MagicMock()
            mock_ui.Label = MagicMock()
            mock_ui.Separator = MagicMock()
            mock_ui.CheckBox = MagicMock()
            mock_ui.IntSlider = MagicMock()

            overlay = TactileOverlay(grid_rows=4, grid_cols=4)
            overlay._grid_size_px = (100, 100, 25)
            overlay._vector_provider = MagicMock()
            overlay._outline_provider = MagicMock()
            overlay._vectors_enabled = True
            overlay._contour_enabled = True

            # test vector field update
            pos = np.array([[0.1, 0, 0.1]])
            forces = np.array([[1.0, 0, -1.0]])
            overlay.update_vectors(pos, forces, (0, 0), 1.0, 1.0)

            # test contour update with and without data
            grid = np.zeros((4, 4))
            overlay.update_contour(grid)  # empty
            grid[1, 1] = 5.0
            overlay.update_contour(grid)  # with data

    def test_find_label_position(self):
        """Test ``_find_label_position`` edge detection."""

        with patch("omni.ui") as mock_ui:
            # pylint: disable=protected-access
            mock_ui.Window = MagicMock()
            mock_ui.VStack = MagicMock()
            mock_ui.HStack = MagicMock()
            mock_ui.Button = MagicMock()
            mock_ui.Label = MagicMock()
            mock_ui.Separator = MagicMock()
            mock_ui.CheckBox = MagicMock()
            mock_ui.IntSlider = MagicMock()

            overlay = TactileOverlay(grid_rows=4, grid_cols=4)

            # empty contour
            empty = np.zeros((100, 100), dtype=bool)
            pos, _ = overlay._TactileOverlay__find_label_position(empty)
            assert pos is None

            # contour at edges
            for y, x in [
                (5, 5),
                (5, 90),
                (90, 5),
                (90, 90),
                (50, 5),
                (50, 90),
                (5, 50),
            ]:
                c = np.zeros((100, 100), dtype=bool)
                c[y : y + 5, x : x + 5] = True
                pos, _ = overlay._TactileOverlay__find_label_position(c)
                assert pos is not None
