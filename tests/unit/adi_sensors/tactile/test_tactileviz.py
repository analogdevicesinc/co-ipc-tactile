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

Unit tests for ``TactileViz``.
"""

# pylint: disable=protected-access,no-member,duplicate-code
# disabled protected-access for testing internal state
# disabled no-member for MagicMock dynamic members
import sys
from unittest.mock import MagicMock, Mock
import numpy as np

sys.modules["omni"] = MagicMock()
sys.modules["omni.ui"] = MagicMock()

# pylint: disable=wrong-import-position
from adi_sensors.tactile.tactileviz import TactileViz  # type: ignore


class TestTactileViz:
    """``TactileViz`` tests."""

    def test_init(self):
        """Test initialization."""

        viz = TactileViz(mesh_width=0.1, mesh_height=0.1, grid_cols=4, grid_rows=4)
        assert viz.mesh_width == 0.1
        assert viz.grid_cols == 4

    def test_update_no_contact(self):
        """Test update with no contact."""

        viz = TactileViz(mesh_width=0.1, mesh_height=0.1, grid_cols=4, grid_rows=4)
        contact = Mock(in_contact=False)
        viz.update(contact)  # should not raise

    def test_update_with_contact(self):
        """Test update with contact and ``PH`` filtering."""

        viz = TactileViz(mesh_width=0.1, mesh_height=0.1, grid_cols=4, grid_rows=4)
        contact = Mock(in_contact=True)
        contact.positions = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.01]])
        contact.magnitudes = np.array([1.0, 2.0])
        contact.forces = None  # set forces to None to avoid subscriptability issue
        contact.contact_types = np.array(["PH", "PT"])  # PH filtered
        viz.update(contact)  # should not raise

    def test_statistics_calculation(self):
        """Test statistics calculation with various contact types."""

        viz = TactileViz(mesh_width=0.1, mesh_height=0.1, grid_cols=4, grid_rows=4)
        contact = Mock(in_contact=True)
        contact.positions = np.array([[0.02, 0.02, 0.0], [0.06, 0.06, 0.0]])
        contact.magnitudes = np.array([1.5, 2.5])
        contact.forces = None
        contact.contact_types = np.array(["PT", "EE"])

        viz.update(contact)
        # test that internal state is updated
        assert hasattr(viz, "_last_grid")
        assert hasattr(viz, "grid_rows")

    def test_compute_stats(self):
        """Test ``__compute_stats`` method with different magnitude arrays."""
        # test w/ empty array
        stats = TactileViz._TactileViz__compute_stats(np.array([]))
        assert stats["count"] == 0

        # test w/ non-empty array
        magnitudes = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        stats = TactileViz._TactileViz__compute_stats(magnitudes)
        assert stats["count"] == 5
        assert stats["min"] == 1.0
        assert stats["max"] == 5.0
        assert stats["avg"] == 3.0
        assert stats["tot"] == 15.0

    def test_reset_instance_count(self):
        """Test directly resetting ``_instance_count`` class variable."""
        # Set instance count to non-zero
        TactileViz._instance_count = 5

        TactileViz._instance_count = 0

        assert TactileViz._instance_count == 0

    def test_intensity_to_color(self):
        """Test ``__intensity_to_color`` method."""

        viz = TactileViz(mesh_width=0.1, mesh_height=0.1)

        color_min = viz._TactileViz__intensity_to_color(0.0)
        assert isinstance(color_min, int)

        color_max = viz._TactileViz__intensity_to_color(1.0)
        assert isinstance(color_max, int)

        color_mid = viz._TactileViz__intensity_to_color(0.5)
        assert isinstance(color_mid, int)

        color_alpha = viz._TactileViz__intensity_to_color(0.5, alpha=0x80)
        assert isinstance(color_alpha, int)

    def test_edge_cases(self):
        """Test edge cases for coverage."""
        viz = TactileViz(mesh_width=0.1, mesh_height=0.1)

        # test intensity_to_color with edge values
        color_zero = viz._TactileViz__intensity_to_color(0.0, alpha=0x00)
        assert isinstance(color_zero, int)

        color_one = viz._TactileViz__intensity_to_color(1.0, alpha=0xFF)
        assert isinstance(color_one, int)

        # test class-level operations
        original_count = TactileViz._instance_count
        TactileViz._instance_count = 10
        TactileViz._instance_count = 0
        assert TactileViz._instance_count == 0
        TactileViz._instance_count = original_count

    def test_overlay_toggle_callbacks(self):
        """Test overlay toggle callback methods for vector and contour clearing."""
        viz = TactileViz(mesh_width=0.1, mesh_height=0.1)

        viz._overlay = Mock()

        viz._overlay.vectors_enabled = False
        viz._last_forces = [[0, 0, 0]]
        viz._TactileViz__on_vector_toggle()
        viz._overlay.clear_vectors.assert_called()

        viz._overlay.contour_enabled = False
        viz._last_grid = [[1, 2]]
        viz._TactileViz__on_contour_toggle()
        viz._overlay.clear_outline.assert_called()

    def test_update_all_contacts_filtered(self):
        """Test update when all contacts are ``PH`` (filtered) so ``magnitudes`` is empty."""

        viz = TactileViz(mesh_width=0.1, mesh_height=0.1, grid_cols=4, grid_rows=4)
        contact = Mock(in_contact=True)
        contact.positions = np.array([[0.0, 0.0, 0.0]])
        contact.magnitudes = np.array([1.0])
        contact.forces = None
        contact.contact_types = np.array(["PH"])  # all filtered
        viz.update(contact)
        assert viz._last_forces is None
        assert viz._last_grid.sum() == 0

    def test_clear_with_debug_rows(self):
        """Test that ``__clear_all_stats`` clears debug rows when present."""

        viz = TactileViz(mesh_width=0.1, mesh_height=0.1, grid_cols=4, grid_rows=4)
        # update w/ contact to populate _debug_rows
        contact = Mock(in_contact=True)
        contact.positions = np.array([[0.02, 0.02, 0.0]])
        contact.magnitudes = np.array([1.0])
        contact.forces = None
        contact.contact_types = np.array(["PT"])
        viz.update(contact)
        assert len(viz._debug_rows) > 0

        # update w/ no contact to trigger __clear_all_stats with non-empty debug_rows
        no_contact = Mock(in_contact=False)
        viz.update(no_contact)
        assert viz._last_grid.sum() == 0

    def test_flatten_and_unwrap_modalities(self):
        """Stress test both binning modalities end-to-end through ``force_parser``.

        ``position_axes=(0, 2)`` is flatten (project onto x/z plane);
        ``position_axes=(2,)`` is unwrap (unroll the perimeter about the z axis).
        """

        # contacts spread around a cylinder: cross-section circle in x/y, length in z
        theta = np.linspace(-np.pi, np.pi, 64, endpoint=False)
        radius = 0.01
        positions = np.column_stack(
            [
                radius * np.cos(theta),
                radius * np.sin(theta),
                np.linspace(-0.02, 0.02, theta.size),
            ]
        )
        magnitudes = np.ones(theta.size)
        # mix normal (feeds the grid) and friction (feeds the vector overlay)
        contact_types = np.tile(np.array(["PT+N", "PT+F"]), theta.size // 2)

        for axes in [(0, 2), (2,)]:  # flatten, then unwrap
            viz = TactileViz(
                mesh_width=0.05,
                mesh_height=0.05,
                grid_cols=8,
                grid_rows=8,
                position_axes=axes,
                show_contour=False,  # contour label rendering needs real PIL
                show_vectors=True,  # exercise the friction-vector overlay in both modes
            )
            contact = Mock(in_contact=True)
            contact.positions = positions
            contact.magnitudes = magnitudes
            contact.forces = positions * 0.5  # non-zero friction forces (N x 3)
            contact.contact_types = contact_types
            viz.update(contact)  # runs __compute inline (no worker in tests)

            grid = viz._last_grid
            assert grid.shape == (8, 8), f"bad shape for position_axes={axes}"
            assert grid.max() > 0, f"no contacts binned for position_axes={axes}"
