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

Unit tests for ``TactileFilter``.
"""

# pylint: disable=protected-access
# disabled protected-access for testing internal state
import numpy as np
from adi_sensors.tactile.tactilefilter import TactileFilter  # type: ignore


class TestTactileFilterEnabled:
    """Test the ``enabled`` property and setter."""

    def test_default_disabled(self):
        """Filter starts disabled."""

        assert TactileFilter().enabled is False

    def test_setter_coerces_to_bool(self):
        """The setter coerces truthy/falsy values to ``bool``."""
        flt = TactileFilter()
        flt.enabled = 1
        assert flt.enabled is True
        flt.enabled = 0
        assert flt.enabled is False


class TestTactileFilterClipOutliers:
    """Test ``clip_outliers``."""

    def test_disabled_returns_unchanged(self):
        """Disabled filter returns the array unchanged."""

        flt = TactileFilter()
        mags = np.array([1.0, 2.0, 3.0, 100.0])
        assert flt.clip_outliers(mags) is mags

    def test_small_input_returns_unchanged(self):
        """Fewer than 4 samples returns unchanged even when enabled"""

        flt = TactileFilter()
        flt.enabled = True
        mags = np.array([1.0, 100.0, 2.0])
        assert flt.clip_outliers(mags) is mags

    def test_zero_mad_returns_unchanged(self):
        """A zero MAD (constant input) returns unchanged."""
        flt = TactileFilter()
        flt.enabled = True
        mags = np.ones(8)
        assert flt.clip_outliers(mags) is mags

    def test_caps_spike(self):
        """A transient spike is capped to the robust upper bound."""
        flt = TactileFilter()
        flt.enabled = True
        mags = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
        out = flt.clip_outliers(mags)
        assert out.max() < 100.0
        assert out[:5].tolist() == mags[:5].tolist()


class TestTactileFilterApply:
    """Test ``apply``."""

    def test_disabled_returns_unchanged(self):
        """Disabled filter returns the grid unchanged."""
        flt = TactileFilter()
        grid = np.eye(4)
        assert flt.apply(grid) is grid

    def test_nonpositive_sigma_returns_unchanged(self):
        """Non-positive sigma returns the grid unchanged."""

        flt = TactileFilter(sigma=0.0)
        flt.enabled = True
        grid = np.eye(4)
        assert flt.apply(grid) is grid

    def test_preserves_total_force(self):
        """Smoothing preserves the total force in the grid."""
        flt = TactileFilter(sigma=1.0)
        flt.enabled = True
        grid = np.zeros((5, 5))
        grid[2, 2] = 10.0
        out = flt.apply(grid)
        assert out.shape == grid.shape
        assert np.isclose(out.sum(), grid.sum())

    def test_zero_grid_stays_zero(self):
        """A zero grid stays zero (no divide-by-zero renormalization)."""

        flt = TactileFilter(sigma=1.0)
        flt.enabled = True
        grid = np.zeros((5, 5))
        out = flt.apply(grid)
        assert np.allclose(out, 0.0)
