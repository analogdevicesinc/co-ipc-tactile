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

import numpy as np
from scipy import ndimage


class TactileFilter:
    """Apply a normalized Gaussian smoothing to a 2D force grid.

    Parameters
    ----------
    sigma : float
        Standard deviation of the Gaussian kernel in taxels (default is ``1.0``,
        matching the Newton sensor ``tangent_sigma`` default).
    """

    def __init__(self, sigma: float = 1.0):
        self.sigma = sigma
        self._enabled = False

    @property
    def enabled(self) -> bool:
        """Whether Gaussian filtering is currently applied."""

        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        self._enabled = bool(value)

    def clip_outliers(self, magnitudes: np.ndarray, k: float = 3.0) -> np.ndarray:
        """Cap transient force spikes using a median/MAD robust upper bound.

        Returns ``magnitudes`` unchanged when filtering is disabled.
        """

        if not self._enabled or magnitudes.size < 4:
            return magnitudes
        median = np.median(magnitudes)
        mad = np.median(np.abs(magnitudes - median))
        if mad <= 0.0:
            return magnitudes
        upper = median + k * 1.4826 * mad
        return np.minimum(magnitudes, upper)

    def apply(self, grid: np.ndarray) -> np.ndarray:
        """Return the Gaussian-smoothed grid, preserving total force.

        Parameters
        ----------
        grid : np.ndarray
            2D array of aggregated contact force magnitudes.
        """

        if not self._enabled or self.sigma <= 0.0:
            return grid

        total = grid.sum()
        smoothed = ndimage.gaussian_filter(
            grid.astype(np.float64), sigma=self.sigma, mode="constant"
        )
        smoothed_total = smoothed.sum()
        if smoothed_total > 1e-12:
            smoothed *= total / smoothed_total
        return smoothed
