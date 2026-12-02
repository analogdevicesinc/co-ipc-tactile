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
from enum import Enum


class MeshAlgorithm(Enum):
    """Mesh algorithms enum.

    WILDMESHING
        Uses the ``wildmeshing`` algorithm for tetrahedralization.
    """

    WILDMESHING = 1


@dataclass
class AlgorithmResolution:
    """Generic mesh quality settings struct for geoemetry tetrahedralization.

    Parameters
    ----------
    resolution : float, optional
        General resolution parameter for the mesh algorithm.
    """

    resolution: float


@dataclass
class WildmeshingResolution(AlgorithmResolution):
    """Wildmeshing quality settings struct for geometry tetrahedralization.

    Parameters
    ----------
    edge_length : float, optional
        Target edge length for the ``wildmeshing`` algorithm (default is ``0.1``).
    stop_quality : int, optional
        Quality threshold to stop the algorithm (default is ``10``).
    max_its : int, optional
        Maximum number of iterations for the algorithm (default is ``80``).
    correct_surface_orientation : bool, optional
        Whether to correct surface orientation (default is ``True``).
    manifold_surface : bool, optional
        Whether to enforce manifold surface (default is ``True``).
    use_input_for_wm : bool, optional
        Whether to use input mesh for ``wildmeshing`` (default is ``True``).
    """

    stop_quality: int
    max_its: int
    correct_surface_orientation: bool
    manifold_surface: bool
    use_input_for_wm: bool

    def __init__(
        self,
        edge_length=0.1,
        stop_quality=10,
        max_its=80,
        correct_surface_orientation=True,
        manifold_surface=True,
        use_input_for_wm=True,
    ):
        super().__init__(edge_length)
        self.stop_quality = stop_quality
        self.max_its = max_its
        self.correct_surface_orientation = correct_surface_orientation
        self.manifold_surface = manifold_surface
        self.use_input_for_wm = use_input_for_wm


@dataclass
class CableResolution(AlgorithmResolution):
    """Quality settings struct for cylinder tetrahedralization.

    Parameters
    ----------
    radial_subdivisions : int
        Number of subdivisions around the circumference.
    height_subdivisions : int
        Number of subdivisions along the length.
    """

    radial_subdivisions: int
    height_subdivisions: int

    def __init__(
        self,
        radial_subdivisions: int = 30,
        height_subdivisions: int = 100,
    ):
        """Initialize ``CableResolution`` with given subdivisions."""

        super().__init__(resolution=1.0 / radial_subdivisions)
        self.radial_subdivisions = radial_subdivisions
        self.height_subdivisions = height_subdivisions
