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

import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from omni import ui  # type: ignore


# named color presets for the legend dropdowns: (label, (r, g, b))
COLOR_PRESETS = [
    ("White", (255, 255, 255)),
    ("Black", (0, 0, 0)),
    ("Red", (255, 0, 0)),
    ("Green", (0, 255, 0)),
    ("Blue", (0, 128, 255)),
    ("Yellow", (255, 255, 0)),
    ("Cyan", (0, 255, 255)),
    ("Magenta", (255, 0, 255)),
    ("Orange", (255, 165, 0)),
    ("Lime", (170, 255, 0)),
    ("Pink", (255, 105, 180)),
    ("Purple", (160, 32, 240)),
    ("Teal", (0, 200, 180)),
    ("Gray", (150, 150, 150)),
]


class TactileOverlay:  # pylint: disable=too-many-instance-attributes
    # pylint "too many" warning temporarily disabled. Visualization structure depends
    # in part on omni's API
    """Handles contour and vector overlays for tactile visualization.

    Parameters
    ----------
    grid_rows : int
        Number of rows in the grid.
    grid_cols : int
        Number of columns in the grid.
    show_contour : bool
        Initial state of contour checkbox (default is ``True``).
    show_vectors : bool
        Initial state of vectors checkbox (default is ``False``).
    contour_clearance : int
        Pixel clearance around contour (default is ``3``).
    contour_gap_tolerance : int
        Gap tolerance for clustering (default is ``2``).
    contour_min_cluster_size : int
        Minimum cluster size (default is ``3``).
    position_axes : tuple
        Indices into position array for ``(col_axis, row_axis)`` (default is ``(0, 2)``).
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        grid_rows: int,
        grid_cols: int,
        show_contour: bool = True,
        show_vectors: bool = False,
        contour_clearance: int = 3,
        contour_gap_tolerance: int = 2,
        contour_min_cluster_size: int = 3,
        position_axes: tuple = (0, 2),
    ):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.position_axes = position_axes
        self._outline_provider = None
        self._outline_image = None
        self._vector_provider = None
        self._vector_image = None
        self._arrow_sample_provider = None
        self._arrow_sample_image = None
        self._vectors_enabled = show_vectors
        self._contour_enabled = show_contour
        self._grid_size_px = None
        self._show_contour = None
        self._show_vectors = None
        self._external_contour_callback = None
        self._external_vector_callback = None
        self._last_contour_hash = None
        self._flash_until = 0
        self._contour_clearance = contour_clearance
        self._contour_gap_tolerance = contour_gap_tolerance
        self._contour_min_cluster_size = contour_min_cluster_size
        self._last_contour_img = None
        self._last_vector_img = None
        self._neutral_base = None
        self._neutral_base_key = None
        self._contour_color = (255, 255, 255)
        self._vector_color = (255, 255, 255)
        self._white_outline_color = 0xFFFFFFFF
        self._line_sample = None
        self._line_combo = None
        self._arrow_combo = None
        self._settings_stack = None

    def build_overlays(self):
        """Build overlay image providers within a ``ZStack``."""

        # contour outline overlay
        self._outline_provider = ui.ByteImageProvider()
        self._outline_image = ui.ImageWithProvider(self._outline_provider)
        self._outline_image.fill_policy = ui.IwpFillPolicy.IWP_STRETCH

        # vector field overlay
        self._vector_provider = ui.ByteImageProvider()
        self._vector_image = ui.ImageWithProvider(self._vector_provider)
        self._vector_image.fill_policy = ui.IwpFillPolicy.IWP_STRETCH

        # init dimensions
        self._grid_size_px = (self.grid_cols * 10, self.grid_rows * 10, 10)
        self.clear_outline()
        self.clear_vectors()

    def build_legend_controls(self, white_outline_color: int):
        """Build the collapsible settings panel (toggles + color dropdowns).

        Parameters
        ----------
        white_outline_color : int
            RGBA color for the contour outline (default is opaque white).
        """

        self._white_outline_color = white_outline_color
        self.__build_settings()

    def __build_settings(self):
        """Build the compact gear-labeled settings panel with toggles and colors."""

        ui.Spacer(height=4)
        settings = ui.CollapsableFrame(
            "settings",
            collapsed=True,
            height=0,
            width=20,
            build_header_fn=self.__build_settings_header,
        )
        with settings:
            self._settings_stack = ui.VStack(spacing=2)
            with self._settings_stack:
                self.__build_toggle_rows()
                self._line_combo = self.__color_combo("Line color")
                self._arrow_combo = self.__color_combo("Arrow color")

    def __build_toggle_rows(self):
        """Build compact contour/vector toggle rows: checkbox + label + sample."""

        with ui.HStack(height=16, spacing=3):
            self._show_contour = ui.CheckBox(height=14, width=14)
            self._show_contour.model.set_value(self._contour_enabled)
            self._show_contour.model.add_value_changed_fn(
                lambda m: self.__on_contour_toggle()
            )
            ui.Label("Contour", width=48, style={"font_size": 9})
            self._line_sample = ui.Rectangle(width=16, height=2)
            self._line_sample.set_style({"background_color": self._white_outline_color})

        with ui.HStack(height=16, spacing=3):
            self._show_vectors = ui.CheckBox(height=14, width=14)
            self._show_vectors.model.set_value(self._vectors_enabled)
            self._show_vectors.model.add_value_changed_fn(
                lambda m: self.__on_vector_toggle()
            )
            ui.Label("Vectors", width=48, style={"font_size": 9})
            self._arrow_sample_provider = ui.ByteImageProvider()
            self._arrow_sample_image = ui.ImageWithProvider(
                self._arrow_sample_provider, width=16, height=10
            )
            self.__draw_arrow_sample()

    def __build_settings_header(self, _collapsed, _title):
        """Header for the settings frame: a drawn gear icon (font glyphs render poorly).

        ``omni.ui`` invokes ``build_header_fn`` as ``fn(collapsed: bool, title: str)``.
        """

        with ui.HStack(height=16, spacing=3):
            provider = ui.ByteImageProvider()
            ui.ImageWithProvider(provider, width=14, height=14)
            provider.set_bytes_data(self.__gear_bytes(14).flatten().tolist(), [14, 14])

    @staticmethod
    def __gear_bytes(n: int) -> np.ndarray:
        """Draw a small gear icon as an RGBA array."""

        yy, xx = np.mgrid[0:n, 0:n]
        cx = cy = (n - 1) / 2.0
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ang = np.arctan2(yy - cy, xx - cx)
        outer = n * 0.45 * (0.82 + 0.18 * (np.cos(ang * 8) > 0))
        gear = (dist <= outer) & (dist >= n * 0.16)
        img = np.zeros((n, n, 4), dtype=np.uint8)
        img[gear] = (210, 210, 210, 255)
        return img

    def __color_combo(self, label: str):
        """Build a labeled color-preset ``ComboBox`` wired to the change handler."""

        ui.Label(label, height=10, style={"font_size": 9})
        combo = ui.ComboBox(
            0,
            *[name for name, _ in COLOR_PRESETS],
            height=14,
            style={"font_size": 9},
        )
        combo.model.add_item_changed_fn(lambda m, i: self.__on_colors_changed())
        return combo

    @property
    def settings_stack(self):
        """The settings ``VStack`` (for adding extra rows)."""

        return self._settings_stack

    def __on_colors_changed(self):
        """Apply the selected colors to the contour, arrows, and legend samples."""

        self._contour_color = COLOR_PRESETS[
            self._line_combo.model.get_item_value_model().as_int
        ][1]
        self._vector_color = COLOR_PRESETS[
            self._arrow_combo.model.get_item_value_model().as_int
        ][1]
        self._neutral_base_key = None  # force rebuild of cached neutral arrow field

        if self._line_sample is not None:
            r, g, b = self._contour_color
            self._line_sample.set_style(
                {"background_color": 0xFF000000 | (b << 16) | (g << 8) | r}
            )
        self.__draw_arrow_sample()

        if self._contour_enabled and self._external_contour_callback:
            self._external_contour_callback()
        if self._vectors_enabled and self._external_vector_callback:
            self._external_vector_callback()

    def set_toggle_callbacks(
        self, on_contour_toggle: callable, on_vector_toggle: callable
    ):
        """Set external callbacks for toggle events.

        Parameters
        ----------
        on_contour_toggle : callable
            Callback function to call when contour toggle is changed.
        on_vector_toggle : callable
            Callback function to call when vector toggle is changed.
        """

        self._external_contour_callback = on_contour_toggle
        self._external_vector_callback = on_vector_toggle

    def __on_contour_toggle(self):
        self._contour_enabled = self._show_contour.model.get_value_as_bool()
        if hasattr(self, "_external_contour_callback"):
            self._external_contour_callback()

    def __on_vector_toggle(self):
        self._vectors_enabled = self._show_vectors.model.get_value_as_bool()
        if hasattr(self, "_external_vector_callback"):
            self._external_vector_callback()

    @property
    def contour_enabled(self) -> bool:
        """Get whether contour overlay is enabled."""

        return self._contour_enabled

    @property
    def vectors_enabled(self) -> bool:
        """Get whether vector field overlay is enabled."""

        return self._vectors_enabled

    def clear_outline(self):
        """Clear the outline overlay to transparent."""

        self._last_contour_img = None
        if self._outline_provider and self._grid_size_px:
            w, h, _ = self._grid_size_px
            self._outline_provider.set_bytes_data([0] * (w * h * 4), [w, h])

    def clear_vectors(self):
        """Clear the vector field overlay to transparent."""

        self._last_vector_img = None
        if self._vector_provider and self._grid_size_px:
            w, h, _ = self._grid_size_px
            self._vector_provider.set_bytes_data([0] * (w * h * 4), [w, h])

    def get_composite_overlay(self) -> "np.ndarray | None":
        """Return combined contour + vector overlay as an RGBA numpy array.

        Returns
        -------
        np.ndarray or None
            RGBA image array (H x W x 4) combining all active overlays,
            or ``None`` if no overlay data is available.
        """

        layers = [
            img
            for img in (self._last_contour_img, self._last_vector_img)
            if img is not None
        ]
        if not layers:
            return None
        if len(layers) == 1:
            return layers[0].copy()
        # alpha-composite contour then vectors
        base = Image.fromarray(layers[0])
        for layer in layers[1:]:
            base = Image.alpha_composite(base, Image.fromarray(layer))
        return np.array(base)

    def __draw_arrow_sample(self):
        """Draw a sample arrow for the legend."""

        w, h = 20, 10
        img = np.zeros((h, w, 4), dtype=np.uint8)
        color = (*self._vector_color, 255)
        for x in range(2, 12):
            img[h // 2, x] = color
        self.__draw_arrow(img, 12, h // 2, 1, 0, length=8, color=color)
        self._arrow_sample_provider.set_bytes_data(img.flatten().tolist(), [w, h])

    def __draw_arrow(
        self,
        img: np.ndarray,
        cx: int,
        cy: int,
        dx: float,
        dz: float,
        length: int = 6,
        color: tuple = (0, 255, 0, 255),
    ):
        # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        # pylint: disable=too-many-nested-blocks,too-many-boolean-expressions
        """Draw an arrow at ``(cx, cy)`` pointing in direction ``(dx, dz)``.

        Parameters
        ----------
        img : np.ndarray
            The image array to draw on (shape HxWx4).
        cx : int
            X coordinate of the arrow center.
        cy : int
            Y coordinate of the arrow center.
        dx : float
            X component of the arrow direction vector.
        dz : float
            Z component of the arrow direction vector.
        length : int
            Length of the arrow in pixels (default is ``6``).
        color : tuple
            RGBA color of the arrow (default is opaque green).
        """

        h, w = img.shape[:2]
        mag = np.sqrt(dx * dx + dz * dz)
        if mag < 1e-6:
            return
        dx, dz = dx / mag, dz / mag

        # triangle vertices: tip and two base corners
        tip = np.array([cx + dx * length, cy + dz * length])
        perp = np.array([-dz, dx])
        base = np.array([cx, cy])
        left = base + perp * length * 0.25
        right = base - perp * length * 0.25

        # bounding box
        xs = [tip[0], left[0], right[0]]
        ys = [tip[1], left[1], right[1]]
        min_x, max_x = max(0, int(min(xs))), min(w, int(max(xs)) + 1)
        min_y, max_y = max(0, int(min(ys))), min(h, int(max(ys)) + 1)
        if min_x >= max_x or min_y >= max_y:
            return

        # vectorized point-in-triangle test over the bounding box
        gx, gy = np.meshgrid(np.arange(min_x, max_x), np.arange(min_y, max_y))

        def cross2d(ax, ay, bx, by):
            return ax * by - ay * bx

        s1 = cross2d(left[0] - tip[0], left[1] - tip[1], gx - tip[0], gy - tip[1])
        s2 = cross2d(right[0] - left[0], right[1] - left[1], gx - left[0], gy - left[1])
        s3 = cross2d(tip[0] - right[0], tip[1] - right[1], gx - right[0], gy - right[1])
        inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | (
            (s1 <= 0) & (s2 <= 0) & (s3 <= 0)
        )
        img[gy[inside], gx[inside]] = color

    def update_vectors(
        self,
        positions: np.ndarray,
        forces: np.ndarray,
        obj_center: tuple,
        mesh_width: float,
        mesh_height: float,
    ):
        # pylint: disable=too-many-locals,too-many-branches,too-many-statements,too-many-nested-blocks
        """Draw vector field showing XZ force directions.

        Parameters
        ----------
        positions : np.ndarray
            Array of contact point positions (shape Nx3).
        forces : np.ndarray
            Array of contact forces corresponding to ``positions`` (shape Nx3).
        obj_center : tuple
            ``(x, z)`` center of the object for vector field alignment.
        mesh_width : float
            Width of the tactile mesh in the X direction (for scaling).
        mesh_height : float
            Height of the tactile mesh in the Z direction (for scaling).
        """

        if not self._vector_provider or not self._grid_size_px:
            return
        self.push_vectors(
            self.compute_vectors(positions, forces, obj_center, mesh_width, mesh_height)
        )

    def push_vectors(self, payload):
        """Upload a precomputed vector overlay payload. Must run on the main thread.

        Parameters
        ----------
        payload : dict or None
            Result of ``compute_vectors``; ``None`` clears the overlay.
        """

        if not self._vector_provider:
            return
        if payload is None:
            self.clear_vectors()
        else:
            self._vector_provider.set_bytes_data(payload["data"], payload["size"])

    def __unwrap_vector_cells(
        self,
        positions: np.ndarray,
        forces: np.ndarray,
        obj_center: tuple,
        mesh_height: float,
    ) -> tuple:
        # pylint: disable=too-many-locals
        """Unwrap-mode placement + force projection for the vector overlay.

        Mirrors ``force_parser``'s unwrap binning (column = perimeter angle about
        ``position_axes[0]``, row = longitudinal position). Each force is resolved
        into the local frame with the tangential component in slot 0 and the
        longitudinal in slot 2, so the shared ``fx, _, fz`` arrow-draw path renders
        it as (horizontal, vertical).

        Parameters
        ----------
        positions : np.ndarray
            Array of contact point positions (shape Nx3).
        forces : np.ndarray
            Array of contact forces corresponding to ``positions`` (shape Nx3).
        obj_center : tuple
            Center of the cross-section plane about which the angle is measured.
        mesh_height : float
            Height of the tactile mesh along the longitudinal axis (for scaling).

        Returns
        -------
        tuple
            ``(cols, rows, proj)`` grid column/row indices and the projected
            ``(tangential, _, longitudinal)`` forces to aggregate per cell.
        """

        long_axis = self.position_axes[0]
        cross_axes = [a for a in (0, 1, 2) if a != long_axis]
        dx = positions[:, cross_axes[0]] - obj_center[0]
        dy = positions[:, cross_axes[1]] - obj_center[1]
        phi = np.arctan2(dy, dx)

        theta = (phi + np.pi) / (2.0 * np.pi)
        cols = np.clip((theta * self.grid_cols).astype(int), 0, self.grid_cols - 1)
        long_pos = positions[:, long_axis]
        rows = np.clip(
            ((long_pos + mesh_height / 2) / mesh_height * self.grid_rows).astype(int),
            0,
            self.grid_rows - 1,
        )

        # tangential = force . (-sin phi, cos phi) in the cross-section plane
        tangential = forces[:, cross_axes[0]] * -np.sin(phi) + forces[
            :, cross_axes[1]
        ] * np.cos(phi)
        proj = np.zeros_like(forces)
        proj[:, 0] = tangential
        proj[:, 2] = forces[:, long_axis]
        return cols, rows, proj

    def compute_vectors(
        self,
        positions: np.ndarray,
        forces: np.ndarray,
        obj_center: tuple,
        mesh_width: float,
        mesh_height: float,
    ):
        # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        # pyliny: disable=too-many-nested-blocks
        """Build the vector-field image without touching omni.ui.

        Safe to call from a worker thread. Returns a payload dict for
        ``push_vectors`` (main thread), or ``None`` to clear the overlay.

        Parameters
        ----------
        positions : np.ndarray
            Array of contact point positions (shape Nx3).
        forces : np.ndarray
            Array of contact forces corresponding to ``positions`` (shape Nx3).
        obj_center : tuple
            ``(x, z)`` center of the object for vector field alignment.
        mesh_width : float
            Width of the tactile mesh in the X direction (for scaling).
        mesh_height : float
            Height of the tactile mesh in the Z direction (for scaling).
        """

        if not self._grid_size_px or not self._vectors_enabled:
            return None

        w, h, cell_size = self._grid_size_px
        arrow_len = max(6, cell_size - 2)

        # aggregate forces per grid cell
        force_grid = np.zeros((self.grid_rows, self.grid_cols, 3))
        has_force = np.zeros((self.grid_rows, self.grid_cols), dtype=bool)

        if positions is not None and len(positions) > 0:
            if len(self.position_axes) == 1:  # unwrap: perimeter angle + longitudinal
                cols, rows, cell_forces = self.__unwrap_vector_cells(
                    positions, forces, obj_center, mesh_height
                )
            else:
                col_axis, row_axis = self.position_axes
                local_col = positions[:, col_axis] - obj_center[0]
                local_row = positions[:, row_axis] - obj_center[1]
                cols = np.clip(
                    ((local_col + mesh_width / 2) / mesh_width * self.grid_cols).astype(
                        int
                    ),
                    0,
                    self.grid_cols - 1,
                )
                rows = np.clip(
                    (
                        (local_row + mesh_height / 2) / mesh_height * self.grid_rows
                    ).astype(int),
                    0,
                    self.grid_rows - 1,
                )
                # (col, _, row) components so the ``fx, _, fz`` arrow path draws
                # the force in the grid's axes, as the unwrap branch does
                cell_forces = np.zeros_like(forces)
                cell_forces[:, 0] = forces[:, col_axis]
                cell_forces[:, 2] = forces[:, row_axis]

            # force_parser flips the heatmap grid on both axes: flip the cells
            # and the directions the same way so the arrows match the heatmap
            rows, cols = self.grid_rows - 1 - rows, self.grid_cols - 1 - cols
            np.add.at(force_grid, (rows, cols), -cell_forces)
            has_force[rows, cols] = True

        # force vectors use the configured color, neutral is the same but dimmed
        force_color = (*self._vector_color, 255)
        neutral_color = (*self._vector_color, 120)

        # the neutral up-arrow field is static; build it once and reuse each frame
        base_key = (w, h, cell_size, arrow_len, self._vector_color)
        if self._neutral_base_key != base_key:
            base = np.zeros((h, w, 4), dtype=np.uint8)
            for r in range(self.grid_rows):
                for c in range(self.grid_cols):
                    cx = c * cell_size + cell_size // 2
                    cy = r * cell_size + cell_size // 2
                    self.__draw_arrow(base, cx, cy, 0, -1, arrow_len, neutral_color)
            self._neutral_base = base
            self._neutral_base_key = base_key

        img = self._neutral_base.copy()

        # only redraw the (usually few) cells that carry a force this frame
        half = int(arrow_len * 0.25) + 1
        force_rows, force_cols = np.nonzero(has_force)
        for r, c in zip(force_rows.tolist(), force_cols.tolist()):
            cx = c * cell_size + cell_size // 2
            cy = r * cell_size + cell_size // 2

            # clear the static neutral arrow underneath this cell
            img[
                max(0, cy - arrow_len - 1) : min(h, cy + 2),
                max(0, cx - half - 1) : min(w, cx + half + 1),
            ] = 0

            fx, _, fz = force_grid[r, c]
            if abs(fx) > 1e-6 or abs(fz) > 1e-6:
                self.__draw_arrow(img, cx, cy, fx, fz, arrow_len, force_color)
            else:
                for ox in [-1, 0, 1]:
                    for oy in [-1, 0, 1]:
                        if 0 <= cx + ox < w and 0 <= cy + oy < h:
                            img[cy + oy, cx + ox] = force_color

        self._last_vector_img = img
        return {"data": img.reshape(-1).tolist(), "size": [w, h]}

    def __cluster_to_contour(
        self, cluster_mask: np.ndarray, dims: tuple, clearance: int, struct: np.ndarray
    ) -> np.ndarray:
        # pylint: disable=too-many-locals
        """Convert a cluster mask to a contour mask.

        Parameters
        ----------
        cluster_mask : np.ndarray
            Boolean mask of the cluster (shape ``grid_rows`` x ``grid_cols``).
        dims : tuple
            ``(width, height, cell_size)`` dimensions for scaling the cluster mask to image size.
        clearance : int
            Pixel clearance around the contour (for dilation/erosion).
        struct : np.ndarray
            Structuring element for dilation/erosion (e.g. 3x3 ones).

        Returns
        -------
        np.ndarray
            Boolean mask of the contour (shape ``grid_rows*cell_size`` x ``grid_cols*cell_size``).
        """

        w, h, cell_size = dims
        scaled = np.repeat(
            np.repeat(cluster_mask, cell_size, axis=0), cell_size, axis=1
        )[:h, :w]
        if clearance > 0:
            scaled = ndimage.binary_dilation(scaled, struct, iterations=clearance)
        eroded = ndimage.binary_erosion(scaled, struct, border_value=True)
        return scaled ^ eroded

    def __find_label_position(
        self, contour_mask: np.ndarray
    ) -> (
        tuple
    ):  # pylint: disable=too-many-boolean-expressions,too-many-return-statements,too-many-locals
        """Find position and rotation for label based on edge proximity.

        Parameters
        ----------
        contour_mask : np.ndarray
            Boolean mask of the contour (shape ``grid_rows*cell_size`` x ``grid_cols*cell_size``).

        Returns
        -------
        tuple
            ``(position, rotation)`` where position is ``(x, y)`` in pixels for label placement,
            and rotation is the angle in degrees to rotate the text for better fit.
        """

        ys, xs = np.where(contour_mask)
        if len(xs) == 0:
            return None, 0

        h, w = contour_mask.shape
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
        margin = 20

        at_top = y_min < margin
        at_bottom = y_max > h - margin
        at_left = x_min < margin
        at_right = x_max > w - margin

        if at_top and at_left:
            return (x_max, y_max), 0  # bottom right
        if at_top and at_right:
            return (x_min, y_max), 0  # bottom left
        if at_bottom and at_left:
            return (x_max, y_min), 0  # top right
        if at_bottom and at_right:
            return (x_min, y_min), 0  # top left
        if at_left:
            return (x_max, cy), 90  # right middle, rotated
        if at_right:
            return (x_min, cy), -90  # left middle, rotated
        if at_top:
            return (cx, y_max), 0  # bottom
        # default: topn
        return (cx, y_min), 0

    def update_contour(
        self,
        grid: np.ndarray,
        clearance: int = None,
        gap_tolerance: int = None,
        min_cluster_size: int = None,
    ):
        """Compute and upload the contour overlay (convenience wrapper).

        Parameters
        ----------
        grid : np.ndarray
            2D array of force magnitudes per cell (shape ``grid_rows`` x ``grid_cols``).
        clearance : int
            Pixel clearance around contour (for dilation/erosion). If ``None``, uses default.
        gap_tolerance : int
            Gap tolerance for clustering (for dilation/erosion). If ``None``, uses default.
        min_cluster_size : int
            Minimum cluster size to draw (in number of cells). If ``None``, uses default.
        """

        if not self._outline_provider or not self._grid_size_px:
            return
        self.push_contour(
            self.compute_contour(grid, clearance, gap_tolerance, min_cluster_size)
        )

    def push_contour(self, payload):
        """Upload a precomputed contour payload. Must run on the main thread.

        Parameters
        ----------
        payload : dict or None
            Result of ``compute_contour``; ``None`` clears the overlay.
        """

        if not self._outline_provider:
            return
        if payload is None:
            self.clear_outline()
        else:
            self._outline_provider.set_bytes_data(payload["data"], payload["size"])

    def compute_contour(
        self,
        grid: np.ndarray,
        clearance: int = None,
        gap_tolerance: int = None,
        min_cluster_size: int = None,
    ):  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        # pylint: disable=too-many-nested-blocks,too-many-return-statements
        """Build the contour image without touching omni.ui.

        Safe to call from a worker thread. Returns a payload dict for
        ``push_contour`` (main thread), or ``None`` to clear the overlay.

        Parameters
        ----------
        grid : np.ndarray
            2D array of force magnitudes per cell (shape ``grid_rows`` x ``grid_cols``).
        clearance : int
            Pixel clearance around contour (for dilation/erosion). If ``None``, uses default.
        gap_tolerance : int
            Gap tolerance for clustering (for dilation/erosion). If ``None``, uses default.
        min_cluster_size : int
            Minimum cluster size to draw (in number of cells). If ``None``, uses default.
        """

        if clearance is None:
            clearance = self._contour_clearance
        if gap_tolerance is None:
            gap_tolerance = self._contour_gap_tolerance
        if min_cluster_size is None:
            min_cluster_size = self._contour_min_cluster_size

        if not self._grid_size_px or not self._contour_enabled:
            return None

        dims = self._grid_size_px
        w, h = dims[0], dims[1]

        if not (grid > 0).any():
            return None

        struct = np.ones((3, 3), dtype=bool)
        mask = grid > 0
        dilated = ndimage.binary_dilation(mask, struct, iterations=gap_tolerance)
        closed = ndimage.binary_erosion(
            dilated, struct, iterations=gap_tolerance, border_value=True
        )
        labeled, num_clusters = ndimage.label(closed, structure=struct)

        # detect shape change for flash effect
        contour_hash = hash(labeled.tobytes())
        if contour_hash != self._last_contour_hash:
            self._last_contour_hash = contour_hash
            self._flash_until = time.time() + 1.5

        flashing = time.time() < self._flash_until
        r, g, b = self._contour_color
        contour_color = (255, 255, 0, 255) if flashing else (r, g, b, 255)

        img = np.zeros((h, w, 4), dtype=np.uint8)
        labels_to_draw = []

        for cluster_id in range(1, num_clusters + 1):
            cluster_mask = labeled == cluster_id
            if cluster_mask.sum() >= min_cluster_size:
                contour = self.__cluster_to_contour(
                    cluster_mask, dims, clearance, struct
                )
                # fill cluster area with semi-transparent white
                self.__cluster_to_contour(cluster_mask, dims, clearance, struct)
                # get filled area (dilated cluster, not just contour)
                cell_size = dims[2]
                scaled = np.repeat(
                    np.repeat(cluster_mask, cell_size, axis=0), cell_size, axis=1
                )[:h, :w]
                if clearance > 0:
                    scaled = ndimage.binary_dilation(
                        scaled, struct, iterations=clearance
                    )
                img[scaled] = (r, g, b, 27)
                img[contour] = contour_color

                total_force = grid[cluster_mask].sum()
                label_text = f"{total_force:.2f} N"

                pos, rotation = self.__find_label_position(contour)
                if pos:
                    labels_to_draw.append((pos, label_text, rotation, contour_color))

        # draw labels with gaps using PIL
        if labels_to_draw:
            pil_img = Image.fromarray(img)
            draw = ImageDraw.Draw(pil_img)

            try:
                font = ImageFont.truetype("arial.ttf", 12)
            except (OSError, IOError):
                font = ImageFont.load_default()

            for (lx, ly), text, rotation, text_color in labels_to_draw:
                bbox = draw.textbbox((0, 0), text, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                gap_margin = 3

                if rotation == 0:
                    # center text in gap
                    tx = lx - tw // 2
                    ty = ly - th // 2
                    gw, gh = tw, th
                else:  # rotated 90 or -90
                    gw, gh = th, tw
                    ty = ly - tw // 2
                    if rotation == 90:
                        tx = lx + gap_margin
                    else:
                        tx = lx - th - gap_margin

                for gx in range(max(0, tx - gap_margin), min(w, tx + gw + gap_margin)):
                    for gy in range(
                        max(0, ty - gap_margin), min(h, ty + gh + gap_margin)
                    ):
                        img[gy, gx] = (0, 0, 0, 0)

                pil_img = Image.fromarray(img)
                draw = ImageDraw.Draw(pil_img)
                if rotation == 0:
                    # draw outline for visibility
                    for ox, oy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        draw.text(
                            (tx + ox, ty + oy), text, fill=(0, 0, 0, 255), font=font
                        )
                    draw.text((tx, ty), text, fill=text_color, font=font)
                else:
                    txt_img = Image.new("RGBA", (tw + 2, th + 2), (0, 0, 0, 0))
                    txt_draw = ImageDraw.Draw(txt_img)
                    # draw outline for visibility
                    for ox, oy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        txt_draw.text(
                            (1 + ox, 1 + oy), text, fill=(0, 0, 0, 255), font=font
                        )
                    txt_draw.text((1, 1), text, fill=text_color, font=font)
                    txt_img = txt_img.rotate(rotation, expand=True)
                    pil_img.paste(txt_img, (tx, ty), txt_img)
                img = np.array(pil_img)

        self._last_contour_img = img
        return {"data": img.reshape(-1).tolist(), "size": [w, h]}
