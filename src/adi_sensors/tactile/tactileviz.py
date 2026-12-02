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

import threading
from pathlib import Path

import numpy as np
from PIL import Image  # type: ignore
from omni import ui  # type: ignore

try:
    import omni.kit.app as _omni_kit_app  # type: ignore
except ImportError:  # pragma: no cover
    _omni_kit_app = None  # pylint: disable=invalid-name

from .tactileoverlay import TactileOverlay
from .tactilefilter import TactileFilter
from .surrogate_physics.ipc.ipctactile import IPCTactile, force_parser


DARK_COLOR = 0xFF333333
TRANSPARENT_DARK = 0x33222222
WHITE_OUTLINE = 0xFFFFFFFF
EMPTY_STATS = {"count": 0, "min": 0.0, "max": 0.0, "avg": 0.0, "tot": 0.0}
# shown in the grid while there is no tactile output (source checkout only)
LOGO_BG = Path(__file__).parents[3] / "docs/src/static/logo/coipctactile_logo_bg.png"

# colormap presets
COLORMAP_PRESETS = [
    (
        "Jet",
        [
            (0, 0, 128),
            (0, 0, 255),
            (0, 255, 255),
            (255, 255, 0),
            (255, 0, 0),
            (128, 0, 0),
        ],
    ),
    (
        "Turbo",
        [(48, 18, 59), (33, 144, 141), (143, 215, 68), (253, 190, 60), (222, 50, 32)],
    ),
    (
        "Viridis",
        [(68, 1, 84), (59, 82, 139), (33, 144, 141), (93, 201, 99), (253, 231, 37)],
    ),
    (
        "Plasma",
        [(13, 8, 135), (126, 3, 168), (204, 71, 120), (248, 149, 64), (240, 249, 33)],
    ),
    (
        "Rainbow",
        [
            (148, 0, 211),
            (0, 0, 255),
            (0, 255, 0),
            (255, 255, 0),
            (255, 127, 0),
            (255, 0, 0),
        ],
    ),
    ("Blue-Red", [(0, 0, 255), (255, 0, 0)]),
    ("Cool-Warm", [(59, 76, 192), (221, 221, 221), (180, 4, 38)]),
    ("Hot", [(0, 0, 0), (255, 0, 0), (255, 255, 0), (255, 255, 255)]),
    ("Grayscale", [(40, 40, 40), (255, 255, 255)]),
]

# IPC contact type tooltips
CONTACT_TYPE_TOOLTIPS = {
    "PT+N": "Point-Triangle normal force (N)",
    "PT+F": "Point-Triangle friction force (N)",
    "EE+N": "Edge-Edge normal force (N)",
    "EE+F": "Edge-Edge friction force (N)",
    "PP+N": "Point-Point normal force (N)",
    "PP+F": "Point-Point friction force (N)",
    "PE+N": "Point-Edge normal force (N)",
    "PE+F": "Point-Edge friction force (N)",
}


class TactileViz:  # pylint: disable=too-many-instance-attributes
    """2D grid visualization of contact forces.

    Parameters
    ----------
    mesh_width : float
        Width of the tactile mesh in meters (maps to grid columns).
    mesh_height : float
        Height of the tactile mesh in meters (maps to grid rows).
    obj_center : tuple, optional
        2D center offset for the selected position axes.
        Only needed if visualizing world coordinates. When using ``local_coords=True``
        in ``extract_contact_forces()``, positions are already centered
        (default is ``(0.0, 0.0)``).
    grid_cols : int, optional
        Number of columns in the grid (default is ``32``).
    grid_rows : int, optional
        Number of rows in the grid (default is ``32``).
    title : str, optional
        Window title (default is ``"Tactile Sensor"``).
    position_axes : tuple, optional
        A 2-tuple ``(col_axis, row_axis)`` flattens one face onto the grid;
        ``(0, 2)`` maps X to columns and Z to rows, ``(0, 1)`` maps X/Y,
        ``(1, 2)`` maps Y/Z, etc. A 1-tuple ``(long_axis,)`` unwraps a
        multi-face sensor (e.g. a finger tip): the perimeter around
        ``long_axis`` becomes columns and ``long_axis`` becomes rows.
    show_contour : bool, optional
        Whether to show contour overlay initially (default is ``True``).
    show_vectors : bool, optional
        Whether to show vector overlay initially (default is ``False``).
    contour_params : dict, optional
        - ``clearance`` (int): Dilation iterations around clusters (default is ``3``).
        - ``gap_tolerance`` (int): Closing iterations to bridge gaps (default is ``2``).
        - ``min_cluster_size`` (int): Minimum cells for a cluster (default is ``3``).

    Examples
    --------
    .. code-block:: python

        viz = TactileViz(mesh_width=0.025, mesh_height=0.05)  # flat 32x32 patch, X->cols, Z->rows

        viz = TactileViz(
            mesh_width=0.025, mesh_height=0.05,
            position_axes=(1, 0),
        )  # flatten a different face: Y->cols, X->rows

        viz = TactileViz(
            mesh_width=0.025, mesh_height=0.05,
            grid_cols=16, grid_rows=16,
            show_vectors=True,
        )  # coarser grid with friction-vector overlay
        viz.update(contact_result)  # push a ContactResult each frame

        viz = TactileViz(
            mesh_width=0.05, mesh_height=0.05,
            position_axes=(2,),
        )  # multi-face finger tip: unwrap the faces around Z onto columns
    """

    _instance_count = (
        0  # class variable to track number of instances for window positioning
    )

    def __sample_cmap(self, t: np.ndarray) -> np.ndarray:
        """Sample the active colormap at intensities ``t`` [0,1] -> ``(N, 3)`` floats."""

        stops = self._cmap
        k = len(stops)
        if k == 1:
            return np.repeat(stops, len(t), axis=0)
        pos = np.clip(t, 0.0, 1.0) * (k - 1)
        idx = np.clip(np.floor(pos).astype(int), 0, k - 2)
        frac = (pos - idx)[:, None]
        return stops[idx] * (1 - frac) + stops[idx + 1] * frac

    def __intensity_to_color(self, intensity: float, alpha: int = 0xFF) -> int:
        """Convert ``intensity`` [0,1] to a 0xAABBGGRR color via the active colormap.

        Parameters
        ----------
        intensity : float
            Normalized intensity value between 0 and 1.
        alpha : int
            Alpha value for the color (default is ``0xFF`` for fully opaque).

        Returns
        -------
        int
            Color in 0xAABBGGRR format.
        """

        r, g, b = (int(v) for v in self.__sample_cmap(np.array([intensity]))[0])
        return (alpha << 24) | (b << 16) | (g << 8) | r

    @staticmethod
    def __compute_stats(magnitudes: np.ndarray) -> dict:
        """Compute count/min/max/avg/tot stats from magnitude array.

        Parameters
        ----------
        magnitudes : np.ndarray
            Array of contact force magnitudes.

        Returns
        -------
        dict
            Stats dictionary with keys: ``count``, ``min``, ``max``, ``avg``, ``tot``.
        """

        if len(magnitudes) > 0:
            return {
                "count": len(magnitudes),
                "min": float(np.min(magnitudes)),
                "max": float(np.max(magnitudes)),
                "avg": float(np.mean(magnitudes)),
                "tot": float(np.sum(magnitudes)),
            }
        return EMPTY_STATS

    def __init__(  # pylint: disable=too-many-arguments
        self,
        mesh_width: float,
        mesh_height: float,
        obj_center: tuple = (0.0, 0.0),
        grid_cols: int = 32,
        grid_rows: int = 32,
        title: str = "Tactile Sensor",
        position_axes: tuple = (0, 2),
        *,
        show_contour: bool = True,
        show_vectors: bool = False,
        contour_params: dict = None,
        filtered: bool = False,
    ):
        self.mesh_width = mesh_width
        self.mesh_height = mesh_height
        self.obj_center = obj_center
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.position_axes = position_axes
        self.cells = []
        self._cell_colors = []
        self._last_grid = None
        self._stats_labels = {}
        self._debug_rows = {}
        self.window = None
        self.max_label = None
        self.min_label = None
        self.type_rows_container = None
        self._last_forces = None
        self._cmap = np.array(COLORMAP_PRESETS[0][1], dtype=float)
        self._scale_cells = []
        self._cmap_combo = None
        self._filter = TactileFilter()
        self._filter.enabled = filtered  # Gaussian smoothing on from the start
        self._last_raw_grid = None
        self._worker = None
        self._worker_stop = False
        self._job = None
        self._ready = None
        self._job_cv = threading.Condition()
        self._render_sub = None
        self._logo = None

        if contour_params is None:
            contour_params = {}
        clearance = contour_params.get("clearance", 3)
        gap_tolerance = contour_params.get("gap_tolerance", 2)
        min_cluster_size = contour_params.get("min_cluster_size", 3)

        self._overlay = TactileOverlay(
            grid_rows,
            grid_cols,
            show_contour,
            show_vectors,
            clearance,
            gap_tolerance,
            min_cluster_size,
            position_axes=self.position_axes,
        )

        self.__build_window(title, grid_rows, grid_cols)

        # worker thread
        # push finished buffers to omni.ui from render loop
        if _omni_kit_app is not None:
            self._worker = threading.Thread(
                target=self.__worker, name="TactileViz.worker", daemon=True
            )
            self._worker.start()
            self._render_sub = (
                _omni_kit_app.get_app()
                .get_update_event_stream()
                .create_subscription_to_pop(self.__flush, name="TactileViz.render")
            )

    def __build_window(self, title: str, grid_rows: int, grid_cols: int):
        """Build the UI window.

        Parameters
        ----------
        title : str
            Window title.
        grid_rows : int
            Number of rows in the grid.
        grid_cols : int
            Number of columns in the grid.
        """

        window_width, window_height = 380, 480
        self.window = ui.Window(
            title,
            width=window_width,
            height=window_height,
            flags=ui.WINDOW_FLAGS_NO_SAVED_SETTINGS,
        )

        # position windows, offset each instance
        offset = TactileViz._instance_count * (window_width + 10)
        self.window.position_x = (
            ui.Workspace.get_main_window_width() - window_width - 20 - offset
        )
        self.window.position_y = (
            ui.Workspace.get_main_window_height() - window_height - 40
        )
        TactileViz._instance_count += 1

        with self.window.frame:
            with ui.VStack():
                ui.Label("Contact force map", height=20)
                with ui.HStack():
                    self.__build_grid_with_overlay(grid_rows, grid_cols)
                    ui.Spacer(width=10)
                    self.__build_scale_bar()
                ui.Spacer(height=5)
                self.__build_stats_panel()

    def __build_grid_with_overlay(self, rows: int, cols: int):
        """Build the force grid with overlay layers.

        Parameters
        ----------
        rows : int
            Number of rows in the grid.
        cols : int
            Number of columns in the grid.
        """

        with ui.ZStack():
            # layer 1: the force grid cells
            self.__build_grid(rows, cols)

            # logo in the middle of the grid, hidden while in contact
            if LOGO_BG.exists():
                self._logo = ui.Image(
                    str(LOGO_BG), fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT
                )

            # layer 2 & 3: contour and vector overlays
            self._overlay.build_overlays()
            self._overlay.set_toggle_callbacks(
                self.__on_contour_toggle, self.__on_vector_toggle
            )

    def __build_grid(self, rows: int, cols: int):
        """Build the force grid with flexible sizing."""

        with ui.VStack(spacing=0):
            for _ in range(rows):
                with ui.HStack(spacing=0, height=ui.Fraction(1)):
                    for _ in range(cols):
                        cell = ui.Rectangle(width=ui.Fraction(1))
                        cell.set_style({"background_color": DARK_COLOR})
                        self.cells.append(cell)
                        self._cell_colors.append(DARK_COLOR)

    def __build_scale_bar(self):
        """Build the color scale bar and legend."""

        with ui.VStack(width=50):
            ui.Label("Force (N)", height=16, style={"font_size": 11})
            self.max_label = ui.Label("0.0", height=14)

            with ui.VStack(spacing=0):
                for i in range(14):
                    scale_cell = ui.Rectangle(height=5)
                    scale_cell.set_style(
                        {"background_color": self.__intensity_to_color(1 - i / 13)}
                    )
                    self._scale_cells.append(scale_cell)
            self.min_label = ui.Label("0.0", height=14)
            ui.Spacer(height=14)

            # overlay legend controls
            self._overlay.build_legend_controls(WHITE_OUTLINE)
            self.__build_colormap_settings()
            ui.Spacer(height=10)

    def __build_colormap_settings(self):
        """Add a colormap dropdown to the legend settings panel."""

        stack = self._overlay.settings_stack
        if stack is None:
            return
        with stack:
            with ui.HStack(height=16, spacing=3):
                filter_cb = ui.CheckBox(height=14, width=14)
                filter_cb.model.set_value(self._filter.enabled)
                filter_cb.model.add_value_changed_fn(self.__on_filter_toggle)
                ui.Label("Gaussian", width=60, style={"font_size": 9})
            ui.Label("Colormap", height=10, style={"font_size": 9})
            self._cmap_combo = ui.ComboBox(
                0,
                *[name for name, _ in COLORMAP_PRESETS],
                height=14,
                style={"font_size": 9},
            )
            self._cmap_combo.model.add_item_changed_fn(
                lambda m, i: self.__on_colormap_changed()
            )

    def __on_colormap_changed(self):
        """Apply the selected colormap to the scale bar and current grid."""

        idx = self._cmap_combo.model.get_item_value_model().as_int
        self._cmap = np.array(COLORMAP_PRESETS[idx][1], dtype=float)

        for i, cell in enumerate(self._scale_cells):
            cell.set_style({"background_color": self.__intensity_to_color(1 - i / 13)})
        if self._last_grid is not None:
            colors, max_text = self.__compute_cell_colors(self._last_grid)
            self.__apply_cell_colors(colors, max_text)

    def __on_filter_toggle(self, model):
        """Enable/disable Gaussian filtering and refresh from the latest grid."""

        self._filter.enabled = model.get_value_as_bool()
        if self._last_raw_grid is not None:
            grid = self._filter.apply(self._last_raw_grid)
            self._last_grid = grid
            colors, max_text = self.__compute_cell_colors(grid)
            self.__apply_cell_colors(colors, max_text)
            if self._overlay.contour_enabled:
                self._overlay.push_contour(self._overlay.compute_contour(grid))

    def __on_vector_toggle(self):
        """Handle vector toggle from overlay."""

        if self._overlay.vectors_enabled and self._last_forces:
            self._overlay.update_vectors(
                *self._last_forces, self.obj_center, self.mesh_width, self.mesh_height
            )
        else:
            self._overlay.clear_vectors()

    def __on_contour_toggle(self):
        """Handle contour toggle from overlay."""

        if self._overlay.contour_enabled and self._last_grid is not None:
            self._overlay.update_contour(self._last_grid)
        else:
            self._overlay.clear_outline()

    def __build_stats_panel(self):
        """Build the stats collapsible panel."""

        # stats panel (Normal, Friction, Total)
        with ui.CollapsableFrame("Stats", height=0, collapsed=False):

            with ui.VStack(spacing=4):
                self.__build_header_row()
                ui.Separator(height=2)

                for name in ["Normal", "Friction"]:
                    self._stats_labels[name] = self.__build_stats_row(name)
                ui.Separator(height=2)
                self._stats_labels["Total"] = self.__build_stats_row("Total")

        # debug panel (all contact types from UIPC)
        with ui.CollapsableFrame("Debug", height=0, collapsed=True):

            with ui.VStack(spacing=4):
                self.__build_header_row()
                ui.Separator(height=2)

                # vertical + horizontal scroll
                with ui.ScrollingFrame(
                    height=150,
                    horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                    vertical_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED,
                ):
                    self.type_rows_container = ui.VStack(spacing=2)

    def __build_header_row(self):
        """Build header row for stats tables."""

        col_width = 60
        with ui.HStack(height=20):
            for label in ["Type", "Count", "Min", "Max", "Avg", "Sum"]:
                with ui.ZStack(width=col_width):
                    ui.Label(label, elided_text=True)

    def __build_stats_row(
        self, name: str, color: int = None, tooltip: str = None
    ) -> tuple:
        """Build a stats row and return label tuple ``(count, min, max, avg, sum)``.

        Parameters
        ----------
        name : str
            Name of the row (e.g. contact type or ``"Total"``).
        color : int
            Optional text color for the row (in 0xAABBGGRR format).
        tooltip : str
            Optional tooltip text for the name label.

        Returns
        -------
        tuple
            Tuple of labels for ``(count, min, max, avg, sum)`` in that order.
        """

        style = {"font_size": 14}
        if color is not None:
            style["color"] = color
        col_width = 60

        with ui.HStack(height=22):

            with ui.ZStack(width=col_width):
                name_label = ui.Label(name, style=style, elided_text=True)
                if tooltip:
                    name_label.set_tooltip(tooltip)
            labels = []

            for _ in range(5):  # count, min, max, avg, sum

                with ui.ZStack(width=col_width):
                    lbl = ui.Label("-", style=style, elided_text=True)
                    labels.append(lbl)
        return tuple(labels)

    def __update_stats_row(self, labels: tuple, stats: dict):
        """Update a stats row from stats dict.

        Parameters
        ----------
        labels : tuple
            Tuple of labels for ``(count, min, max, avg, sum)`` in that order.
        stats : dict
            Dictionary containing the stats values.
        """

        count_lbl, min_lbl, max_lbl, avg_lbl, sum_lbl = labels
        count_lbl.text = str(stats["count"])
        if stats["count"] > 0:
            min_lbl.text = f"{stats['min']:.4f}"
            max_lbl.text = f"{stats['max']:.4f}"
            avg_lbl.text = f"{stats['avg']:.4f}"
            sum_lbl.text = f"{stats['tot']:.1f}"
        else:
            min_lbl.text = max_lbl.text = avg_lbl.text = sum_lbl.text = "-"

    def __clear_all_stats(self):
        """Clear all stats labels."""

        for labels in self._stats_labels.values():
            self.__update_stats_row(labels, EMPTY_STATS)
        for labels in self._debug_rows.values():
            self.__update_stats_row(labels, EMPTY_STATS)

    def __compute_cell_colors(self, grid: np.ndarray) -> tuple:
        """Compute per-cell 0xAABBGGRR colors from the force grid (no omni.ui).

        Safe to call from a worker thread. Returns ``(colors_list, max_text)``.

        Parameters
        ----------
        grid : np.ndarray
            2D array of force magnitudes corresponding to the grid cells.
        """

        max_val = grid.max() + 1e-9
        grid_flat = grid.reshape(-1)

        # vectorized 0xAABBGGRR color computation for active cells
        intensity = grid_flat / max_val
        rgb = self.__sample_cmap(intensity).astype(np.uint32)
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        colors = np.uint32(0xFF000000) | (b << 16) | (g << 8) | r
        colors = np.where(grid_flat > 0, colors, np.uint32(TRANSPARENT_DARK))
        return colors.tolist(), f"{grid.max():.2f}"

    def __apply_cell_colors(self, colors: list, max_text: str):
        """Apply precomputed cell colors to the grid widgets. Main thread only.

        Parameters
        ----------
        colors : list
            Per-cell 0xAABBGGRR colors from ``__compute_cell_colors``.
        max_text : str
            Text for the scale-bar max label.
        """

        self.max_label.text = max_text

        # only touch cells whose color actually changed (set_style is expensive)
        cell_colors = self._cell_colors
        for i, color in enumerate(colors):
            if cell_colors[i] != color:
                self.cells[i].set_style({"background_color": color})
                cell_colors[i] = color

    def __clear_grid(self):
        """Clear grid to dark."""

        cell_colors = self._cell_colors
        for i, cell in enumerate(self.cells):
            if cell_colors[i] != DARK_COLOR:
                cell.set_style({"background_color": DARK_COLOR})
                cell_colors[i] = DARK_COLOR
        self._overlay.clear_outline()
        self._overlay.clear_vectors()

    def __populate_grid(
        self, positions: np.ndarray, magnitudes: np.ndarray
    ) -> np.ndarray:
        """Populate force grid from contact positions and magnitudes.

        Parameters
        ----------
        positions : np.ndarray
            Array of contact positions (N x 3).
        magnitudes : np.ndarray
            Array of contact force magnitudes (N).

        Returns
        -------
        np.ndarray
            2D array of force magnitudes corresponding to the grid cells.
        """

        # only discretization + sizing; binning is delegated to force_parser
        contact = IPCTactile.ContactResult(
            in_contact=True, positions=positions, magnitudes=magnitudes
        )
        return force_parser(
            contact,
            position_axes=self.position_axes,
            grid_size=(self.grid_rows, self.grid_cols),
            mesh_width=self.mesh_width,
            mesh_height=self.mesh_height,
            obj_center=self.obj_center,
        )

    def __compute_debug(
        self, magnitudes: np.ndarray, contact_types: np.ndarray
    ) -> list:
        """Compute per-type debug stats (no omni.ui). Safe on a worker thread.

        Parameters
        ----------
        magnitudes : np.ndarray
            Array of contact force magnitudes (N).
        contact_types : np.ndarray
            Array of contact types (N).

        Returns
        -------
        list
            List of ``(contact_type, stats)`` tuples for the present types.
        """

        return [
            (ct, self.__compute_stats(magnitudes[contact_types == ct]))
            for ct in np.unique(contact_types)
        ]

    def __apply_debug(self, debug: list):
        """Apply debug stats to the panel, building rows as needed. Main thread only.

        Parameters
        ----------
        debug : list
            List of ``(contact_type, stats)`` tuples from ``__compute_debug``.
        """

        present = set()
        for ct, stats in debug:
            present.add(ct)
            if ct not in self._debug_rows:
                with self.type_rows_container:
                    self._debug_rows[ct] = self.__build_stats_row(
                        str(ct),
                        tooltip=CONTACT_TYPE_TOOLTIPS.get(ct, f"Contact type: {ct}"),
                    )
            self.__update_stats_row(self._debug_rows[ct], stats)
        for ct, labels in self._debug_rows.items():
            if ct not in present:
                self.__update_stats_row(labels, EMPTY_STATS)

    def update(self, contact):
        """Hand the latest ``ContactResult`` to the render pipeline.

        Makes a (cheap!) array cp of contacts, image building runs on worker
        thread; finished buffers pushed to omni.ui to unblock render-er.

        Parameters
        ----------
        contact : ContactResult
            ``ContactResult`` object containing contact positions, magnitudes, types, etc.
        """

        if not contact.in_contact:
            job = {"in_contact": False}
        else:
            forces = contact.forces
            job = {
                "in_contact": True,
                "positions": np.array(contact.positions, copy=True),
                "magnitudes": np.array(contact.magnitudes, copy=True),
                "forces": None if forces is None else np.array(forces, copy=True),
                "contact_types": np.array(contact.contact_types, copy=True),
            }

        if self._worker is None:
            # headless / tests: no render loop to push from, so do it inline
            self.__apply(self.__compute(job))
            return

        with self._job_cv:
            self._job = job
            self._job_cv.notify()

    def __worker(self):
        """Worker loop: build render payloads off the main thread."""

        while True:
            with self._job_cv:
                while self._job is None and not self._worker_stop:
                    self._job_cv.wait()
                if self._worker_stop:
                    return
                job = self._job
                self._job = None
            payload = self.__compute(job)
            with self._job_cv:
                self._ready = payload

    def __compute(self, job: dict) -> dict:
        """Build a render payload from a contact snapshot (no omni.ui).

        Runs on the worker thread. All numpy/scipy/PIL work happens here.

        Parameters
        ----------
        job : dict
            Snapshot produced by ``update``.
        """
        # pylint: disable=too-many-locals

        if not job["in_contact"]:
            self._last_grid = np.zeros((self.grid_rows, self.grid_cols))
            self._last_forces = None
            return {"mode": "clear"}

        # filter ground plane contacts
        contact_types_all = job["contact_types"]
        if contact_types_all.dtype.kind not in "US":
            contact_types_all = contact_types_all.astype(str)
        mask = np.char.find(contact_types_all, "PH") < 0
        positions = job["positions"][mask]
        magnitudes = job["magnitudes"][mask]
        forces = None if job["forces"] is None else job["forces"][mask]
        contact_types = contact_types_all[mask]

        if len(magnitudes) == 0:
            grid = np.zeros((self.grid_rows, self.grid_cols))
            self._last_grid = grid
            self._last_forces = None
            colors, max_text = self.__compute_cell_colors(grid)
            return {
                "mode": "empty",
                "colors": colors,
                "max_text": max_text,
                "contour": self._overlay.compute_contour(grid),
            }

        normal_mask = np.char.find(contact_types, "+F") < 0  # normal-force grid only
        friction_mask = ~normal_mask  # friction shown as vectors
        norm_mag = self._filter.clip_outliers(magnitudes[normal_mask])
        grid = self.__populate_grid(positions[normal_mask], norm_mag)
        grid_sum = grid.sum()
        if grid_sum > 0:  # undo force_parser's 12-bit scaling( to actual forces)
            grid = grid.astype(np.float64) * (norm_mag.sum() / grid_sum)
        self._last_raw_grid = grid
        grid = self._filter.apply(grid)
        self._last_grid = grid
        self._last_forces = (
            (positions.copy(), forces.copy()) if forces is not None else None
        )
        colors, max_text = self.__compute_cell_colors(grid)
        stats = {
            "Normal": self.__compute_stats(
                magnitudes[np.char.find(contact_types, "+N") >= 0]
            ),
            "Friction": self.__compute_stats(
                magnitudes[np.char.find(contact_types, "+F") >= 0]
            ),
            "Total": self.__compute_stats(magnitudes),
        }
        vectors = (
            self._overlay.compute_vectors(
                positions[friction_mask],
                forces[friction_mask],
                self.obj_center,
                self.mesh_width,
                self.mesh_height,
            )
            if forces is not None
            else None
        )
        return {
            "mode": "contact",
            "colors": colors,
            "max_text": max_text,
            "stats": stats,
            "debug": self.__compute_debug(magnitudes, contact_types),
            "contour": self._overlay.compute_contour(grid),
            "vectors": vectors,
        }

    def __flush(self, _event=None):
        """Upload the most recent computed payload. Runs on the Kit render loop."""

        with self._job_cv:
            payload = self._ready
            self._ready = None
        if payload is not None:
            self.__apply(payload)

    def __apply(self, payload: dict):
        """Push a computed payload to the omni.ui widgets. Main thread only.

        Parameters
        ----------
        payload : dict
            Result of ``__compute``.
        """

        mode = payload["mode"]
        if self._logo is not None:
            self._logo.visible = mode != "contact"
        if mode == "clear":
            self.__clear_all_stats()
            self.__clear_grid()
            return

        self.__apply_cell_colors(payload["colors"], payload["max_text"])
        self._overlay.push_contour(payload["contour"])

        if mode == "empty":
            self.__clear_all_stats()
            self._overlay.clear_vectors()
            return

        for name, stats in payload["stats"].items():
            self.__update_stats_row(self._stats_labels[name], stats)
        self.__apply_debug(payload["debug"])
        self._overlay.push_vectors(payload["vectors"])

    def destroy(self):
        """Stop the worker thread, release the render subscription, close window."""

        if self._worker is not None:
            with self._job_cv:
                self._worker_stop = True
                self._job_cv.notify()
            self._worker.join(timeout=1.0)
            self._worker = None
        if self._render_sub is not None:
            self._render_sub.unsubscribe()
            self._render_sub = None
        if self.window is not None:
            self.window.destroy()
            self.window = None

    def save_image(
        self,
        filepath: str,
        scale: int = 4,
        save_npy: bool = True,
        overlay: bool = False,
        filtered: bool = False,
    ):
        """Save current grid visualization as an image.

        Parameters
        ----------
        filepath : str
            Path to save the image (should end with ``.png``).
        scale : int
            Scale factor for the output image resolution (default is ``4``).
        save_npy : bool
            Whether to also save the raw grid data as a ``.npy`` file (default is ``True``).
        overlay : bool
            Whether to composite contour/vector overlays onto the image (default is ``False``).
        filtered : bool
            Whether to Gaussian-smooth the grid before saving (default is ``False``).
        """

        if filtered and self._last_raw_grid is not None:
            was = self._filter.enabled
            self._filter.enabled = True
            grid = self._filter.apply(self._last_raw_grid)
            self._filter.enabled = was
        elif self._last_grid is not None:
            grid = self._last_grid
        else:
            grid = np.zeros((self.grid_rows, self.grid_cols))

        if save_npy:
            np.save(filepath.rsplit(".", 1)[0] + ".npy", grid)

        max_val = grid.max() + 1e-9
        img = np.full((self.grid_rows, self.grid_cols, 3), 51, dtype=np.uint8)
        mask = grid > 0
        if mask.any():
            intensities = grid[mask] / max_val
            img[mask] = self.__sample_cmap(intensities).astype(np.uint8)

        base = Image.fromarray(img).resize(
            (self.grid_cols * scale, self.grid_rows * scale), Image.Resampling.NEAREST
        )

        if overlay:
            overlay_img = self._overlay.get_composite_overlay()
            if overlay_img is not None:
                overlay_pil = Image.fromarray(overlay_img).resize(
                    base.size, Image.Resampling.NEAREST
                )
                base = Image.alpha_composite(base.convert("RGBA"), overlay_pil)

        base.save(filepath)
