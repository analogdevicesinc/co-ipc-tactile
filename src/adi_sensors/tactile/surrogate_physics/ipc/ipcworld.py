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

# pylint: disable=too-many-lines

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from enum import Enum
from typing import List, Type, Union
import numpy as np  # type: ignore
from isaaclab.assets import Articulation  # type: ignore

# import warnings are temporarily disabled (i.e., runs on remote machine)
from uipc import Engine, Logger, World, Scene, view  # type: ignore
from uipc.geometry import ground  # type: ignore
from uipc.core import ContactSystemFeature  # type: ignore
from uipc.constitution import (  # type: ignore
    AffineBodyConstitution,
    StableNeoHookean,
    SoftPositionConstraint,
    SoftVertexStitch,
    HookeanSpring,
    KirchhoffRodBending,
)

try:  # legacy support for pyuipc, which was renamed to uipc
    from pyuipc.core import Animation  # type: ignore
except ModuleNotFoundError:
    # pylint: disable=ungrouped-imports
    from uipc.core import Animation  # type: ignore
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import (
    RigidBodyConstitution,
    NeoHookeanConstitution,
    CableConstitution,
)
from adi_sensors.tactile.surrogate_physics.interfaces import (
    Constitution,
    SurrogateWorld,
)
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh
from adi_sensors.utils import deprecated, log_str_id, omni

try:
    _VERSION = version("adi-co-ipc-tactile")
except PackageNotFoundError:  # not installed, e.g. run from the sources
    _VERSION = "unknown"

_BANNER = r"""
        ##################
        ### .,############
        ###  .,. #########                ____
        ###   .,,,. ######   (__)(__)   /     \    CO-IPC-Tactile {version}
        ###    ...,,.. ###  (_ ) (__)  |       |   Analog Devices, Inc.
        ###         ######   ( _) ( _) \______/
        ###      #########    (__)(_ )   ( _)
        ###   ############
        ##################
"""


class IPCWorldValidationError(Exception):
    """Exception raised when IPCWorld fails sanity checks during initialization.

    This typically occurs when:
    - Mesh intersects with the ground (half plane)
    - Mesh elements are too close (distance < thickness for fabric/shell)
    - Mesh has inverted/degenerate elements (non-positive volume)
    - Self-intersecting geometry

    Check the IPC sanity check output in the logs for details.
    The ``close_mesh.obj`` file saved in ``./sanity_check/`` can help diagnose the issue.
    """


class IPCConstraintTypeException(Exception):
    """Raised when a constraint handle or operand is the wrong IPC constraint type."""


class ConstraintType(Enum):
    """Type of constraint to register between ``IPCObject`` instances.

    ARTICULATION_IPC
        Articulation link drives all IPC vertices each step.
    PRIM_IPC_STATIC
        Pin rigid body at its initial pose, or track a USD prim.
    IPC_IPC
        Stitch vertices of two IPC objects together.
    IPC_FIXEDJOINT
        Weld two IPC affine bodies together via ``AffineBodyFixedJoint``.
    PRIM_IPC_DYNAMIC
        Bind specific IPC vertices to USD prims bidirectionally.
    """

    ARTICULATION_IPC = "articulation_ipc"
    PRIM_IPC_STATIC = "prim_ipc_static"
    IPC_IPC = "ipc_ipc"
    IPC_FIXEDJOINT = "ipc_fixedjoint"
    PRIM_IPC_DYNAMIC = "prim_ipc_dynamic"


class IPCWorld(SurrogateWorld):  # pylint: disable=too-many-instance-attributes
    # disabled too many instance attributes warning, each serves a purpose
    """IPC implementation of ``SurrogateWorld``.
    Takes in input a set of ``IPCObject`` instances and simulates their soft-body
    physics using ``libuipc`` library (https://github.com/spiriMirror/libuipc).

    Parameters
    ----------
    objs : Union[IPCObject, List[IPCObject]]
        Single or list of ``IPCObject`` instances to be simulated in the ``IPCWorld``.
    config : WorldConfig, optional
        Configuration parameters for the ``IPCWorld``. If ``None``, default parameters are used.
    contact_exclusions : List[List[IPCObject]], optional
        Groups of objects whose mutual contacts should be disabled. Each inner list
        is an independent exclusion group: every object in a group will not generate
        contact forces with any other object in the same group.
        A pair disables one specific contact; a larger list disables all
        mutual contacts within that group.
    constitutions : List[Type[Constitution]], optional
            Constitution types to register with the scene (default all known types are
            registered). Pass explicit list (e.g. [``RigidBodyConstitution``,
            ``NeoHookeanConstitution``]) to register only those types.
    """

    _instance = None
    GROUND = "ground"  # the ground plane in ``set_friction``

    @dataclass
    class WorldConfig:  # pylint: disable=too-many-instance-attributes
        """Config for ``IPCWorld`` (physics quantities, solver parameters, contact settings).

        Parameters
        ----------
        dt : float
            Time step length (default is ``1/60`` seconds).
        gravity : tuple
            Gravity vector (default is ``(0.0, 0.0, -9.81)``).
        friction_rate : float
            Friction rate for contact handling (default is ``0.5``).
        d_hat : float
            Distance threshold for contact handling (default is ``1e-4``).
        resistance : float
            Contact resistance (default is ``1e11``).
        engine : str
            Backend engine for ``libuipc``. Only ``"cuda"`` is available!
        ground_plane : float
            Height of ground plane (default is ``0.0``).
        ground_normal : tuple
            Normal vector of ground plane (default is ``(0, 0, 1)``).
        """

        dt: float = 1 / 60.0  # time step length
        gravity: tuple = (0.0, 0.0, -9.81)
        friction_rate: float = 0.5
        d_hat: float = 1e-4  # distance threshold for contact handling
        resistance: float = 1e11  # contact resistance
        engine: str = "cuda"  # in libuipc only "cuda" backend is available
        # at the time of writing
        ground_plane: float = 0.0  # height of ground plane
        ground_normal: tuple = (
            0.0,
            0.0,
            1.0,
        )  # required to set z-up direction

        # solver optimization parameters
        linear_tol_rate: float = 1e-3  # looser = faster
        line_search_max_iter: int = 8
        newton_max_iter: int = 1024
        newton_velocity_tol: float = 0.05
        newton_transrate_tol: float = (
            0.1  # ABD affine tolerance (m/s); higher = fewer Newton iters
        )
        semi_implicit_enable: bool = True  # early Newton termination (arxiv:2512.12151)
        semi_implicit_beta_tol: float = (
            1e-3  # beta threshold for semi-implicit termination
        )
        friction_enable: bool = True
        solver: str = "fused_pcg"  # CUDA-graph PCG; "linear_pcg" is the plain one
        log_level: str = "info"  # "info", "warn", "error", "debug", "critical"

    def __new__(cls, *args, **kwargs) -> "IPCWorld":
        if cls._instance is not None:
            raise RuntimeError("Only one IPCWorld instance allowed")
        cls._instance = super().__new__(cls)  # pylint: disable=no-value-for-parameter
        return cls._instance

    def __init__(
        self,
        objs: Union[IPCObject, List[IPCObject]],
        config: WorldConfig = None,
        contact_exclusions: List[List[IPCObject]] = None,
        constitutions: List[Type[Constitution]] = None,
    ):
        """Initialize ``IPCWorld`` given a set of objects, configuration parameters, and optionally
        contacts to disable."""

        super().__init__(objs)

        self.__log_str_id = log_str_id(IPCWorld)
        self._contact_exclusions = contact_exclusions or []
        self._friction, self._friction_pairs = {None: None}, []  # set_friction
        self._dynamic_ipc_updates = (
            []
        )  # per-step target updaters for IPC_IPC constraints

        if isinstance(objs, IPCObject):
            self.objs = [objs]
        else:
            self.objs = objs

        if not self.objs:
            omni.log.warn(
                f"{self.__log_str_id}no objects provided, only ground will be simulated"
            )

        # validate no two objects share a USD prim path
        prim_paths = [
            str(o.usd_mesh.prim.GetPath())
            for o in self.objs
            if o.usd_mesh is not None and o.usd_mesh.prim is not None
        ]
        dupes = [p for p in prim_paths if prim_paths.count(p) > 1]
        if dupes:
            raise ValueError(
                f"{self.__log_str_id}duplicate USD prim path(s) among IPC objects: "
                f"{sorted(set(dupes))}. Each object must have a unique prim."
            )

        if config is None:
            config = self.WorldConfig()
        self.config = config

        print(_BANNER.format(version=_VERSION))  # start-up banner and config
        for key, value in vars(self.config).items():
            print(f"        {key:<24}{value}")

        self._time = 0.0  # do not change sim time

        _log_levels = {  # libuipc log level
            "debug": Logger.Level.Debug,
            "info": Logger.Level.Info,
            "warn": Logger.Level.Warn,
            "error": Logger.Level.Error,
            "critical": Logger.Level.Critical,
        }
        Logger.set_level(_log_levels.get(self.config.log_level, Logger.Level.Info))

        self.engine = Engine(config.engine)
        self.world = World(self.engine)

        ipc_config = Scene.default_config()
        ipc_config["dt"] = self.config.dt
        ipc_config["gravity"] = [[g] for g in self.config.gravity]
        # libuipc expects gravity as column vector
        ipc_config["contact"]["d_hat"] = self.config.d_hat
        ipc_config["linear_system"]["tol_rate"] = self.config.linear_tol_rate
        ipc_config["linear_system"]["solver"] = self.config.solver
        ipc_config["line_search"]["max_iter"] = self.config.line_search_max_iter
        ipc_config["newton"]["max_iter"] = self.config.newton_max_iter
        ipc_config["newton"]["velocity_tol"] = self.config.newton_velocity_tol
        ipc_config["newton"]["transrate_tol"] = self.config.newton_transrate_tol
        ipc_config["newton"]["semi_implicit"][
            "enable"
        ] = self.config.semi_implicit_enable
        ipc_config["newton"]["semi_implicit"][
            "beta_tol"
        ] = self.config.semi_implicit_beta_tol
        ipc_config["contact"]["friction"]["enable"] = self.config.friction_enable

        self.scene = Scene(ipc_config)

        # init contact model for ground/object, object/object interaction
        self.__init_contact_tabular()

        # initialize constitutions in the scene
        self.__init_constitutions(constitutions)

        # initialize ground plane
        self.__init_ground()

        # initialize objects in the scene
        self.__init_objects()

    @property
    def time(self) -> float:
        """Get simulation time.

        Returns
        -------
        float
            The current simulation time.
        """

        return self._time

    # (constitution class, class-attr name, libuipc factory)
    # lazily instantiated once and inserted into the constitution tabular
    _CONSTITUTION_REGISTRY = [
        (RigidBodyConstitution, "_affine_body", AffineBodyConstitution),
        (NeoHookeanConstitution, "_stable_neo_hookean", StableNeoHookean),
        (NeoHookeanConstitution, "_soft_position_constraint", SoftPositionConstraint),
        (CableConstitution, "_hookean_spring", HookeanSpring),
        (CableConstitution, "_kirchhoff_rod_bending", KirchhoffRodBending),
        (CableConstitution, "_soft_position_constraint", SoftPositionConstraint),
    ]

    def __init_constitutions(self, constitutions: List[Type[Constitution]] = None):
        """Register constitution types with the scene's tabular.
        If ``constitutions`` is ``None``, all known types are registered.
        Otherwise only the given types are registered.

        Parameters
        ----------
        constitutions : List[Type[Constitution]], optional
            Constitution types to register with the scene (default all known types are
            registered). Pass explicit list (e.g. [``RigidBodyConstitution``,
            ``NeoHookeanConstitution``]) to register only those types.
        """
        needed = (
            {cls for cls, _, _ in self._CONSTITUTION_REGISTRY}
            if constitutions is None
            else set(constitutions)
        )
        ct = self.scene.constitution_tabular()
        for cls, attr, factory in self._CONSTITUTION_REGISTRY:
            if cls not in needed:
                continue
            if getattr(cls, attr) is None:
                setattr(cls, attr, factory())
            ct.insert(getattr(cls, attr))

        self._registered_constitutions = needed
        omni.log.info(
            f"{self.__log_str_id}registered constitution types: "
            f"{[c.__name__ for c in needed]}"
        )

    def __init_contact_tabular(self):
        """Internal initialization of contact tabular."""

        ct = self.scene.contact_tabular()
        ct.default_model(self.config.friction_rate, self.config.resistance)
        self.default_contact = ct.default_element()

        # create one contact element per exclusion group and disable
        # mutual contact within each
        self._exclusion_elems = {}  # id(obj) -----> contact element
        for group_idx, group in enumerate(self._contact_exclusions):
            if len(group) < 2:
                omni.log.warn(
                    f"{self.__log_str_id}contact_exclusions group {group_idx} has "
                    f"fewer than 2 objects, skipping"
                )
                continue
            for obj in group:  # own element per object: one may sit in several groups
                if id(obj) not in self._exclusion_elems:
                    self._exclusion_elems[id(obj)] = ct.create(f"excl_{id(obj)}")
            for a in group:
                for b in group:
                    ct.insert(
                        self._exclusion_elems[id(a)],
                        self._exclusion_elems[id(b)],
                        self.config.friction_rate,
                        self.config.resistance,
                        False,  # disable contact within this group
                    )
            omni.log.info(
                f"{self.__log_str_id}disabled mutual contact for "
                f"exclusion group {group_idx} ({len(group)} objects)"
            )

        omni.log.info(
            f"{self.__log_str_id}contact tabular initialized with "
            f"friction_rate={self.config.friction_rate}, "
            f"resistance={self.config.resistance}"
        )

    def __init_ground(self):
        """Internal initialization of ground plane."""

        ground_normal = np.array(self.config.ground_normal)
        # add check for ground_normal and gravity are in opposite directions
        gravity_dir = np.array(self.config.gravity)
        gravity_dir = gravity_dir / np.linalg.norm(gravity_dir)

        dot_product = np.dot(gravity_dir, ground_normal)
        if not np.isclose(dot_product, -1.0, rtol=1e-5):
            raise ValueError(
                f"Ground normal {self.config.ground_normal} and gravity direction "
                f"{self.config.gravity} must be in exactly opposite directions. "
                f"Dot product: {dot_product}, expected: -1.0"
            )
        geos = self.scene.objects().create("ground").geometries()
        self._ground_slot, _ = geos.create(
            ground(self.config.ground_plane, ground_normal)
        )
        omni.log.info(
            f"{self.__log_str_id}ground plane created at height={self.config.ground_plane} "
            f"with normal={self.config.ground_normal}"
        )

    def __init_objects(self):
        """Internal initialization of objects."""

        # initialize objects in scene
        for ipc_obj in self.objs:
            self.__register_object(ipc_obj)

    def __register_object(self, ipc_obj):
        """Register a single IPC object with the scene.

        Parameters
        ----------
        ipc_obj : IPCObject
            The ``IPCObject`` to register with the scene.
        """
        ipc_obj.surrogate_mesh.ipc_scene = self.scene

        # material
        ipc_obj.material_constitution.apply_constitution(
            ipc_obj.surrogate_mesh
        )  # material constitution for each object's mesh
        if not ipc_obj.self_collision:  # the constitution turns it on for soft bodies
            view(ipc_obj.surrogate_mesh.mesh.meta().find("self_collision"))[0] = 0
        omni.log.info(
            f"{self.__log_str_id}applied "
            f"{ipc_obj.material_constitution.__class__.__name__} constitution "
            f"for obj_{ipc_obj.surrogate_mesh.mesh_id}"
        )

        # contact exclusion element if object belongs to a group
        excl_elem = self._exclusion_elems.get(id(ipc_obj))
        if excl_elem is not None:
            excl_elem.apply_to(ipc_obj.surrogate_mesh.mesh)
        else:
            self.default_contact.apply_to(ipc_obj.surrogate_mesh.mesh)

        # scene object
        ipc_obj.surrogate_mesh.ipc_scene_object = self.scene.objects().create(
            f"obj_{ipc_obj.surrogate_mesh.mesh_id}"
        )  # create scene object and add geometry for each mesh
        (
            geo_slot,
            rest_geo_slot,
        ) = ipc_obj.surrogate_mesh.ipc_scene_object.geometries().create(
            ipc_obj.surrogate_mesh.mesh
        )
        ipc_obj.surrogate_mesh.geo_slot = geo_slot
        ipc_obj.surrogate_mesh.rest_geo_slot = rest_geo_slot
        omni.log.info(
            f"{self.__log_str_id}scene object set for obj_{ipc_obj.surrogate_mesh.mesh_id}"
        )

    def add(self, ipc_obj):
        """Add an IPC object to the simulation.
        Registers the object's constitution (if new) and geometry with the
        scene, then appends it to the object list so subsequent ``step``
        calls include it.
        Raises ``RuntimeError`` if ``step`` already been called at least once.

        Parameters
        ----------
        ipc_obj : IPCObject
            The ``IPCObject`` to add to the simulation.
        """
        if self._time > 0.0:
            msg = (
                f"{self.__log_str_id}cannot add objects after step() has been "
                "called. The libuipc CUDA backend does not rebuild GPU buffers "
                "at runtime (GlobalVertexManager.rebuild() is not implemented "
                "at the time of writing). Add all objects before the first "
                "step()."
            )
            omni.log.error(msg)
            raise RuntimeError(msg)

        self.__register_object(ipc_obj)
        self.objs.append(ipc_obj)

        # invalidate Fabric prim cache so so it's populated again, after
        # new geom added
        if hasattr(ipc_obj, "usd_mesh") and ipc_obj.usd_mesh is not None:
            ipc_obj.usd_mesh.fabric_prim = None

    @deprecated(
        "register_surrogate_update is now register_constraint "
        "with ConstraintType.ARTICULATION_IPC"
    )
    def register_surrogate_update(self, **kwargs):
        """Register a callback to update surrogate mesh from USD mesh each step.
        The callback is registered to the scene animator, which runs every step.

        Parameters
        ----------
        **kwargs
            Arguments forwarded to the underlying handler:

            ``ARTICULATION_IPC``:
                ``ipc_object``, ``target_articulation``, ``target_link_name``, ``offset=None``
        """

        self.register_constraint(ConstraintType.ARTICULATION_IPC, **kwargs)

    def register_constraint(self, constraint_type: ConstraintType, **kwargs):
        """Register a constraint between ``IPCObject`` instances.

        Parameters
        ----------
        constraint_type : ConstraintType
            Which constraint to register.
        **kwargs
            Arguments forwarded to the underlying handler:

            - ``ARTICULATION_IPC``: ``ipc_object``, ``target_articulation``,
              ``target_link_name``, ``offset=None``
            - ``PRIM_IPC_STATIC``: ``ipc_object``, ``usd_prim=None``
            - ``IPC_IPC``: ``ipc_object_a``, ``ipc_object_b``, ``vertex_pairs``,
              ``kappa=None``, ``b_local_points=None``
            - ``IPC_FIXEDJOINT``: ``ipc_object_a``, ``ipc_object_b``,
              ``strength_ratio=100.0`` (both must be affine bodies)
            - ``PRIM_IPC_DYNAMIC``: ``ipc_object``, ``vertex_indices``, ``usd_prims``

        Examples
        --------
        .. code-block:: python

            ipc_world.register_constraint(
                ConstraintType.ARTICULATION_IPC,
                ipc_object=finger_ipc,
                target_articulation=robot,
                target_link_name="index_tip",
            )

            ipc_world.register_constraint(
                ConstraintType.PRIM_IPC_STATIC,
                ipc_object=bench_ipc,
            )

            ipc_world.register_constraint(
                ConstraintType.IPC_IPC,
                ipc_object_a=cable, ipc_object_b=plug,
                vertex_pairs=[[0, 42], [-1, 17]],
            )

            ipc_world.register_constraint(
                ConstraintType.PRIM_IPC_DYNAMIC,
                ipc_object=cable,
                vertex_indices=[0, -1],
                usd_prims=[connector_1, connector_2],
            )
        """

        dispatch = {
            ConstraintType.ARTICULATION_IPC: self.__register_articulation_ipc,
            ConstraintType.PRIM_IPC_STATIC: self.__register_prim_ipc_static,
            ConstraintType.IPC_IPC: self.__register_ipc_ipc,
            ConstraintType.IPC_FIXEDJOINT: self.__register_ipc_fixedjoint,
            ConstraintType.PRIM_IPC_DYNAMIC: self.__register_prim_ipc_dynamic,
        }
        handler = dispatch.get(constraint_type)
        if handler is None:
            raise ValueError(f"Unknown constraint type: {constraint_type}")
        return handler(**kwargs)

    def remove_constraint(self, handle):
        """Release a constraint returned by ``register_constraint`` (``IPC_IPC``
        or ``IPC_FIXEDJOINT``). Calls the release closure, which sets
        ``is_constrained`` to 0; the backend re-reads it on the next ``step()``.

        Parameters
        ----------
        handle : callable
            The release closure returned by ``register_constraint``.
        """

        handle()

    def __register_articulation_ipc(
        self,
        ipc_object: IPCObject,
        target_articulation: Articulation,
        target_link_name: str,
        offset: np.ndarray = None,
    ):
        """Articulation --> IPC: drive IPC constraint from articulation link.
        IPC object follows the link as it moves.
        Meant for objects to be driven by articulation but still simulated in IPC.
        Registers an animator callback that reads the world pose of an
        articulation link every step and writes it to the IPC rigid/soft
        body constraint (``aim_transform`` / ``aim_position``).

        Parameters
        ----------
        ipc_object : IPCObject
            The ``IPCObject`` whose surrogate mesh will be updated from ``Articulation``.
        target_articulation : Articulation
            The articulation to which the ``IPCObject`` is linked.
        target_link_name : str
            The name of the link in the articulation to which the ``IPCObject`` is linked.
        offset : np.ndarray
            Offset from the link frame to place the surrogate mesh (default is no offset).

        Examples
        --------
            ipc_world.register_surrogate_update(
                ipc_object=finger_ipc,
                target_articulation=robot,
                target_link_name="index_tip",
            )
        """

        if offset is None:
            offset = np.array([0.0, 0.0, 0.0])

        def surrogate_update_callback(
            info: Animation.UpdateInfo,
        ):
            """Callback to update surrogate mesh from USD mesh."""
            ipc_object.surrogate_mesh.update_surrogate_mesh_from_usd(
                target_articulation,
                target_link_name,
                info,
                offset,
            )

        self.scene.animator().insert(
            ipc_object.surrogate_mesh.ipc_scene_object, surrogate_update_callback
        )
        omni.log.info(
            f"{self.__log_str_id}registering surrogate update callback for "
            f"obj_{ipc_object.surrogate_mesh.mesh_id}"
        )

    def __register_prim_ipc_static(
        self,
        ipc_object: IPCObject,
        usd_prim=None,
        vertices=None,
    ):
        """Prim ---> IPC: pin IPC rigid body in place.
        Registers an animator callback that constrains the IPC rigid body
        every step.
        Meant for static objects that should not move in the simulation.
        If no ``usd_prim`` passed, pins at the object's initial pose (static).
        If a ``usd_prim`` passed, reads the prim's world transform each step,
        IPC follows if the prim moves.

        Parameters
        ----------
        ipc_object : IPCObject
            The rigid-body ``IPCObject`` to constrain.
        usd_prim : Optional USD prim (Xformable)
            If provided, the IPC object will track this prim's world transform.

        Examples
        --------
            ipc_world.register_fixed_constraint(bench_ipc)  # static

            ipc_world.register_fixed_constraint(obj_ipc, usd_prim=prim)
        """
        mesh = ipc_object.surrogate_mesh
        if (
            usd_prim is None
            and self._time == 0.0  # libuipc reads is_fixed at init only
            and isinstance(ipc_object.material_constitution, RigidBodyConstitution)
        ):  # static affine body: fixed, i.e. out of the solve, no callback
            view(mesh.geo_slot.geometry().instances().find("is_fixed"))[0] = 1
            return
        # capture the initial 4x4 transform (used when no usd_prim)
        init_transform = np.eye(4, dtype=np.float64)
        # pylint: disable=protected-access
        # protected access disabled for convention read out
        init_transform[:3, :3] = (
            mesh._IPCMesh__get_rotation_matrix().T
        )  # row-->col convention
        # pylint: enable=protected-access
        init_transform[:3, 3] = np.array(mesh.pos)

        def fixed_constraint_callback(
            info: Animation.UpdateInfo,
        ):
            """Callback to apply fixed constraint."""

            # pylint: disable=protected-access
            # protected access disabled for constraint callback
            ipc_object.surrogate_mesh.apply_fixed_constraint(
                info, init_transform, usd_prim, vertices
            )

        self.scene.animator().insert(
            ipc_object.surrogate_mesh.ipc_scene_object, fixed_constraint_callback
        )
        mode = "tracking USD prim" if usd_prim else "static"
        omni.log.info(
            f"{self.__log_str_id}registering fixed constraint ({mode}) for "
            f"obj_{ipc_object.surrogate_mesh.mesh_id}"
        )

    def __register_ipc_ipc(
        self,
        ipc_object_a: IPCObject,
        ipc_object_b: IPCObject,
        vertex_pairs: list,
        kappa: float = None,
        b_local_points: np.ndarray = None,
    ):
        # pylint: disable=too-many-locals, too-many-arguments, too-many-positional-arguments
        """IPC <---> IPC binding.

        If:
        - ``kappa is None`` (default): pin object A's vertices to object B's
          world positions via A's ``SoftPositionConstraint``, refreshed each
          step so A tracks B as it moves (B is the anchor). Releasable; returns
          a release callable for ``remove_constraint``.
        - ``kappa`` given: stitch the pairs via ``SoftVertexStitch`` with that
          stiffness. Not releasable (kappa is baked at init); returns ``None``.

        Parameters
        ----------
        ipc_object_a : IPCObject
            First IPC object.
        ipc_object_b : IPCObject
            Second IPC object.
        vertex_pairs : list
            Pairs of vertex indices ``[[idx_a, idx_b], ...]`` where ``idx_a`` is a vertex index
            in object A and ``idx_b`` in object B.
        kappa : float, optional
            ``SoftVertexStitch`` stiffness. Omit (``None``) to get a releasable
            ``SoftPositionConstraint`` pin instead.
        b_local_points : np.ndarray, optional
            Points ``(N, 3)`` in object B's local (rest) frame, one per pair. If given
            (releasable pin only, B an affine body), each object A vertex follows its
            point on B instead of the vertex ``idx_b``, so A can be pinned where B has
            no vertex. Ignored with ``kappa``.

        Examples
        --------
            ipc_world.register_vertex_stitch(
                cable, plug,
                vertex_pairs=[[0, 42], [-1, 17]],
            )   # pin cable endpoints to plug vertices
        """
        pairs = np.array(vertex_pairs, dtype=np.int32)

        geo_a = ipc_object_a.surrogate_mesh.geo_slot.geometry()
        geo_b = ipc_object_b.surrogate_mesh.geo_slot.geometry()
        n_a = np.array(geo_a.positions().view()).reshape(-1, 3).shape[0]
        n_b = np.array(geo_b.positions().view()).reshape(-1, 3).shape[0]
        pairs[pairs[:, 0] < 0, 0] += n_a  # resolve negative indices
        pairs[pairs[:, 1] < 0, 1] += n_b

        if kappa is not None:
            # SoftVertexStitch: real stiffness, baked at init (not releasable)
            svs = SoftVertexStitch()
            stitch_geo = svs.create_geometry(
                (
                    ipc_object_a.surrogate_mesh.geo_slot,
                    ipc_object_b.surrogate_mesh.geo_slot,
                ),
                pairs,
                kappa=kappa,
            )
            stitch_obj = self.scene.objects().create(
                f"stitch_{ipc_object_a.surrogate_mesh.mesh_id}"
                f"_{ipc_object_b.surrogate_mesh.mesh_id}"
            )
            stitch_obj.geometries().create(stitch_geo)
            omni.log.warn(
                f"{self.__log_str_id}IPC_IPC stitch with kappa={kappa} uses "
                f"SoftVertexStitch and cannot be released; returning no handle. "
                f"Omit kappa to get a releasable constraint."
            )
            omni.log.info(
                f"{self.__log_str_id}registered vertex stitch between "
                f"obj_{ipc_object_a.surrogate_mesh.mesh_id} and "
                f"obj_{ipc_object_b.surrogate_mesh.mesh_id} "
                f"pairs={pairs.tolist()} kappa={kappa}"
            )
            return None

        # pin each obj A vertex to obj B's live world position (B is the anchor);
        # refreshed each step so A tracks B as it moves
        idx_pairs = [(int(a), int(b)) for a, b in pairs]

        def update():
            geo_b_live = ipc_object_b.surrogate_mesh.get_geometry()
            tf = np.array(geo_b_live.transforms().view())[0]
            if b_local_points is None:
                live_b = np.array(geo_b_live.positions().view()).reshape(-1, 3)
                live_b = live_b[[b for _, b in idx_pairs]]
            else:  # follow these points of B, not its vertices
                live_b = np.reshape(b_local_points, (-1, 3))
            live_b = live_b @ tf[:3, :3].T + tf[:3, 3]
            aim_pos = geo_a.vertices().find("aim_position")
            is_const = geo_a.vertices().find("is_constrained")
            for (a, _), target in zip(idx_pairs, live_b):
                view(aim_pos)[a] = target.reshape(3, 1)
                view(is_const)[a] = 1

        self._dynamic_ipc_updates.append(update)

        omni.log.info(
            f"{self.__log_str_id}registered releasable stitch between "
            f"obj_{ipc_object_a.surrogate_mesh.mesh_id} and "
            f"obj_{ipc_object_b.surrogate_mesh.mesh_id} "
            f"pairs={pairs.tolist()}"
        )

        def release():
            if update in self._dynamic_ipc_updates:
                self._dynamic_ipc_updates.remove(update)
            is_c = geo_a.vertices().find("is_constrained")
            for a, _ in idx_pairs:
                view(is_c)[a] = 0

        return release

    def __register_ipc_fixedjoint(
        self,
        ipc_object_a: IPCObject,
        ipc_object_b: IPCObject,
        strength_ratio: float = 100.0,
    ):
        """IPC <---> IPC weld (releasable).
        Pin object A's affine instance to its initial pose via
        ``SoftTransformConstraint``, with object B as the (typically static)
        anchor. Returns a release callable that ``remove_constraint`` invokes to
        drop object A mid-sim. Both operands must be affine bodies
        (``RigidBodyConstitution``).

        Parameters
        ----------
        ipc_object_a : IPCObject
            First affine-body IPC object.
        ipc_object_b : IPCObject
            Second affine-body IPC object.
        strength_ratio : float
            Not applied; the soft-pin strength comes from the object's
            constitution. Overwriting the instance ``strength_ratio`` here
            destabilizes the solve.

        Raises
        ------
        IPCConstraintTypeException
            If either object is not an affine body.

        Examples
        --------
            ipc_world.register_constraint(
                ConstraintType.IPC_FIXEDJOINT,
                ipc_object_a=connector, ipc_object_b=socket,
            )
        """
        for obj in (ipc_object_a, ipc_object_b):
            if not isinstance(obj.material_constitution, RigidBodyConstitution):
                raise IPCConstraintTypeException(
                    f"IPC_FIXEDJOINT requires affine-body operands "
                    f"(RigidBodyConstitution), got "
                    f"{type(obj.material_constitution).__name__} for "
                    f"obj_{obj.surrogate_mesh.mesh_id}"
                )

        mesh = ipc_object_a.surrogate_mesh
        geo = mesh.geo_slot.geometry()
        init_transform = np.array(geo.transforms().view())[0]
        view(geo.instances().find("aim_transform"))[0] = init_transform
        view(geo.instances().find("is_constrained"))[0] = 1

        omni.log.info(
            f"{self.__log_str_id}registered releasable weld pinning "
            f"obj_{ipc_object_a.surrogate_mesh.mesh_id} to its initial pose "
            f"(anchored to obj_{ipc_object_b.surrogate_mesh.mesh_id}) "
            f"strength_ratio={strength_ratio}"
        )

        def release():
            view(geo.instances().find("is_constrained"))[0] = 0

        return release

    def __register_prim_ipc_dynamic(
        self,
        ipc_object: IPCObject,
        vertex_indices: Union[int, List[int]],
        usd_prims: Union[object, List[object]],
    ):
        """Prim(s) <--> IPC binding.
        Pins vertices of an IPC object to USD prim(s) via ``SoftPositionConstraint``,
        updates constraint targets each step to follow the prim(s) as they move.
        Meant for dynamic objects that should follow USD but still be simulated in IPC.
        Registers an animator callback that each step:
        1. Reads USD prim world positions and sets them as ``aim_position``
           on IPC vertices (USD drives IPC via soft constraint).
        2. Reads IPC vertex positions and writes them to USD prim
           translations (IPC drives USD).

        Requires that the object's constitution includes
        ``SoftPositionConstraint`` (cables, ``NeoHookean``, etc.).

        Parameters
        ----------
        ipc_object : IPCObject
            The IPC object whose vertices to bind.
        vertex_indices : Union[int, List[int]]
            Vertex index or list of indices to bind.  Negative indices are supported.
        usd_prims : Union[object, List[object]]
            USD prim(s) to bind. Must match length of ``vertex_indices`` (1:1 mapping).

        Examples
        --------
            ipc_world.register_vertex_prim_binding(
                cable, [0, -1], [connector_1_prim, connector_2_prim]
            )  # bind cable endpoints to two connector prims
        """

        indices = (
            vertex_indices
            if isinstance(vertex_indices, (list, tuple))
            else [vertex_indices]
        )
        prims = usd_prims if isinstance(usd_prims, (list, tuple)) else [usd_prims]
        if len(prims) != len(indices):
            raise ValueError(
                f"usd_prims length ({len(prims)}) must match "
                f"vertex_indices length ({len(indices)})."
            )

        def vertex_prim_binding_callback(
            info: Animation.UpdateInfo,
        ):
            ipc_object.surrogate_mesh.bind_vertices_to_prims(
                info,
                prims,
                indices,
            )

        self.scene.animator().insert(
            ipc_object.surrogate_mesh.ipc_scene_object, vertex_prim_binding_callback
        )
        omni.log.info(
            f"{self.__log_str_id}registering bidirectional vertex-prim binding for "
            f"obj_{ipc_object.surrogate_mesh.mesh_id} "
            f"vertices={indices} prims={len(prims)}"
        )

    def set_friction(
        self,
        friction_rate: float,
        obj_a: IPCObject = None,
        obj_b: Union[IPCObject, str] = None,
    ):
        """Set the friction coefficient, applied at the first ``step`` (before init).
        Raises ``RuntimeError`` if ``step`` already been called at least once, or if
        the generic friction is set twice.

        +-----------+-----------+----------------------------------------------+
        | obj_a     | obj_b     | Friction                                     |
        +===========+===========+==============================================+
        | None      | None      | Generic, any other pair (only once)          |
        +-----------+-----------+----------------------------------------------+
        | IPCObject | None      | ``obj_a`` against everything (geometric mean |
        |           |           | if both objects are set this way)            |
        +-----------+-----------+----------------------------------------------+
        | IPCObject | IPCObject | Between ``obj_a`` and ``obj_b`` only         |
        +-----------+-----------+----------------------------------------------+

        Pairs override objects, objects override the generic friction; pairs in
        ``contact_exclusions`` stay disabled.

        Parameters
        ----------
        friction_rate : float
            The friction coefficient.
        obj_a : IPCObject, optional
            The object (default is ``None``, i.e., the generic friction).
        obj_b : IPCObject or str, optional
            The object in contact with ``obj_a``, or ``IPCWorld.GROUND`` for the ground
            plane (default is ``None``, i.e., ``obj_a`` against everything).
        """

        if self._time != 0.0 or (obj_a is None and self._friction[None] is not None):
            raise RuntimeError(f"{self.__log_str_id}set_friction: once, before init")
        if obj_b is None:
            self._friction[obj_a] = friction_rate  # generic (None) or one object
        else:
            self._friction_pairs.append((obj_a, obj_b, friction_rate))

    def __apply_friction(self):
        """Internal application of the friction set by ``set_friction``, before init."""

        ct, res = self.scene.contact_tabular(), self.config.resistance
        if (mu0 := self._friction.pop(None)) is not None:
            ct.default_model(mu0, res)
        objs, elems = self._friction, {}  # elems: own element per object / ground
        for o in [*objs, *(o for p in self._friction_pairs for o in p[:2])]:
            if o not in elems:
                elems[o] = ct.create(f"friction_{len(elems)}")
                s = self._ground_slot if o == self.GROUND else o.surrogate_mesh.geo_slot
                elems[o].apply_to(s.geometry())  # scene copy, read by world.init

        def elem(o):
            return elems.get(o, self._exclusion_elems.get(id(o), self.default_contact))

        groups = [g for g in self._contact_exclusions if len(g) >= 2]
        for a, b in ((a, b) for g in groups for a in g for b in g):  # keep exclusions
            ct.insert(elem(a), elem(b), 0.0, res, False)
        each = [
            (a, b, mu if b is a or b not in objs else (mu * objs[b]) ** 0.5)
            for a, mu in objs.items()
            for b in [*self.objs, self.GROUND]
        ]
        for a, b, mu in each + self._friction_pairs:
            if not any(a in g and b in g for g in groups):
                ct.insert(elem(a), elem(b), mu, res, True)

    def step(self):
        """Advance the surrogate physics simulation by one time step.
        Raises ``IPCWorldValidationError``: If the world fails IPC sanity checks on first step.
        """

        if self._time == 0.0:
            self.__apply_friction()
            self.world.init(self.scene)

            # verify world init
            cont_sys = self.world.features().find(ContactSystemFeature)
            if cont_sys is None:
                err_msg = (
                    f"{self.__log_str_id}IPCWorld failed sanity check. "
                    "Check logs for details. Possible causes:\n"
                    "  - Mesh intersects with the ground (half plane)\n"
                    "  - Mesh self-intersection (elements too close, distance < thickness)\n"
                    "  - Inverted/degenerate elements (non-positive volume)\n"
                    "  - For fabric/shell: try reducing 'thickness' parameter\n"
                    "See ./sanity_check/ folder for diagnostic mesh files."
                )
                omni.log.error(err_msg)
                raise IPCWorldValidationError(err_msg)

            omni.log.info(
                f"{self.__log_str_id}IPCWorld initialized with {len(self.objs)} objects"
            )

        self._time += self.config.dt

        # pylint: disable=protected-access
        # protected access disabled for optimization (cachings)
        IPCMesh._articulation_pose_cache.clear()  # invalidate cached poses
        for update in self._dynamic_ipc_updates:  # refresh IPC_IPC pin targets
            update()
        self.world.advance()
        self.world.retrieve()

        for ipc_obj in self.objs:
            # update USD mesh from (one-step-advanced) surrogate mesh
            ipc_obj.update_usd_mesh_from_surrogate()
