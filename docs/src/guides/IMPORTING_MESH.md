<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="../static/logo/coipctactile_logo_tiny.png">
</picture>

# Importing a mesh

This page describes how to port an arbitrary USD mesh (already present in
a scene) into an IPC (surrogate-physics) object, attach it to
some construct in the scene (e.g. a robot articulation, so that you read the
tactile output at the end effector of a robotic arm) and read the reported
tactile contact forces.

For a complete example see the demo builders,
[`demo/builders.py`](https://github.com/analogdevicesinc/co-ipc-tactile/tree/main/demo/builders.py).

## Import the USD mesh from a prim

Use `import_usd_mesh_from_prim` to clone a mesh out of the USD stage and wrap it
in a `USDMesh`. Point it at the parent prim path and the child prim that holds
the geometry.

```python
from adi_sensors.tactile.surrogate_physics.usd.usdmesh import import_usd_mesh_from_prim
import numpy as np

usd_mesh = import_usd_mesh_from_prim(
    source_prim_path="/World/my_asset",   # parent prim to search under
    child_name="MyMeshPart",              # descendant prim holding the geometry
    pos=np.array([0.0, 0.0, 0.1]),        # world position
    quat=np.array([1.0, 0.0, 0.0, 0.0]),  # orientation (w, x, y, z)
)
```

### Identify OpenUSD paths

`source_prim_path` is an ancestor prim to search under, and `child_name` is the
name of a descendant prim that holds the mesh geometry. The importer descends
into that prim and clones the first `Mesh` that has points.

For example, given a USD layer like this (abbreviated from
[`ethernet.usda`](https://github.com/analogdevicesinc/co-ipc-tactile/blob/main/demo/assets/ethernet.usda)):

```text
def Xform "root"
{
    def Xform "connector_a"         # this is source_prim_path = "/root/connector_a"
    {
        def Mesh "rj45"             # and this child_name = "rj45" (physical geom here)
        {
            float3[] extent = [(-0.0418, -0.007, -0.0076), (0, 0.007, 0.0076)]
            int[] faceVertexCounts = [3, 3, 3, ...]
            int[] faceVertexIndices = [0, 1, 2, ...]
            point3f[] points = [...]
        }
    }
    def Xform "connector_b" { ... }
}
```

> We strongly recommend you use USDA to store your OpenUSD scenes, so that you can
> identify the correct hierarchy on the fly!

Given the above USDA slice, you import it with:

```python
usd_mesh = import_usd_mesh_from_prim(
    source_prim_path="/root/connector_a",
    child_name="rj45",
)
```

## Add a material constitution

The constitution decides how the object behaves physically. Four families exist as of now:

| Constitution | Use for |
|--------------|---------|
| `NeoHookean` | soft/deformable solids (gels, sensor pads) |
| `RigidBody`  | rigid objects (tables, links) |
| `Fabric`     | thin shells (carpets, cloth) |
| `Cable`      | 1D flexible (cables, ropes) |

The easiest way is to load a preset from YAML with `load_constitution`:

```python
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import load_constitution

constit = load_constitution("tactile_sensor_pad")   # e.g. soft sensor material
```

Available presets include `pvc`, `tactile_sensor_pad`, `tactile_carpet`,
`finger_link`, `soft_rubber`, `soft_bunny`, `wood`, and
`pvc_cable_hookeanspring_kirchhoff` but feel free to add a different constitution
preset for your specific needs.

## Create the IPCObject

Wrap the USD mesh and the constitution in an `IPCObject`. Construction
automatically volumetrizes the surface mesh (via wildmeshing) into an IPC
surrogate mesh.

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject

ipc_obj = IPCObject(usd_mesh=usd_mesh, constit=constit)
```

`IPCObject` auto-volumetrizes the USD surface with wildmeshing, which works well
for many meshes (especially if irregular) but not all.
In some cases you want to skip the automatic USD-to-IPC tetrahedralization
altogether to save time, or fine-tune it manually. This happens especially for
difficult geometry. You can skip wildmeshing and volumetrize
the mesh with an external mesher (e.g. [fTetWild](https://github.com/wildmeshing/fTetWild)
or [Gmsh](https://gmsh.info/)) and import the resulting volumetric (`.msh`) mesh
directly as an `IPCMesh`, then pass it as `surrogate_mesh`:

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipcmesh import IPCMesh

# load a pre-volumetrized tetrahedral mesh instead of wildmeshing a USD surface
ipc_mesh = IPCMesh(file_path="my_mesh_vol.msh", constit=constit)
ipc_obj = IPCObject(surrogate_mesh=ipc_mesh, constit=constit)
```

You can also bind an externally tetrahedralized mesh to an **existing** USD prim
by passing both. IPC still uses your `.msh` (wildmeshing is skipped), while
rendering and per-frame write-back target your USD surface:

```python
usd_mesh = import_usd_mesh_from_prim(source_prim_path="/root/connector_a", child_name="rj45")
ipc_mesh = IPCMesh(file_path="my_mesh_vol.msh", constit=constit)

ipc_obj = IPCObject(usd_mesh=usd_mesh, surrogate_mesh=ipc_mesh, constit=constit)
```

> When a `surrogate_mesh` is provided, wildmeshing is skipped and the `usd_mesh`
> argument controls rendering only:
>
> - **`surrogate_mesh` only** `IPCObject` auto-creates an empty `USDMesh` (using
>   the surrogate mesh's pose) and re-syncs it each frame from the volumetric mesh's
>   extracted surface.
> - **`usd_mesh` + `surrogate_mesh`** rendering and write-back target the existing
>   USD prim you pass in.
>
> Passing `usd_mesh` alone is the from-USD-surface path, where wildmeshing generates
> the volumetric mesh for you.

## Build the IPC world

Collect all your IPC objects and create the world:

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import IPCWorld

config = IPCWorld.WorldConfig(
    dt=1 / 60.0,
    d_hat=1e-3,          # contact activation distance (barrier d̂)
    friction_rate=0.5,
    resistance=1e9,      # contact barrier stiffness (κ)
    log_level="info",
)

ipc_world = IPCWorld(objs=[ipc_obj], config=config)
```

`IPCWorld` also accepts `contact_exclusions` (a list of object pairs whose mutual
contact is disabled) and `constitutions` (constitution types to pre-register). See
[IPC & LibUIPC](../IPC.md) for how the `WorldConfig` knobs map to the solver math.

## Add constraints

Use `register_constraint` with a `ConstraintType` to anchor the object.

For a mesh that needs to follow a robot articulation (like a tactile sensor) on an
end-effector, use:

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import ConstraintType
import numpy as np

# (a) Follow a robot articulation link
ipc_world.register_constraint(
    ConstraintType.ARTICULATION_IPC,
    ipc_object=sensor_ipc,
    target_articulation=robot,             # an isaaclab Articulation
    target_link_name="panda_leftfinger",
    offset=np.array([0.0, 0.0, 0.038]),    # offset in the link frame
)
```

For an object that doesn't move (like a desk top) use `PRIM_IPC_STATIC`. The body
is held at its initial pose:

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipcworld import ConstraintType

# (b) Fixed constraint held in place
ipc_world.register_constraint(
    ConstraintType.PRIM_IPC_STATIC,
    ipc_object=desktop_ipc,
)
```

For an object that moves by pinning specific vertices to prims
(e.g. a cable whose endpoints attach to connectors), use `PRIM_IPC_DYNAMIC`. This
binds individual vertices to prims bidirectionally and the prim drives those
vertices and the vertices write back to the prim:

```python
# (c) Mobile constraint: pin specific vertices to moving prims
ipc_world.register_constraint(
    ConstraintType.PRIM_IPC_DYNAMIC,
    ipc_object=cable_ipc,
    vertex_indices=[0, -1],                # e.g. the two endpoints
    usd_prims=[connector_a_prim, connector_b_prim],   # 1:1 with vertex_indices
)
```

> This requires a constitution with a `SoftPositionConstraint` (cables,
> `NeoHookean`, ...).

The remaining constraint type is `ConstraintType.IPC_IPC` (stitch two IPC objects
together via `vertex_pairs`).

## Read the tactile output

Create an `IPCTactile` for the sensor object, then call
`extract_contact_forces` each frame. It returns a `ContactResult`.

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipctactile import IPCTactile

tactile = IPCTactile(ipc_world, ipc_obj)

contact = tactile.extract_contact_forces(
    local_coords=True,          # express forces in the sensor frame
    exclude_self_contact=True,
)
```

`ContactResult` fields:

| Field | Type | Meaning |
|-------|------|---------|
| `in_contact` | `bool` | whether any contact exists |
| `magnitudes` | `(N,)` | force magnitudes (N) |
| `forces` | `(N, 3)` | force vectors (N) |
| `positions` | `(N, 3)` | contact positions |
| `contact_types` | `(N,)` | labels like `"PT+N"`, `"EE+F"` |

## (Optional) Visualize tactile output

`TactileViz` opens an Omniverse UI window that renders the sensor's contact
forces as a 2D heatmap (red = high, blue = low).
It can also overlay the contact-patch contour and (per-cell) force vectors.
Hovering a cell shows the IPC contact type.
Rendering it every frame can lower simulation FPS; disable it when not required.

```python
from adi_sensors.tactile.tactileviz import TactileViz

viz = TactileViz(mesh_width=0.035, mesh_height=0.025, title="My Sensor")
viz.update(contact)   # call every frame with the latest ContactResult
```

Key params:

| Parameter | Meaning |
|-----------|---------|
| `mesh_width`, `mesh_height` | Pad size in m |
| `grid_cols`, `grid_rows` | Heatmap resolution (default `32 x 32`) |
| `position_axes` | Which two position axes map to (columns, rows); default `(0, 2)` (= X, Z) |
| `title` | Window title |
| `show_contour` | Draw the contact-patch outline (default `True`) |
| `show_vectors` | Draw per-cell force vectors (default `False`) |
| `obj_center` | 2D centre offset; leave `(0, 0)` when using `local_coords=True` |

Call `viz.update(contact)` each frame with the latest `ContactResult`.

## Per-frame loop

Finally, here is an example of a per-frame loop you would have in Isaac Lab with
IPC in co-simulation.

```python
while simulation_app.is_running():
    isaac_sim.step()        # advance Isaac physics (PhysX / Newton)
    robot.update(dt)        # refresh articulation buffers
    ipc_world.step()        # advance the IPC simulation by dt

    contact = tactile.extract_contact_forces(local_coords=True)
    viz.update(contact)
```
