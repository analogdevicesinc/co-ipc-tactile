<picture>
  <source media="(prefers-color-scheme: dark)" srcset="static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="static/logo/coipctactile_logo_tiny.png">
</picture>

# IPC & LibUIPC

CO-IPC-Tactile uses **Incremental Potential Contact (IPC)** as its contact
solver, through the [LibUIPC](https://github.com/spiriMirror/libuipc) library.
IPC treats contact as *optimization*: every timestep minimizes an incremental
potential whose log-barrier makes interpenetration infinitely costly, so states
stay intersection- and inversion-free.

Furthermore, IPC reports the actual contacts between contact primitives in
simulation, without further simplifications; so reported contacts are provably
the ones happening between meshes subject to contacts and forces in
simulation.

## Mechanism

- Each step solves an unconstrained minimization of the **incremental potential**
  by projected Newton.
- A **log-barrier** on contact distance diverges as gaps close, guaranteeing
  intersection-free states.
- **Continuous collision detection** filters the line search, keeping every
  iterate penetration- and inversion-free.

## Key equations

Incremental potential (inertia + elasticity + contact barrier):

$$
E = \tfrac{1}{2}(x - \tilde{x})^{\top} M (x - \tilde{x}) + h^2 \Psi + \kappa \sum b(d)
$$

Log-barrier energy, diverging as the gap $d \to 0$ (for $0 < d < \hat{d}$):

$$
b(d) = -(d - \hat{d})^2 \ln\!\left(\frac{d}{\hat{d}}\right)
$$

Projected-Newton step on a symmetric positive-definite (SPD) Hessian, solved by
preconditioned conjugate gradient (PCG):

$$
H\,\Delta x = -\nabla E
$$

where:

- $x$ are the vertex positions and $\tilde{x}$ the inertial (predicted) positions;
- $M$ is the mass matrix and $h$ the timestep;
- $\Psi$ is the elastic potential (from the material constitution);
- $\kappa$ is the barrier stiffness and $b(d)$ the log-barrier over the contact
  distance $d$;
- $\hat{d}$ is the barrier activation distance (contact is active for $d < \hat{d}$);
- $H$ is the SPD Hessian and $\nabla E$ the gradient of the incremental potential.

### Key equations in the code

The `IPCWorld.WorldConfig` exposes the solver knobs directly:

| Symbol | Meaning | `WorldConfig` field |
|--------|---------|---------------------|
| $\hat{d}$ | barrier activation distance | `d_hat` |
| $\kappa$ | contact barrier stiffness / resistance | `resistance` |
| $h$ | timestep | `dt` |
| $\Psi$ | material elasticity | the object's constitution |
| PCG | linear solve for $H\,\Delta x = -\nabla E$ | `solver`, `linear_tol_rate` |
| Newton | outer iterations | `newton_max_iter`, `newton_velocity_tol` |

```python
config = IPCWorld.WorldConfig(
    dt=1 / 60.0,          # h
    d_hat=1e-4,           # contact activation distance
    resistance=1e11,      # barrier stiffness
    friction_rate=0.5,
    newton_max_iter=1024,
    engine="cuda",
)
ipc_world = IPCWorld(objs=[my_object], config=config)
```

Elasticity $\Psi$ comes from the object's **constitution** (see the constitutions
module), e.g. a `NeoHookean` solid, a `Fabric` shell, or a `Cable` rod. Attach
one when you build an `IPCObject`:

```python
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import load_constitution
from adi_sensors.tactile.surrogate_physics.ipc.ipcobject import IPCObject

ipc_obj = IPCObject(usd_mesh=usd_mesh, constit=load_constitution("tactile_sensor_pad"))
```

Because contact is resolved from **barrier energy on mesh primitives**, the
reported contacts carry primitive-level type labels (point-triangle, edge-edge,
etc.); see [Contact Model](CONTACT_MODEL.md) and `ContactResult.contact_types`.
