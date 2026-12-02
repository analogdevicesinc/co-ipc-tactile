<picture>
  <source media="(prefers-color-scheme: dark)" srcset="static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="static/logo/coipctactile_logo_tiny.png">
</picture>

# Contact Model

A **contact model** is how the underlying physics in a simulator decides *when* two meshes touch,
*how* it resolves the resulting non-penetration and friction, and *what* forces it
reports back.
Different engines make different choices, which matter for the tactile sensing
we are modeling here, in terms of the contact force field (the magnitude, direction,
and location of every contact).

For instance, a contact model that only
reports a few contact points is faster, but doesn't produce good tactile
data.

This page compares the three contact models relevant to CO-IPC-Tactile:
PhysX's manifold contact, hydroelastic (pressure-field) contact, and IPC.

## Contact models compared

| | **PhysX manifold** | **Hydroelastic** | **IPC** |
|---|---|---|---|
| Solver | Rigid-body impulse (projected/temporal Gauss–Seidel, PGS/TGS) | Pressure-field compliant | Optimization / time integration for deformables |
| Contact is... | convex collisions with contact manifolds | intersection of two pressure fields | barrier potential on mesh primitives |
| Reported via | contact callbacks | integrated traction over a patch | barrier energy |
| Resolution | small persistent point set (~4/pair) | patch-based, smooth | per-primitive, mesh-resolution dependent |

## PhysX manifold

![PhysX manifold contact](static/img/manifold.gif)

Fast rigid-body contact: a small persistent set of contact points resolved with
velocity-level impulses.

- Narrow phase uses Gilbert–Johnson–Keerthi (GJK) for separation and the
  Expanding Polytope Algorithm (EPA) for penetration depth.
- A persistent manifold caches ~4 points per pair across frames.
- An iterative impulse solver (TGS/PGS) enforces non-penetration and friction.

$$
0 \le d_n \perp \lambda_n \ge 0 \qquad
\Delta v = M^{-1} J^{\top} \lambda \qquad
\lVert f_t \rVert \le \mu f_n
$$

(Signorini complementarity; impulses mapped to velocities; Coulomb friction cone.)
Good for rigid dynamics, but it under-reports contacts.

## Hydroelastic

![Hydroelastic contact](static/img/hydroelastic.gif)

Each body carries a precomputed scalar pressure field (zero on the surface,
rising inward); the contact surface is the patch where the two fields balance,
and traction is integrated over it for net wrench (no point spikes).

$$
p_0 = E\,\varepsilon \qquad p_A(x) = p_B(x) \qquad f = \int_S T\, dS
$$

It is smoother than manifold contact, but still not a deformable, primitive-accurate
force field.

## IPC

![IPC contact](static/img/ipc.gif)

Contact as optimization with a log-barrier that forbids interpenetration (see
[IPC & LibUIPC](IPC.md)):

$$
E = \tfrac{1}{2}(x-\tilde{x})^{\top} M (x-\tilde{x}) + h^2 \Psi + \kappa \sum b(d)
$$

This gives intersection-free, inversion-free, deformable contacts with forces
derived from barrier energy on individual mesh primitives.

## IPC contact reporting

`IPCTactile.extract_contact_forces` returns a `ContactResult` whose
`contact_types` label each contact by the mesh primitives involved and whether
it is a normal or friction force:

| Label | Meaning |
|-------|---------|
| `PT+N` / `PT+F` | Point–Triangle normal / friction |
| `EE+N` / `EE+F` | Edge–Edge normal / friction |
| `PP+N` / `PP+F` | Point–Point normal / friction |
| `PE+N` / `PE+F` | Point–Edge normal / friction |

```python
from adi_sensors.tactile.surrogate_physics.ipc.ipctactile import IPCTactile

tactile = IPCTactile(ipc_world, sensor_obj)
contact = tactile.extract_contact_forces(local_coords=True)

contact.in_contact      # bool
contact.magnitudes      # (N,) force magnitudes [N]
contact.forces          # (N, 3) force vectors [N]
contact.positions       # (N, 3) contact positions
contact.contact_types   # (N,) labels like "PT+N", "EE+F"
```

## Tactile mesh resolution

IPC reports forces *per mesh primitive*, so the tactile detail scales with the
resolution of the sensor pad's tet mesh. When meshing a pad (e.g. with `box_tets`,
see `.claude/skills/co-ipc-tactile/scripts/tactile_on_link.py`) the tet-volume
cap `max_volume` sets it: **smaller = finer** (more primitives, a richer force
field, but slower IPC steps), **larger = coarser** (fewer contacts, faster).
