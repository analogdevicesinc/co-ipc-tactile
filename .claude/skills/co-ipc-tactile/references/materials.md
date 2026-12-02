# Materials

Named entries in
`src/adi_sensors/tactile/surrogate_physics/ipc/constitutions/default_constitutions.yaml`, loaded
with `load_constitution(name)`.

## List them

```python
from adi_sensors.tactile.surrogate_physics.ipc.constitutions import constitution_factory

for name, mat in constitution_factory.load_constitutions_yaml().items():
    print(f"{name:40s} {mat['constitutive_model']:12s} {mat['properties']}")
```

## Models (SI units)

| Model | Required properties | Use |
|---|---|---|
| `NeoHookean` | `mass_density`, `youngs_modulus`, `poisson_ratio`, `strength_rate` | soft solids, pads |
| `RigidBody` | `mass_density`, `kappa` | rigid objects, connectors |
| `Fabric` | `mass_density`, `youngs_modulus`, `poisson_ratio`, `thickness`, `bending_stiffness` | shells |
| `Cable` | `mass_density`, `kappa`, `thickness`, `bending_stiffness`, `strength_rate` | 1D cables |

Missing fields raise `ConstitutionValidationError`. `strength_rate` is the stiffness of the
driving constraint (`ARTICULATION_IPC`, pins). `RigidBodyProperties.strength_ratio` is a tuple,
code only: the YAML loader converts everything to `float`.

## Add one

In the YAML (used by name, e.g. `CableCfg.material`; picked up with `pip install -e .`):

```yaml
stiff_cable:
  constitutive_model: Cable
  properties:
    mass_density: 1330
    kappa: 1e9
    thickness: 0.005
    bending_stiffness: 5e7
    strength_rate: 1000.0
```

Or in code, for one-offs (not for `CableCfg`, which takes a name):

```python
soft_pad = NeoHookeanConstitution(
    NeoHookeanConstitution.NeoHookeanProperties(
        mass_density=1000.0, youngs_modulus=5e4, poisson_ratio=0.45, strength_rate=5000.0
    )
)
```

Do not rename or change existing entries without asking, scripts depend on them. Keep `yamllint`
happy.

## Tune

- softer pad, more taxels: lower `youngs_modulus` (`poisson_ratio` < 0.5);
- cable: `kappa` stretch, `bending_stiffness` bending, larger `thickness` means fewer segments;
- fabric failing the sanity check: lower `thickness`.

Then `pytest tests/unit/adi_sensors/tactile/surrogate_physics/test_constitutions`.
