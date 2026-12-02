# Install

Commands are in `docs/src/INSTALL.md`; follow it step by step. `README.md` has an older copy, do
not use it. Ask before any `sudo`.

## Preflight

```bash
uname -s; nvidia-smi; cmake --version; nvcc --version; gcc --version
```

Stop on non-Linux or without an NVIDIA GPU. Compare versions with the INSTALL.md table.

## Pick the path

Ask the user which variant of step 1: a **new environment** (uv venv, installs Isaac Sim / Lab
too) or an **existing environment** that already has Isaac Sim / Lab (only LibUIPC and this
package are added).

In both cases, at the LibUIPC step:

- clone and compile it first (INSTALL.md "Compiling LibUIPC", in `~/libuipc`), then install
  the built `uipc` (`cd ~/libuipc/build/python && pip install .`) rather than exporting
  `PYTHONPATH` / `LD_LIBRARY_PATH`;
- do not use the precompiled `pyuipc` package (Ubuntu 22.04 only, not tested with this repo).

`ssh-add` passphrase keys first, otherwise git / uv hang.

## Check each step

| After | Check |
|---|---|
| venv | `which python` points into the venv |
| Isaac Sim / Lab | `pip show isaacsim isaaclab` lists `6.2.0.0` and `3.0.0` |
| before LibUIPC | `git -C ~/libuipc describe --tags` is `v0.0.29` |
| LibUIPC | `python ~/libuipc/python/uipc_info.py` runs |
| `pip install -e .` | `python -c "import adi_sensors.tactile"` |

LibUIPC must be built against the venv's Python (the one Isaac Sim runs in): configure with
`-DUIPC_PYTHON_EXECUTABLE_PATH=$(which python)`. With a mismatch it builds, but
`import uipc` fails in Isaac Sim.

Isaac Lab 3.x already installed in the venv: keep it, skip the `3.0.0` check.

Build errors: INSTALL.md "Troubleshooting" only, no other CMake flags.

## Verify

```bash
pytest tests/  # mocks Isaac and LibUIPC, no GPU
cd .claude/skills/co-ipc-tactile/scripts
python tactile_on_link.py --steps 300
```

Both pads should print non-zero contact forces once the gripper closes (~frame 60).

Developers: `pre-commit install`.
