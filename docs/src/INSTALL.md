<picture>
  <source media="(prefers-color-scheme: dark)" srcset="static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="static/logo/coipctactile_logo_tiny.png">
</picture>

# Installation

CO-IPC-Tactile depends on Isaac Sim / Isaac Lab and the external
[LibUIPC](https://github.com/spiriMirror/libuipc) contact solver (Linux, CUDA).
Tested with **Isaac Sim 6.2.0**, **Isaac Lab v3.0.0** (Python 3.12), and **LibUIPC**
`v0.0.29`.

The editable install uses Wildmeshing 2.0. With `use_input_for_wm=True`,
the simulator uses input-surface winding numbers and applies winding
correction when `correct_surface_orientation=True`. With
`use_input_for_wm=False`, TetWild computes winding numbers on its tracked
surface and repairs inconsistent winding on closed components internally.

1. **Set up Isaac Sim and Isaac Lab.** Pick one of the two.

   *New environment (uv-based).* Create a venv and install Isaac Sim, Isaac Lab
   and PyTorch (CUDA 13.0), pinned in `requirements.txt`. `requirements-overrides.txt`
   settles a `urllib3` pin on which Isaac Sim 6.2.0 and Isaac Lab 3.0.0 disagree:

   ```bash
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install --upgrade pip setuptools wheel
   uv pip install -r requirements.txt \
       --override requirements-overrides.txt \
       --index-strategy unsafe-best-match
   ```

   *Existing environment.* If you already have Isaac Sim and Isaac Lab (for instance
   in the environment of another ADI repository), activate it instead:

   ```bash
   source /path/to/your/venv/bin/activate
   ```

   Either way, check that Isaac Lab is there:

   ```bash
   python -c "import isaaclab; print('isaaclab ok')"
   ```

2. **Install LibUIPC.** Compile it first (see "Compiling LibUIPC" below), against the
   same **CUDA** and **Python** as your Isaac Sim / Isaac Lab. Then install the built
   `uipc` package into the environment:

   ```bash
   cd ~/libuipc/build/python
   pip install .
   cd -
   python -c "import uipc; print('uipc ok')"
   ```

3. **Install this package.** This also installs its runtime dependencies
   (`setup.py`):

   ```bash
   pip install -e .
   python -c "import adi_sensors.tactile; print('adi_sensors ok')"
   ```

## Windows with PowerShell

Use a Windows Python 3.12 environment. PyPI publishes a LibUIPC 0.0.29 wheel for
Windows x86-64.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt `
    --override requirements-overrides.txt --index-strategy unsafe-best-match
uv pip install --python .\.venv\Scripts\python.exe pyuipc==0.0.29 -e .
.\.venv\Scripts\python.exe demo/runner.py --tactile
```

On first launch, Isaac Sim prompts for the NVIDIA Omniverse license agreement.

## Compiling LibUIPC

LibUIPC is compiled from source, outside this repository (here in
`~/libuipc`, tag `v0.0.29`). At the time of writing the only precompiled Linux package
(`pip install pyuipc`) is for Ubuntu 22.04.

```bash
git clone --branch v0.0.29 https://github.com/spiriMirror/libuipc.git ~/libuipc
```

Prerequisites (Linux); full details in the
[LibUIPC docs](https://spirimirror.github.io/libuipc-doc/build_install/linux/):

| Name   | Version     | Usage           |
|--------|-------------|-----------------|
| CMake  | ≥ 3.26, < 4 | build system    |
| Python | 3.12        | build system    |
| CUDA   | ≥ 12.4      | GPU programming |
| vcpkg  | ≥ 2025.7.25 | package manager |

Toolchain versions must be mutually compatible: GCC/G++ must match your CUDA
(see [this table](https://gist.github.com/ax3l/9489132)).

> Tested combinations used CMake 3.28 / 3.31, NVCC 12.9 / 13.0,
> and GCC/G++ 11.4 / 11.5.

On a fresh machine install the build tools, and CMake < 4 if yours is older
than 3.26 (`pip install cmake` gives 4.x):

```bash
sudo apt install -y build-essential ninja-build
pip install "cmake>=3.26,<4"
```

Install vcpkg and export the toolchain + CUDA variables (add these to
`~/.bashrc`, adjusting `CUDA_VERSION` to your CUDA):

```bash
mkdir -p ~/Toolchain && cd ~/Toolchain
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg && ./bootstrap-vcpkg.sh && cd -

# add these to your ~/.bashrc:
export CMAKE_TOOLCHAIN_FILE="$HOME/Toolchain/vcpkg/scripts/buildsystems/vcpkg.cmake"
export CUDA_VERSION="13.0"  # yours (nvcc --version), 12.4 or newer!
export CUDA_HOME="/usr/local/cuda-$CUDA_VERSION"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
export NVCC="$CUDA_HOME/bin/nvcc"
```

Then compile (with the venv active). If you have multiple GCC versions, install
GCC/G++ 11 (`sudo apt install -y gcc-11 g++-11`) and pass them explicitly:

```bash
source ~/.bashrc
cmake -S ~/libuipc -B ~/libuipc/build \
    -DUIPC_BUILD_PYBIND=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
    -DCMAKE_CUDA_COMPILER=$NVCC
cmake --build ~/libuipc/build -j$(nproc)
```

## Troubleshooting

**Build LibUIPC against Isaac Sim's Python.** Its Python bindings must be compiled
against the exact interpreter Isaac Sim uses (the venv's `python`), or `import uipc`
fails inside Isaac Sim. Pass it explicitly, with the venv active:

```bash
cmake -S ~/libuipc -B ~/libuipc/build \
    -DUIPC_BUILD_PYBIND=ON -DCMAKE_BUILD_TYPE=Release \
    -DUIPC_PYTHON_EXECUTABLE_PATH=$(which python) \
    -DCMAKE_CUDA_COMPILER=$NVCC
```

**Make the built library importable.** If you build without installing the `uipc`
package, add the pybind output and the shared libraries to your environment (in
`~/.bashrc`; adjust the `cpython-312` tag to your Python):

```bash
UIPC_BUILD="$HOME/libuipc/build"
export PYTHONPATH="$UIPC_BUILD/python/build/lib.linux-x86_64-cpython-312:$PYTHONPATH"
export LD_LIBRARY_PATH="$UIPC_BUILD/Release/bin:$LD_LIBRARY_PATH"
```

Then verify with the venv's Python:

```bash
python ~/libuipc/python/uipc_info.py
```

**CMake can't find CUDA or the host compiler.** Extend the CUDA / CMake exports
(in `~/.bashrc`; adjust `CUDA_VERSION`):

```bash
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_PATH/bin:$CUDA_PATH/nvvm/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:$CUDA_PATH/extras/CUPTI/lib64:$LD_LIBRARY_PATH"
export CMAKE_CUDA_HOST_COMPILER="$CUDA_HOME/bin/gcc"
```

**`CMAKE_TOOLCHAIN_FILE` not set.** Export it as in "Compiling LibUIPC", then delete the old
build folder (`rm -rf ~/libuipc/build`) and configure again.

**vcpkg can't download a package** (e.g. a company filter blocks SourceForge).
Get the same archive from another mirror, check its SHA512 against the one in the
error, and put it in `~/Toolchain/vcpkg/downloads/` under the file name vcpkg
expects; vcpkg then uses it instead of downloading.

For `tinyxml` (SourceForge), the Ubuntu archive has the identical tarball:

```bash
mkdir -p ~/Toolchain/vcpkg/downloads
curl -L -o ~/Toolchain/vcpkg/downloads/tinyxml_2_6_2.tar.gz \
    http://archive.ubuntu.com/ubuntu/pool/universe/t/tinyxml/tinyxml_2.6.2.orig.tar.gz
sha512sum ~/Toolchain/vcpkg/downloads/tinyxml_2_6_2.tar.gz  # starts with 133b5db06131a90a
```

**`charset_normalizer` error at Isaac Sim startup** (Isaac Sim 6.2,
[isaac-sim/IsaacSim#929](https://github.com/isaac-sim/IsaacSim/issues/929)): Kit
mixes Isaac Sim's bundled `charset_normalizer` with the venv's compiled one. Match
the bundled version and preload the venv copy:

```bash
pip install --force-reinstall --no-deps charset_normalizer==3.5.1
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
echo "import charset_normalizer" > "$SITE/zz_preload_charset_normalizer.pth"
```

**`PermissionError` on `/tmp/https/...lock`.** Isaac Lab caches remote assets in
the temp folder; if another user owns `/tmp/https`, use your own (in `~/.bashrc`):

```bash
mkdir -p ~/.cache/isaaclab_tmp
export TMPDIR="$HOME/.cache/isaaclab_tmp"
```

## Verify

```bash
python ~/libuipc/python/uipc_info.py
```

Then run the demo (see the [Demo](demos.rst) page, `demo/README.md` in the repository).
