# Vertex

Vertex computes nonlinear spin-wave spectra for ordered magnets. Give it a
unit cell, moment frames, exchange matrices, fields and spin directions.
At each momentum it returns the transverse, longitudinal and mixed complex
structure factors, linear energies and two-magnon continuum bounds.

The CPU and CUDA backends use double precision. CUDA accelerates the
two-magnon sums. The CPU handles the eigensystems and final spin projections.
A serial WebAssembly build runs in a dedicated browser worker.

## Start with Python

Install a C++17 compiler with OpenMP, Eigen 3, CMake 3.18 or newer, Python
3.10 or newer and the Python development headers. From this directory, in
a virtual environment, run

```sh
python3 -m pip install -e '.[native]'
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -Dvertex_python=on
cmake --build build/cpu -j4
python3 -m examples.square
```

[The square lattice example](examples/square.py) builds a ferromagnet from
arrays and prints its dispersion along Γ–X–M–Γ. See the
[Python guide](spinwaves/README.md) for cuts, polarized spectra, powder
averages and HDF5 output. Use `import vertex as sw`.

To use CUDA, build a second module alongside the CPU module with an
architecture supported by your GPU and toolkit. For example, use 80 for
an A30 or 120 for an RTX 5060 Ti.

```sh
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release -Dvertex_python=on \
  -Dvertex_backend=cuda -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/gpu -j4
```

Classical minimization is optional. Install GSL and add `-Dvertex_gsl=on`
when configuring the build to run [the minimization example](examples/minimize.py)
and the Yb₂Ti₂O₇ [path](examples/yb_cut.py) and [window](examples/yb_window.py)
examples. The square lattice example supplies the order directly.

## C++ and the command line

Use `-Dvertex_python=off` for a native-only build. Link the CMake target
`vertex::solver` and include `<vertex/solver.hpp>`. The
[solver guide](docs/solver.md) covers the C++ API and the model text format.

The command-line reader prepares a model once, then reuses files in the
working directory. In a fresh directory with your model file, run

```sh
main-model.out -model cell.txt -l1 16 -l2 16 -prep -ansatz
main-model.out -model cell.txt -l1 16 -l2 16 -q1 4 -q2 2 -nw 256 -del .025
```

Use the executable in your build directory. This example uses a layer
with a known order. Omit `-ansatz` to minimize first in a GSL build.

## Browser

With Emscripten, GNU Make, Python and Eigen installed, run `make -C web -j4`.
Load `build/web/vertex.js` in a classic script tag. The
[browser example](docs/solver.md#browser) shows how to request the full
complex tensors and the neutron intensity.

## Licence

Vertex is available under the [MIT licence](LICENSE). See the
[third-party notices](THIRD_PARTY.md) for bundled material and dependencies.
