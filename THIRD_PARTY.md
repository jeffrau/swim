# Third-party material

[The MIT licence](LICENSE) covers the original Swim code. Bundled material
retains its original notices and terms.

| Component | Source and terms |
|---|---|
| PCG C++ headers | Copyright 2014 Melissa O’Neill. [Apache 2.0](licenses/apache-2.0.txt). See the notices in `pcg_random.hpp`, `pcg_extras.hpp` and `pcg_uint128.hpp`. |
| Random-number utilities | Copyright 2015 Melissa E. O’Neill. [MIT](licenses/randutils.txt). |
| Magnetic form factors | See [sources and conventions](spinwaves/README.md#form-factors) and the per-ion source returned by `ion(...).source`. |

The build uses externally supplied Eigen headers, including Eigen's FFT
module for the CPU solver. CUDA builds link cuFFT from the CUDA Toolkit.
Native builds use OpenMP and can use pybind11.
Check the terms of each dependency before redistributing linked binaries.

## Crystal Geometry

Swim and GLC use [Crystal Geometry](vendor/crystal-geometry/README.md)
for periodic neighbour searches. Swim bundles the [MIT licence](vendor/crystal-geometry/LICENSE)
and a [manifest](vendor/crystal-geometry/source.json) with the upstream
revision and file hashes.

## Crystal symmetry

Swim includes a pinned source snapshot of [crystal-symmetry](vendor/crystal-symmetry/README.md)
under the [MIT licence](vendor/crystal-symmetry/LICENSE). The [manifest](vendor/crystal-symmetry/source.json)
records the upstream revision and file hashes.

The standard space and layer group data come from @spglib/moyo-wasm 0.21.0
under the [Moyo MIT license](vendor/crystal-symmetry/licenses/moyo.txt). Site frames and doublet
matrices use the Vista site representations at e06193c under the
[Vista MIT license](vendor/crystal-symmetry/licenses/vista.txt). The generated data are compiled
into the standalone symmetry library. Neither package is a runtime dependency.
