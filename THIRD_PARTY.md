# Third-party material

[The MIT licence](LICENSE) covers the original Vertex code. Bundled material
retains its original notices and terms.

| Component | Source and terms |
|---|---|
| PCG C++ headers | Copyright 2014 Melissa O’Neill. [Apache 2.0](licenses/apache-2.0.txt). See the notices in `pcg_random.hpp`, `pcg_extras.hpp` and `pcg_uint128.hpp`. |
| Random-number utilities | Copyright 2015 Melissa E. O’Neill. [MIT](licenses/randutils.txt). |
| Magnetic form factors | See [sources and conventions](spinwaves/README.md#form-factors) and the per-ion source returned by `ion(...).source`. |

The build uses externally supplied Eigen headers, including Eigen's FFT
module for the CPU solver. CUDA builds link cuFFT from the CUDA Toolkit.
Native builds use OpenMP and can use pybind11 and the GNU Scientific
Library. GSL is a GPL dependency of the optional classical minimizer.
Check the terms of each dependency before redistributing linked binaries.
