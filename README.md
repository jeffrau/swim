# Swim

Swim calculates magnon energies, linewidths, neutron scattering, magnetic
susceptibility, ESR, Raman spectra and thermodynamics in ordered magnets
at zero and finite temperature.
It uses linear and nonlinear spin-wave theory and runs on CPUs and NVIDIA GPUs.

[What's new in Swim 0.11.0](docs/releases.md) · [Static self-consistency and order relaxation](docs/static_reference.md) · [Spiral pitch](docs/quantum_pitch.md) · [Dipolar chains and layers](docs/ewald.md)

[Open Swim](https://jeffrau.github.io/swim/) to build a model
and plot a spectrum in your browser. No installation is needed.

[Symmetry guide](docs/symmetry.md) · [Website guide](docs/solver.md#swim-website) · [Jupyter notebooks](notebooks/) · [Python API reference](docs/python.md) · [Python examples](spinwaves/README.md)

## Install the Python interface

You need Python 3.10 or newer with development headers, CMake 3.18 or newer,
Eigen 3 and a C++17 compiler with OpenMP. From the repository root, run
these commands in a virtual environment.

```sh
python3 -m pip install -e '.[native]'
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -Dswim_python=on
cmake --build build/cpu --target spinwaves_python -j 4
```

The build includes pinned [Crystal Geometry](vendor/crystal-geometry/README.md)
and [Crystal Symmetry](vendor/crystal-symmetry/README.md) sources.
No separate installation or download is required.
The CPU build uses Eigen's FFT module. For a [GPU build](spinwaves/README.md#installation),
install the CUDA Toolkit with cuFFT. Both builds include
[classical energy minimization](docs/python.md#minimization).

## Calculate a magnon energy

Start with a spin-½ ferromagnet on a square lattice. Set the nearest-neighbour
exchange to −1 and the field along z to 0.5. Both are in energy units.

```python
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], a2=[0, 1, 0], sites=[[0, 0, 0]])
model = sw.spin_model(cell, fields=[[0, 0, 0.5]], order=[[0, 0, 1]])
model.add_exchange(cell.neighbours(1), -1)

calc = sw.calculation(
    model, spin=0.5, grid=64, energy=(0, 5), bins=256, delta=0.025
)
print(calc.quasiparticles((0.5, 0, 0)).energies)  # [2.5]
```

## Plot a neutron spectrum

In the same Python session, follow the path Γ → X → M → Γ. The coordinates
are in reciprocal lattice units. The magnon energy rises from 0.5 at Γ to
4.5 at M and returns to 0.5.

```python
import matplotlib.pyplot as plt

path = sw.path(
    [(0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0, 0, 0)],
    labels=["Γ", "X", "M", "Γ"],
)
cut = calc.run(path)
plt.style.use("default")
cut.plot(energy_sigma=0.05)
plt.savefig("square.png")
```

Swim reports [scattering per magnetic cell](docs/normalization.md).
Here the cell contains one spin. The plot shows a density per unit
energy. `cut.integrate(2, 3).values` gives the weight in that interval.

## Reopen the spectrum and choose a spin axis

Swim saves the complex spin correlation tensor in HDF5. You can separate
the spin-flip and non-spin-flip intensities along any axis without repeating
the calculation.

```python
cut.save("square.h5")
saved = sw.load("square.h5")
axis = (1, 0, 0)
spin_flip = saved.sf(axis).values
non_spin_flip = saved.nsf(axis).values
```

## More examples

- [Check an exchange matrix against the bond symmetry](docs/symmetry.md#check-an-exchange-matrix-from-a-paper) · [Check a g tensor](docs/symmetry.md#check-a-g-tensor)
- [Find the triangular 120° order and construct its magnetic supercell](spinwaves/README.md#find-the-triangular-order)
- [Identify a soft mode and its symmetry](spinwaves/README.md#which-mode-softens)
- [Find harmonic modes between grid points and calculate ordered moments](spinwaves/README.md#harmonic-modes-between-grid-points)
- [Compare linear and nonlinear spin waves in an antiferromagnetic chain](examples/linear.py)
- [Plot momentum planes and powder spectra](spinwaves/README.md)
- [Average over a finite momentum window](examples/yb_window.py)
- [Check a zero mode and estimate pinning](spinwaves/README.md#check-a-zero-mode)
- [Compare a rotating frame with a four-site spiral](spinwaves/README.md#calculate-a-spiral-in-one-cell)
- [Compare circular polarizations in electron spin resonance](spinwaves/README.md#electron-spin-resonance)
- [Calculate Chern numbers and thermal Hall conductivity on a kagome lattice](examples/kagome_hall.py)
- [Use the solver from C++, the command line or JavaScript](docs/solver.md)

[MIT licence](LICENSE) · [Third-party notices](THIRD_PARTY.md)
