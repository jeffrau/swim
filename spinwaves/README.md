# Swim in Python

[Python API reference](../docs/python.md) · [Installation](#installation)

You define the lattice, sites, magnetic moments, fields, interactions and order with arrays. Python passes the model straight to the C++ solver in the same process. You can change a cut, reuse the prepared calculation and plot the result without creating any files.

## From arrays to a spectrum

A square-lattice ferromagnet needs one site and two bonds per cell. The two primitive translations are `a1` and `a2`. The field sets the gap to 0.5.

```python
import swim as sw

cell = sw.unit_cell(
    a1=[1, 0, 0],
    a2=[0, 1, 0],
    sites=[[0, 0, 0]],
    angstrom=3.,
)
square = sw.spin_model(
    cell, fields=[[0, 0, .5]],
)
for bond in cell.neighbours(1):
    square.add_exchange(bond, -1.)

fm = sw.calculation(
    square, order=[[0, 0, 1]],
    grid=(16, 8), energy=(0, 6),
    bins=256, delta=.025,
)
scan = sw.path([
    (0, 0, 0), (.5, 0, 0),
    (.5, .5, 0), (0, 0, 0),
], labels=["Γ", "X", "M", "Γ"])

result = fm.run(scan)
print(result.modes().values[:, 0])
image = result.image(sigma=.05)
image.plot()
```

The first mode along Γ → X → M → Γ runs from 0.5 to 2.5 to 4.5 and back to 0.5. Run this calculation with `python3 -m examples.square`. The script prints the dispersion and works without a display.

## Installation

Use Python 3.10 or newer, Python development headers, pybind11, NumPy and h5py. Matplotlib draws figures, SciPy smooths spectra and spglib checks domain operations. The C++ build needs CMake, a C++17 compiler, Eigen and OpenMP. Install GSL for the minimization and Yb₂Ti₂O₇ examples. The commands below enable it. Omit `-Dswim_gsl=on` to work with supplied orders. From the repository root, install in editable mode for use in other directories.

```sh
python3 -m pip install -e '.[native,symmetry]'
cmake -S . -B build/cpu -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -Dswim_python=on -Dswim_gsl=on
cmake --build build/cpu -j 4 \
    --target spinwaves_python
python3 -m examples.square
```

The CPU build uses the FFT module shipped with Eigen (`unsupported/Eigen/FFT`).
For CUDA, install the CUDA Toolkit including cuFFT. Configure `build/gpu`
with `-Dswim_backend=cuda` and `-Dswim_python=on -Dswim_gsl=on`,
then build the same `spinwaves_python` target. CMake links cuFFT automatically.
To use a different build tree, set the environment variable `spinwaves_build`
to the build directory or the parent of `cpu` and `gpu` before importing the package.

By default a calculation uses CUDA when a GPU module and a usable device are present, then falls back to CPU. Specify `use_gpu=True` or `False` to require one backend. An explicit GPU request fails if CUDA is unavailable. You can open and plot saved HDF5 results with just the Python package.

## Conventions and reuse

**Geometry.** Specify `a1` for a chain, add `a2` for a layer and `a3` for a 3D cell. Each primitive translation and site position has three Cartesian components. One length unit equals `angstrom` Å. Inspect `cell.a1`, `cell.a2` and `cell.a3` directly. Unused axes are `None`. The solver includes perpendicular padding in the reciprocal basis for low-dimensional cells.

**Moments.** Give one 3 × 3 frame per site. Its columns map local spin components into the Cartesian magnetic moment, including the g tensor. Frames default to the identity. Fields are Cartesian vectors in energy units before applying the frame. Convert a laboratory field in tesla to an energy first. The order consists of unit vectors in the local spin basis.

**Neighbours.** `cell.neighbours()` gives the nearest shell. Pass 2 for the next distinct distance, 3 for the third, and so on. You can also call `sw.neighbours(cell, 2)` as in C++. Both forms accept the spelling `neighbors`. On the square lattice the second shell contains the diagonals.

```python
for bond in sw.neighbours(cell, 2):
    print(bond.i, bond.j, bond.index)
    print(cell.delta(bond))
```

`bond.i` and `bond.j` are zero-based site indices. `bond.index` gives the integer cell translation of the second site. `cell.delta(bond)` gives the Cartesian displacement including the basis positions. For direction-dependent interactions, use this displacement to construct the exchange matrix.

**Counting bonds.** The loop visits each bond once per cell. `model.add_exchange(bond, exchange)` adds its reverse with the transposed matrix and opposite offset. This gives four directed terms from two nearest-neighbour bonds on the square lattice. A scalar exchange means that scalar times the identity. You can still enter an individual bond with `model.add_exchange(i, j, shift, exchange)`. Set unused shift entries to zero. An on-site term appears once. Use `reverse=False` only when entering the directed terms yourself.

**Reuse.** A calculation takes a snapshot. Editing the original model or array leaves earlier calculations unchanged. The first run prepares the order automatically. Call `fm.prepare()` to do that ahead of time. For nonlinear calculations the first spectrum builds the modes and response tables. Later cuts share these tables until a dipolar approach changes or you call `fm.close()`. A later run can prepare the calculation again.

## Linear spin waves

Set `linear=True` to compute the one-magnon intensity for any ordered model.
Use the same paths, planes, powder averages and polarization analysis as for
nonlinear spectra. For example, reuse the square lattice and scan above.

```python
linear = sw.calculation(
    square, order=[[0, 0, 1]], linear=True, grid=(16, 8),
    energy=(0, 6), bins=256, delta=.025,
)
cut = linear.run(scan)
print(linear.diagram_path)  # linear
print(cut.sf((0, 0, 1)).values.shape)  # (19, 256)
```

The default is `linear=False`. For spectra at zero and finite temperature,
the linear solver evaluates only the requested grid momenta on the CPU, even in CUDA
builds. The transverse channel carries the signal. The longitudinal and
mixed channels, interaction corrections and two-magnon diagnostics are
zero. The saved recipe records `linear=True`.
See the [linear solver conventions](../docs/solver.md#linear-spin-waves).

To see where interactions matter, run `python3 -m examples.linear`.
It compares the same spin-1 antiferromagnetic chain in both modes at
q = (¼, 0, 0). The magnon energy shifts from about 2.646 to 2.678.
Only the nonlinear spectrum has longitudinal weight between 4 and 7.
All energies are in units of the transverse exchange.

## Observation time and broadening

At zero temperature, `broadening="window"` selects the positive-energy
transitions first, then broadens each with a Lorentzian of half width
`delta`. A peak close to zero can leave a visible tail at negative
energy. The default `broadening="legacy"` broadens the signed response
first and sets the negative-energy part to zero.

Reuse the square ferromagnet above. Its zone-centre mode has energy 0.5
and unpolarized weight 0.5 for an approach along the ordered spin.
Choose a large width here to make the tails easy to see.

```python
import numpy as np

q = sw.point([0, 0, 0], approach=[0, 0, 1])
for convention in ("legacy", "window"):
    calc = sw.calculation(
        square, order=[[0, 0, 1]], spin=.5, grid=8, linear=True,
        energy=(-2., 2.), bins=400, delta=.1, supersample=10,
        broadening=convention,
    )
    cut = calc.run(q)
    signal = cut.intensity().values
    area = np.dot(signal, np.diff(cut.edges))
    print(convention, round(area, 4))
```

The areas are about 0.4329 and 0.4830. Widening the energy interval
and refining the bins recovers the full 0.5 in window mode. Keep both
tails when checking integrated weight. The tail below zero comes from
the finite observation time. The unbroadened mode has zero gain weight.

Both conventions give the same response at positive temperature. The
[observation window](../docs/observation_window.md) also applies to nonlinear
and quartic spectra. Use `window=sw.box(...)` on `run` separately to
average over momentum. Plot smoothing with `sigma` is another operation.

## Finite-temperature spectra

Use the same square-lattice model to resolve both signs of the energy transfer.

```python
warm = sw.calculation(
    square, order=[[0, 0, 1]], grid=(16, 8),
    temperature=.15, energy=(-6, 6), bins=512, delta=.025,
)
cut = warm.run(scan)
print(cut.source["settings"]["temperature"])
```

Here `temperature` means k_B T in exchange energy units. At positive
temperature the nonlinear longitudinal signal includes scattering of thermal magnons,
even for a collinear ferromagnet. The default `statistics="quantum"`
includes the Bose factors.
See the [solver conventions](../docs/solver.md#finite-temperature) for
resolution, zero-frequency scattering and the stability requirements.

## Classical spin waves

Use `statistics="classical"` with positive `temperature`. Set `spin` to
the spin length. Swim uses equipartition directly, so the temperature
can be small compared with the exchange. The spin reduction should stay
small compared with the spin length.

For the square ferromagnet above, the zone-centre energy is 0.5.
At k_B T = 0.05 each sign of the energy transfer carries an occupation
of 0.05 / 0.5 = 0.1.

```python
classical = sw.calculation(
    square, order=[[0, 0, 1]], spin=1., grid=(16, 8),
    statistics="classical", temperature=.05, linear=True,
    energy=(-10, 10), bins=500, delta=.025,
)
poles = classical.modes([0, 0, 0])
print(poles.energies)                  # [0.5]
print(round(poles.weights[0, 0, 0].real, 3))  # 0.05
cut = classical.run(scan)
print(cut.source["settings"]["statistics"])  # classical
```

Omit `linear=True` for the perturbative calculation with cubic and
quartic interactions. It includes the connected zero-frequency signal
from thermal scattering. Use `self_consistent="quartic"` to iterate the
quartic terms alone. The [compass example](../docs/classical.md#thermal-gap-of-the-square-lattice-compass-ferromagnet)
shows how to obtain a thermal gap from `quasiparticles` even when the
original harmonic model has a zero mode.

## Quartic self-consistency

To see how thermal magnons change the dispersion, use the square lattice
and `scan` from the first example. The solver iterates the static quartic
correction at fixed order. It omits all cubic terms. This works at zero
and finite temperature.

```python
sc = sw.calculation(
    square, order=[[0, 0, 1]], grid=(16, 8),
    self_consistent="quartic", temperature=.5,
    energy=(-6, 6), bins=512, delta=.025,
)
sc_cut = sc.run(scan)
history = sc.convergence()
print(history.iterations, history.residual)

x = (.5, 0, 0)
print(sc.modes(x).energies)           # [2.5]
print(sc.quasiparticles(x).energies)  # about [2.4512]
```

The run solves for the correction automatically. On this 16 × 8 grid the
energy at X changes from 2.5 to about 2.4512. To compare the whole path, plot
`sc.modes(scan).energies` and `sc_cut.modes().values`.
The latter reads the converged dispersion from the result. The spectrum
includes transverse and longitudinal scattering with zero mixed response.

Check grid convergence separately from the iteration residual. For example,
doubling both grid lengths to `(32, 16)` gives four times as many momenta.
For this model the [quartic contraction](../docs/solver.md#quartic-contraction)
scales linearly with that count. With Ewald dipoles, Swim uses FFTs by default.

If the initial Hamiltonian is unstable, check the order. A starting
shift such as `solver=dict(mu=.1)` can stabilize the first iteration.
It leaves the target Hamiltonian unchanged. See the
[iteration settings and convergence checks](../docs/python.md#quartic-self-consistency).

### Checking a dipolar calculation

On a small grid you can check the default FFT result against the direct
momentum sum. Here the field opens a gap in a cubic ferromagnet. The
approach direction sets the Ewald limit at the internal Γ point even
though the requested energy is at X.

```python
import numpy as np

cubic = sw.unit_cell(
    a1=[1, 0, 0], a2=[0, 1, 0], a3=[0, 0, 1],
    sites=[[0, 0, 0]], angstrom=3.,
)
bulk = sw.spin_model(cubic, fields=[[0, 0, .5]], order=[[0, 0, 1]])
for bond in cubic.neighbours():
    bulk.add_exchange(bond, -1.)

def energy_at_x(method):
    c = sw.calculation(
        bulk, grid=4, temperature=.5, dipolar=True,
        self_consistent="quartic", solver=dict(quartic_sum=method),
    )
    x = sw.point((.5, 0, 0), approach=(1, 0, 0))
    return c.quasiparticles(x).energies

reference = energy_at_x("direct")
np.testing.assert_allclose(energy_at_x("auto"), reference)
np.testing.assert_allclose(energy_at_x("fft"), reference)
print(reference)  # [2.49399922]
```

For production calculations you can omit `quartic_sum`. The default uses
the same Ewald cutoff, splitting parameter and directional limit as the
direct sum.

## Number-conserving harmonic models

For the default nonlinear solver, `diagrams="auto"` checks the harmonic pairing, hole amplitudes and
counterterms on the full internal grid. The check uses exact zeros.
For parallel spins coupled by Heisenberg and antisymmetric DM exchange,
the solver imposes the exact bond identity e₊ᵀ J e₊ = 0 before Fourier
transformation. This also works for tilted orders.

The cubic coupling is checked separately. Isotropic exchange between
exactly antiparallel spins has no cubic term. Swim also checks bonds
where each spin lies along a Cartesian axis. The axes can differ.
For example, for spins along x and −y, the x row and y column of the
exchange matrix must vanish except at their intersection. Swim
enforces these identities before rotating to local axes. There is
no numerical cutoff for weak couplings. In arbitrary rotated frames,
even a roundoff residual can keep the full calculation active.

```python
from examples.kagome_hall import kagome

calc = sw.calculation(kagome(), grid=32, temperature=.45,
                      diagrams="number_conserving")
print(calc.diagram_path)  # density
```

Choose `"full"` to check the same theory without diagram reductions.
Use `"number_conserving"` to require the reduction. It raises an error
when the prepared tables fail the check. In C++ set `settings.diagrams`
and inspect `solver.diagram_path()`. The command line accepts the same
values with `-diagrams` during preparation and the subsequent queries.

| Harmonic pairing absent | Cubic vertex absent | Cubic vertex present |
| --- | --- | --- |
| Zero temperature | `harmonic` gives the transverse one-magnon response | `decay` retains the normal decay self-energy |
| Positive temperature | `density` retains thermal occupations, the normal static shift and longitudinal scattering | `decay_and_scattering` also keeps the anomalous and mixed terms generated by thermal scattering |

The reduced paths keep the same tensor shapes. A vanishing channel
contains zeros. The density response includes connected fluctuations
at exactly equal energies. For
example, a flat magnon band with occupation n contributes n(1+n) to the
integrated density peak even though the occupation difference is zero.
The solver obtains it from the zero Matsubara frequency before broadening.

## Paired models without cubic terms

For a collinear antiferromagnet the harmonic problem can have pairing
even when the cubic vertex vanishes. Here a staggered field pins the
order along z.

```python
cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0], [.5, 0, 0]])
af = sw.spin_model(cell, order=[[0, 0, 1], [0, 0, -1]],
                   fields=[[0, 0, .2], [0, 0, -.2]])
for bond in cell.neighbours():
    af.add_exchange(bond, 1.)

calc = sw.calculation(af, grid=16)
print(calc.diagram_path)  # longitudinal
```

Only the longitudinal continuum needs a dynamic bubble sum. The
transverse response still includes the static self-energy and the
correction to the spin operator. The mixed channel vanishes. If the
cubic vertex is nonzero anywhere on the grid, the paired model uses
`"full"`. See [nonlinear diagrams](../docs/solver.md#nonlinear-diagrams)
for the C++ settings and the terms retained in each channel.

## Energies and linewidths

Use `warm` and `scan` from the square-lattice example above to request
observables directly, without computing a spectrum.

```python
terms = warm.thermodynamics()
print(terms.classical, terms.normal_ordering, terms.zero_point, terms.thermal)
print(terms.total)
modes = warm.quasiparticles(scan)
print(modes.bare, modes.energies, modes.linewidths)
sigma = warm.self_energy((.25, 0, 0), [.1, .2, .3])
print(sigma.normal[:, 0, 0], sigma.anomalous[:, 0, 0])
```

With quantum statistics, `zero_point_energy()` returns the half-sum per magnetic cell,
`thermal_free_energy()` the thermal contribution, and `free_energy()`
their sum with the classical and normal-ordering terms. Set `order` on
each calculation to supply states along a manifold.
With classical statistics the normal-ordering and zero-point terms
vanish. Both choices use the bare harmonic energies for thermodynamics.

Both diagnostics accept a vector with an optional `frame`, or a point,
path, plane or volume on the exact grid. The geometry axes come first.
The mode arrays end in the band index. The complex `shifts` give the
on-shell energy correction and minus the half width. The retarded
self-energies end in (frequency, site, site). Both use the calculation's
`delta`.

## Harmonic modes between grid points

To follow a band smoothly from Γ to X, choose the number of points on
the path. Here `warm` still has a 16 × 8 grid. Swim solves the harmonic
problem at all 101 momenta directly.

```python
dense = sw.path([(0, 0, 0), (.5, 0, 0)], count=101)
poles = warm.modes(dense)
energy = poles.energies[:, 0]
loss = poles.intensity()[:, 0]
gain = poles.intensity(gain=True)[:, 0]
print(energy[[0, -1]])  # [0.5 2.5]
print(loss[0], gain[0])
```

Each intensity is the unpolarized neutron weight of the first band,
including its Bose factor. The path supplies the direction of approach
at Γ. Plot `gain` at `poles.gain_energies[:, 0]`, which uses the dispersion
at −Q. These are bare modes for either setting of `linear`.

For an equal-time map you can sum both signs of the energy transfer
without choosing an energy range or a linewidth. This example takes the
xx component of the connected one-magnon tensor.

```python
hk = sw.plane("hk0", u_range=(-.5, .5, 51), v_range=(-.5, .5, 51))
tensor = warm.harmonic_structure_factor(hk)
xx = tensor[..., 0, 0].real
print(xx.shape)  # (51, 51)
```

For the path above, the same tensor is already in `poles.equal_time`.
See the [mode arrays and normalization](../docs/python.md#harmonic-modes-and-equal-time-correlations).

## Ordered moments

To find how much of the spin remains along the ordered direction, average
over the full internal grid. Changing the path or plane has no effect.

```python
sites = warm.site_averages()
print(sites.fraction[0])  # ordered fraction at site 0
print(sites.spin[0])      # spin in the model's local coordinates
print(sites.moment[0])    # magnetic moment in Cartesian coordinates
```

The square lattice has identity site frames, so the last two vectors
coincide. If a frame includes a g tensor, `moment` includes it too.
For dipoles pass a Cartesian direction, for example
`warm.site_averages(approach=(1, 0, 0))`. See [site averages](../docs/python.md#site-averages).

## Perturbative averages

To see the effect of interactions on the ordered spin length, compare
the leading value with the result through order 1/S. This example uses
the [four-site model](#a-four-site-example) at k_B T = 0.05 meV. Start
with a small grid because the cubic interaction couples pairs of momenta.

```python
import numpy as np
import swim as sw
from examples.yb_cut import model, order

c = sw.calculation(model, order=order, grid=(2, 3, 2), temperature=.05)
leading = c.site_averages()
a = c.perturbative_averages(matrices=True)
print(leading.longitudinal[0], a.magnitude[0])
print(a.normal.shape)  # (2, 3, 2, 4, 4)
```

On this small grid the spin length at site 0 changes from about 0.404
to 0.361 before applying the g tensor. Check convergence with grid size
before using those values. Omit `matrices=True` if you only need site
averages.

To recover each site's density and pair average, take the diagonal in
the two site indices and average over the three grid axes. Keep Γ in
the sum because it carries the contribution from the mean boson field.

```python
for matrix, local in [(a.normal, a.density), (a.anomalous, a.pair)]:
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    np.testing.assert_allclose(diagonal.mean(axis=(0, 1, 2)), local)
```

See [perturbative averages](../docs/python.md#perturbative-averages)
for the individual corrections and matrix conventions.

## Berry curvature and thermal Hall conductivity

`thermal_hall` and `thermal_hall_spectrum` require quantum statistics.

Run `python3 -m examples.kagome_hall` for a three-band ferromagnet with
out-of-plane Dzyaloshinskii–Moriya exchange.

```python
from examples.kagome_hall import kagome

calc = sw.calculation(kagome(), grid=48, temperature=.4)
print([calc.chern_number(i) for i in range(3)])  # +1, 0, -1
omega = calc.berry_curvature()                   # (48, 48, 3 bands, 3 components)
print(calc.thermal_hall(si=True)[2])            # xy, W/K per layer
parts = calc.thermal_hall_spectrum(si=True)
print(parts[..., 2].sum(axis=(0, 1)))           # contributions by band
```

The component order is (yz, zx, xy). The first axes are the active grid
lengths. Select one band or a group with `bands=0` or `bands=[0,1]` to
sum over the selected bands, removing the band axis. Group bands that
touch. In 3D use `calc.chern_number([0,1], axes=(0,1), slice=2)` for a
plane at the third grid index along the remaining primitive direction.

Curvature and Hall calculations use analytic velocities by default.
Use `method="plaquette"` to check mesh convergence independently for isolated
bands. Dipoles require this method and an explicit Cartesian `approach`.
The default units set k_B = ℏ = 1. With energies in meV, `si=True`
returns W/K per layer in 2D or W/(K m) in 3D. Set `angstrom` on the cell
for the 3D conversion. See the [sign, normalization and band conventions](../docs/solver.md#berry-curvature-and-thermal-hall-conductivity).

## Minimize the classical energy

You can find the spin directions before choosing a momentum grid or energy range. Here is a two-site antiferromagnetic chain in a field along z.

```python
import swim as sw

chain = sw.unit_cell(
    a1=[1, 0, 0],
    sites=[[0, 0, 0], [.5, 0, 0]],
)
af = sw.spin_model(
    chain, fields=[[0, 0, .5]] * 2,
)
for bond in chain.neighbours():
    af.add_exchange(bond, 1.)

initial = [[1, 0, 0], [-1, 0, 0]]
relaxed = af.minimize(initial, spin=.5)
print(relaxed)
print(af.energy(relaxed, spin=.5))
```

Each spin tips toward the field. The two z components are both 0.25. The transverse components are opposite, with a freely rotating common axis. The energy per two-site cell falls from −0.5 to −0.5625.

**Choose the starting directions.** Pass an array with one local unit vector per site. With no argument, the first start uses `model.order` if set, otherwise a random configuration. The model and input array stay unchanged. Pass the returned array directly to `sw.calculation(model, order=relaxed)` or assign it to `model.order`. The function spelling `sw.minimize(model, initial)` also works.

**Compare several starts.** The minimizer varies every spin independently within the periodic cell you supply. If the expected order has a longer period, build the corresponding magnetic cell first. A local minimum need not be the ground state. To compare candidate states, use several starts with a reproducible seed.

```python
best = af.minimize(
    starts=8, seed=57, full_output=True,
)
print(best.order, best.energy)
print(best.converged, best.max_torque)
```

`starts` includes the initial configuration. Subsequent starts are random. The result describes the lowest-energy trial, including its zero-based `start`, `initial_energy`, `iterations` and final `residual`. For a field scan that follows a particular domain, pass the previous solution as the next initial order and keep `starts=1`. Run `python3 -m examples.minimize` to see the canting evolve with field.

**Accuracy.** The C++ minimizer uses the existing GSL simplex search, then reduces the torque perpendicular to each spin. The residual is the largest torque divided by its site's field and coupling scale, evaluated site by site. The standalone defaults are `tol=1e-14`, `max_iter=10000` per start, `starts=1`, and `seed=0`. With `full_output=True` check `converged`. The array-only call warns if the selected trial reaches its iteration limit without converging.

**Interactions.** Both `minimize` and `energy` use the model's exchange matrices, fields and moment frames. Match the spin length and any `dipolar=True`, `ew_lambda` and `ew_cutoff` settings to the spectrum calculation. The optional pinning field acts only in the spin-wave solver.

## A four-site example

The standalone script `examples/yb_cut.py` contains the complete zero-field Thompson example. It defines the primitive vectors, four sites, local axes and g tensors. The cell generates twelve nearest-neighbour bonds. The script uses the two site indices on each bond to construct its exchange matrix. It expresses the global [001] direction in each site's local axes and passes those four starting directions to `model.minimize`. The minimizer can rotate all four spins independently.

From the repository root, `python3 -m examples.yb_cut` writes a cut and three-panel plot in `build/measurements`. The following snippets use the model and order arrays defined at the top of that script. Importing them does no spectrum calculation.

```python
from examples.yb_cut import model, order

calc = sw.calculation(
    model, order=order, grid=32, spin=.5,
    energy=(0, 1.25), bins=1024,
    delta=.001, threads=8,
)
line = sw.path([
    (0, 0, 0), (2, -2, 0),
    (2, 0, 0), (0, 0, 0),
])

cut = calc.run(line)
cut.save("yb.h5")
ax = cut.plot(sigma=.02)
```

The full 32³ path has 99 measurement rows and 94 distinct solver momenta. On the RTX 5060 Ti the native Python run took about seven seconds and kept 45.73 MiB. With the numerically minimized order, each complex response tensor agreed with the earlier saved calculation to better than 10⁻⁹ in relative norm. Changing a neutron polarization axis uses the same result.

## Grid, order and coordinates

A scalar grid repeats along active dimensions. A 2D cell gets (32, 32, 1) from `grid=32`. Use `grid=(32, 24)` in 2D or `grid=(32, 24, 8)` in 3D. The C++ cell constructors use x for 1D and xy for 2D.

Pass a direction array directly with `order=order`, or set `model.order` and use the default `order="ansatz"`. Choose `order="minimize"` to relax the model's initial directions automatically. With no stored order this uses one random start with seed 0. Inspect the prepared order with `calc.order`.

The optional `solver` dictionary accepts `order_iter`, `order_tol`, `ew_lambda` and `ew_cutoff`. [Quartic self-consistency](#quartic-self-consistency) adds `mu`, `mixing`, `mf_tol`, `mf_iter` and `quartic_sum`. Use `dipolar=True` to enable Ewald interactions. The linewidth `delta` enters the solve. The display width `sigma` is an energy standard deviation.

All frames use three components.

- **hkl** uses 2π times the supplied coordinates by default, as in the cubic Monte Carlo plots. Supply a conventional reciprocal basis as three rows via `hkl` on the unit cell for a different cell.
- **primitive** gives coefficients of the cell's reciprocal vectors.
- **grid** uses signed integer indices in the primitive grid.
- **cartesian** uses radians per model length.
- **inverse_angstrom** uses Cartesian Å⁻¹. Supply the length of a model unit via `angstrom`.

```python
q = sw.point(
    (0, 0, 0), frame="cartesian",
    approach=(1, -1, 0),
)
spectrum = calc.run(q)
```

An approach is a direction in the same frame. At Q = 0 it determines the neutron projector. Dipolar zone centers also require a direction. Each path segment keeps both endpoints so a corner can have two different limits. For individual spectra, quasiparticles and self-energies, off-grid queries report the nearest node and offset. [Harmonic modes](#harmonic-modes-between-grid-points) accept continuous Q without interpolation.

## Reopen and analyze

```python
cut = sw.load("yb.h5")
print(cut.summary())
print(cut.q, cut.energy)
print(cut.available)

tt = cut.tensor("tt", row=11)
xy = tt[:, 0, 1].imag
total = cut.intensity()
mixed = cut.intensity("tl")
modes = cut.modes().values
dos = cut.dos().values
```

Rows are loaded on demand. For 1,024 bins one tensor row has shape (1024, 3, 3). Omitting the part adds tt, ll and tl once each. Individual Q tensors include the site phases and moment frames. `cut.magnetic()` applies the transverse projector on both sides.

The default intensity is spectral density. `scale="native"` retrieves the solver's bin-sum scale for spectra. `cut.integrate(.2, .6, sigma=.02)` smooths before integration and weights partial bins by overlap. This measures only the requested energy interval. The DOS has its own histogram edges.

## Polarization

```python
axis = (0, 0, 1)
total = cut.intensity()
sf = cut.sf(axis)
nsf = cut.nsf(axis)
chiral = cut.chiral(axis)
plus = cut.sf(axis, incident="+")
minus = cut.sf(axis, incident="-")
```

An axis is the neutron quantization direction in Cartesian crystal coordinates. The default spin-flip signal averages the two incident signs. Adding the non-spin-flip signal recovers the unpolarized intensity. For purely magnetic scattering the two non-spin-flip channels coincide.

The signed chiral signal is half the difference of plus and minus. Reversing the axis exchanges the incident signs.

Use `axis="q"` to follow each local scattering vector. Window averages keep this chiral projection separately. This is magnetic longitudinal polarization analysis. Nuclear amplitudes, interference and polarization inefficiencies are outside this model.

## Control every pixel

```python
import matplotlib.pyplot as plt

image = cut.sf(axis).image(sigma=.02)
fig, ax = plt.subplots()
mesh = ax.pcolormesh(
    image.x_edges, image.y_edges,
    image.data, cmap="turbo",
)
fig.colorbar(mesh, ax=ax)
```

The unsmoothed values are available as `sf.values` in row, energy order. The masked image is in vertical, horizontal order. Both `sw.plot(sf, ax=ax)` and `sf.plot(ax=ax)` return the axes and accept Matplotlib styling options. The path coordinate is cumulative Cartesian distance.

For manual imshow panels, each segment supplies the doubled columns and exact extent of the segment. The two outer half-columns are masked. Adjacent segments meet at the symmetry line with independent one-sided limits. Use a shared normalization.

```python
fig, ax = plt.subplots()
for data, extent in image.panels:
    ax.imshow(
        data, extent=extent,
        origin="lower", aspect="auto",
        interpolation="none",
        vmin=0, vmax=80,
    )
ax.set_xlim(image.ticks[[0, -1]])
ax.set_xticks(image.ticks, image.labels)
```

## Planes and volumes

```python
plane = sw.plane(
    "hhk", u_range=(-1, 1, 33),
    v_range=(-1, 1, 33),
    approach=(1, -1, 0),
)
fixed = calc.run(plane, at=.5)
band = calc.run(plane, band=(.45, .55))
band.plot()
```

Alternatively set `u=(1,1,0)`, `v=(0,0,1)` and an optional `origin`. Ranges include both endpoints. For orthogonal directions the plot uses the physical aspect ratio. For oblique directions the axes show coefficients.

A single energy selects the containing bin, including the lower edge. The result exposes its actual edges. A band retains only the integrated map. The native solver still evaluates the energy spectrum. Omitting both options retains the full energy dependence.

```python
cube = sw.volume(
    h=(-1, 1, 33), k=(-1, 1, 33),
    l=(-1, 1, 33), approach=(0, 0, 1),
)
job = calc.plan(cube, band=(.45, .55))
print(job.summary())
data = job.run(save="cube.h5")
data.intensity().slice(l=0).plot()
```

The size estimate covers response arrays. One 33³ tensor map needs about 15.6 MiB. Storing all 1,024 energies would need about 15.6 GiB plus metadata and diagnostics.

## Average a finite-width cut

```python
scan = sw.path([
    (-2.5, -.5, 0), (.5, 2.5, 0),
], count=97)
window = sw.box(
    ((-1, 1, 0), .2),
    ((0, 0, 1), .2),
)
job = calc.plan(scan, window=window)
print(job.summary())
```

**The box moves with the measurement.** Each pair gives a direction and half-width about the current center. The first spans ±0.2 cubic r.l.u. along the normalized [−1,1,0] direction. The second spans ±0.2 along [001]. A one-axis box is a line, two axes a rectangle and three a volume. Axes must be perpendicular in the reciprocal metric. Unspecified directions have zero thickness.

A center may lie between nodes when using a window. The default averages all exact grid nodes within inclusive bounds. For this 32³ example the 97 slices cover 5,675 physical Q values requiring 3,744 solver rows. The planner groups translations across zones. It preserves opposite momenta and applies phases, form factors and projectors separately at every physical Q.

```python
preview = calc.run(
    scan, window=window,
    method=sw.sample(16, seed=57),
    instrument=sw.direct(ei=2.5),
    form_factor="yb3+",
)
preview.sf((0, 0, 1)).plot()
preview.coverage().plot()
preview.stderr().plot()
```

Uniform sampling is without replacement. The same selected Q values serve the full spectrum. Files record the actual indices and destination rows. The projected tensor mean is available through `magnetic()`. A new fixed spin axis can be chosen later. Changing the window, form factor or incident energy requires a new reduction.

The standard error is for total unpolarized intensity on a single sampled domain. It includes a finite-population correction. It is an estimate for a masked ratio. With fewer than two accepted draws it is unknown unless the population was exhausted. For combined domains and masked band integrals use independent seeds. Errors at neighboring energies share the same samples.

Run `python3 -m examples.yb_window` to compare a full average with a six-sample estimate on a 16³ grid for the Thompson model of Yb₂Ti₂O₇.

## Powder and kinematics

```python
shells = sw.powder(q=(.3, 1.8), bins=24)
instrument = sw.direct(
    ei=2.5, angle=(5, 135),
    flux="kf_ki",
)
job = calc.plan(
    shells, instrument=instrument,
    form_factor="yb3+",
)
print(job.summary())
```

Shell edges are in Å⁻¹ with a closed lower and open upper bound. Exact powder uses a complete 3D nondipolar grid. The reduction groups physical Q by reduced momentum and retains shell means, counts and the three scalar contributions. A sampled powder keeps a bounded random subset per shell. Powder polarization with a laboratory orientation distribution needs a separate model.

The kinematic envelope uses positive neutron energy loss, incident energy in meV and the full scattering angle in degrees. Masks are evaluated at energy-bin centers. Rejected samples contribute to neither numerator nor denominator. A bin with no acceptance is NaN and plots blank. The optional kf/ki multiplier affects the numerator only. Detector geometry and a crystal rotation scan are separate experimental inputs.

## Form factors

```python
print(sw.ions)
print(sw.ion("er3+").source)
custom = sw.form_factor(
    j0=(.6, 10, .4, 4, 0, 0, 0),
    source="illustrative fit",
)
view = cut.intensity(form_factor=custom)
```

For custom fits, enter three or four pairs of amplitudes and exponents
followed by a constant. Notebook 07 uses four pairs for Ir⁴⁺. See the
[coefficient convention](../docs/python.md#form-factors-and-kinematics)
for `j0` and `j2`.

The table includes 80 ion and neutral-atom entries. Form factors are amplitudes evaluated at |Q| in Å⁻¹. The intensity gets the squared amplitude once. The optional orbital term uses (2/g − 1) times j2. Magnetic trivalent rare earths use the free-ion Landé factors listed in `neutrons.py`. Ce³⁺ has a combined fit. Other entries default to j0. Override with `sw.ion("co2+", g=2.2)` when appropriate. The current reduction applies a common factor to equivalent ions.

The numerical table comes from the public-domain [periodictable 2.1.0 magnetic coefficients](https://sources.debian.org/src/python-periodictable/2.1.0-1/periodictable/magnetic_ff.py), following [Brown, International Tables C §4.4.5](https://onlinelibrary.wiley.com/iucr/itc/Cb/ch4o4v0001/). Pr³⁺ j2 uses the Brown row in [Sunny 0.7.8](https://github.com/SunnySuite/Sunny.jl/blob/v0.7.8/src/FormFactor.jl). The Yb³⁺ fit uses rounded coefficients. Saved measurements carry the selected coefficients and source.

## Symmetry-related domains

By default a calculation uses the order you supplied. To average over
its distinct orientations, pass `calc.domain_rotations()` to `plan` or
`run`. For the zero-field Yb₂Ti₂O₇ example above, the net moment can
point along any of the six signed cubic axes.

```python
ops = calc.domain_rotations()
print(len(ops))  # 6
domains = calc.plan(line, rotations=ops)
print(domains.summary())
```

Several symmetries may produce the same order. In K₂IrCl₆, reversing
the type-III pattern simply translates it. The 48 spatial symmetries
give three orientations, Z, X and Y. Only 16 symmetries preserve the
entire 12³ grid. To see how this affects a momentum window, use
`solve` from notebook 07 with the website's grid.

```python
iridate = solve(12, .1)
print(len(iridate.symmetries()))                      # 48
print(len(iridate.symmetries(grid_compatible=True)))  # 16
ops = iridate.domain_rotations()
box = sw.box(axes=np.eye(3), half_width=[.04, .04, .20])
cut = iridate.run(sw.point([1, .5, 0]), window=box, rotations=ops)
print(cut.array("domain_drawn")[:, 0])  # [5 3 3]
```

Swim holds the box fixed in the laboratory and projects the neutron
response at each sampled Q. Each domain gets one third of the weight
even though the first has five samples and the others have three.
Pass `weights=[2, 1, 1]` to give the reference domain half the population.
For a path without a window, Swim uses the exact points common to
the selected grids.

For independently calculated states, use `sw.average([a, b], weights=[2, 1])`
on compatible results in a common frame. See the
[domain reference](../docs/python.md#domains) and
[website controls](../docs/solver.md#magnetic-domains-on-the-website).

## Storage and jobs

To follow a domain as the field changes, start each minimization from the previous solution. Here the applied fields are in energy units and the spectra are queued after the orders have been found.

```python
jobs = {}
previous = order
for b in (0., .01, .02):
    m = model.copy()
    m.fields = np.tile(
        [0, 0, b], (len(order), 1),
    )
    previous = m.minimize(previous)
    field = sw.calculation(
        m, grid=16, order=previous,
    )
    jobs[f"field_{b}"] = field.plan(line)

results = sw.queue(jobs, out="fields")
```

The local queue runs one job at a time. It shares the native state between adjacent cuts on the same calculation and releases tables it created when moving to another calculation. It skips completed matching inputs and native builds, and rejects conflicting outputs. An interrupted measurement starts over.

**In memory.** Small measurements use an in-memory HDF5 buffer. When the estimated response and averaging buffers exceed 128 MiB the calculation stages them on disk. This threshold excludes solver tables, geometry, metadata and individual spectra. Set `scratch` to choose a temporary directory. Pass `save="cut.h5"` to stage a result next to its destination and publish it once complete. Existing files are preserved. The destination filesystem must support hard links.

**What gets saved.** Choose `keep="tensor"` for polarization, `"channels"` for scalar files or `"sites"` for individual-Q diagnostics. A file records the resolved Hamiltonian, initial directions, solver settings, module hashes, energy normalization, geometry and sampling settings. If any rows were solved, `cut.array("prepared_order")` gives the actual spin directions. A fully inaccessible request skips the solve.

**Rebuild the input.** The saved model includes both directions of every bond. Reopening it restores exactly those terms. This example changes the grid and keeps the solver settings from a native result.

```python
previous = sw.load("yb.h5")
restored = previous.spin_model()
finer = sw.calculation(
    restored, grid=48,
    **previous.source["settings"],
)
print(finer.plan(line).summary())
```
