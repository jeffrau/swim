# Swim in Python

[Python API reference](../docs/python.md) · [Installation](#installation)

You can define the model with arrays or [build it from symmetry](#build-a-model-from-symmetry). Python passes the model straight to the C++ solver in the same process. You can change a cut, reuse the prepared calculation and plot the result without creating any files.

## From arrays to a spectrum

A square-lattice ferromagnet needs one site and two bonds per cell. The two primitive translations are `a1` and `a2`. The field sets the gap to 0.5.

```python
import swim as sw

cell = sw.unit_cell(
    a1=[1, 0, 0],
    a2=[0, 1, 0],
    sites=[[0, 0, 0]],
    angstrom_per_unit=3.,
)
square = sw.spin_model(
    cell, fields=[[0, 0, .5]],
)
square.add_exchange(cell.neighbours(1), -1.)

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
print(result.reference_energies().values[:, 0])
image = result.image(energy_sigma=.05)
image.plot()
```

The colour scale gives $\mathrm{spin}^2$ per unit energy per magnetic cell. Here
the cell has one spin. The 16 × 8 grid sets the momenta. Its 128 points
are already accounted for in the [Fourier normalization](../docs/normalization.md).

The first mode along $\Gamma$ → X → M → $\Gamma$ runs from 0.5 to 2.5 to 4.5 and back to 0.5. Run [the example](../examples/square.py) with `python3 -m examples.square`. It prints the dispersion and the equal-time intensity along the path without opening a display.

## Installation

Use Python 3.10 or newer, Python development headers, pybind11, NumPy and h5py.
Matplotlib draws figures. SciPy smooths spectra and refines ordering wavevectors.
The C++ build needs CMake, a C++17 compiler, Eigen and OpenMP. Both CPU and CUDA
builds include [classical minimization](#minimize-the-classical-energy).
From the repository root, install in editable mode for use in other directories.

```sh
python3 -m pip install -e '.[native]'
cmake -S . -B build/cpu -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -Dswim_python=on
cmake --build build/cpu -j 4 \
    --target spinwaves_python
python3 -m examples.square
```

The `spinwaves_python` target builds `_swim_symmetry` by default from
the bundled `vendor/crystal-symmetry` sources and tables. No separate
symmetry package is needed. If you update Swim, rerun the CMake configure
and build commands above, then restart any open notebook kernels.
Keep using `import swim as sw` and [`sw.space_group` or `sw.layer_group`](../docs/python.md#crystal-symmetry).

If you configure with `-Dswim_symmetry=OFF`, install `spglib` with `pip install -e '.[native,symmetry]'`
to keep domain discovery for explicit models. Constructing a model from
a group and recovering a group require the native module.

The CPU build uses the FFT module shipped with Eigen (`unsupported/Eigen/FFT`).
For CUDA, install the CUDA Toolkit including cuFFT. Configure `build/gpu`
with `-Dswim_backend=cuda` and `-Dswim_python=on`,
then build the same `spinwaves_python` target. CMake links cuFFT automatically.
To use a different build tree, set the environment variable `spinwaves_build`
to the build directory or the parent of `cpu` and `gpu` before importing the package.

By default a calculation uses CUDA when a GPU module and a usable device are present, then falls back to CPU. Specify `use_gpu=True` or `False` to require one backend. An explicit GPU request fails if CUDA is unavailable. You can open and plot saved HDF5 results with just the Python package.

Both backends prepare soft harmonic modes on the CPU. The additional
[Green function check](#check-a-soft-mode) is off by default.

## Build a model from symmetry

### Start with a matrix

Take the square compass ferromagnet with $J=1,\ K=5$. On the x
bond the exchange matrix is diagonal with entries −6, −1, −1. Choose
the bond by its Cartesian displacement. The shift in the call to
`add_exchange` counts primitive translations.

```python
import numpy as np
import swim as sw

layer = sw.layer_group(61)
layer.add_orbit("a")
unit = layer.unit_cell()
b = next(b for b in unit.neighbours(1) if np.allclose(abs(unit.delta(b)), [1, 0, 0]))
print(layer.bond(b.i, b.j, b.shift))
layer.add_exchange(b.i, b.j, b.shift, tensor=np.diag([-6., -1., -1.]))
compass = layer.model(order=[[1, 0, 0]])
```

The fourfold rotation gives the y bond. For the [honeycomb example](../examples/rucl3.py),
run `python3 -m examples.rucl3`. The [symmetry guide](../docs/symmetry.md#check-an-exchange-matrix-from-a-paper)
shows how to check the spin axes, read a rejected matrix and fit a
tensor explicitly. [Notebook 04](../notebooks/04_kitaev_field.ipynb)
uses the vertical bond to construct a pure Kitaev model.

### A pyrochlore lattice

The magnetic sites occupy Wyckoff position `16d` of space group 227.
The conventional cubic cell contains 16 sites. The primitive cell used
by the solver contains four.

```python
import swim as sw

c = sw.space_group(227, a=1)
sites = c.add_orbit("d")
print(sites)                       # (0, 1, 2, 3)
print(c.moment_basis(0))
print(c.bond(0, 1).basis.labels)   # ['J', 'Dy', 'Γxx', 'Γyz']
```

Choose the Heisenberg and Dzyaloshinskii–Moriya coefficients on the
bond from site 0 to site 1. Swim generates all 12 nearest-neighbour
bonds and includes both directions in the solver model.

```python
bonds = c.add_exchange(0, 1, coefficients={"J": .18, "Dy": -.02})
model = c.model()
print(len(bonds.members), len(model.exchanges))  # 12 24

recovered = sw.symmetry.recover(model)
print(recovered.info.number)                     # 227
```

`sw.symmetry.recover(model)` finds the editable parent crystal without
the fields or order. For a supercell, `recovered.model(primitive=True)`
gives the chemical cell. Pass the original fields and order to
`recovered.model(fields=model.fields, order=model.order)` to restore an
ordered input in its original site order. See the
[four-site K₂IrCl₆ example](../docs/symmetry.md#recover-the-cubic-parent).

The numbers illustrate the tensor convention. To use an anisotropic
moment, pass `g={"gxx": 2., "gxy": .1}` in the original `add_orbit`
call. You can also pass a full 3 × 3 matrix as `g`. The
[moment example](../docs/symmetry.md#check-a-g-tensor) explains how to
read its rows and columns. Inspect `c.frames[0]` to see the resulting matrix. An explicit
doublet can change which coefficients are allowed. Check the labels
again after choosing one from `c.info.position("d").doublets`. The choices
here are `"G4g"`, `"G5g+G6g"` and `"Eg"`.

### Local axes and exchange coefficients

A non-Kramers doublet on 16d can have a longitudinal moment. Give
the local g factor and the Ising coupling directly.

```python
ising = sw.space_group(227)
ising.add_orbit("d", doublet="Eg", spin_basis="local", g={"zz": 6.})
bond = ising.add_exchange(0, 1, spin_basis="local", form="spherical",
                          coefficients={"zz": -.10})
print(bond.basis.labels)  # ['zz', '+-', '++']
```

Use `spin_basis="local"` on each input that uses local axes. Omitting
`form` in local axes selects Cartesian components. For ladder operators,
use `form="spherical"`. The key `"+-"` is the signed real coefficient
of $S_i^+ S_j^-$. See the [Er₂Ti₂O₇ and square-lattice examples](../docs/symmetry.md#signed-spherical-coefficients)
for the reference axes and signs.

Choose the axes for the exported model separately. To specify an order
along each site's local z axis, use `ising.model(spin_basis="local",
order=[[0, 0, 1]] * 4)`. The default `ising.model()` keeps solver axes.

The exported model keeps the `Eg` declaration in memory. You can
inspect the domains even though only the z component carries a moment.

```python
local = ising.model(spin_basis="local", order=[[0, 0, 1]] * 4)
print(sw.symmetry.recover(local).orbits[0].doublet)  # Eg
print(len(sw.symmetry.detect(local).representatives))  # 2
```

For a model read from numerical arrays, `doublets="auto"` searches
the catalogue. Here the Ising tensors alone allow three choices. Use
`doublets={0: "Eg"}` when you know the assignment, or restrict the
search to non-Kramers doublets with `kramers=False`. See
[Which doublet fits?](../docs/symmetry.md#which-doublet-fits).

### A honeycomb ferromagnet

Layer group 80 generates two sites from position `b` and three bonds
from a single nearest neighbour. Start with spins along z. At zero
field a spatial symmetry takes this order to the one along −z. A
field along z leaves a single domain.

```python
import swim as sw

layer = sw.layer_group(80, acute=True)
layer.add_orbit("b")
layer.add_exchange(0, 1, coefficients={"J": -1.})

order = [[0, 0, 1], [0, 0, 1]]
orbit = layer.detect(order=order)
print(len(orbit.representatives))  # 2

fields = [[0, 0, .5], [0, 0, .5]]
honeycomb = layer.model(fields=fields, order=order)
print(len(sw.symmetry.detect(honeycomb).representatives))  # 1

calc = sw.calculation(honeycomb, spin=.5, grid=8)
print(calc.quasiparticles([0, 0, 0]).energies)  # [0.5 3.5]
```

`detect` finds the symmetries that survive in the applied field. Here
the field along z reduces the two orientations to one. Use
`calc.domains()` to select orientations for a measurement.

See the [symmetry guide](../docs/symmetry.md) to build a non-Kramers
Ising model and project an exchange matrix. The [Python reference](../docs/python.md#crystal-symmetry)
lists coordinate conventions and [domain averaging options](../docs/python.md#domains).

### Magnetic supercells

Use `model.supercell` when the magnetic period is larger than the
chemical cell. For example, this one-site square antiferromagnet needs
two sites for Néel order.

```python
import swim as sw

lattice = sw.layer_group(61, a=1.)
lattice.add_orbit("a")
lattice.add_exchange(0, 0, [1, 0, 0], coefficients={"J": 1.})
chemical = lattice.model()
lt = chemical.luttinger_tisza(grid=8, vectors=False)
print(lt.minima)  # [[0.5 0.5 0. ]]

magnetic = chemical.supercell(q=lt.minima[0])
magnetic.order = [[0, 0, 1], [0, 0, -1]]
check = magnetic.stability(grid=8, spin=.5)
print(check.max_torque, check.minimum)  # 0.0 0.0
```

`q` selects the smallest compatible cell in the parent's `hkl` convention.
By default an existing order repeats unchanged. For one wavevector,
`axis` lets you rotate the spins in successive copies.
For a prescribed size use `chemical.supercell([2, 3])`. The native
symmetry extension is required. See [the full mapping](../docs/python.md#magnetic-supercells)
and [type-III order on the FCC lattice](../docs/symmetry.md#type-iii-order-on-the-fcc-lattice).

The two zero modes at $\Gamma$ of the magnetic cell rotate the Néel vector.
To check their character, project onto the two staggered transverse
patterns. Sum over the zero modes because the eigensolver can mix them.

```python
patterns = [
    [[1, 0, 0], [-1, 0, 0]],
    [[0, 1, 0], [0, -1, 0]],
]
weights = check.project(patterns)
print(check.eigenvalues[0, 0])            # [0. 0. 2. 2.]
print(round(float(weights[0, 0, :2].sum()), 6))  # 2.0
```

### Build a spiral from a mode

Take a chain with antisymmetric exchange along +z. The bond energy
is proportional to $(\mathbf S_i\times\mathbf S_{i+1})\cdot\hat{\mathbf z}$. Starting along +x, the next spin
should point along −y. For a positive quarter turn, choose −z as
the rotation axis.

```python
import numpy as np
import swim as sw

chain_cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
chain = sw.spin_model(chain_cell, order=[[1, 0, 0]])
chain.add_exchange(0, 0, [1, 0, 0], [[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
lt = chain.luttinger_tisza(grid=8)
print(lt.minima[:, 0])  # [0.25 0.75]

spiral = chain.supercell(q=lt.minima[0], axis=[0, 0, -1])
np.testing.assert_allclose(spiral.order[1], [0, -1, 0], atol=1.e-12)
test = spiral.stability(grid=8)
np.testing.assert_allclose([test.max_torque, test.minimum], 0., atol=1.e-12)
```

The four spins point along +x, −y, −x and +y in sequence. Check the
handedness against the lowest mode at $h=1/4$ (index 2). With the
$\exp(+i\mathbf q\cdot\mathbf R)$ convention, the real part of (1, i, 0) times this phase
gives exactly those directions.

```python
weight = lt.project([[1, 1j, 0]])
np.testing.assert_allclose(weight[2, 0], 1.)
```

The [rotation axis](../docs/python.md#magnetic-supercells) is in solver
spin coordinates. This constructs a trial order. Use [stability](../docs/python.md#check-an-order)
to check the torques and curvatures.
The [one-cell calculation](#calculate-a-spiral-in-one-cell) below compares
a rotating frame with an explicit four-site spiral.

### Find the triangular order

A 16 × 16 grid misses the corners of the triangular Brillouin zone.
Start there, refine the wavevector and use it to construct the
three-sublattice 120° state of a nearest-neighbour antiferromagnet.

```python
import numpy as np
import swim as sw

triangle = sw.layer_group(80, a=1., acute=True)
triangle.add_orbit("a")
triangle.add_exchange(0, 0, [1, 0, 0], coefficients={"J": 1.})
af = triangle.model(order=[[1, 0, 0]])

candidate = af.luttinger_tisza_minimum(grid=16)
print(candidate.hkl)
print(round(float(candidate.minimum), 12))  # -3.0
```

The acute primitive vectors enclose 60°. In that basis the two
corners have coordinates (⅓, ⅔) and (⅔, ⅓). The crystal keeps its
conventional `hkl` basis. For instance, primitive (⅓, ⅔) gives
conventional (⅓, ⅓, 0) here.
Check the period in primitive coordinates, then pass the model's own
`hkl` row to `supercell`.

```python
primitive = af.cell.vectors @ candidate.q / (2*np.pi)
np.testing.assert_allclose(np.sort(primitive % 1), [1/3, 2/3], atol=1.e-12, rtol=0.)

ordered = af.supercell(q=candidate.hkl, axis=[0, 0, 1])
check = ordered.stability(q=[0, 0], spin=1.)
per_site = ordered.energy(spin=1.) / len(ordered.order)
print(len(ordered.order), per_site)  # 3 -1.5
np.testing.assert_allclose(per_site, candidate.minimum / 2)
np.testing.assert_allclose(check.max_torque, 0., atol=1.e-12)
```

For unit spins the energy per site reaches half the lowest exchange
eigenvalue. Checking $\Gamma$ here tests stationarity in the magnetic cell.
Use `ordered.stability(grid=24, spin=1.)` to inspect curvatures across
the zone. For an incommensurate minimum, see the
[$J_1\text{–}J_2$ chain](../docs/python.md#refine-an-ordering-wavevector).

### Check a soft mode

Use the triangular model `ordered` above to check whether roundoff
affects the spectrum at $\Gamma$. Keep the same grid, pinning and linewidth
for both runs. The approach specifies the neutron projection at $\mathbf Q=0$.

```python
gamma = sw.point([0, 0, 0], approach=[1, 0, 0])
settings = dict(grid=12, spin=2.5, pinning=.0003,
                energy=(0, 11), bins=220, delta=.1)
normal = sw.calculation(ordered, **settings)
refined = sw.calculation(ordered, refine_green=True, **settings)

a = normal.run(gamma, keep="sites")
b = refined.run(gamma, keep="sites")
print(np.max(np.abs(b.array("sites") - a.array("sites"))))
```

The default run skips the Green function sensitivity check. The second
run checks for amplified rounding errors and recomputes the Green function
at affected frequencies in higher precision on the CPU. The two spectra
can agree exactly. Both runs use the same automatic
[soft-mode preparation](../docs/solver.md#soft-modes-and-numerical-precision).
On the 36 × 36 triangular grid, the full path requires `refine_green=True`
to match symmetry-related components at `rtol=2e-10` and `atol=2e-11`
when testing real and imaginary parts separately. Full spectra always
evaluate each distinct momentum directly.

## Conventions and reuse

**Geometry.** Specify `a1` for a chain, add `a2` for a layer and `a3` for a 3D cell. Each primitive translation and site position has three Cartesian components. One length unit equals `angstrom_per_unit` Å. Inspect `cell.a1`, `cell.a2` and `cell.a3` directly. Unused axes are `None`. Chains and layers can have any orientation. The extra reciprocal axes complete the coordinate system without introducing periodic images.

**Moments.** Give one 3 × 3 frame per site. Its columns map local spin components into the Cartesian magnetic moment, including the g tensor. Frames default to the identity. The order consists of unit vectors in the local spin basis.

**Fields.** For energies in meV, set `fields = 0.05788382 * field_tesla`
with one laboratory vector per site in a NumPy array. Swim applies
`model.cell.frames[i].T @ model.fields[i]` once. For a 5 T field
along z and $g=2$ the stored z component is 0.2894191 meV and the
Zeeman energy is 0.5788382 meV. The [website](../docs/solver.md#set-a-magnetic-field)
defaults to tesla. Its Python export converts `field_tesla` to meV
regardless of the [project units](../docs/solver.md#project-units).

**Neighbours.** `cell.neighbours()` gives the nearest shell. Pass 2 for the next distinct distance, 3 for the third, and so on. You can also call `sw.neighbours(cell, 2)` as in C++. Both forms accept the spelling `neighbors`. On the square lattice the second shell contains the diagonals.

```python
for bond in sw.neighbours(cell, 2):
    print(bond.i, bond.j, bond.shift)
    print(cell.delta(bond))
```

`bond.i` and `bond.j` are zero-based site indices. `bond.shift` gives the
integer cell translation of the second site. `cell.delta(bond)` gives
the full Cartesian displacement, including the basis positions. In a
[skew cell](../docs/python.md#neighbour-shells) a nearest neighbour can
lie several primitive translations away. In a layer, the height
difference between sites contributes to the length.

For a coupling that changes sign on reversal, specify the direction
explicitly. For example, in the [DM chain](#first-energy-moment) the
matrix is for the positive x bond. The order and orientation of bonds
returned by `neighbours` can change even when the distances are identical.

**Counting bonds.** Use `model.add_exchange(cell.neighbours(), -1.)` to
put one scalar on every first neighbour. For a near-degenerate shell,
`cell.neighbours(tolerance=1.e-8)` uses the inclusive tolerance of GLC.
For a matrix, loop over bonds and choose each orientation explicitly. `model.add_exchange(bond, exchange)` adds its reverse with the transposed matrix and opposite offset. This gives four directed terms from two nearest-neighbour bonds on the square lattice. A scalar exchange means that scalar times the identity. You can still enter an individual bond with `model.add_exchange(i, j, shift, exchange)`. Set unused shift entries to zero. An on-site term appears once. Use `reverse=False` only when entering the directed terms yourself.

**Reuse.** A calculation takes a snapshot. Editing the original model or array leaves earlier calculations unchanged. The first run prepares the order automatically. Call `fm.prepare()` to do that ahead of time. For nonlinear calculations the first spectrum builds the modes and response tables. Later cuts share these tables until the 3D dipolar approach changes or you call `fm.close()`. A later run can prepare the calculation again.

## Using a GLC model

For a spin-3/2 ferromagnetic chain take $J=-1$ and $g=2$. The laboratory
field energy is 0.25, so the gap is 0.5. With both packages installed,
the same Hamiltonian can give a magnon energy in Swim and the
high-temperature energy series in GLC.

```python
import glc
import swim as sw

g = glc.model(glc.unit_cell([1]), field=[0, 0, 1], mu_b=.25)
a = g.add_spin(1.5, g=2.)
g.add_exchange(a, a, [1], -1.)

chain = sw.spin_model.from_glc(g, order=[[0, 0, 1]])
print(chain.spin, chain.energy())  # 1.5, -3.0 per cell
calc = sw.calculation(chain, grid=4)
print(calc.harmonic_modes([.5, 0, 0]).energies)  # [6.5]

back = glc.model.from_swim(chain, spin=chain.spin)
thermal = glc.high_temperature(back, order=4).run()
print(thermal.energy_per_cell.coefficients)  # approximately (0, -5, 0, 17/3)
```

Each conversion makes an independent copy. GLC fixes the spin when
building the model. Swim keeps it as a default that you can override
on the calculation. The two packages share Crystal Geometry, but you
can import a model without regenerating any bonds. See
[models from GLC](../docs/python.md#models-from-glc) for the supported
terms, units and conventions.

## Calculate a spiral in one cell

Take a chain with one spin per cell. The exchange on the positive
bond favours a quarter turn from +x to +y. In this example the
antisymmetric exchange has the opposite sign to the
[mode example](#build-a-spiral-from-a-mode).

```python
import numpy as np
import swim as sw

cell = sw.unit_cell([1, 0, 0], sites=[[0, 0, 0]])
chain = sw.spin_model(cell, order=[[1, 0, 0]])
chain.add_exchange(0, 0, [1, 0, 0], [[0, -1, 0], [1, 0, 0], [0, 0, -.8]])

spiral = chain.rotating_frame(q=[.25], axis=[0, 0, 1])
print(spiral.order_at([1]))  # [[0. 1. 0.]]
print(spiral.energy())       # -0.25 per spin at S = 1/2
```

The spins turn by 90° per cell. The rotating axes turn with them,
so the solver can use a single site. Pinning regularizes the zero
mode for the spin-wave calculation. It leaves the classical energy
above unchanged.

```python
settings = dict(spin=.5, pinning=.2, bins=40, delta=.05, threads=1)
twist = sw.calculation(spiral, grid=12, **settings)
line = sw.path([[0, 0, 0], [.5, 0, 0]])
cut = twist.run(line)
print(cut.tensor().shape)  # (7, 40, 3, 3)
print(twist.site_averages(cell=[1]).moment.round(6))
# [[0.       0.489904 0.      ]]
```

Check the full nonlinear response against a four-site supercell.
Both systems have twelve spins, so the larger cell needs only three
grid points. Swim reports the tensor per input cell. Divide the
four-site result by four to compare the same weight per spin.

```python
four = chain.supercell(q=[.25], axis=[0, 0, 1])
explicit = sw.calculation(four, grid=3, **settings)
np.testing.assert_allclose(cut.tensor(), explicit.run(line).tensor() / 4, atol=1.e-12)
```

What changes on ten cells? The requested quarter turn puts 2½ turns
in the box. The spin at the far boundary points along −x. An axial
microwave field can still probe the uniform component.

```python
ten = sw.calculation(spiral, grid=10, **settings)
print(ten.order_at([10]))  # [[-1.  0.  0.]]
axial = ten.esr(polarization=[0, 0, 1], frequencies=[1.])
```

A drive along x needs momenta at ±2.5 grid steps. That call raises
on this grid. Keep twelve cells for the original pitch, or explicitly
choose the nearest periodic spiral on ten cells.

```python
rounded = sw.calculation(spiral, grid=10, spiral_q="nearest", **settings)
print(rounded.requested_q)  # [0.25 0.   0.  ]
print(rounded.effective_q)  # [0.2 0.  0. ]
transverse = rounded.esr(polarization=[1, 0, 0], frequencies=[1.])
```

The rounded spiral turns by 72° per cell. It is a different magnetic
state. See [rotating frames](../docs/python.md#rotating-frames) for
the symmetry test, coordinate conventions and available measurements.

To repeat the calculation on a different grid, use the model and settings
from the saved cut. Swim remembers the original quarter turn.

```python
rounded.run(line, save="spiral.h5")
saved = sw.load("spiral.h5")
again = sw.calculation(saved.spin_model(), grid=12, **saved.source["settings"])
print(again.effective_q)  # [0.25 0.   0.  ]
print(again.run(line).array("rotation_shifts")[:, 0])  # [ 0  3 -3]
```

### Does the quantum correction change the pitch?

Use the exact quarter turn in `twist` above. In this chain the harmonic
energy is symmetric about $1/4$, so the leading shift vanishes.

```python
pitch = twist.quantum_pitch()
np.testing.assert_allclose(pitch.shift_1, 0., atol=1.e-12)
np.testing.assert_allclose(pitch.q, [.25, 0, 0], atol=1.e-12)
print(pitch.stiffness)  # [[9.8696044]]
```

Why start at $1/4$? At $1/5$ the two neighbours still exert equal
and opposite torques on each spin. Increasing the pitch towards
$1/4$ lowers the classical energy even though the net torque is zero.
The pitch itself must also be stationary.

`spiral.minimize()` relaxes spins at a **fixed** pitch.
To [minimize the classical energy](../docs/python.md#minimize-a-classical-pitch)
over the pitch and reference spins together, start from a guess.

```python
guess = chain.rotating_frame(q=[.2], axis=[0, 0, 1])
minimum = guess.minimize_pitch(spin=.5)
print(guess.rotation.q[0])              # still 0.2
print(round(minimum.rotation.q[0], 6))  # 0.25
```

`minimum` is a new model. Pass it to `sw.calculation` with the default
`spiral_q="exact"`. You can skip the search when you already know
the classical minimum. `quantum_pitch()` requires an exact pitch,
quantum statistics at zero temperature and no quartic iteration.

For a nonzero shift, try the [Cs₂CuCl₄ example](../docs/python.md#quantum-pitch-shift).
On the $12\times12$ grid the classical value $q_b=0.553281$ becomes
about $0.530381$ at first order and $0.518969$ at second order.
`calc.quantum_pitch(order=2)` returns both increments and their sum
with the classical pitch in `q`. The calculation keeps its original
pitch. Check the dependence on grid size and
[pinning](../docs/python.md#zero-modes-and-pinning). A [second-order
warning](../docs/python.md#pitch-shift-warnings) can flag loss of
precision at weak pinning or a large correction.

## Single-ion anisotropy

For a spin-3/2 ion with an easy axis along z, add a negative zz entry.
The tensor is in the same spin axes as the order. The field is in
Cartesian coordinates. Here the moment frame is the identity.

```python
import numpy as np
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
ion = sw.spin_model(cell, fields=[[0, 0, 1.6]], order=[[0, 0, 1]])
ion.add_single_ion(0, np.diag([0, 0, -.18]))
single = sw.calculation(ion, spin=1.5, grid=1)
mode = single.quasiparticles([0, 0, 0])
print(mode.reference_energies, mode.energies)  # [2.14] [1.96]
```

The field contributes 1.6 to the gap. The anisotropy contributes
$0.18\,[(3/2)^2-(1/2)^2]=0.36$, giving 1.96. The harmonic approximation
gives 2.14. Set `spin` explicitly here. For a quantum spin ½ a symmetric
single-ion tensor adds only a constant, so omit it in a doublet model.

Use [`crystal.add_single_ion`](../docs/symmetry.md#single-ion-anisotropy)
to generate all symmetry-related tensors. See the
[API reference](../docs/python.md#single-ion-anisotropy) for how Swim
stores them.

## Check a zero mode

Consider the nearest-neighbour Heisenberg antiferromagnet on the
diamond lattice. The two sites of the primitive cell point in opposite
directions. Space group 227 generates the four nearest neighbours
from one bond.

```python
import numpy as np
import swim as sw

crystal = sw.space_group(227, a=1.)
crystal.add_orbit("a")
bond = crystal.unit_cell().neighbours(1)[0]
crystal.add_exchange(bond.i, bond.j, bond.shift, tensor=np.eye(3))
diamond = crystal.model(order=[[0, 0, 1], [0, 0, -1]])

bare = sw.calculation(diamond, spin=.5, grid=8)
report = bare.zero_modes()
for p in report.points:
    print(p.index, p.nullity, p.singular)  # (0, 0, 0) 2 2
```

Both directions at $\Gamma$ are singular. The nonlinear calculation
needs this point in its internal sum even for a spectrum away from
$\Gamma$. Without pinning it stops with `Unregulated zero mode`.

Inspect the suggested field and its effect on the zero modes before
deciding whether to use it.

```python
print(f"{report.first_positive:.8f}")    # 0.11302884
print(f"{report.suggested:.8f}")         # 0.01130288
print(f"{report.trial_gap:.8f}")         # 0.15045832
print(f"{report.trial_density[0]:.8f}")  # 0.01204129
print(bare.pinning)                      # 0.0
```

Multiplying the suggested field by $S$ gives the stiffness shift,
5% of the smallest positive stiffness. The trial density includes only $\Gamma$, with its weight of
$1/8^3$. Compare that with the **full** density on two grids.

```python
for length in (8, 16):
    pinned = sw.calculation(diamond, spin=.5, grid=length, pinning="auto")
    density = pinned.site_averages().density[0]
    print(length, f"{pinned.pinning:.8f}", f"{density:.8f}")
# 8 0.01130288 0.12208517
# 16 0.00287518 0.12008361
```

The estimate decreases on the finer grid. To isolate the effect of the
field at a fixed size, repeat with a fraction of the estimate.

```python
weaker = sw.calculation(diamond, spin=.5, grid=8, pinning=bare.pinning_scale() / 2)
print(weaker.site_averages().density.round(8))  # [0.12825259 0.12825259]
```

The density changes more on halving the field at size eight than it
did on doubling the grid with `"auto"`. Check both dependences for
the quantity you intend to report. The trial gap comes from the added
field. See the [zero-mode reference](../docs/python.md#zero-modes-and-pinning)
for regular ferromagnetic zeros, static inverses and dipolar directions.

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
$\mathbf q=(1/4,0,0)$. The magnon energy shifts from about 2.646 to 2.678.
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
and quartic spectra. Use `momentum_window=sw.box(...)` on `run` separately to
average over momentum. Plot smoothing with `energy_sigma` is another operation.

## Finite-temperature spectra

Use the same square-lattice model to resolve both signs of the energy transfer.

```python
warm = sw.calculation(
    square, order=[[0, 0, 1]], grid=(16, 8),
    kbt=.15, energy=(-6, 6), bins=512, delta=.025,
)
cut = warm.run(scan)
print(cut.source["settings"]["temperature"])
```

Here `kbt` means $k_{\mathrm B}T$ in exchange energy units. At positive
temperature the nonlinear longitudinal signal includes scattering of thermal magnons,
even for a collinear ferromagnet. The default `statistics="quantum"`
uses the Bose occupation $n(\varepsilon)=1/(\exp(\varepsilon/(k_{\mathrm B}T))-1)$.
The one-magnon weights include $1+n$ for energy loss and $n$ for energy
gain, each evaluated at the corresponding positive excitation energy.
See the [solver conventions](../docs/solver.md#finite-temperature) for
resolution, zero-frequency scattering and the stability requirements.

## Classical spin waves

Use `statistics="classical"` with positive `kbt`. Set `spin` to
the spin length. Swim uses equipartition directly, so the temperature
can be small compared with the exchange. The spin reduction should stay
small compared with the spin length.

For the square ferromagnet above, the zone-centre energy is 0.5.
At $k_{\mathrm B}T=0.05$ each sign of the energy transfer carries an occupation
of $k_{\mathrm B}T/\varepsilon=0.05/0.5=0.1$.

```python
classical = sw.calculation(
    square, order=[[0, 0, 1]], spin=1., grid=(16, 8),
    statistics="classical", kbt=.05, linear=True,
    energy=(-10, 10), bins=500, delta=.025,
)
poles = classical.harmonic_modes([0, 0, 0])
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
and `scan` from the first example. This calculation iterates the static
quartic correction at fixed order and omits cubic terms. It works at zero
and finite temperature.

```python
sc = sw.calculation(
    square, order=[[0, 0, 1]], grid=(16, 8),
    self_consistent="quartic", kbt=.5,
    energy=(-6, 6), bins=512, delta=.025,
)
sc_cut = sc.run(scan)
history = sc.convergence()
print(history.iterations, history.residual)

x = (.5, 0, 0)
print(sc.harmonic_modes(x).energies)           # [2.5]
print(sc.quasiparticles(x).energies)  # about [2.4512]
```

The run solves for the correction automatically. On this 16 × 8 grid the
energy at X changes from 2.5 to about 2.4512. To compare the whole path, plot
`sc.harmonic_modes(scan).energies` and `sc_cut.reference_energies().values`.
The latter reads the converged dispersion from the result. The spectrum
includes transverse and longitudinal scattering with zero mixed response.

The same `sc` gives the [free energy of the converged state](#self-consistent-quartic-free-energy).

Check grid convergence separately from the iteration residual. For example,
doubling both grid lengths to `(32, 16)` gives four times as many momenta.
For this model the [quartic contraction](../docs/solver.md#quartic-contraction)
scales linearly with that count. With Ewald dipoles, Swim uses FFTs by default.

If the initial Hamiltonian is unstable, check the order. A starting
shift such as `solver=dict(initial_shift=.1)` can stabilize the first iteration.
It leaves the target Hamiltonian unchanged.

Quartic iteration uses Anderson by default. Omitting `quartic_solver`,
passing `"auto"` and passing `"anderson"` are equivalent. For Broyden,
use `solver=dict(quartic_solver="broyden")`. To reproduce the previous
linear mixing iteration, use `solver=dict(quartic_solver="mixing")`.
Keep any starting shift in the same dictionary. The numeric `mixing`
sets the step fraction, including the first step and fallback to linear
mixing in the accelerated methods.

Compare the energies as well as `history.iterations` and the final
residual. Different methods can reach different roots at the same tolerance.
See the [K₂IrCl₆ comparison](../docs/symmetry.md#type-iii-order-on-the-fcc-lattice)
and [convergence diagnostics](../docs/python.md#quartic-self-consistency).

### Add a one-loop response

For a magnet with cubic interactions, first decide whether to change
the reference spin directions or only the spectrum.

- To leave the directions fixed, add `corrections="one_loop"` alongside
  `self_consistent="quartic"` in `sw.calculation`. The default
  `tadpole="auto"` then includes the transverse displacement once
  after convergence. `tadpole="iterate"` updates it inside the
  static solve. Both choices evaluate the dynamical diagrams afterwards.
- To find a nearby minimum of the centred Gaussian free energy first,
  set `order="quartic_minimize"` and supply starting directions on
  the model. This keeps the pitch fixed. `order="minimize"` still
  minimizes the classical energy.

The [canted dimer](../docs/python.md#one-loop-response-on-a-quartic-reference)
illustrates both choices. Compare the reference energies, the additional
on-shell shifts and the [static stiffness](../docs/python.md#static-stiffness).
Convergence of the first step alone does not establish stability of
the final response.

### Dipoles in an isolated layer

Two translations give a single layer. The [Ewald sum](../docs/solver.md#preparing-the-ewald-grid)
repeats it in the plane and keeps the height of each site. To add
a second sheet at a fixed distance, put its sites in the same cell.
Adding a third translation would make the stack periodic.

In this square layer the dipolar interaction favours in-plane spins.
A 1 meV field along z holds the spins perpendicular to the layer.
Use a 1 Å lattice spacing, an identity moment frame and $S=1$ to
check the energy scale against the [dipole energy](../docs/python.md#dipoles-in-chains-layers-and-bulk).

```python
import numpy as np
import swim as sw

sheet = sw.unit_cell([1, 0, 0], [0, 1, 0], sites=[[0, 0, 0]], angstrom_per_unit=1)
film = sw.spin_model(sheet, fields=[[0, 0, 1]], order=[[0, 0, 1]])
film_calc = sw.calculation(film, spin=1, grid=8, dipolar=True, linear=True)
origin = film_calc.harmonic_modes([0, 0, 0])
print(origin.energies)  # [0.27259232] meV

vertical = sw.path([[0, 0, .1], [0, 0, .4]], count=7)
scan_z = film_calc.run(vertical)
np.testing.assert_allclose(scan_z.q[:, 2], 2*np.pi*np.linspace(.1, .4, 7))
```

At $\Gamma$ the raw modes need no direction in 1D or 2D. To project
the neutron response at physical $\mathbf Q=0$, use
`film_calc.run(sw.point([0, 0, 0], approach=[1, 0, 0]))`.
The vertical scan keeps the same in-plane momentum at all seven points.
For this one-site layer the energies are constant. In a buckled layer,
relative phases can change the intensity along the scan.

### Checking a dipolar calculation

On a small grid you can check the default FFT result against the direct
momentum sum. Here the field opens a gap in a cubic ferromagnet. The
approach direction sets the Ewald limit at the internal $\Gamma$ point even
though the requested energy is at X.

```python
import numpy as np

cubic = sw.unit_cell(
    a1=[1, 0, 0], a2=[0, 1, 0], a3=[0, 0, 1],
    sites=[[0, 0, 0]], angstrom_per_unit=3.,
)
bulk = sw.spin_model(cubic, fields=[[0, 0, .5]], order=[[0, 0, 1]])
for bond in cubic.neighbours():
    bulk.add_exchange(bond, -1.)

def energy_at_x(method):
    c = sw.calculation(
        bulk, grid=4, kbt=.5, dipolar=True,
        self_consistent="quartic", solver=dict(quartic_sum=method),
    )
    x = sw.point((.5, 0, 0), approach=(1, 0, 0))
    return c.quasiparticles(x).energies

reference = energy_at_x("direct")
np.testing.assert_allclose(energy_at_x("auto"), reference)
np.testing.assert_allclose(energy_at_x("fft"), reference)
print(reference)  # [2.49399922]
```

`quartic_sum` controls the contraction independently of the iteration
method. All three runs above use Anderson. The default sum uses
the same Ewald cutoff, splitting parameter and directional limit as the
direct sum.

## Number-conserving harmonic models

For the default nonlinear solver, `diagrams="auto"` checks the harmonic pairing, hole amplitudes and
counterterms on the full internal grid. The check uses exact zeros.
For parallel spins coupled by Heisenberg and antisymmetric DM exchange,
the solver imposes the exact bond identity $\mathbf e_+^{\mathsf T}J\mathbf e_+=0$ before Fourier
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

calc = sw.calculation(kagome(), grid=32, kbt=.45,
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

The `"harmonic"` path can still include the static quantum shift from
[single-ion anisotropy](#single-ion-anisotropy). In the spin-3/2 example,
`single.diagram_path` reports `"harmonic"` and the gap is 1.96. Setting
`linear=True` would give 2.14.

The reduced paths keep the same tensor shapes. A vanishing channel
contains zeros. The density response includes connected fluctuations
at exactly equal energies. For
example, a flat magnon band with occupation n contributes $n(1+n)$ to the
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
print(modes.reference_energies, modes.energies, modes.linewidths)
sigma = warm.self_energy((.25, 0, 0), [.1, .2, .3])
print(sigma.normal[:, 0, 0], sigma.anomalous[:, 0, 0])
```

With quantum statistics, `zero_point_energy()` returns the half-sum per magnetic cell,
`thermal_free_energy()` the thermal contribution, and `free_energy()`
their sum with the classical and normal-ordering terms. Set `order` on
each calculation to supply states along a manifold.
With classical statistics the normal-ordering and zero-point terms
vanish. These calls use the bare harmonic energies. For temperature
derivatives see [heat capacity](#heat-capacity). For interaction effects,
see the [perturbative correction](#interacting-free-energy) or the
[self-consistent quartic free energy](#self-consistent-quartic-free-energy).

Both diagnostics accept a vector with an optional `frame`, or a point,
path, plane or volume on the exact grid. The geometry axes come first.
The mode arrays end in the band index. The complex `shifts` give the
on-shell energy correction and minus the half width. The retarded
self-energies end in (frequency, site, site). Both use the calculation's
`delta`.

## Harmonic modes between grid points

To follow a band smoothly from $\Gamma$ to X, choose the number of points on
the path. Here `warm` still has a 16 × 8 grid. Swim solves the harmonic
problem at all 101 momenta directly.

```python
dense = sw.path([(0, 0, 0), (.5, 0, 0)], count=101)
poles = warm.harmonic_modes(dense)
energy = poles.energies[:, 0]
loss = poles.intensity()[:, 0]
gain = poles.intensity(gain=True)[:, 0]
print(energy[[0, -1]])  # [0.5 2.5]
print(loss[0], gain[0])
```

Each intensity is the area of the first band's unpolarized neutron
peak per magnetic cell, including its Bose factor. Add pole areas
directly without a bin width. The path supplies the direction of approach
at $\Gamma$. Plot `gain` at `poles.gain_energies[:, 0]`, which uses the dispersion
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

## Electron spin resonance

Which sense of rotation excites a spin along $+z$? Take a spin ½
in a field with Zeeman energy 1 meV and an identity moment frame.
Calculate the uniform response once, then change the polarization.

```python
import numpy as np
import swim as sw

cell = sw.unit_cell([1, 0, 0], sites=[[0, 0, 0]])
ion = sw.spin_model(cell, fields=[[0, 0, 1]], order=[[0, 0, 1]])
resonance = sw.calculation(ion, spin=.5, grid=4, delta=.05)
energy = np.linspace(-1.5, 1.5, 601)
chi = resonance.susceptibility(frequencies=energy)

minus = chi.project([1, -1j, 0])
plus = chi.project([1, 1j, 0])
peak = np.argmax(minus.loss)
print(minus.energy[peak], minus.loss[peak].round(6))  # 1.0 10.0
print(plus.loss[peak].round(6))                       # -0.006246
```

For a field $\mathrm{Re}[\mathbf b\,e^{-i\omega t}]$, the drive
$(1,-i,0)$ excites the positive-energy pole. Its peak loss is
$S/\delta=10$ here. The opposite drive selects the pole at −1 meV.
Its small signed tail at +1 meV comes from the finite width.
The two curves retain this sign information.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(energy, minus.loss, label=r"$(1,-i,0)$")
ax.plot(energy, plus.loss, label=r"$(1,+i,0)$")
ax.axhline(0, color="0.6", lw=.6)
ax.set(xlabel="Energy (meV)", ylabel=r"Loss ($\mathrm{spin}^2$/meV per cell)")
ax.legend()
plt.show()
```

For one drive, use `esr` directly. It returns the same projection at
$\mathbf Q=0$. Its `absorption` multiplies the loss by the signed energy.
Both calls normalize the field vector.

```python
signal = resonance.esr(polarization=[1, -1j, 0], frequencies=energy)
np.testing.assert_allclose(signal.total, minus.total)
np.testing.assert_allclose(signal.absorption, energy * minus.loss)
```

For a spatially varying field, pass the wavevector or a path to
[`susceptibility`](../docs/python.md#dynamic-susceptibility).
See the [ESR reference](../docs/python.md#electron-spin-resonance)
and [derivation](../docs/dynamic_susceptibility.md).

To see how the external spin operators affect a peak, try the
[thermal spin example](../docs/python.md#product-of-corrected-spin-vertices).
The experimental `vertex_product=True` changes the ESR weight while
the resonance stays at 1 meV. The default is `False`.

## Harmonic Raman scattering

Can crossed light polarizations excite a single magnon? Take a
square-lattice ferromagnet in a 1 meV field along z. Give the x and y
bonds opposite $xz$ exchange. Their torques cancel in the Hamiltonian,
so the spins stay along z. The Raman operator $R_{xx}-R_{yy}$ subtracts
the two bond contributions and the torques add.

```python
import numpy as np
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], a2=[0, 1, 0], sites=[[0, 0, 0]])
magnet = sw.spin_model(cell, fields=[[0, 0, 1]], order=[[0, 0, 1]])
xz = np.array([[0, 0, .2], [0, 0, 0], [.2, 0, 0]])
magnet.add_exchange(0, 0, [1, 0, 0], -np.eye(3) + xz)
magnet.add_exchange(0, 0, [0, 1, 0], -np.eye(3) - xz)

raman = sw.calculation(magnet, spin=.5, grid=8, energy=(0, 2), bins=200, delta=.02)
r = raman.harmonic_raman()
crossed = r.project(incoming=[1, 1, 0], outgoing=[1, -1, 0])
difference = r.contract([1, -1, 0, 0, 0, 0])
print(f"{crossed.zeroth_moment:.4f}")              # 0.0100
print(f"{difference.zeroth_moment:.4f}")           # 0.0400
print(f"{crossed.total @ np.diff(r.edges):.6f}")  # 0.009873
```

The crossed polarizations select $(R_{xx}-R_{yy})/2$ because `project`
normalizes both vectors. Halving the amplitude divides the area by four.
The line at 1 meV has area 0.01 $\mathrm{meV}^2$ per cell. Integrating
the plotted curve from 0 to 2 meV misses the Lorentzian tails.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(crossed.energy, crossed.one_magnon)
ax.set(xlabel="Energy loss (meV)", ylabel="Raman density (meV per cell)", ylim=(0, None))
plt.show()
```

At positive temperature, the occupations of the modes also fluctuate.
Their connected weight at exactly zero transfer is available separately
even when the plot shows only the inelastic lines.

```python
hot = sw.calculation(magnet, spin=.5, grid=8, kbt=.5, energy=(-2, 2), bins=400, delta=.02)
signal = hot.harmonic_raman().project(incoming=[1, 1, 0], outgoing=[1, -1, 0])
print(f"{signal.zero_energy_weight:.8f}")  # 0.00109358
```

See the [two-magnon example and array
shapes](../docs/python.md#harmonic-raman-scattering) and
[exchange operator](../docs/raman.md).

## Perturbative Raman scattering

What changes when the uniform magnon can mix with two magnons?
Use the polarized `magnet` from the [crossed-polarization example](#harmonic-raman-scattering)
on a $5\times5$ grid. The same calculation gives both spectra.

```python
calc = sw.calculation(magnet, spin=.5, grid=5, energy=(0, 2), bins=200, delta=.02)
light = dict(incoming=[1, 1, 0], outgoing=[1, -1, 0])
bare = calc.harmonic_raman().project(**light)
p = calc.perturbative_raman().project(**light)

np.testing.assert_allclose(p.order_s3, bare.one_magnon, atol=1.e-14)
print(f"{p.order_s2.min():.6f}  {p.order_s2.max():.6f}")  # -0.081427  0.080622
print(f"{p.zeroth_moment:.4f}  {p.first_moment:.4f}")     # 0.0100  0.0100
```

The correction moves weight from just above 1 meV to just below it.
For this model the full area stays at 0.01 $\mathrm{meV}^2$ per cell
and the first moment at 0.01 $\mathrm{meV}^3$ per cell. Both moments
include transitions outside the plotted range.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(bare.energy, bare.total, label="Harmonic")
ax.plot(p.energy, p.total, label="Through order $S^2$")
ax.plot(p.energy, p.order_s2, label="Order $S^2$ term")
ax.axhline(0, color="0.6", lw=.6)
ax.set(xlim=(.8, 1.2), xlabel="Energy loss (meV)", ylabel="Raman density (meV per cell)")
ax.legend()
plt.show()
```

Try `delta=.01` with the same bins. The strict expansion of the shifted
peak gives a negative total in the bin just above 1 meV. Keep the
negative values when plotting or integrating. The sign change shows
where a first-order expansion of a narrow line becomes unreliable.

Here the one-magnon weight starts at $S^3$, so the $S^2$ term is its
first relative $1/S$ correction. For a channel that starts with a pair,
the same call gives only the leading weight. Run [the example](../examples/raman.py)
with `python3 -m examples.raman`. See the [API](../docs/python.md#perturbative-raman-scattering)
and [derivation](../docs/raman.md#strict-expansion-through-order-s-squared).

## Static structure factor

Use `static_structure_factor` to include the effects of interactions at
equal time. Reuse the [warm square ferromagnet](#finite-temperature-spectra)
and the grid path `scan` from the [first example](#from-arrays-to-a-spectrum).

```python
static = warm.static_structure_factor(scan)
diffuse = static.intensity("connected")
bragg = static.intensity("bragg")
print(static.ll[0, 2, 2].real)     # about 0.000943
print(static.bragg[0, 2, 2].real)  # about 31.882
```

At $\Gamma$, fluctuations in the thermal magnon number give the first value.
This scattering has zero energy transfer and stays in `connected`. The
second value comes from the mean magnetization of the 128-cell system.
`static.intensity()` includes both contributions. To leave out the Bragg
peak, use `warm.static_structure_factor(scan, include_bragg=False)`.
This also avoids the extra Bragg calculation for models with cubic terms.

Use exact grid points here. The 101-point path above visits momenta
between nodes of the 16 × 8 grid. See the [array shapes and projection
options](../docs/python.md#static-structure-factor).

## Static susceptibility

Use the same [square ferromagnet](#finite-temperature-spectra) and
`scan` to follow the response to a weak field. The first point is $\Gamma$,
where the field is uniform. The order is along z.

```python
import numpy as np

chi = warm.static_susceptibility(scan)
print(chi.total.shape)  # (19, 3, 3)
print(chi.total[0].diagonal().real.round(8))  # [0.99815316 0.99815316 0.00628506]
```

For this isotropic ferromagnet a transverse field tilts the magnetization.
The uniform x response is the magnetization divided by the field $h=0.5$.
Total $S^z$ is conserved, so its response is the [connected variance](#static-structure-factor)
divided by $k_{\mathrm B}T=0.15$. Check both against the same calculation.

```python
magnetization = warm.site_averages().moment[0, 2]
np.testing.assert_allclose(chi.total[0, 0, 0], magnetization / .5)
np.testing.assert_allclose(chi.total[0, 2, 2], static.connected[0, 2, 2] / warm.kbt)
```

Use `static.connected` here because `static.total` includes the Bragg
peak. For quantum spins the variance formula generally fails for
components that do not commute with the Hamiltonian. For
[classical spins](../docs/classical.md#static-susceptibility) it applies
to the full tensor. See the [API reference](../docs/python.md#static-susceptibility)
and the [derivation](../docs/static_susceptibility.md).

### Check the field derivative

Tilt the field slightly in either direction along x. At each field,
follow the same ordered state and keep the temperature fixed. Here
the spins align with the field exactly. For anisotropic exchange,
find the stationary order again at each step.

```python
def shifted(hx):
    field = np.array([hx, 0., .5])
    tilted = square.copy()
    tilted.fields = [field]
    tilted.order = [field / np.linalg.norm(field)]
    return sw.calculation(tilted, grid=warm.grid, kbt=warm.kbt)

step = 1.e-4
plus, minus = shifted(step), shifted(-step)
mx_plus = plus.site_averages().moment[0, 0]
mx_minus = minus.site_averages().moment[0, 0]
slope = (mx_plus - mx_minus) / (2 * step)
curvature = (
    plus.free_energy() - 2 * warm.free_energy() + minus.free_energy()
) / step**2
np.testing.assert_allclose([slope, -curvature], chi.total[0, 0, 0], rtol=1.e-6)
```

Both the slope of the x moment and the negative curvature of the free
energy give $\chi_{xx}\simeq 0.998153$. Use the default `free_energy()` here.
Differentiating the interaction correction twice would add terms one
order beyond this susceptibility.

### Neutron and susceptibility maps

Use the same grid points for an equal-time neutron map and the response
to a field along [110]. On the 16 × 8 grid the steps in h and k are
1/16 and 1/8. The first axis of each map is h, the second is k.

```python
hk = sw.plane(
    "hk0", u_range=(0, .5, 9), v_range=(0, .5, 5), approach=(1, 0, 0),
)
corr = warm.static_structure_factor(hk, include_bragg=False)
response = warm.static_susceptibility(hk)

neutron_map = corr.intensity()
b = np.array([1., 1., 0.]) / np.sqrt(2)
field_map = (b @ response.total @ b).real
print(neutron_map.shape, field_map.shape)  # (9, 5) (9, 5)
```

The neutron map sums moment fluctuations perpendicular to Q.
At $\mathbf Q=0$ the projection uses `approach`. The susceptibility map
measures the response along `b` even when Q points along the field.
For `imshow` with h horizontal, transpose each map.

X is at $(h,k)=(1/2,0)$, index `[-1, 0]`. Check this point in
conventional and Cartesian coordinates.

```python
x_hkl = np.array([.5, 0., 0.])
x_cart = x_hkl @ warm.frame("hkl")
chi_x = warm.static_susceptibility(x_hkl)
corr_x = warm.static_structure_factor(x_cart, frame="cartesian")
np.testing.assert_allclose(chi_x.total, response.total[-1, 0])
np.testing.assert_allclose(corr_x.connected, corr.connected[-1, 0])
```

Both calls also accept a path. Each segment includes both endpoints.
A shared waypoint occurs twice, with the direction of each segment in
`.approach`. The two projections can differ at $\mathbf Q=0$.

## First energy moment

What changes if a magnon costs a different energy at Q and −Q?
Take a chain in a field along z with a Dzyaloshinskii–Moriya exchange
on each bond. At $\mathbf Q=(1/4,0,0)$ the energy loss and gain peaks sit at
1.125 and −0.875. Each contributes its signed energy times its area.

```python
import numpy as np
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
chain = sw.spin_model(cell, fields=[[0, 0, 1]], order=[[0, 0, 1]])
d = .125
chain.add_exchange(0, 0, [1, 0, 0], [[0, d, 0], [-d, 0, 0], [0, 0, 0]])

q = np.array([.25, 0, 0])
calc = sw.calculation(chain, spin=.5, grid=4, kbt=.5)
first = calc.first_moment(q)
fsum = calc.first_moment(q, symmetrized=True)
reverse = calc.first_moment(-q)
np.testing.assert_allclose(fsum.total, (first.total + reverse.total.T) / 2, atol=1e-13)
print(f"{first.total[0, 0].real:.8f}")  # 0.17799248
print(f"{fsum.total[0, 1].imag:.8f}")   # 0.01121329
```

The default result is ordered. The quantum f-sum uses the transpose at
the opposite momentum, so even its xy entry can have an imaginary part.
The example includes the first nonlinear correction. As a separate
check in linear theory, weight both sets of bare poles by their energies.
`gain_energies` already carries the minus sign.

```python
linear = sw.calculation(chain, spin=.5, grid=4, kbt=.5, linear=True)
poles = linear.harmonic_modes(q)
loss = poles.energies[0] * poles.weights[0]
gain = poles.gain_energies[0] * poles.gain_weights[0]
np.testing.assert_allclose(linear.first_moment(q).total, loss + gain, atol=1e-13)
```

This check uses the chain's single band. For several bands, sum over
all of them. The [direct calculation](../docs/python.md#first-energy-moment)
needs no energy range or linewidth. See the [sum rule and independent
checks](../docs/first_moment.md).

## Ordered moments

To find how much of the spin remains along the ordered direction, average
over the full internal grid. Changing the path or plane has no effect.

```python
sites = warm.site_averages()
print(sites.longitudinal_fraction[0])  # ordered fraction at site 0
print(sites.spin[0])      # spin in the model's local coordinates
print(sites.moment[0])    # magnetic moment in Cartesian coordinates
```

The square lattice has identity site frames, so the last two vectors
coincide. If a frame includes a g tensor, `moment` includes it too.
With dipoles the same call works for a chain or layer. In 3D, pass a
Cartesian direction to [`site_averages`](../docs/python.md#site-averages)
to set the limit at $\Gamma$.

## Perturbative averages

To see the effect of interactions on the ordered spin length, compare
the leading value with the result through order $1/S$. This example uses
the [four-site model](#a-four-site-example) at $k_{\mathrm B}T=0.05$ meV. Start
with a small grid because the cubic interaction couples pairs of momenta.

```python
import numpy as np
import swim as sw
from examples.yb_cut import model, order

c = sw.calculation(model, order=order, grid=(2, 3, 2), kbt=.05)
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
the two site indices and average over the three grid axes. Keep $\Gamma$ in
the sum because it carries the contribution from the mean boson field.

```python
for matrix, local in [(a.normal, a.density), (a.anomalous, a.boson_pair)]:
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    np.testing.assert_allclose(diagonal.mean(axis=(0, 1, 2)), local)
```

See [perturbative averages](../docs/python.md#perturbative-averages)
for the individual corrections and matrix conventions.

## Interacting free energy

For the [four-site Yb₂Ti₂O₇ model](#a-four-site-example) at $k_{\mathrm B}T=0.05$ meV, one
call gives the harmonic value and the leading correction. Run this
example from the repository root.

```python
import swim as sw
from examples.yb_cut import model, order

yb = sw.calculation(model, order=order, spin=.5, grid=(2, 3, 2), kbt=.05)
f = yb.thermodynamics(interacting=True)
print(f.harmonic, f.correction, f.total)
print(f.quartic, f.tadpole, f.three_magnon)
```

On this small grid the free energy changes from −0.648120 to −0.668405
meV per magnetic cell. The three-magnon term alone contributes −0.019711
meV of the −0.020286 meV correction. Divide by four to compare energies
per Yb. Check convergence with grid size before drawing physical conclusions.
The three-magnon term sums over pairs of momenta.

For just the total use `yb.free_energy(interacting=True)`. If you already
have `f`, read `f.total` to avoid repeating the sum. The default
`yb.free_energy()` gives `f.harmonic`. Both values refer to the supplied
order. To compare stationary orders in the same cell, keep the grid,
temperature, field and any pinning fixed.

This expansion requires positive bare modes. Leave `linear` and
`self_consistent` at their defaults. See the [individual terms](../docs/python.md#free-energy)
and the [derivation](../docs/free_energy.md).

## Heat capacity

How much does the cubic interaction contribute to the heat capacity?
Reuse `yb` from the [Yb₂Ti₂O₇ calculation](#interacting-free-energy)
to get the harmonic value and all the corrections in one call.

```python
t = yb.thermodynamics(derivatives=True, interacting=True)
print(t.harmonic.heat_capacity)
print(t.quartic.heat_capacity)
print(t.cubic.heat_capacity)
print(t.heat_capacity / 4)  # per Yb
```

At $k_{\mathrm B}T=0.05$ meV the harmonic value is $0.173714\,k_{\mathrm B}$
per four-site cell. The quartic correction is $-0.225676\,k_{\mathrm B}$
and the cubic correction is $+0.581089\,k_{\mathrm B}$. The total is
$0.132282\,k_{\mathrm B}$ per Yb. The net correction exceeds the harmonic
value on this small grid. Check grid convergence and the size of the
perturbative terms before comparing with experiment.

For a single quantity, `yb.heat_capacity()` gives the harmonic value
per cell and `yb.heat_capacity(interacting=True)` includes both
corrections. The same choice applies to `yb.internal_energy()` and
`yb.entropy()`. See the [units and definitions](../docs/python.md#internal-energy-entropy-and-heat-capacity).

## Self-consistent quartic free energy

Reuse the [16 × 8 square ferromagnet](#quartic-self-consistency) to
compare the bare and self-consistent results per magnetic cell.

```python
print(sc.free_energy())          # about -0.769258
print(sc.quartic_free_energy())  # about -0.769539
```

Use `sc.quartic_thermodynamics()` to inspect the contributions. Its
`gaussian` subtotal includes the classical energy and the free energy
of the dressed modes. The `total` adds the `counterterm` once to avoid
double counting. This energy is for the centred reference at the
prepared directions. It excludes cubic interactions and is unavailable
with `tadpole="iterate"`. On a centred reference with `corrections="one_loop"`,
[`thermodynamics(interacting=True)`](../docs/python.md#free-energy)
also includes the residual source and connected cubic vacuum energy.
Use the Gaussian objective alone for `relax_order()`.

For the [K₂IrCl₆ example](../docs/symmetry.md#type-iii-order-on-the-fcc-lattice),
`ir.quartic_free_energy()` gives −2.390973 meV per four-site magnetic cell
on the 12³ grid. Divide by four for the energy per Ir. See the
[individual terms](../docs/python.md#self-consistent-quartic-free-energy).

## Self-consistent heat capacity

To follow the [square ferromagnet](#quartic-self-consistency) as the
temperature rises, hold the applied field, spin directions and grid
fixed. Each calculation finds its own quartic correction.

```python
for kbt in (.1, .3, .5):
    fm_sc = sw.calculation(
        square, order=[[0, 0, 1]],
        grid=(16, 8), kbt=kbt,
        self_consistent="quartic",
    )
    tq = fm_sc.quartic_thermodynamics(
        derivatives=True,
    )
    print(kbt, tq.entropy, tq.heat_capacity)
```

At $k_{\mathrm B}T=0.5$ the heat capacity is $0.282160\,k_{\mathrm B}$
per cell. Holding the dressed spectrum fixed gives $0.267767\,k_{\mathrm B}$.
The remaining $0.014393\,k_{\mathrm B}$ comes from the change of that
spectrum with temperature. Use `fm_sc.quartic_heat_capacity()` for the
total alone. `fm_sc.heat_capacity()` gives the bare harmonic result.

For models with multiple solutions, check that successive temperatures
stay on the same branch. The derivative at each temperature describes
that particular solution. See the [response diagnostics](../docs/python.md#checking-the-thermal-response).

## Equal-time spin sum rule

For each quantum spin, the average of the local trace over the grid
must give S(S + 1). Use the [four-site calculation](#perturbative-averages)
above to check all four Yb sites. Include $\Gamma$ once and keep the Bragg term.
Request the spin blocks before applying the local g tensors.

```python
indices = np.indices(c.grid).reshape(3, -1).T
spins = c.static_structure_factor(indices, frame="grid", sites=True, moments=False)
local = spins.total.mean(axis=0)
for i in range(4):
    block = slice(3*i, 3*i + 3)
    np.testing.assert_allclose(local[block, block].trace(), 0.75)
```

Each 3 × 3 diagonal block belongs to one spin ½. The four traces sum
to 3. The [local sum rule](../docs/normalization.md#local-sum-rule)
uses these diagonal blocks because the neutron intensity also contains
interference, moment frames and projection. The classical sum rule
gives $S^2$ per spin. Here the nonlinear tensor is a strict expansion
through order $S^0$. An energy integral of `calc.run` uses a resummed
spectrum, omits the Bragg peak and can lose weight outside the window.
See the [derivation and independent checks](../docs/equal_time.md).

## Berry curvature and thermal Hall conductivity

`thermal_hall` and `thermal_hall_spectrum` require quantum statistics.

Run `python3 -m examples.kagome_hall` for a three-band ferromagnet with
out-of-plane Dzyaloshinskii–Moriya exchange. The
[directed 2 → 1 bond](../docs/symmetry.md#directed-exchange-on-kagome)
points along +x, with `Dz = 0.15`. Reversing this sign reverses the
thermal Hall response.

```python
from examples.kagome_hall import kagome

calc = sw.calculation(kagome(), grid=48, kbt=.4)
print([calc.chern_number(i) for i in range(3)])  # +1, 0, -1
omega = calc.berry_curvature()                   # (48, 48, 3 bands, 3 components)
print(calc.thermal_hall(si=True)[2])            # xy, W/K per layer
parts = calc.thermal_hall_spectrum(si=True)
print(parts[..., 2].sum(axis=(0, 1)))           # contributions by band
```

The component order is (yz, zx, xy). The kagome example lies in the xy
plane, so its normal is along z and the code reads component 2. For
a tilted layer, project the [three components onto the layer normal](../docs/python.md#berry-curvature-and-thermal-hall-conductivity).
The first axes are the active grid lengths. Select one band or a group with `bands=0` or `bands=[0,1]` to
sum over the selected bands, removing the band axis. Group bands that
touch. In 3D use `calc.chern_number([0,1], axes=(0,1), slice=2)` for a
plane at the third grid index along the remaining primitive direction.

Curvature and Hall calculations use analytic velocities by default.
Use `method="plaquette"` to check mesh convergence independently for isolated
bands. Dipoles require this method in both 2D and 3D. Only the 3D
dipolar calculation requires an explicit Cartesian `approach`.
The default units set $k_{\mathrm B}=\hbar=1$. With energies in meV, `si=True`
returns W/K per layer in 2D or W/(K m) in 3D. Set `angstrom_per_unit` on the cell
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
print(best.converged, best.residual, best.escapes, best.unstable)
```

`starts` includes the initial configuration. Further starts are random.
Swim returns the lowest-energy converged trial, keeping the first within
roundoff. If none converge, it returns the lowest-energy trial.
`best.initial_energy` always gives the energy at the start of the first
trial, even when another trial wins.
For a field scan in one domain, pass the previous solution
as the next initial order and keep `starts=1`. Run `python3 -m examples.minimize`
to see how the canting changes with field.

**Check convergence.** The C++ minimizer uses preconditioned Polak–Ribière+
conjugate gradients on unit spins. It evaluates the energy change directly
for each trial step to retain accuracy near a minimum. The residual is the
largest ratio of a site's torque magnitude to its field and coupling
scale. Once the residual reaches `tol`, Swim checks the constrained Hessian
for collective rotations within the cell. The curvature test allows for
roundoff after scaling. Swim also tries finite steps along flat directions.
These probes can miss higher-order instabilities.

With `full_output=True`, check `best.converged` before using the order.
`best.escapes` counts successful steps away from stationary points in that
trial. `best.unstable` flags an unresolved instability. See the
[reversed-spin example](../docs/python.md#minimization) for all diagnostics.
The defaults are `tol=1e-14`, `max_iter=10000` per start, `starts=1` and `seed=0`.

**Interactions.** Both `minimize` and `energy` use the model's exchanges,
single-ion anisotropy, fields and moment frames. Match the spin length and
any `dipolar=True`, `ewald_lambda` and `ewald_cutoff` settings to the spectrum
calculation. The optional pinning field acts only in the spin-wave solver.

## A four-site example

[Notebook 05](../notebooks/05_yb2ti2o7.ipynb) builds the Thompson model
from one local g tensor and one exchange matrix on 16d. For comparison
with saved site-resolved data, `examples/yb_cut.py` gives all four sites
in the order of the reference data and constructs the bond phases
explicitly. Both start from cubic [001] expressed in each site's local
axes. `model.minimize` can rotate all four spins independently.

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
ax = cut.plot(energy_sigma=.02)
```

The full 32³ path has 99 measurement rows and 94 distinct solver momenta. On the RTX 5060 Ti the native Python run took about seven seconds and kept 45.73 MiB. With the numerically minimized order, each complex response tensor agreed with the earlier saved calculation to better than $10^{-9}$ in relative norm. Changing a neutron polarization axis uses the same result.

### Which mode softens?

For the same zero-field Yb₂Ti₂O₇ model, compare the lowest static
stiffness at $\Gamma$ on a small 4³ grid. This uses the minimized order from
[the example script](../examples/yb_cut.py).

```python
import numpy as np
import swim as sw
from examples.yb_cut import model, order

yb = sw.calculation(model, order=order, grid=4, spin=.5)
gamma = [0, 0, 0]
bare = yb.stability(gamma, level="harmonic")
quartic = yb.stability(gamma, level="quartic")
dressed = yb.stability(gamma)

for result in (bare, quartic, dressed):
    print(f"{result.level:>8} {result.minimum:+.8f} meV")
```

| Static approximation | Lowest stiffness at $\Gamma$ |
| --- | ---: |
| Harmonic | +0.06080435 meV |
| One $H_4$ correction | +0.03214291 meV |
| Full correction including $H_3$ | −0.00067752 meV |

The sign changes when the cubic terms enter. This is a static
instability of the dressed approximation on this grid. Check grid
convergence before drawing a phase boundary. Varying the spectral
width `delta` leaves these numbers unchanged.

The four spins in this model use local axes. Uniform local x and y
patterns span the $\Gamma_5$ subspace. Project onto both at once to find how
much of the softest mode lies in that subspace.

```python
xy = np.array([[[1, 0, 0]] * 4, [[0, 1, 0]] * 4])
overlap = dressed.project(xy)
print(round(float(overlap[0]), 8))  # 1.0
```

With the native symmetry extension you can check the identification
independently. The 48 operations at $\Gamma$ give exactly one two-dimensional
sector here. Its weights agree with the explicit projection for every mode.

```python
sectors = dressed.sectors()
doublet, = [s for s in sectors if s.dimension == 2]
print(len(doublet.operations), doublet.multiplicity)  # 48 1
np.testing.assert_allclose(doublet.weights, overlap, atol=1.e-12)
```

The $\Gamma_5$ name comes from the spin patterns in this model. Swim returns
[characters and weights](../docs/python.md#symmetry-sectors), so
you can check the convention for a different cell or choice of axes.

### Check symmetry reuse on a plane

Use the same Yb₂Ti₂O₇ model to compare the complex site matrices
before projecting onto neutron intensity. A small plane over several
zones includes both reciprocal copies and symmetry-related points.

```python
yb_plane = sw.plane("hk0", frame="grid", u_range=(-4, 4, 9),
                    v_range=(-4, 4, 9), approach=[0, 1, 0])
yb_scan = sw.calculation(model, order=order, grid=4, bins=32,
                         supersample=1, delta=.025)
windows = [(0.1, 0.6), (0.4, 1.2)]
direct = yb_scan.run(yb_plane, energy_windows=windows, keep="sites")
shared = yb_scan.run(yb_plane, energy_windows=windows, keep="sites",
                     symmetry_reuse=True)
print(shared.reuse)
np.testing.assert_allclose(shared.array("sites"), direct.array("sites"),
                           rtol=2.e-10, atol=2.e-11)
```

With the native symmetry module, this cut needs 7 direct solves for
16 distinct grid momenta. Python uses the [shared planner](../docs/symmetry.md#plan-equivalent-momenta)
when you request [symmetry reuse](../docs/python.md#symmetry-reuse) on
an energy cut. Omit the option for a direct check. Full spectra in
Python always use direct evaluation.

## Grid, order and coordinates

A scalar grid repeats along active dimensions. A 2D cell gets (32, 32, 1) from `grid=32`. Use `grid=(32, 24)` in 2D or `grid=(32, 24, 8)` in 3D. Grid lengths follow the [translation vectors](../docs/python.md#unit-cells-and-bonds) in the order you supply them, even for a tilted cell.

Pass a direction array directly with `order=order`, or set `model.order` and use the default `order="ansatz"`. Choose `order="minimize"` to relax the model's initial directions automatically. With no stored order this uses one random start with seed 0. Inspect the prepared order with `calc.order`.

The optional `solver` dictionary accepts `order_max_iter`, `order_tol`, `ewald_lambda` and `ewald_cutoff`. [Quartic self-consistency](#quartic-self-consistency) adds `initial_shift`, `quartic_solver`, `mixing`, `quartic_tol`, `quartic_max_iter` and `quartic_sum`. Use `dipolar=True` for [chains and layers](#dipoles-in-an-isolated-layer)
or [bulk cells](#checking-a-dipolar-calculation). The linewidth `delta` enters the solve. The display width `energy_sigma` is an energy standard deviation.

All frames use three components.

- **hkl** uses $2\pi$ times the supplied coordinates by default, as in the cubic Monte Carlo plots. Supply a conventional reciprocal basis as three rows via `hkl_basis` on the unit cell for a different cell.
- **primitive** gives coefficients of the cell's reciprocal vectors.
- **grid** uses signed integer indices in the primitive grid.
- **cartesian** uses radians per model length.
- **inverse_angstrom** uses Cartesian $\text{Å}^{-1}$. Supply the length of a model unit via `angstrom_per_unit`.

```python
q = sw.point(
    (0, 0, 0), frame="cartesian",
    approach=(1, -1, 0),
)
spectrum = calc.run(q)
```

An approach is a direction in the same frame. At $\mathbf Q=0$ it determines the neutron projector. Only 3D dipoles also need a direction at reciprocal images of the zone centre. Each path segment keeps both endpoints so a corner can have two different limits. For individual spectra, quasiparticles and self-energies, off-grid queries report the nearest node and offset. Only the [periodic components](../docs/python.md#momentum-coordinates) have to match the grid. [Harmonic modes](#harmonic-modes-between-grid-points) accept continuous Q without interpolation.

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
modes = cut.reference_energies().values
dos = cut.dos().values
```

This Yb₂Ti₂O₇ cell contains **four Yb ions and two formula units**.
The site frames include the g tensors. The same factors convert a
spectral density or an integrated weight after loading the file.

```python
per_yb = total.values / 4                  # μB²/meV per Yb
per_formula = total.values / 2             # μB²/meV per formula unit
area_per_yb = cut.integrate(.2, .6).values / 4  # μB² per Yb
```

The [normalization example](../docs/normalization.md#example-with-four-yb-ions)
uses the same cell for equal time and susceptibility. The number of
domains does not enter these conversions.

Rows are loaded on demand. For 1,024 bins one tensor row has shape (1024, 3, 3). Omitting the part adds tt, ll and tl once each. Individual Q tensors include the site phases and moment frames. `cut.projected_tensor()` applies the transverse projector on both sides.

`scale="native"` retrieves the solver's bin sums for spectra.
`cut.integrate(.2, .6, energy_sigma=.02)` smooths before integration
and weights partial bins by overlap. Divide the result by 0.4 meV
for the mean density across this interval. The DOS has its own
histogram edges.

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

image = cut.sf(axis).image(energy_sigma=.02)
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
fixed = calc.run(plane, energy_bin_at=.5)
band = calc.run(plane, energy_window=(.45, .55))
band.plot()
```

Alternatively set `u=(1,1,0)`, `v=(0,0,1)` and an optional `origin`. Ranges include both endpoints. For orthogonal directions the plot uses the physical aspect ratio. For oblique directions the axes show coefficients.

`energy_bin_at` gives the density in the bin containing the requested energy,
including the lower edge. `energy_window` gives the integral, with partial bins
weighted by their overlap. Omit the selection for a full spectrum.

For several maps, give the energy windows together. The solver shares
samples wherever the windows or their resolution tails overlap. Here
the Gaussian standard deviation is 0.02 meV.

```python
maps = calc.run(plane, energy_windows=[(.25, .35), (.45, .55)], energy_sigma=.02)
maps.intensity().energy_window(0).plot()
print(maps.energy_windows[1])  # [0.45 0.55]
```

The last axis of `maps.intensity().values` indexes the requested
intervals. In the K₂IrCl₆ example in notebook 07, four maps share one
momentum slab and three magnetic domains. The notebook divides the
integrals by the window width and number of Ir sites to report the
average intensity per meV per Ir. See [energy cuts](../docs/python.md#energy-cuts)
for array shapes and resolution conventions.

```python
cube = sw.volume(
    h=(-1, 1, 33), k=(-1, 1, 33),
    l=(-1, 1, 33), approach=(0, 0, 1),
)
job = calc.plan(cube, energy_window=(.45, .55))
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
job = calc.plan(scan, momentum_window=window)
print(job.summary())
```

**The box moves with the measurement.** Each pair gives a direction and half-width about the current center. The first spans ±0.2 cubic r.l.u. along the normalized [−1,1,0] direction. The second spans ±0.2 along [001]. A one-axis box is a line, two axes a rectangle and three a volume. Axes must be perpendicular in the reciprocal metric. Unspecified directions have zero thickness.

A center may lie between nodes when using a window. The default averages all exact grid nodes within inclusive bounds. For this 32³ example the 97 slices cover 5,675 physical Q values requiring 3,744 solver rows. The planner groups translations across zones. It preserves opposite momenta and applies phases, form factors and projectors separately at every physical Q.

```python
preview = calc.run(
    scan, momentum_window=window,
    momentum_sampling=sw.sample(16, seed=57),
    instrument=sw.direct(ei=2.5),
    form_factor="yb3+",
)
preview.sf((0, 0, 1)).plot()
preview.coverage().plot()
preview.stderr().plot()
```

Uniform sampling is without replacement. The same selected Q values serve the full spectrum. Files record the actual indices and destination rows. The projected tensor mean is available through `projected_tensor()`. A new fixed spin axis can be chosen later. Changing the window, form factor or incident energy requires a new reduction.

The standard error is for total unpolarized intensity on a single sampled domain. It includes a finite-population correction. It is an estimate for a masked ratio. With fewer than two accepted draws it is unknown unless the population was exhausted. For combined domains and masked band integrals use independent seeds. Errors at neighboring energies share the same samples.

Run `python3 -m examples.yb_window` to compare a full average with a six-sample estimate on a 16³ grid for the Thompson model of Yb₂Ti₂O₇.

## Powder and kinematics

```python
shells = sw.powder(q_range=(.3, 1.8), q_bins=24)
instrument = sw.direct(
    ei=2.5, two_theta_range_deg=(5, 135),
    flux="kf_ki",
)
job = calc.plan(
    shells, instrument=instrument,
    form_factor="yb3+",
)
print(job.summary())
```

Shell edges are in $\text{Å}^{-1}$ with a closed lower and open upper bound. Exact powder uses a complete 3D nondipolar grid. The reduction groups physical Q by reduced momentum and retains shell means, counts and the three scalar contributions. A sampled powder keeps a bounded random subset per shell. Powder polarization with a laboratory orientation distribution needs a separate model.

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

The table includes 80 ion and neutral-atom entries. Form factors are amplitudes evaluated at $\lvert\mathbf Q\rvert$ in $\text{Å}^{-1}$. The intensity gets the squared amplitude once. The optional orbital term uses (2/g − 1) times j2. Magnetic trivalent rare earths use the free-ion Landé factors listed in `neutrons.py`. Ce³⁺ has a combined fit. Other entries default to j0. Override with `sw.ion("co2+", g=2.2)` when appropriate. The current reduction applies a common factor to equivalent ions.

The numerical table comes from the public-domain [periodictable 2.1.0 magnetic coefficients](https://sources.debian.org/src/python-periodictable/2.1.0-1/periodictable/magnetic_ff.py), following [Brown, International Tables C §4.4.5](https://onlinelibrary.wiley.com/iucr/itc/Cb/ch4o4v0001/). Pr³⁺ j2 uses the Brown row in [Sunny 0.7.8](https://github.com/SunnySuite/Sunny.jl/blob/v0.7.8/src/FormFactor.jl). The Yb³⁺ fit uses rounded coefficients. Saved measurements carry the selected coefficients and source.

## Symmetry-related domains

By default a calculation uses one domain. For the zero-field Yb₂Ti₂O₇
example above, the net moment can point along any of the six signed
cubic axes. Inspect these orientations and plan an equal average over
all six.

```python
for domain in calc.domains():
    print(domain.moments.mean(axis=0))
job = calc.plan(line, domains="average")
print(job.domain_populations)
```

In this zero-field model, opposite domains give the same unpolarized
intensity at fixed Q. Notebook 05 therefore uses one member of each
pair. Their chiral signals have opposite signs, so a polarized calculation
can depend on the populations within each pair.

Several symmetries may produce the same order. In K₂IrCl₆, reversing
the type-III pattern simply translates it. The 48 spatial symmetries
give three orientations, Z, X and Y. Only 16 symmetries preserve the
entire 12³ grid. To see how this affects a momentum window, use
`solve` from notebook 07 with the website's grid.

```python
iridate = solve(12, .1)
print(len(iridate.symmetries()))                      # 48
print(len(iridate.symmetries(grid_compatible=True)))  # 16
z, x, y = iridate.domains()
print(x.order, x.cell.vectors)
box = sw.box(axes=np.eye(3), half_width=[.04, .04, .20])
q = sw.point([1, .5, 0])
cut = iridate.run(q, momentum_window=box, domains="average")
print(cut.array("domain_drawn")[:, 0])  # [5 3 3]
```

Swim holds the box fixed in the laboratory and projects the neutron
response at each sampled Q. Each domain gets one third of the weight
even though the first has five samples and the others have three.
Pass `domain_populations=[2, 1, 1]` to give the reference domain half the
population. To combine just Z and Y, use the same order for both arguments.

```python
cut = iridate.run(q, momentum_window=box, domains=[z, y], domain_populations=[.7, .3])
```

For a path without a window, Swim uses the exact points common to the
populated domains.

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

**In memory.** Small measurements use an in-memory HDF5 buffer. When the estimated response and averaging buffers exceed 128 MiB the calculation stages them on disk. This threshold excludes solver tables, geometry, metadata, individual spectra and the separate 128 MiB cache available for symmetry reuse. Set `scratch` to choose a temporary directory. Pass `save="cut.h5"` to stage a result next to its destination and publish it once complete. Existing files are preserved. The destination filesystem must support hard links.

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
