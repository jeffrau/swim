# Swim solver

The C++ solver and JavaScript worker return the full complex spin response
at a single momentum. The [Python API](python.md) adds energy
binning, paths, domain averages, neutron observables and file storage.
To build a model and plot spectra interactively, see the
[Swim website](#swim-website).

Scattering is **per magnetic unit cell**. See [structure factor normalization](normalization.md)
for Fourier phases, energy units, neutron projection and supercell conversions.

## C++

Link to `swim::solver` in CMake and include `<swim/solver.hpp>`. This
example uses a one-site square lattice with unit ferromagnetic exchange.

```cpp
#include <swim/solver.hpp>

swim::spectrum square() {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1,0,0), vec3(0,1,0));
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3(0,0,.5)};
  for (auto bond : neighbours(model.cell, 1)) {
    auto term = bond_to_term<mat3>(bond, -mat3::Identity());
    model.exchanges.push_back(term);
    model.exchanges.push_back(conjugate(term));
  }
  swim::settings options;
  options.size = {16, 16, 1};
  options.spin = .5;
  swim::solver solver(model, {vec3(0,0,1)}, options);
  return solver.point({4, 2, 0}, 0., 6., 256, .025);
}
```

Supply a stationary order in local spin coordinates and both directions
of each bond between distinct spins. The reverse uses the transposed
matrix. Add [single-ion anisotropy](#single-ion-anisotropy) once per site.
Spectral calls keep the supplied order fixed. To vary the directions
first, use the [Gaussian search](#relax-the-order-in-c) or Python's
[classical minimizer](python.md#minimization).

`model.fields[i]` is a laboratory vector in energy units. For a
[website field in tesla](#set-a-magnetic-field) and energies in meV,
store `0.05788382 * B`. The solver applies the transpose of the site
moment frame once to obtain the field in spin coordinates.

The solver copies the model and builds grid tables as needed. Reuse the instance
for successive points. Make one call at a time
on an instance. The returned spectra own their arrays.

- `settings.size` sets the three grid lengths. Set unused lengths to one.
  The full periodic grid includes $\Gamma$ and every other soft point.
  The legacy `spin_waves::tabulate_ks` rejects nonzero grid shifts.
  `threads` defaults to one. `pinning` defaults to zero. See
  [zero modes and pinning](#zero-modes-and-pinning) to inspect the grid
  or opt into a field estimate.
- `statistics` defaults to `"quantum"`. To use [classical spin waves](classical.md),
  set `statistics = "classical"` and supply a positive `temperature` in energy units.
- `vertex_product` defaults to `false`. Set it to `true` to include the
  [product of corrected spin vertices](#product-of-corrected-spin-vertices)
  in nonlinear dynamics.
- For dipoles set `dipolar = true`. The cell determines which
  translations repeat in the [Ewald sum](#preparing-the-ewald-grid).
  The default `ew_lambda = 0` selects the automatic splitting.
  The default `ew_cutoff` is 8. In 3D, call `solver.prepare(approach)`
  to specify or change the Cartesian direction at the zone centre.
- `point(indices, lo, hi, samples, delta)` samples the half-open interval
  [lo, hi) at uniform spacing with positive broadening delta. The three
  integer indices are coefficients of the reciprocal primitive vectors
  divided by their respective grid lengths. The solver wraps the internal
  momentum and preserves the requested Cartesian `q` across zones.
- Each of `tt`, `ll` and `tl` contains one complex matrix per frequency
  before basis phases. Rows and columns use index `3*site + component`.
  For total momentum k the nonlinear continuum bounds are the extrema
  of the energy sum over all bands and all grid pairs (q, k − q).
  The result includes `frequencies`, quadratic mode `energies` and two-magnon
  `edges`. A sixth argument from 2 through the sample count requests
  density-of-states bins in `dos` and on-shell `shifts`.
- `swim::solver::backend()` reports `cpu`, `cuda` or `wasm`.

### Preparing the Ewald grid

Construct `unit_cell` with one vector for an isolated chain, two for
an isolated layer or three for bulk. Swim sums the 3D dipole tensor
over translations of that cell. Site displacements include transverse
offsets in a chain and height differences in a layer. To model a stack
with open top and bottom faces, use two translations and include all
layers of the stack in the basis. A third translation repeats the
stack even when `settings.size[2]` is one. See the
[Ewald sums for chains and layers](ewald.md) for the derivation.

For example, this square layer has one spin per cell, unit moment
frame, spacing 1 Å and a field of 1 meV along $z$. The field stabilizes
the perpendicular order. At $\Gamma$ the dipoles reduce the harmonic
energy from 1 meV to about 0.27259232 meV.

```cpp
#include <swim/solver.hpp>

double layer_gap() {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1,0,0), vec3(0,1,0));
  model.cell.units = 1.;
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3(0,0,1)};
  swim::settings options;
  options.size = {8,8,1};
  options.spin = 1.;
  options.linear = true;
  options.dipolar = true;
  swim::solver solver(model, {vec3(0,0,1)}, options);
  return solver.modes(vec3::Zero()).energies[0];
}
```

**Splitting and cutoff.** The automatic inverse length $\lambda$
depends on the supplied cell. In Python use `ewald_lambda` and
`ewald_cutoff` for `ew_lambda` and `ew_cutoff`.

| Periodicity | Cell measure | Automatic $\lambda$ |
| --- | --- | --- |
| Chain | Length $L$ | $\sqrt{\pi}/L$ |
| Layer | Area $A$ | $\sqrt{\pi/A}$ |
| Bulk | Absolute volume $V$ | $\sqrt{\pi/V}$ |

For a chain or layer, `ew_cutoff` $C$ gives a real-space radius
$C\sqrt{\pi}/\lambda$ for the full distance $|\mathbf R+\mathbf d|$
and a reciprocal radius $2C\sqrt{\pi}\lambda$ for
$|\mathbf q_{\parallel}-\mathbf G|$. Here $\mathbf d$ is the site
offset, $\mathbf q_{\parallel}$ is the component in the periodic span,
and $\mathbf G$ runs over the reciprocal lattice in that span.
In 3D the existing cutoff acts on integer lattice indices. Test
convergence by increasing $C$ and varying $\lambda$ at fixed geometry.

**Zone centre.** In one or two periodic dimensions the sum of
$1/r^3$ converges absolutely. The uniform and limiting dipole tensors
agree at $\Gamma$. The layer tensor can still have a cusp there.
In 3D the uniform tensor at exactly zero momentum enters the static
energy and the directional limit enters the fluctuations. The
[neutron projector](python.md#momentum-coordinates) at physical
$\mathbf Q=0$ needs a direction in all dimensions.

Both CPU and CUDA builds prepare the dipolar tensors on the host.
At each momentum Swim evaluates the site pairs together, using one
common diagonal and one tensor per unordered pair. The `threads`
setting controls parallel work across momenta.

Solver instances in the same process and backend can share one
read-only grid of Cartesian tensors. The 64 MiB budget includes the
momentum list. Larger grids compute rows as needed. The cell vectors,
length scale, site positions in input order, grid momenta, cutoff and
splitting must match. The solver applies the moment frames and spin
directions after lookup, so changes to either can reuse the same geometry.

In 3D, changing direction can reuse the geometry. The
[FFT quartic sum](#quartic-contraction) rebuilds the transformed
exchange for the new limit.
See the [cubic example](python.md#match-a-dipolar-website-result).

### Neighbour shells and cutoffs

`neighbours(cell, order)` selects the requested distance shell, counting
from 1. `shell(cell, cutoff)` collects **all** bonds with Cartesian length
$0 < d \leq \mathrm{cutoff}$ in model units. For example, compare the
diagonals with the full set of edges and diagonals on a square lattice.

```cpp
unit_cell skew(vec3(1,7,0), vec3(0,1,0));
skew.add_site(vec3::Zero());
const auto edges = neighbours(skew, 1);            // 2 bonds
const auto diagonals = neighbours(skew, 2);        // 2 bonds
const auto through = shell(skew, std::sqrt(2.));   // 4 bonds
```

Both calls return one representative per reverse pair. Crystal Geometry,
shared with GLC, uses a QR factorization of the periodic vectors to bound
the integer shifts. Swim builds the pinned sources in `vendor/crystal-geometry`
offline, including when `swim_symmetry=OFF`. To test a different checkout,
set `CRYSTAL_GEOMETRY_SOURCE_DIR` in CMake or Make.

The search uses full Cartesian distances, including separation perpendicular
to a chain or layer. By default a numbered shell includes all lengths
that differ from its first member by less than $10^{-12}$ in model units.
To match GLC use `neighbours(cell, 1, 1.e-8)`. The third argument is an
absolute, inclusive tolerance on the distance from zero or the first
member of a shell. Use a finite positive value below half the shortest
primitive vector length. The cutoff in `shell` remains exact and inclusive.
In C++ only, `neighbours(cell, 0)`
returns the on-site links.

Inspect `delta(cell, bond)` to identify a direction. Swim retains the
historical tie order for typical small cells. The orientation and order
can vary between the two calls, bases, cell sizes and standard library
versions. For sign-sensitive exchange, specify the directed link and
add its transposed reverse. See the [Python example](python.md#neighbour-shells).

### Zero modes and pinning

`solver.zero_modes(approach, require_gap)` returns a
`swim::zero_mode_report` for the **bare, unpinned** grid, even if the
solver already has pinning or a converged quartic correction. The
defaults are `approach = vec3::Zero()` and `require_gap = false`.
`solver.pinning()` returns the field actually in use.

For example, the uniform mode of a ferromagnetic chain is regular at
zero temperature. A static inverse at that momentum still needs a
gap. This function estimates a field for that inverse.

```cpp
#include <swim/solver.hpp>

double chain_pinning() {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1, 0, 0));
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3::Zero()};
  auto bond = neighbours(model.cell, 1).front();
  auto term = bond_to_term<mat3>(bond, -mat3::Identity());
  model.exchanges.push_back(term);
  model.exchanges.push_back(conjugate(term));

  swim::settings options;
  options.size = {8, 1, 1};
  options.spin = .5;
  swim::solver probe(model, {vec3(0, 0, 1)}, options);
  auto report = probe.zero_modes(vec3::Zero(), true);
  options.pinning = report.pinning_scale();
  swim::solver pinned(model, {vec3(0, 0, 1)}, options);
  return pinned.pinning();  // 0.02928932
}
```

`report.points` contains `swim::zero_mode` entries with `index`,
`nullity`, `singular` and `tolerance`. Inspect `report.unstable`,
`minimum` and `minimum_index` before interpreting the zeros.
`report.pinning_scale()` reuses the scan. `solver.pinning_scale()`
runs a new one with the same optional arguments as `zero_modes`.
Both return zero when no field is needed and throw `std::domain_error`
when `report.reason` is nonempty. A successful trial satisfies
`options.spin * report.suggested == 0.05 * report.first_positive`
up to roundoff. `trial_gap` and `trial_density` cover only the affected
momenta. With no trial the gap is zero and the density vector is empty.

To use the default estimate at construction, set
`options.auto_pinning = true` and leave `options.pinning` at zero.
The default for `auto_pinning` is `false`. Automatic pinning works
with dipoles in chains and layers. For 3D dipoles pass the Cartesian
direction to `probe.pinning_scale(direction)` and set `options.pinning` explicitly.
See [the Python reference](python.md#zero-modes-and-pinning) for the
criterion and [the grid comparison](../spinwaves/README.md#check-a-zero-mode)
for a singular antiferromagnetic mode.

### Single-ion anisotropy

`swim::add_single_ion(model, i, tensor)` adds $\mathbf S_i^{\mathsf T}K\mathbf S_i$. Pass the
`heisenberg_model` by reference, a zero-based site index and a finite
real symmetric `mat3` in that site's input spin coordinates.

```cpp
#include <swim/solver.hpp>

swim::mode_shifts single_ion_gap() {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1, 0, 0));
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3(0, 0, 1.6)};
  mat3 k = mat3::Zero();
  k(2, 2) = -.18;
  swim::add_single_ion(model, 0, k);

  swim::settings options;
  options.spin = 1.5;
  swim::solver solver(model, {vec3(0, 0, 1)}, options);
  return solver.quasiparticles({0, 0, 0}, .01);
}
```

Here `bare[0]` is 2.14 and `energies[0]` is 1.96, the exact energy
difference between $m=3/2$ and $m=1/2$. In $(S-n)^2$ the identity
$n^2=(a^\dagger)^2 a^2+n$ gives the extra shift $K_{zz}$. For a general tensor, both
spin operators act on the same ion. Their commutators generate terms
absent from exchange between distinct spins.

| Calculation | Single-ion terms |
| --- | --- |
| Ordinary nonlinear quantum | Normal ordering gives a linear source in $H_3$ and normal and anomalous quadratic terms in $H_4$. These enter spectra, shifts, site averages, perturbative averages and the static structure factor at their respective orders. |
| `self_consistent = "quartic"` alone | Iterates $H_4$ including its quadratic terms. Omits all of $H_3$, including the source. |
| Quartic with `corrections = "one_loop"` | Keeps the quadratic contacts in the reference. The [tadpole setting](#one-loop-response-in-c) controls the linear source. |
| Linear spectra and harmonic thermodynamics | Use the bare quadratic Hamiltonian. The harmonic free energy includes the [transverse contraction](#thermodynamics). |
| Classical statistics | Uses K in the classical Hamiltonian. The quantum commutator terms vanish. |

The helper stores one zero-translation entry with $J=2K$ because the
directed exchange sum carries a factor of ½. A nonzero cell offset still
couples distinct spins when folded onto a finite grid. See the
[derivation](equal_time.md) and [Python example](python.md#single-ion-anisotropy).

This is a fixed-order large-S treatment. For quantum spin ½ the exact
operator is the constant tr(K)/4. Omit it in a doublet model.

### Soft modes and numerical precision

Near a soft mode, small changes in the input or the self-energy can
produce a much larger change in the response. Both CPU and CUDA builds
use double precision for ordinary frequency sweeps and saved spectra.
CUDA kernels also use double precision.

During preparation the host can repeat a sensitive harmonic eigensolve
in `long double` where this gives extra precision. Swim normalizes the
spin directions and the refined eigenvectors before rounding to double
precision. This preparation and the compensated sum for the
[one-point correction](#site-averages) run automatically. For finite-range
exchange with integer cell shifts, Swim reduces the shifts modulo the
grid periods before evaluating Fourier phases. Fractional shifts and
Ewald sums use Cartesian phases.

**Green function refinement is off by default.** To check a sharp
resonance, set `options.refine_green = true` on `swim::settings` before
constructing the solver. In Python use `sw.calculation(model, refine_green=True)`.
The command-line flag is `-refine_green`. See the [comparison at $\Gamma$](../spinwaves/README.md#check-a-soft-mode).

For cubic diagrams with coupled particle and hole blocks, this option
checks how strongly the Green function amplifies roundoff in the
self-energy. At sensitive frequencies the host sums the signed
two-particle poles again with compensated addition and inverts the
matrix in `long double`. This can cost extra CPU time even with CUDA.
With `refine_green = false` the solver skips this check entirely.
Linear and Gaussian-only quartic calculations omit cubic diagrams
and need no Green function refinement.

Neither setting changes the grid, pinning, linewidth or numerical
tolerances. A singular harmonic mode can still require explicit pinning.

Swim imposes no rotational symmetry on directly calculated spectra.
To check a rotation, evaluate each physical Q directly, rotate the
tensor and compare real and imaginary parts separately. Small differences
can persist even with refinement because the input exchanges and spin
directions have finite precision.

For example, on a 12 × 12 triangular grid the zero-frequency TT tensor
at reduced $\Gamma$ was checked at six rotations of the same physical Q.
The largest component difference under rotation was about $1.29\times10^{-11}$
with `refine_green=True` and $1.28\times10^{-11}$ in a separate 56-digit
calculation of the same stored model. At each Q the two calculations
agreed to within $7.38\times10^{-12}$ in absolute value. These figures apply
to this particular model and grid.

## Ordering wavevectors and stability

Two free functions in `<swim/solver.hpp>` let you inspect a model before
constructing a solver. Both return `swim::order_spectrum` and accept
zero and negative eigenvalues.

```cpp
#include <swim/solver.hpp>
#include <cmath>
#include <iostream>

int main() {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1,0,0), vec3(0,1,0));
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3::Zero()};
  for (auto bond : neighbours(model.cell, 1)) {
    auto term = bond_to_term<mat3>(bond, mat3::Identity());
    model.exchanges.push_back(term);
    model.exchanges.push_back(conjugate(term));
  }

  swim::settings options;
  options.size = {6, 8, 1};
  options.spin = .5;
  const auto lt = swim::luttinger_tisza(model, options);
  const auto trial = swim::classical_stability(model, {vec3(0,0,1)}, options);
  const int k = 3*8 + 4;  // (1/2, 1/2, 0) in reciprocal lattice units
  std::cout << lt.eigenvalues(k,0) << ' ' << trial.eigenvalues(k,0) << '\n';

  const double half_pi = std::acos(0.);
  matd momenta(2, 3);
  momenta <<  half_pi, 2*half_pi, 0,
             -half_pi, 2*half_pi, 0;
  const auto exchange = swim::luttinger_tisza(model, options, momenta);
  const auto tilt = swim::classical_stability(model, {vec3(0,0,1)}, options, momenta);
  std::cout << exchange.eigenvalues(0,0) << ' ' << tilt.eigenvalues(0,0) << '\n';
}
```

The first line prints `-4 -2`. The square antiferromagnet favours the
Néel wavevector. The aligned trial spins have zero torque, yet a
staggered tilt lowers their energy. The second line prints `-2 -1.5`
at $(\pi/2,\pi,0)$, between points of the 6 × 8 grid.

- `swim::luttinger_tisza(model, options, vectors, approach)` diagonalizes
  the exchange kernel without $S^2$. Each effective field
  `model.cell.frames[i].transpose() * model.fields[i]` must vanish.
  For $n$ sites there are $B=3n$ components in site order $(x_1,y_1,z_1,x_2,\ldots)$.
  Check the spin length at each site when using a mode to construct an order.
- `swim::classical_stability(model, order, options, vectors, approach)`
  takes one unit direction per site in solver spin coordinates. It returns
  the classical angular Hessian, including exchange with $S^2$ and fields with S.
  Check the rows of `torque` first. Each is the unit direction crossed with
  the energy gradient. At a stationary order, the Hessian equals S times
  the unpinned harmonic stiffness. Its eigenvalues measure energy curvature.
  The $B=2n$ rows of `axes` give the transverse unit vectors in component
  order $(x_1,\ldots,x_n,y_1,\ldots,y_n)$. Both `axes` and `torque` are empty for
  Luttinger–Tisza.

Both calls accept an overload with `const matd &momenta` immediately
after `options`. Supply one or more finite Cartesian wavevectors as rows
of three components, in radians per model length. The output keeps
the input row order and ignores `options.size`. See the Python
[continuous minimum search](python.md#refine-an-ordering-wavevector)
for refinement with SciPy.

Without `momenta`, set `options.size` for the unshifted grid. It defaults
to `{1, 1, 1}` and unused directions must have length one. For a grid
of size $(L_1,L_2,L_3)$, row `k = (i*L2 + j)*L3 + l` corresponds to the
grid point (i, j, l).

All overloads use `options.threads` on the CPU and require positive
`spin` and zero `pinning`. The trailing arguments default to `vectors=true`
and `approach=vec3::Zero()`. With `options.dipolar=true` in 3D, supply a nonzero
Cartesian approach whenever a requested momentum is a reciprocal image
of $\Gamma$, including $\Gamma$ itself. The order's energy gradient uses the uniform
interaction.

Row k holds the Cartesian wavevector in `q` and B ascending values in
`eigenvalues`. Row `k*B + b` of `eigenvectors` holds the normalized
complex amplitudes of mode b. Multiply by $\exp(+i\mathbf q\cdot\mathbf R)$ for cell translation
R, without a basis-site phase. Set `vectors=false` to leave this matrix
empty. See the [Python examples](python.md#ordering-wavevectors-and-stability)
for finding minima and projecting onto spin patterns.

## Standalone crystal symmetry

The C++17 library `swim::symmetry` builds crystals, constrains the
exchange and moment tensors, and finds magnetic domains. It uses Eigen
and the bundled crystallographic tables. You can build it independently
of the spin-wave solver. The [symmetry guide](symmetry.md#use-the-library-from-c)
includes a standalone C++ example with a non-Kramers doublet.

```sh
cmake -S symmetry -B build/symmetry-lib -DCMAKE_BUILD_TYPE=Release
cmake --build build/symmetry-lib
```

In a CMake project, add the `symmetry` subdirectory and link your target
to `swim::symmetry`. The full Swim build includes it by default. Setting
`-Dswim_symmetry=OFF` there also disables the Python symmetry extension.

This example expands one pyrochlore bond and checks the spatial
symmetries of the resulting Hamiltonian. In C++ the dimension comes
first in `catalogue(3, 227)` and `crystal(3, 227)`.

```cpp
#include <swim/symmetry.hpp>
#include <iostream>

namespace sy = swim::symmetry;

int main() {
    sy::crystal c(3, 227, {{"a", 1.}});
    c.set_orbits({{"d"}});
    auto bonds = c.exchange({0, 1, {0, 0, 0}});
    // bonds.basis.labels gives J, Dy, Γxx, Γyz for this reference bond.
    auto tensors = bonds.evaluate({.18, -.02, 0., 0.});

    sy::hamiltonian h{3, c.vectors};
    h.frames = c.moments({{}});
    h.declared = c.operations;
    for (const auto &site : c.sites) {
        h.positions.push_back(site.position);
        h.time.push_back(site.time);
    }
    for (std::size_t i = 0; i < bonds.members.size(); ++i)
        h.add_exchange(bonds.members[i].link, tensors[i]);

    auto group = sy::little_group(h, sy::vector::Zero());
    std::cout << group.size() << '\n';  // 48 operations at Γ
    auto orbit = sy::detect(h);
    std::cout << h.positions.size() << ' ' << h.exchanges.size() << ' '
              << orbit.operations.size() << '\n';  // 4 24 48
}
```

`set_orbits` takes all the Wyckoff seeds at once. To select a doublet,
assign a plain-text key from `c.info().position("d").doublets` to
`seed.doublet`. For example, `sy::seed s{"d"}; s.doublet = "G5g+G6g";`
selects the dipolar–octupolar doublet at 16d in space group 227.
An empty key selects an ordinary axial spin. Give `moments` one
coefficient list per seed. An empty list gives unit response for a bare
spin and projects the identity onto the allowed moment tensors for a
doublet. Lattice vectors are rows, positions are primitive
fractional coordinates and bond shifts are integer cell translations.
`add_exchange` inserts the transposed reverse bond automatically.

`sy::hamiltonian` holds the inputs for symmetry analysis. Set `h.fields`
to the Cartesian fields in energy units and `h.order` to unit spins in
the solver basis when needed. Keep `h.declared` for singular moment frames
and `h.time` for doublets with mixed time-reversal parities.

- `sy::detect(h, tolerance)` returns the operations of the Hamiltonian
  including fields. `orbit.representatives` indexes one operation per
  orientation of `h.order` modulo translations. The earlier spelling
  `sy::domain_orbit` remains available. `sy::preserves(h, rotation, tolerance)`
  checks one Cartesian operation. Both checks default to `1.e-7`.
- `sy::little_group(h, q, tolerance)` returns a `std::vector<sy::mapping>`
  of unitary Hamiltonian operations preserving the supplied cell and q
  modulo reciprocal periods. Supply q in **primitive reciprocal coordinates**.
  The tolerance defaults to `1.e-7`. The order does not restrict this group.
  Distinct translations can share the same rotation. Use `sites[i].site`,
  `sites[i].shift` and `spin[i]` to [transform a Fourier amplitude](symmetry.md#little-groups-and-spin-patterns).
- `sy::recover(h, spin_axes, tolerance)` returns the primitive parent
  crystal. It fits sites, moment frames and directed exchange, ignoring
  fields and order. It tries alternative bases and origins and may
  find a subgroup. This call assumes axial spins.
- `sy::recover_parent(h, spin_axes, tolerance)` also returns the
  primitive Hamiltonian and the [map back to the input cell](symmetry.md#use-the-library-from-c).
  Both recovery calls default to identity spin axes and `1.e-8`.
  With `auto fit = sy::recover_parent(h);`, call `fit.detect(h)`
  to retain the parent's spin and time-reversal actions in the input
  cell. This handles repeated ordinary spins with singular moment
  frames. The detection tolerance defaults to `1.e-7`.
- `sy::recover_doublets(h, options)` checks the moment and exchange
  tensors against the candidate doublets. Use `sy::doublet_search options;`
  and set `options.sites[0] = "Eg";` to fix the orbit of input site 0.
  Its result supports `fit.detect(h)`. See the
  [C++ doublet example](symmetry.md#use-the-library-from-c) for the
  optional geometry and Kramers filter.

### Tensor components in C++

`crystal::moment(site, axes, form)`, `crystal::moments(values, axes, form)`
and `crystal::exchange(link, axes, form)` all take the same last two
arguments. Their defaults are `spin_basis::solver` and `tensor_form::standard`.

- `spin_basis::solver` uses solver spin axes. `spin_basis::local` uses
  the local triad of each site.
- `tensor_form::standard` keeps the original labels in solver axes and
  selects Cartesian components in local axes. Use `tensor_form::cartesian`
  or `tensor_form::spherical` to choose explicitly.

For a non-Kramers doublet on 16d, specify the longitudinal g factor
and the coupling of the two local z components directly.

```cpp
#include <swim/symmetry.hpp>
#include <iostream>

namespace sy = swim::symmetry;

int main() {
    sy::crystal c(3, 227);
    sy::seed site{"d"};
    site.doublet = "Eg";
    c.set_orbits({site});

    const auto local = sy::spin_basis::local;
    const auto g = c.moment(0, local).coefficients({{"zz", 6.}});
    const auto frames = c.moments({g}, local);
    const auto orbit = c.exchange({0, 1, {0, 0, 0}}, local, sy::tensor_form::spherical);
    const auto values = orbit.basis.coefficients({{"zz", -.10}});
    const auto tensors = orbit.evaluate(values);
    std::cout << frames.size() << ' ' << tensors.size() << '\n';  // 4 12
}
```

`basis.coefficients(named)` returns a vector in `basis.labels` order.
Omitted labels give zero. Use `basis.evaluate(values)` for the reference
matrix and `orbit.evaluate(values)` for all images. Exchange matrices
remain Cartesian in solver axes. A moment basis evaluates to a lab tensor,
and `c.moments` returns the frames mapping solver spins to lab moments.
Use `basis.project(matrix)` on a Cartesian solver exchange or a lab
moment tensor to fit its coefficients, even for spherical labels.

For a basis you already have, `basis.components(form, left, right)`
chooses independent entries of `left * J * right.transpose()` while
preserving the allowed tensor space. Both triads have right-handed
orthonormal rows and default to identity. For unrestricted exchange,
`sy::exchange_basis(form, left, right)` supplies all nine real parameters
and defaults to Cartesian form.

`sy::spherical(j)` returns an `Eigen::Matrix3cd` with rows (+, −, z)
and columns (−, +, z). `sy::cartesian(s)` requires a real Cartesian
result. See [signed coefficients](symmetry.md#signed-spherical-coefficients)
for the signs and factors of two and the [standalone example](../examples/symmetry.cpp)
for constructing the full Hamiltonian.

### Magnetic supercells

`swim::symmetry::supercell` returns a `supercell_data` layout. Link to
`swim::symmetry` and include `<swim/symmetry.hpp>`. C++ takes wavevectors
in **primitive reciprocal coordinates**. [Python](python.md#magnetic-supercells)
takes the model's `hkl` coordinates and converts them before calling C++.

```text
sy::supercell(dimension, vectors, fractional_positions, links, q,
              transform = Eigen::Matrix3i::Identity(), max_cells = 2147483647)
```

- `dimension` is 1, 2 or 3. `vectors` is a nonsingular 3 × 3 matrix of
  Cartesian lattice rows. Supply a complete basis even for a layer or
  chain. Positions are fractional in this basis.
- `links` lists the parent bonds. Each `sy::bond` gives two zero-based
  site indices and a three-integer shift in the parent cell.
- For commensurate waves, pass a vector of primitive reciprocal triples
  as `q` and leave `transform` at identity. A parent translation `t`
  belongs to the new lattice if its dot product with each wavevector
  is an integer.
  For Cartesian Q in radians per length, multiply the column Q by
  `vectors` and divide by $2\pi$ to get primitive coefficients.
- For a chosen cell, pass an empty `q` and a nonsingular integer
  `transform`. Each row specifies a new translation in the parent basis.
  Leave inactive axes unchanged and all inactive wavevector and bond
  shift components zero.
- `max_cells` limits the number of copies. A singular transform, a
  period that cannot be resolved, or a size beyond the limit or index
  range raises `sy::error`.

This example builds the two-site square Néel cell and a six-site rectangle.

```cpp
#include <swim/symmetry.hpp>
#include <iostream>

namespace sy = swim::symmetry;

int main() {
    const sy::matrix vectors = sy::matrix::Identity();
    const std::vector<sy::vector> sites = {{0, 0, 0}};
    const std::vector<sy::bond> links = {{0, 0, {1, 0, 0}}, {0, 0, {0, 1, 0}}};
    const auto neel = sy::supercell(2, vectors, sites, links, {{.5, .5, 0}});
    std::cout << neel.positions.size() << ' ' << neel.phases[1][0] << '\n';  // 2 0.5

    const sy::vector spin(.6, 0, .8);
    const auto rotations = sy::spiral_rotations(neel.phases, {0, 0, 1});
    const sy::vector second = rotations[1] * spin;
    std::cout << second.x() << ' ' << second.z() << '\n';  // -0.6 0.8

    Eigen::Matrix3i rows = Eigen::Matrix3i::Identity();
    rows.diagonal() << 2, 3, 1;
    const auto box = sy::supercell(2, vectors, sites, links, {}, rows);
    std::cout << box.positions.size() << ' ' << box.links.size() << '\n';  // 6 12
}
```

The new direct rows are `out.transform.cast<double>() * vectors`.
`out.translations[c]` identifies copy c in parent lattice steps.
`out.phases[c][k]` is its phase for wave k in cycles modulo one.
For n parent sites, entry `c*n + i` in `out.positions` is the wrapped
fractional position of site i in copy c. `out.offsets` gives the
new-cell translations removed during wrapping. Inactive coordinates
stay unwrapped.

`out.links` follows the same copy order, with the original link order
inside each copy. Reuse the corresponding exchange tensor for every
image. Each supplied direction appears once per copy. When assembling
a Hamiltonian, copy the frames and fields and supply the magnetic order.

For a single ordering wave, `sy::spiral_rotations(out.phases, axis)`
returns one 3 × 3 rotation per copy. Each phase row must contain one
value in [0, 1) in cycles. The library normalizes the finite, nonzero
axis in solver spin coordinates. Multiply every parent spin column by
`rotations[c]` to seed copy c. This rotates through $2\pi$ times the phase
and preserves the component along the axis, including at period two.

## Frequency samples and energy bands

Rebuild the CPU or CUDA library and any Python extensions after updating.
Use the `solver` from the square-lattice example above to evaluate a
list of frequencies at one momentum.

```cpp
swim::grid q{4, 2, 0};
auto values = solver.sample(q, {2.51, 1.75, 2.51}, .025);
```

`sample` takes a nonempty `vector<double>` of finite frequencies and
a positive Lorentzian half width. It returns unbinned `tt`, `ll` and
`tl` site matrices in the requested order, including repeated values.
The continuum `edges` are zero, and `dos` and `shifts` are empty.
Use `point` for continuum diagnostics.

Both calls give densities per unit energy. The dynamical site matrices
store iS before basis phases. Multiply by −i for the physical tensor,
then sum the site pairs with their phases at full Q. Add TT, LL and TL
once each. The result is [per magnetic cell](normalization.md#low-level-conventions).
The equal-time and first-moment calls and both [static](#static-susceptibility)
and [dynamic](#dynamic-susceptibility-and-esr) susceptibilities already
return physical tensors.

For integrals on a uniform grid, construct a `swim::energy_selection`
once and reuse it at every momentum. Here 60 bins span [0, 6), with
240 raw samples. The two intervals [2.45, 2.60) and [2.50, 2.65)
share bin 25. The first uses half of bin 24 and the second uses half
of bin 26.

```cpp
matd fractions(2, 3);
fractions << .5, 1., 0.,
             0., 1., .5;
swim::energy_selection cut(0., 6., 60, 240, {24, 25, 26}, fractions);
auto maps = solver.bands(q, cut, .025);
```

`maps.tt[i]`, `maps.ll[i]` and `maps.tl[i]` are integrated site matrices
for row `i` of `fractions`. Each column corresponds to one selected bin
in the supplied list. Use dimensionless overlap fractions. Swim includes
the raw sample spacing in the integral. The calculation is a discrete
sum on the original grid. The result uses the same iS convention as
`sample`, with no further factor of the energy step or $2\pi$.

- `energy_selection(lo, hi, bins, nraw, indices, fractions)` requires
  `lo < hi` and `nraw >= bins >= 2`. Supply a nonempty, strictly increasing
  list of zero-based bin indices. The matrix has one row per output
  band and one column per selected bin.
- Sample `i` at `lo + i * (hi - lo) / nraw` belongs to bin
  `floor(i * bins / nraw)`. `cut.frequencies()` lists the retained
  samples. `cut.bin(i)` gives the column of the selected bin for
  retained sample `i`.
- To get only the sample list and bin assignment, omit `fractions`.
  With fractions, `cut.integrate(values)` reduces a vector of matrices
  evaluated at `cut.frequencies()`. `solver.bands` requires fractions.

The [Python energy cuts](python.md#energy-cuts) build these weights from
energy intervals and an optional Gaussian resolution. With an energy-dependent
neutron mask, Python keeps the selected bins through the acceptance and
population averages before integrating.

## Nonlinear diagrams

Leave `swim::settings::diagrams` at `"auto"` to let Swim select
the nonzero contributions. Inspect `solver.diagram_path()` in C++ or
`calc.diagram_path` in Python. The [number-conserving cases](../spinwaves/README.md#number-conserving-harmonic-models)
depend on temperature and the cubic vertex.

With pairing, hole amplitudes or counterterms, the ordinary nonlinear
calculation reports `"longitudinal"` if the cubic vertex (`tJ_PZ`)
vanishes exactly on the entire prepared grid and there is no local $H_3$
source. A zero at $\Gamma$ alone is insufficient. A nonzero entry anywhere
selects `"full"`.

For [single-ion anisotropy](#single-ion-anisotropy) a local $H_3$ source
selects `"full"` even for an unpaired vacuum. An anomalous $H_4$ term also
requires the paired calculation. A purely normal $H_4$ shift can survive
on the `"harmonic"` path.

On both CPU and CUDA, `"longitudinal"` means that only LL needs a
dynamic bubble sum. It retains creation, annihilation and scattering
processes, including thermal fluctuations at equal energies. TT
retains the paired Green function, static normal and anomalous
corrections and spin-operator renormalization. TL vanishes.
Set `diagrams = "full"` to check the unreduced result.

### Product of corrected spin vertices

Set `options.vertex_product = true` on `swim::settings` before constructing
the solver. The option is experimental, defaults to `false` and is
incompatible with `options.linear = true`. It retains the product of
the two external spin corrections in the dynamical structure factor,
[susceptibility and ESR](#dynamic-susceptibility-and-esr). The default
keeps the separate first-order corrections.

For example, compare the loss at the 1 meV resonance of a thermal spin ½
with the [Python calculation](python.md#product-of-corrected-spin-vertices).

```cpp
#include <swim/solver.hpp>
#include <cmath>
#include <complex>

double peak_loss(bool product) {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1,0,0));
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3(0,0,1)};
  swim::settings options;
  options.size = {4, 1, 1};
  options.spin = .5;
  options.temperature = 1. / std::log(11.);
  options.vertex_product = product;
  swim::solver solver(model, {vec3(0,0,1)}, options);
  const vec3c drive(1., std::complex<double>(0., -1.), 0.);
  return solver.esr(drive, {1.}, .05).loss(0);  // false gives 8.0, true gives 8.1
}
```

The self-energy, mode energies and static observables are unchanged.
The extra term goes beyond the controlled first correction. It does
not enforce positivity or higher-order sum rules.

## Spectral broadening

Set `swim::settings::broadening` before constructing a native solver.
The default is `"legacy"`. For example, use the square model above and
include both signs of the energy transfer.

```cpp
swim::settings options;
options.size = {16, 16, 1};
options.broadening = "window";
swim::solver solver(model, {vec3(0,0,1)}, options);
auto spectrum = solver.point({0, 0, 0}, -2., 2., 400, .1);
```

The final argument is the Lorentzian half width $\delta$. The standard native
commands accept `-broadening legacy` or `-broadening window`. Python takes
`broadening` directly on `sw.calculation`.

At zero temperature, `"legacy"` broadens the signed response and keeps
nonnegative frequencies. `"window"` selects positive transitions before
applying the Lorentzian. Integrating the latter over the whole real
axis preserves the connected spectral weight. At positive temperature
both settings use the same thermal response, including the connected
zero-frequency term.

The choice applies to linear, nonlinear and self-consistent quartic
spectra, including every nonzero TT, LL and TL contribution. At fixed
$\delta$ it leaves `quasiparticles` and `self_energy` unchanged. The
[observation window](observation_window.md) requires a stable response.
Singular harmonic modes or a nonpositive dressed static matrix can
prevent the projection. For an unstable dressed response, the error
reports the reduced grid index and the minimum static stiffness when
available. The window leaves [pinning](#zero-modes-and-pinning)
unchanged, retains every momentum and has no fallback to legacy broadening.

## Linear spin waves

Set `options.linear = true` on the C++ `swim::settings` object,
or pass `linear=True` to `sw.calculation` in Python. Both default to false.
The selected mode is reported by `solver.diagram_path()` in C++ and
`calc.diagram_path` in Python. Both return `"linear"` for this mode.
Linear spectra use the same momentum grid and frequency samples.
Swim solves only the requested momenta on the CPU, including in a CUDA build.
The static structure factor, static susceptibility, first energy moment,
[harmonic Raman scattering](#harmonic-raman-scattering), site averages,
thermodynamics and transport still prepare the full harmonic grid on demand.
A [zero-mode scan](#zero-modes-and-pinning), including the one requested
by `auto_pinning`, also visits the full grid. At zero temperature a
finite-width linear resolvent can still be evaluated at a singular zero
even when a normalized mode is unavailable.

### Default frequency convention

The transverse tensor contains the one-magnon response. At zero temperature
the solver broadens the signed spectrum and keeps nonnegative frequencies,
as in the original `-linear` command. At positive temperature the solver
weights creation at q and annihilation at −q before broadening. Quantum
weights are $1+n$ and $n$ with Bose occupations. Classical weights are
$k_{\mathrm B}T/\varepsilon$ for both processes. Each uses its own positive excitation
energy $\varepsilon$. A thermal zero mode requires regularization.

`quasiparticles` returns the bare energies with zero shifts and intrinsic
linewidths. The self-energies, longitudinal and mixed tensors are zero.
As in `-linear`, two-magnon edges and DOS are zero placeholders.
The `diagrams` setting selects reductions only for nonlinear calculations.

## Quartic self-consistency

`swim::settings::self_consistent` defaults to the empty string. Set it
to `"quartic"` to iterate the full static $H_4$ correction at fixed order.
By default the response omits $H_3$, including the tadpole, decay and
mixed terms. For the remaining diagrams see the [one-loop option](#one-loop-response-in-c).
It supports zero and positive temperature. Leave `linear` false and use
`diagrams` set to `"auto"` or `"full"`. `solver.diagram_path()` returns
`"quartic"` for either setting. The default uses the same longitudinal
reduction with the converged modes. Choosing `"full"` leaves $H_3$ out
of the quartic approximation.

Reuse the square lattice and `options` from the [C++ example](#c).

```cpp
options.self_consistent = "quartic";
options.quartic_solver = "auto";  // Anderson
options.quartic_sum = "auto";     // choose the H₄ contraction independently
options.temperature = .5;
options.mu = .1;
swim::solver sc(model, {vec3(0,0,1)}, options);
auto history = sc.convergence();
auto count = history.iterations();
double residual = history.residual();
auto bands = sc.quasiparticles({8, 0, 0}, .025);
```

The first grid solve starts with the diagonal shift `mu` (default 0).
This shift seeds the iteration and drops out of the fixed-point equation.
At each step Swim recomputes the normal and anomalous corrections from
the current modes and occupations. It subtracts the current shift and
records the maximum absolute matrix element of the difference over the
grid in `history.residuals`. This residual has energy units.

`swim::settings::quartic_solver` chooses the update rule.

- `"auto"` (default) and `"anderson"` both use type-II Anderson acceleration.
- `"broyden"` uses Broyden's second method to update the inverse Jacobian.
- `"mixing"` reproduces the previous iteration. It adds `mixing` times
  the difference to the shift. The default fraction is `0.5` and the
  allowed interval is (0, 1].

Both accelerated methods start from ordinary mixing and keep up to six
updates. Swim falls back to mixing if the proposed step has no positive
component along the mixed step, or if the extrapolation increases the
residual. For an unstable trial Hamiltonian, Swim can retry mixing and
halve the step. These checks do not guarantee a unique solution.
Different methods can reach different roots at the same tolerance.

All methods test the unmixed residual against `mf_tol` (default `1e-8`).
`history.iterations()` counts complete grid solves, including
`history.rejected` discarded extrapolations. `history.backtracks` counts
invalid trials caught before a solve. `history.restarts` counts resets
of the acceleration history, including capacity and rank resets.
If the starting Hamiltonian is unstable, recovery fails or the iteration
limit `mf_iter` (default 1000 solves) is exhausted, Swim throws
`std::runtime_error`. For 3D dipoles call `sc.prepare(approach)` with a
nonzero Cartesian direction before inspecting convergence.

`point`, [`susceptibility` and `esr`](#dynamic-susceptibility-and-esr),
`static_structure_factor`, `site_averages`, `quasiparticles` and `self_energy`
solve automatically. In the default Gaussian calculation the transverse
and longitudinal responses use the converged modes. The mixed response
vanishes. Both `bare` and `energies` in
`mode_shifts` contain the converged dispersion with zero additional shifts
and intrinsic widths. `self_energy` returns the static corrections to the
original quadratic Hamiltonian. Continuous `modes`, `harmonic_structure_factor`,
`thermodynamics()` and transport use the original harmonic Hamiltonian.
For [static susceptibility](#static-susceptibility) and the
[first energy moment](#first-energy-moment) on this reference enable
one-loop corrections. The [Raman calculations](#harmonic-raman-scattering)
require self-consistency off.

### One-loop response in C++

Use `settings.corrections` and `settings.tadpole` with
`self_consistent = "quartic"`. Both default to `"auto"`.
In an ordinary calculation leave both at that default.

| Setting | Meaning on a quartic reference |
| --- | --- |
| `corrections = "auto"` or `"none"` | Stop after the static solve and use the existing response on those modes. |
| `corrections = "one_loop"` | Evaluate the residual interactions once on the converged modes. `solver.diagram_path()` returns `"quartic_one_loop"`. |
| `tadpole = "auto"` | Use `"perturbative"` with `"one_loop"` and `"off"` otherwise. |
| `tadpole = "off"` | Suppress the shift of the mean spin and its insertions. The one-loop bubble and mixed channels can still contribute. |
| `tadpole = "perturbative"` | Evaluate the source and the displacement once after convergence. Requires `"one_loop"`. |
| `tadpole = "iterate"` | Include the static tadpole in every trial and retain the final displacement. The dynamical bubble stays outside the iteration. |

Here is the [Python dimer](python.md#one-loop-response-on-a-quartic-reference)
in C++. Change only `options.tadpole` to compare the static treatments.

```cpp
#include <swim/solver.hpp>
#include <cmath>

swim::mode_shifts dimer_modes() {
  heisenberg_model pair;
  pair.cell = unit_cell(vec3(1,0,0));
  pair.cell.add_site(vec3::Zero());
  pair.cell.add_site(vec3(.5,0,0));
  pair.fields = {vec3(0,0,1.1475), vec3(0,0,1.1475)};
  mat3 j = vec3(1.,.4,.7).asDiagonal();
  auto link = bond_to_term<mat3>(bond(0,1,vec3::Zero()), j);
  pair.exchanges = {link, conjugate(link)};
  const double x = std::sqrt(1. - .45*.45);
  swim::settings options;
  options.size = {4,1,1};
  options.spin = 1.5;
  options.mf_tol = 1.e-11;
  options.self_consistent = "quartic";
  options.corrections = "one_loop";
  options.tadpole = "perturbative";
  swim::solver calc(pair, {vec3(x,0,.45), vec3(-x,0,.45)}, options);
  return calc.quasiparticles({2,0,0}, .05);
}
```

`mode_shifts::bare` contains the reference energies.
`shifts` and `linewidths` describe the subsequent on-shell correction.
`solver.self_energy` returns the **total** normal and anomalous
corrections relative to the original quadratic Hamiltonian. In the
Dyson inverse Swim subtracts the shift already included in the modes.
This counts each static insertion once. The optional
[vertex product](#product-of-corrected-spin-vertices) affects the
dynamical spin response independently of this choice.

`solver.reference_shift(indices)` returns the accepted Nambu matrix
shift at one grid point. `solver.reference()` returns
`swim::reference_data`. Its `classical` and `fluctuation` sources sum to
`remaining` before the static solve. `displacement` is the complex
boson mean per site and `residual` is the scalar fixed-point residual.

`solver.with_corrections("one_loop", "perturbative")` returns an
independent `std::unique_ptr<swim::solver>` reusing the converged
reference. Its second argument defaults to `"auto"`. Pass `"iterate"`
explicitly to retain an iterated reference. Changing the fixed point
requires a new solver. For 3D dipoles first call `prepare(direction)`.

### Relax the order in C++

The angular search uses a centred quartic solve at fixed pinning.
For example, continue with the square-lattice `sc` above.

```cpp
auto fit = sc.relax_order(vec3::Zero(), 1.e-7, 100);
double initial = fit.energies.front();
double final_energy = fit.energies.back();
```

`solver::relax_order(approach, tol, max_iter)` defaults to these
arguments. For three-dimensional dipoles pass a nonzero Cartesian
`approach`. The solver reconverges the centred Gaussian reference
at each trial orientation and leaves the original solver unchanged.
Failure throws. The returned `swim::order_solution` stores the
directions and tangent gradient as one row per site in `order` and
`gradient`. `energies` starts at the seed, `residuals` gives the inner
residual at each accepted order and `rejected` counts discarded trials.
`solver.order_gradient(approach)` evaluates the tangent gradient on
a centred branch at the current directions. The stopping criterion
uses the largest row norm. `covariance_probe` reports the lowest Ritz
estimate from up to 12 steps in the covariance metric. A resolved
negative direction rejects the branch. Other negative directions may
escape detection. `angular_minimum` is the lowest eigenvalue of the
full tangent Hessian, computed by differencing reconverged gradients.
The search can follow a downhill collective rotation away from a saddle.

Pass the new directions to a separate solver for the desired response. This search fixes the pitch. Iterating the tadpole at those
directions defines a different fixed point. See the
[Python workflow](python.md#relax-the-order-at-fixed-pitch).

### Checking a quartic symmetry

The [symmetry planner](symmetry.md#plan-equivalent-momenta) finds
equivalent momentum requests for [Python energy cuts](python.md#symmetry-reuse).
For a self-consistent calculation, check each candidate operation against
the converged quartic correction on the entire internal grid before
sharing a response.

For the square ferromagnet above, a quarter turn about z maps the only
site to itself with zero cell shift. The grid indices are rows and the
spins are columns.

```cpp
Eigen::Matrix3i action;
action <<  0, 1, 0,
          -1, 0, 0,
           0, 0, 1;
const mat3 rotate = action.transpose().cast<double>();
const bool valid = sc.preserves_quartic(
    action, {0}, {Eigen::Vector3i::Zero()}, {rotate}, 2.e-12);  // true
```

`solver.preserves_quartic(action, sites, offsets, spin, tolerance)`
requires a non-dipolar quartic solver. It prepares the
converged state as needed. The caller first verifies the Hamiltonian,
ordered state and integer action on the grid.

- `action` is an `Eigen::Matrix3i`. A row of grid indices k maps to
  `k * action` modulo the three grid lengths.
- `sites[i]` is the target site of parent site i. The `vector<int>` must
  be a permutation. `offsets[i]` is its `Eigen::Vector3i` cell shift
  and `spin[i]` its `mat3` transformation in solver spin coordinates.
- The last argument is a tolerance strictly between zero and one.
  Python passes `2.e-12`. The check includes translation phases and
  the change of transverse spin axes at each site.

A false result rules out that operation for reuse. The Python measurement
layer handles the cache, transformed responses and solve counts.

### Quartic contraction

`swim::settings::quartic_sum` selects how to evaluate $H_4$. Leave it at
`"auto"` outside quartic mode. In Python use the same strings in the
[`solver` dictionary](python.md#quartic-self-consistency).

| Setting | Method |
| --- | --- |
| `"auto"` (default) | FFTs for Ewald dipoles, on-site and bond correlations for finite-range exchange on an unshifted periodic grid. |
| `"fft"` | Force double-precision complex FFTs for the momentum convolutions. |
| `"direct"` | Sum over momentum pairs directly for a reference calculation. |

For N grid points and n sites per cell, the FFT contraction costs
$O(n^2 N\log N)$ per iteration. The solver caches one transformed exchange
per ordered site pair during the iteration. In 3D, changing the Cartesian
approach to $\Gamma$ rebuilds the cache with the new directional Ewald value.
The cutoff and splitting parameter retain their usual meanings.

For B distinct directed exchange bonds the bond contraction costs
$O(N(B+n^2))$. Translations that coincide modulo the grid lengths count
once for each ordered pair of sites. The direct sum costs $O(N^2)$ at fixed
n. Every method uses the full grid and leaves the other diagrams unchanged.

The CPU build uses Eigen's bundled FFT module. CUDA builds require the
CUDA Toolkit with cuFFT. CMake links `CUDA::cufft` through `swim::solver`.

### Command-line self-consistency

When reproducing a calculation, check which terms entered the iteration.
The iterated tadpole resembles the static content of `-scinf`.
The command-line flags have their own preparation and checkpoint rules.

| Selection | Terms included in the iteration | Temperature |
| --- | --- | --- |
| Python or C++ `self_consistent="quartic"` with `tadpole="off"` or `"perturbative"` | Static $H_4$ only | Zero or positive |
| Python or C++ `self_consistent="quartic"` with `tadpole="iterate"` | Static $H_4$ and the cubic tadpole | Zero or positive |
| `-prep -scinf` | Static $H_4$ and the cubic tadpole | Zero only |
| `-prep -sc0` | Static $H_4$, the cubic tadpole and the zero-frequency cubic bubble | Zero only |

For a nonlinear command-line calculation, `-prep` alone prepares the
state without iteration. Choose at most one iteration flag during
preparation. Use the same `-common` prefix when reading the order,
exchange and mean-field checkpoints. Their binary formats are unchanged.

The driver rejects `-scinf -sc0` together and the retired options
`-scen` and `-scpole` before writing files. The
[on-shell diagnostics](#direct-diagnostics) remain available independently
of the iteration.

## Native observables

These C++ and Python calls use the order and temperature of the calculation.
Harmonic modes are prepared on the host with either backend. The direct
self-energies, mode shifts and Raman line broadening use the selected backend.

### Static stiffness

With the [square-lattice solver](#c) above, compare the bare and
interacting stiffness at $\Gamma$. Both minima are 0.5 in this example.

```cpp
using level = swim::stability_level;
const swim::grid k{0, 0, 0};
const auto bare = solver.stability(k, level::harmonic);
const auto response = solver.stability(k);  // level::automatic
std::cout << bare.eigenvalues[0] << ' ' << response.eigenvalues[0] << '\n';
```

`solver.stability(indices, level, approach)` accepts one integer grid
index per axis, wrapped periodically. The third argument defaults to
`vec3::Zero()`. For 3D dipolar $\Gamma$ supply a nonzero Cartesian approach.
Check convergence in `ew_cutoff` when comparing the reciprocal images
of q and −q.

`swim::stability_level::automatic` selects `harmonic` for linear runs,
`quartic` for quartic runs without a one-loop pass and `dressed` otherwise.

- `harmonic` works even at a saddle or a zero mode and is the only choice
  for linear runs. At zero pinning, multiplying its transverse matrix by
  S gives the [classical angular Hessian](#ordering-wavevectors-and-stability).
- In ordinary nonlinear runs `quartic` adds $H_4$ once and `dressed` includes
  the active cubic bubble and tadpole as well. Both need a valid harmonic
  reference.
- On a quartic reference `quartic` gives the converged stiffness,
  including any iterated tadpole. With `corrections = "one_loop"`,
  `dressed` also includes the remaining zero-frequency self-energy.
  Otherwise these levels agree.

The solver assembles the transverse stiffness at zero Matsubara
frequency, including the thermal derivative at degeneracy. No spectral
width enters. For $n$ sites, `swim::stiffness_data` contains

- `nambu`, the $2n\times 2n$ matrix $-G(0)^{-1}$ in the $(a_{\mathbf q}, a^\dagger_{-\mathbf q})$ basis,
  and `matrix`, its unitary transform to transverse x then y coordinates.
- `eigenvalues` in ascending order and normalized rows of `eigenvectors`
  from the ordinary Hermitian problem for `matrix`, without the bosonic
  metric. A negative value signals a static instability in this approximation.
- `axes`, the 2n transverse unit vectors in solver coordinates, and
  `distortions` and `moments`, each with 2n mode rows and 3n site-major
  xyz columns. The latter includes the site moment frames.

See the [Python reference](python.md#static-stiffness) for scans,
projections and symmetry sectors.

### Harmonic modes

```cpp
const vec3 q(0.86, 0., 0.);
auto poles = solver.modes(q);
auto tensor = solver.harmonic_structure_factor(q);
```

Both calls take a continuous **Cartesian** Q in radians per model length.
At a 3D dipolar zone centre pass a second Cartesian vector for the direction
of approach. Both calls solve the bare harmonic problem at Q for either
value of `settings.linear`. They need no grid indices or frequency samples.

`swim::mode_data` stores the positive branches in `energies` and the
signed negative branches in `gain_energies`, ordered by increasing absolute
energy within each sign. The latter describe removal at −Q. The positive
modes occupy rows of `x` and `y` with sites in columns and bosonic norm
$\lVert x\rVert^2-\lVert y\rVert^2=1$. Each row of `amplitudes` gives the three Cartesian
components A after applying the site frames and phases $\exp(-i\mathbf Q\cdot\mathbf r)$.

For each band, `weights` contains $(1+n) A A^\dagger$. The corresponding gain
tensor in `gain_weights` uses the negative branch's amplitude and occupation
n at its absolute energy. Sum both sets of 3 × 3 matrices over bands to
obtain `poles.equal_time`. This is exactly what `harmonic_structure_factor`
returns. The connected one-magnon tensor excludes Bragg peaks, the
longitudinal continuum, magnetic form factors and neutron projection.

The band tensors are integrated pole weights per magnetic cell. With
moment maps in $\mu_{\mathrm B}$ their units are $\mu_{\mathrm B}^2$, even when plotting the poles on
an energy axis in meV.

Only the summed weight of a degenerate subspace is unique. Normalization
requires a positive definite harmonic Hamiltonian. Check the order and
use `settings.pinning` to regularize a singular zero mode if needed.
See the [Python array shapes](python.md#harmonic-modes-and-equal-time-correlations).

### Rotating frames

Python's [`model.rotating_frame`](python.md#rotating-frames) prepares a
periodic model and combines the laboratory response. The native solver
takes the periodic model. For an allowed rotation $U_d$ through the
translation $d$, its directed bond is $J_{ab}(d)U_d$. The reference
order is the order at the origin. The pitch and grid choice belong to
the calling code in Python or [Studio](#spirals-on-the-website).

For harmonic modes, `solver.projected_modes(q, approach, vertex)` returns
`swim::mode_data` at a continuous Cartesian momentum in radians per model
length. A finite complex `mat` of size $3\times 3n$ supplies the operator
in site order. Each three-column block replaces the site's phase and
moment map. The solver supplies the spin normalization. An empty `mat{}`
gives the usual `solver.modes(q, approach)`.

For example, insert this before the return in [`square()`](#c) to keep
only the x component of the spin at the origin.

```cpp
  mat vertex = mat::Zero(3, 3);
  vertex(0, 0) = 1.;
  auto x = solver.projected_modes(vec3::Zero(), vec3::Zero(), vertex);
  double area = x.equal_time(0, 0).real();  // S/2 = 0.25
```

In a spiral, each harmonic $m$ of the rotation uses solver momentum
$\mathbf Q-m\mathbf k$. Its site block is
$e^{-i\mathbf Q\cdot\mathbf r_a}g_a P_m$, evaluated at the **laboratory**
momentum $\mathbf Q$. Combine blocks for coincident momenta before
calculating weights. The [one-cell example](../spinwaves/README.md#calculate-a-spiral-in-one-cell)
uses the ordinary nonlinear solver and checks its full tensor against a
supercell. See the [derivation](rotating_frame.md) for the projectors.

### Dynamic susceptibility and ESR

```text
solver.susceptibility(indices, energy, delta, sites=false, moments=true)
solver.esr(polarization, energy, delta)
```

Insert this block before the return in [`square()`](#c). The uniform
mode has energy 0.5. Its loss for the resonant circular drive is
$S/\delta=10$ at that energy.

```cpp
const std::vector<double> energy{-.5, 0., .5};
const vec3c b(1., std::complex<double>(0., -1.), 0.);
const swim::dynamic_susceptibility_data chi =
    solver.susceptibility({0, 0, 0}, energy, .05);
const swim::polarized_response signal = chi.project(b);
const double loss = signal.loss(2);              // 10
const auto esr = solver.esr(b, energy, .05);    // same uniform response
const double absorption = esr.absorption(2);     // 5
```

Pass exact integer grid indices and a nonempty vector of signed energies.
The solver samples the retarded response at each $E+i\delta$ with finite
$\delta>0$. For a 3D dipolar zone centre, including ESR, first call
`solver.prepare(approach)` with a nonzero Cartesian direction.

- `chi.q` gives the full Cartesian wavevector. At sample `i`,
  `chi.total(i)` adds the complex matrices `tt[i]`, `ll[i]` and `tl[i]`.
  `chi.loss(i)` gives the Hermitian matrix $(\chi-\chi^\dagger)/(2i)$.
  The result is already a physical response per magnetic cell, in squared
  moments per energy. No neutron projection or thermal population factor
  is applied to the output.
- The default 3 × 3 tensor includes moment frames and full basis phases.
  `sites=true` returns unphased $3n \times 3n$ matrices for $n$ sites.
  `moments=false` leaves both operators in spin coordinates.
- With `sites=false`, `chi.project(b)` normalizes the real or complex
  drive and forms $b^\dagger\chi b$. Use it for several drives at one Q.
  `solver.esr` computes this projection for moments at Q = 0.
  `signal.total(i)` is complex, `signal.loss(i)` is its imaginary part and
  `signal.absorption(i)` is `energy[i] * signal.loss(i)`. Drive amplitude
  and power prefactors are omitted.

The same spectral solver handles linear, nonlinear and converged quartic
response, with quantum or classical statistics. At zero energy a conserved
quantity can have zero retarded response and nonzero
[static susceptibility](#static-susceptibility). See the [Python example](../spinwaves/README.md#electron-spin-resonance)
and [derivation](dynamic_susceptibility.md).

### Harmonic Raman scattering

```text
solver.harmonic_raman(lo, hi, bins, delta)
```

In [`square()`](#c), set `options.temperature = .5` before constructing
the solver and insert this block before the return. The isotropic
ferromagnet has only occupation fluctuations in this channel. The
inelastic curve vanishes, yet the connected zero-energy weight is finite.

```cpp
const swim::raman_data r = solver.harmonic_raman(-2., 2., 400, .02);
const vec3c incoming(1., 1., 0.), outgoing(1., -1., 0.);
const swim::raman_spectrum crossed = r.project(incoming, outgoing);
swim::optical_vector c;
c << 1., -1., 0., 0., 0., 0.;
const auto difference = r.contract(c);
const auto density = crossed.total();  // 400 zeros
const double area = crossed.zero_energy_weight;  // 0.00313857 meV² per cell
```

`r.project` normalizes each laboratory polarization and conjugates the
outgoing vector. `r.contract` takes six complex coefficients as supplied
in `swim::raman_data::components` order, `xx, yy, zz, xy, xz, yz`.
Here `difference.zeroth_moment` equals four times `area`. Both calls
reuse the optical tensor. See the [one-magnon example](../spinwaves/README.md#harmonic-raman-scattering)
for a channel with a finite-energy line.

Each entry of `r.total()` is a Hermitian `swim::optical_matrix` of size
6 × 6. `crossed.total()` returns real densities. Both sum `one_magnon`,
`magnon_pair` and `thermal_scattering` for nonzero transfers. `energy`
gives the bin centres and `edges` the `bins + 1` boundaries. `mean` is the
operator expectation per cell, separate from the connected response.
`zeroth_moment` and `first_moment` sum all unbroadened lines at both
signs, including those outside the window. The separate area
`zero_energy_weight` contributes only to the zeroth moment.

The optical operator weights off-site exchanges by unit bond directions
at zero momentum transfer. Use positive bare modes, quantum or classical
statistics and no quartic iteration. `settings.linear` leaves this response
unchanged. For 3D dipoles call `solver.prepare_harmonic(approach)` first
with a nonzero Cartesian direction. The host evaluates the vertices
and moments. CPU or CUDA integrates the Lorentzian lines of positive
half width `delta` over each bin and divides by its width. The neutron
`settings.broadening` option has no effect. See the [Python conventions
and units](python.md#harmonic-raman-scattering) and [derivation](raman.md).

### Perturbative Raman scattering

```text
solver.perturbative_raman(lo, hi, bins, delta)
```

This calculation keeps the connected spectrum through order $S^2$ in
integrated weight. The following square ferromagnet has opposite $xz$
couplings on the two bond directions. The crossed channel excites a
single magnon, so the calculation includes its first relative $1/S$
correction.

```cpp
#include <swim/solver.hpp>

swim::perturbative_raman_spectrum crossed_square() {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1,0,0), vec3(0,1,0));
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3(0,0,1)};
  for (auto bond : neighbours(model.cell, 1)) {
    mat3 j = -mat3::Identity();
    j(0,2) = j(2,0) = bond.index.x() == 0 ? -.2 : .2;
    auto term = bond_to_term<mat3>(bond, j);
    model.exchanges.push_back(term);
    model.exchanges.push_back(conjugate(term));
  }
  swim::settings options;
  options.size = {5, 5, 1};
  options.spin = .5;
  swim::solver solver(model, {vec3(0,0,1)}, options);
  const swim::perturbative_raman_data r = solver.perturbative_raman(0., 2., 200, .02);
  return r.project(vec3c(1., 1., 0.), vec3c(1., -1., 0.));
}
```

`crossed_square().zeroth_moment` is 0.01 $\mathrm{meV}^2$ per cell.
The [harmonic conventions](#harmonic-raman-scattering) for `components`,
`project`, `contract`, `energy`, `edges`, `zero_energy_weight` and both
moments carry over. The mean includes the displacement through order $S$.

`total()` sums `order_s3` and `order_s2` on both the tensor and the
projected spectrum. The former is the bare one-magnon density. The
latter includes pair and thermal transfers, cubic interference and
corrections to the single line and optical vertices. Keep negative
values, including those from derivatives of a shifted line. If the
linear optical vertex vanishes, the result contains only the leading
$S^2$ response. Order $S$ is outside this expansion.

Use `settings.linear = false`, no self-consistency and positive bare modes.
Both statistics are available. For 3D dipoles first call
`solver.prepare_harmonic(approach)` with a nonzero Cartesian direction.
The host computes the contractions and treats repeated poles analytically.
The selected CPU or CUDA backend sums the momentum-dependent lines in
batches. See the [Python comparison](../spinwaves/README.md#perturbative-raman-scattering)
and [derivation](raman.md#strict-expansion-through-order-s-squared).

### Static structure factor

```text
solver.static_structure_factor(indices, include_bragg=true, sites=false, moments=true)
```

Pass a `swim::grid` of integer indices as for `point`. The [square example](#c) has
16 × 16 cells and $S=\tfrac12$. At $\Gamma$ the ordered spin gives $256 S^2=64$ in zz.
The two transverse components each contribute S/2 to the connected trace.
Insert this block before the return in `square()`.

```cpp
const swim::static_data gamma = solver.static_structure_factor({0, 0, 0});
const double elastic = gamma.bragg(2, 2).real();           // 64
const double variance = gamma.connected().trace().real();  // 0.5
const double weight = gamma.total().trace().real();        // 64.5
```

The result holds complex ordered equal-time tensors per magnetic cell.
`connected()` adds `tt`, `ll` and `tl`, with both mixed orders already in
`tl`. It includes fluctuations at zero energy transfer. `total()` adds
`bragg`, the disconnected term at reciprocal vectors. The calculation
uses no frequencies, broadening, form factors or polarization projector.

- `q` is the full Cartesian momentum in radians per model length. The
  default 3 × 3 tensors include site moment frames and basis phases
  $\exp(-i\mathbf Q\cdot\mathbf r)$ at that Q. For a 3D dipolar zone centre call
  `solver.prepare(approach)` first with a nonzero Cartesian direction.
- `sites = true` returns unphased 3n × 3n matrices in site-major order
  for $n$ sites. `moments = false` omits the site frames. For example,
  `solver.static_structure_factor({4, 2, 0}, false, true, false)` gives
  the connected spin blocks before conversion to magnetic moments.
- `include_bragg = false` leaves `bragg` empty. Use `connected()` in this
  case. Calling `total()` throws `std::logic_error`.

Use a stationary order and positive internal modes. The ordinary
nonlinear calculation expands both the connected and disconnected tensors
through absolute order $S^0$. In the Bragg product the classical spin of
order $S$ multiplies the correction of order $1/S$. Their product contributes
at order one, just like the square of the leading spin reduction. With
cubic interactions Swim obtains the transverse correction from equilibrium
torque. An outer product of `site_averages().spin` alone misses this term.
The strict quantum calculation includes the linear and quadratic terms
from [single-ion normal ordering](#single-ion-anisotropy).

`linear = true` stops at order S. Its connected tensor agrees with
`harmonic_structure_factor` on the grid. Quartic self-consistency
alone gives the converged Gaussian contractions and zero `tl`.
[One-loop corrections](#one-loop-response-in-c) restore the remaining
terms in the connected and Bragg tensors on the converged modes.
Both CPU and CUDA builds evaluate the equal-time tensors on the host.
With $H_3$, computing the Bragg correction can cost $O(N^2)$ for N grid points.
The first reciprocal vector triggers this work and subsequent calls
reuse it on the same prepared grid. Exclude Bragg weight to skip it.

See the [derivation and independent checks](equal_time.md), the
[Python projection](python.md#static-structure-factor) and the
[local sum rule](../spinwaves/README.md#equal-time-spin-sum-rule).

### Static susceptibility

```text
solver.static_susceptibility(indices, sites=false, moments=true)
```

Pass a `swim::grid` of integer indices. For the zero-temperature
[square ferromagnet](#c) the uniform transverse susceptibility is
$S/h=1$ and the longitudinal susceptibility vanishes. Insert this
block before the return in `square()`.

```cpp
const swim::susceptibility_data chi = solver.static_susceptibility({0, 0, 0});
const auto response = chi.total();
const double transverse = response(0, 0).real();    // 1
const double longitudinal = response(2, 2).real();  // 0
```

`total()` adds the complex matrices `tt`, `ll` and `tl`, including both
mixed orders. The result is the connected isothermal response per
magnetic cell in squared moments per energy. It includes the static
variance of conserved quantities and excludes the disconnected Bragg
term. No linewidth enters the zero Matsubara frequency calculation.
For a drive at a specified frequency use [`solver.susceptibility`](#dynamic-susceptibility-and-esr).

`q` holds the full Cartesian momentum in radians per model length.
The 3 × 3 tensors include the same moment frames and basis phases as
[`static_structure_factor`](#static-structure-factor). Set `sites = true`
to keep unphased site blocks, or `moments = false` to omit the frames.
For example, `solver.static_susceptibility({8, 0, 0}, true, false)`
gives the spin blocks at X. For 3D dipolar zone centres, first call
`solver.prepare(approach)` with a nonzero Cartesian direction.

Use a stationary order with a positive reference spectrum. The nonlinear
calculation expands the transverse propagator to one self-energy
insertion and includes the corrections to the spin operators, the
longitudinal correlation and the mixed terms. This keeps the response
through relative order $1/S$. Inverting the [static stiffness](#static-stiffness)
alone would miss the operator corrections and the longitudinal and mixed
channels. `linear = true` gives only the leading transverse tensor.
On a quartic reference this call requires `corrections = "one_loop"`.
It holds the reference fixed during the perturbative evaluation.

For a uniform field, compare the nonlinear result with the negative
second field derivative of `solver.free_energy()`. Follow the classical
stationary order as the field changes. Two field derivatives of the
[interaction correction](#interacting-free-energy) would contribute at
the next order.

See the [Python example](python.md#static-susceptibility),
[field derivative check](../spinwaves/README.md#check-the-field-derivative)
and [derivation](static_susceptibility.md).

### First energy moment

```text
solver.first_moment(indices, sites=false, moments=true, symmetrized=false)
```

Pass integer indices as a `swim::grid`. In the
[square ferromagnet](#c), X has indices `{8, 0, 0}`.
The single pole at energy 2.5 has xx weight $S/2=0.25$, so its
first moment is 0.625. Insert this block before the return in `square()`.

```cpp
const swim::first_moment_data first = solver.first_moment({8, 0, 0});
const auto fsum = solver.first_moment({8, 0, 0}, false, true, true);
const auto tensor = first.total();
const double mxx = tensor(0, 0).real();       // 0.625
const double mxy = tensor(0, 1).imag();       // 0.625
const double fxy = fsum.total()(0, 1).imag(); // 0
```

`total()` adds the complex matrices `tt`, `ll` and `tl`. Both mixed
orders are included in `tl`. Each transition contributes its signed
energy times its area, in energy times squared moments per magnetic
cell. Zero-transfer terms drop out. The calculation uses no linewidth,
energy window, form factor or neutron projection.

`q` is the full Cartesian momentum in radians per model length. The
default 3 × 3 tensors include the site moment frames and basis phases.
Set `sites = true` for unphased 3n × 3n site blocks, or `moments = false`
for spin components before the frames. At a 3D dipolar zone centre, first
call `solver.prepare(approach)` with a nonzero Cartesian direction.

The default preserves operator order. `symmetrized = true` averages
with the transpose at $-\mathbf Q$. In quantum theory this gives half the
expectation of the double commutator. The classical symmetrized result
is zero. Use a stationary order with positive reference modes. The default
nonlinear calculation includes the strict relative $1/S$ correction.
`linear = true` uses the bare poles. A quartic reference requires
`corrections = "one_loop"`. Both builds evaluate the contractions on the host.

See the [Python API](python.md#first-energy-moment) and
[derivation and checks](first_moment.md).

### Site averages

```cpp
auto sites = solver.site_averages();
auto moment = sites.moment.row(0);
```

This call averages over the internal momentum grid. For 3D dipoles call
`solver.prepare(approach)` first with a nonzero Cartesian direction.
`swim::site_data` holds one entry per site in `density` = $\langle a^\dagger a\rangle$,
`longitudinal` = $S-\langle a^\dagger a\rangle$, `fraction` = `longitudinal` / S,
`one` = $\langle a\rangle$ and `pair` = $\langle aa\rangle$. The last two are complex. The cubic
correction `one` contributes to the transverse spin and vanishes in
linear and Gaussian-only modes. The [tadpole setting](#one-loop-response-in-c)
selects the displacement on a quartic reference. Swim forms the particle and hole source
products in complex `long double` and sums them over the grid with
compensated addition. It then solves the static response once at $\Gamma$.
This lets nearly cancelling terms combine before a large susceptibility
amplifies their rounding errors.

Rows of `spin` give the ordered spin in the model's local coordinates.
Rows of `moment` give the Cartesian moment after applying the site's frame.
See [`calc.site_averages`](python.md#site-averages).

### Perturbative averages

```cpp
swim::perturbative_data averages = solver.perturbative_averages(true);
double length = averages.magnitude.at(0);
const auto &normal_at_gamma = averages.normal.at(0);
```

`solver.perturbative_averages(bool matrices = false)` requires stable
positive reference energies and `linear = false`. On a quartic
reference set `corrections = "one_loop"`. For 3D dipoles first call `solver.prepare(approach)` with a nonzero
Cartesian direction.

The calculation keeps a single self-energy insertion in the harmonic
Green function, including the static quartic term, the cubic tadpole and
the frequency-dependent cubic self-energy. Swim evaluates the equal-time
sums analytically at zero and finite temperature, including the static
Matsubara contribution of degenerate transitions. There is no spectral
broadening. The cubic term requires a double momentum sum on CPU threads
in both CPU and CUDA builds.

The site vectors `magnitude`, `density` and `pair` include corrections
through absolute order $1/S$. Their `_correction` fields add to `longitudinal`,
`density` and `pair` from `site_averages()`, respectively. The spin length
before the g tensor is $S-\langle a^\dagger a\rangle+\lvert\langle a\rangle\rvert^2$. The solver retains only the
leading `one` = $\langle a\rangle$ and returns no corrected spin direction.

The leading $\langle a\rangle$ is of order $1/\sqrt{S}$. Its squared magnitude enters the spin
length at order $1/S$. The next term in $\langle a\rangle$, of order $1/(S\sqrt S)$, would require a single
$H_5$ insertion, a mixed $H_3 H_4$ contribution and three $H_3$ insertions.
Computing the spin direction at that order also requires the correction
to the transverse spin operator.

Passing `true` fills `normal`, `anomalous`, `normal_correction` and
`anomalous_correction`. Each vector contains one complex site matrix
per momentum in grid order, last index fastest, starting at $\Gamma$. By default
these vectors are empty. See the [matrix definitions and $\Gamma$ terms](python.md#momentum-matrices)
and the [square and triangular lattice checks](python.md#ordered-moment-at-zero-temperature).

### Thermodynamics

`solver.thermodynamics()` returns four double-precision energies **per
magnetic cell**. Call `total()` on the result for their sum. For grid
size $N$, positive energies $\varepsilon$ and $\tau=k_{\mathrm B}T$, the quantum terms are

| Member | Contribution |
| --- | --- |
| `classical` | Exchange, field and any pinning energy of the supplied order |
| `normal_ordering` | $-\frac{1}{2N}\sum_{\mathbf k}\operatorname{tr}A(\mathbf k)$ plus the on-site transverse contraction |
| `zero_point` | $\frac{1}{2N}\sum_{\mathbf k n}\varepsilon_{\mathbf k n}$ |
| `thermal` | $\frac{\tau}{N}\sum_{\mathbf k n}\log(1-e^{-\varepsilon_{\mathbf k n}/\tau})$, zero at $\tau=0$ |

$A$ is the particle block of the harmonic Hamiltonian, including $S$. For a
directed on-site exchange tensor $J=2K$ the extra contraction is
$S(J_{xx}+J_{yy})/4=S(K_{xx}+K_{yy})/2$ in the local frame of the ordered spin.
Pinning contributes
$-S^2$ times the pinning parameter per spin to the classical energy.
`solver.zero_point_energy()`, `solver.thermal_free_energy()` and
`solver.free_energy()` return the half-sum, thermal part and total,
respectively. Supply each order separately to compare a family of states.
Use a stable spectrum with positive energies. No zero mode is dropped.

With `statistics = "classical"` the energy of the supplied order is
unchanged. Both `normal_ordering` and `zero_point` vanish and `thermal`
is $\frac{\tau}{N}\sum_{\mathbf k n}\log(\varepsilon_{\mathbf k n}/\tau)$. These calls use the bare harmonic spectrum
even after quartic self-consistency.

For internal energy, entropy and heat capacity use
[`solver.thermal_properties()`](#temperature-derivatives).

### Interacting free energy

`solver.interacting_free_energy()` gives the free energy per magnetic
cell through absolute order $S^0$. Use `solver.interacting_thermodynamics()`
for the separate terms. For example, reuse `model` and `options` from
the [16 × 16 square ferromagnet](#c) at $k_{\mathrm B}T=0.5$.

```cpp
options.temperature = .5;
swim::solver warm(model, {vec3(0, 0, 1)}, options);
const swim::interacting_energy_terms f = warm.interacting_thermodynamics();
const double harmonic = f.harmonic.total();  // -0.76924911
const double shift = f.correction();         // -0.00026573
const double total = f.total();              // -0.76951484
```

`f.harmonic` holds the original `swim::energy_terms`. The three additional
members are doubles. `quartic` is the first-order expectation of $H_4$.
The second-order $H_3$ contribution splits into `tadpole` from the linear
source and `three_magnon` from the remaining cubic terms. Both vanish
for this ferromagnet. Quantum calculations include the
[single-ion normal-ordering terms](#single-ion-anisotropy).

- `f.cubic()` returns `f.tadpole + f.three_magnon`.
- `f.correction()` returns `f.quartic + f.cubic()`.
- `f.total()` returns `f.harmonic.total() + f.correction()`.

For the strict expansion, use a stationary order with strictly positive
bare modes on the full grid. For 3D dipoles call `solver.prepare(approach)`
first with a nonzero Cartesian direction.

With `self_consistent = "quartic"`, `corrections = "one_loop"` and a
centred reference, `solver.interacting_thermodynamics()` instead returns
the dressed subtotal in `harmonic` and the Gaussian counterterm in
`quartic`. Their sum is `solver.quartic_free_energy()`. The total adds
the energy of the remaining linear source, if enabled, and the cubic
vacuum diagram. Both interacting energy calls reject linear runs, the
Gaussian-only option and an iterated tadpole. Interacting temperature
derivatives require self-consistency off.

The three-magnon term uses a direct double momentum sum on CPU or CUDA.
Swim skips that sum when the cubic coupling vanishes, or at zero
temperature when all harmonic hole amplitudes vanish. At positive
temperature the analytic weights include the equal-energy limit.
There is no spectral broadening parameter. Both quantum and classical
statistics are supported. See the [derivation and checks](free_energy.md)
and the [Python interface](python.md#free-energy).

### Temperature derivatives

`solver.thermal_properties()` returns `swim::thermodynamic_data` for
the bare harmonic problem. Pass `true` to include the strict interaction
correction. Reuse `warm` from the [square ferromagnet](#interacting-free-energy).

```cpp
const auto t = warm.thermal_properties(true);
const swim::thermal_values values = t.total();
const double heat_capacity = values.heat_capacity;
const double extra = t.correction().heat_capacity;
```

Each of `t.harmonic`, `t.quartic`, `t.tadpole`, `t.three_magnon`,
`t.cubic()`, `t.correction()` and `t.total()` gives four doubles per
magnetic cell. The members `free_energy` and `internal_energy` use
exchange energy units. The members `entropy` and `heat_capacity` use
$k_{\mathrm B}$. The sums follow the same grouping as the
[free-energy contributions](#interacting-free-energy). Inactive terms
are zero.

For just one value call `solver.internal_energy()`, `solver.entropy()`
or `solver.heat_capacity()`. Each defaults to the bare harmonic result
and accepts `true` for the perturbative total. For 3D dipoles call
`solver.prepare_harmonic(approach)` first with a nonzero Cartesian
direction. The derivatives hold fields, couplings and spin directions
fixed for both quantum and classical statistics. They require a
positive bare spectrum. The interacting
option has the same restrictions as `interacting_free_energy()`.
For the converged quartic branch use
[`solver.quartic_thermal_properties()`](#self-consistent-temperature-derivatives).
See the [Python example](python.md#internal-energy-entropy-and-heat-capacity)
and [derivation](free_energy.md#temperature-derivatives).

### Self-consistent quartic free energy

Reuse the [quartic solver](#quartic-self-consistency) `sc`. For 3D dipoles,
call `sc.prepare(direction)` first with a nonzero Cartesian direction.

```cpp
const swim::quartic_energy_terms fq = sc.quartic_thermodynamics();
const double subtotal = fq.gaussian.total();
const double correction = fq.counterterm;
const double energy = fq.total();  // subtotal + correction
```

`sc.quartic_free_energy()` gives the same total per magnetic cell.
Both calls require `options.self_consistent = "quartic"` and reuse
the accepted solution. Its modes must be positive across the grid,
even when the bare Hamiltonian is unstable. The one-loop response
leaves this centred energy unchanged. With `tadpole = "iterate"`
the solver rejects the centred free energy and thermal derivatives.

`fq.gaussian` is a `swim::energy_terms` with the classical energy of the
fixed order and the dressed quadratic contributions. The quantum
normal-ordering term uses the dressed trace and the original single-ion
constant. With classical statistics only `classical` and `thermal` contribute
to the subtotal. At the fixed point the counterterm subtracts the
expectation of the normal-ordered four-boson interaction, leaving the
quadratic single-ion terms counted once. It also accounts for the
residual at finite tolerance. Cubic interactions are omitted.

`sc.free_energy()` still evaluates the bare harmonic problem.
See the [derivation](free_energy.md#self-consistent-quartic-free-energy)
and [Python example](python.md#self-consistent-quartic-free-energy).

### Self-consistent temperature derivatives

Use the same `sc` as for the [quartic free energy](#self-consistent-quartic-free-energy).
With 3D dipoles call `sc.prepare(direction)` first. Both statistics require a
converged, positive dressed spectrum. The spin directions and fields stay
fixed, and the quartic calculation omits cubic interactions.

```cpp
const auto tq = sc.quartic_thermal_properties();
const double f_sc = tq.free_energy();
const double heat = tq.heat_capacity;
const double fixed = tq.fixed_heat_capacity;
const double response = tq.response_heat_capacity;
```

`swim::quartic_thermal_data` contains the `quartic_energy_terms` in
`energy`. `total()` and `free_energy()` both return `energy.total()`.
`internal_energy` uses the same units. `entropy` and the heat capacities
are in $k_{\mathrm B}$ per magnetic cell. The heat capacity is the sum of
the fixed-spectrum value and the response of the dressed modes.

`sc.quartic_internal_energy()` and `sc.quartic_entropy()` skip the
linear response solve. `sc.quartic_heat_capacity()` returns the full
heat capacity. It and `sc.quartic_thermal_properties()` accept
`double response_tol = 1.e-11` and `int response_max_iter = 200`,
in that order. Require `0 < response_tol < 1` and a positive
iteration limit. Inspect `response_iterations`, `response_residual` and
`response_gain` on the full result. The response residual is relative.
`sc.convergence().residual()` measures the quartic iteration in energy units.
The gain measures amplification along the thermal drive alone. Check
stability separately and tighten both tolerances near a branch merger.
See the [Python example and diagnostics](python.md#self-consistent-heat-capacity)
and [derivation](free_energy.md#self-consistent-temperature-derivatives).

### Direct diagnostics

```cpp
auto modes = solver.quasiparticles({4, 2, 0}, .025);
auto sigma = solver.self_energy({4, 2, 0}, {0., .5, 1.}, .025);
```

The indices and broadening follow `point`. The first call gives `bare`
energies $\varepsilon$ and complex on-shell `shifts` $\Sigma$.
The `energies` are $\varepsilon+\operatorname{Re}\Sigma$ and the
`linewidths` are the half widths $-\operatorname{Im}\Sigma$. Within a degenerate harmonic
subspace the projected correction is diagonalized before sorting the shifts
by their real parts. The second call gives `normal` and `anomalous` site
matrices evaluated at each $\omega+i\delta$ in the local boson basis. Both include
the static corrections. Neither call computes a neutron spectrum.

### Berry curvature and thermal Hall conductivity

`thermal_hall` and `thermal_hall_spectrum` require quantum statistics.

```cpp
auto omega = solver.berry_curvature();
double c = solver.chern_number({0});
auto kappa = solver.thermal_hall();
auto by_band = solver.thermal_hall_spectrum();
auto flux_density = solver.berry_curvature({0}, swim::curvature_method::plaquette);
```

The three components are Cartesian (yz, zx, xy). In two dimensions
the Berry curvature and thermal Hall vectors lie along the layer normal.
For a layer in the xy plane only xy can contribute. For a tilted layer
take the dot product with the desired unit normal to obtain the signed
response. A matrix row is indexed by grid point (last
primitive index fastest), then positive band in ascending energy. A
nonempty list of zero-based bands gives one sum per point. Combine
touching bands, for example `solver.berry_curvature({0,1})`. The solver
checks for degeneracies on the sampled grid. Check gaps between samples
and refine the mesh before interpreting an integer.

The default `velocity` method differentiates the exchange Hamiltonian using
the bond displacement, including the basis. For a layer only the
in-plane component enters the derivative. With connection
$\mathbf A=i u^\dagger\eta\nabla u$, $\eta=\operatorname{diag}(1,\ldots,1,-1,\ldots,-1)$, the curvature is
$\Omega_{xy}=-2\operatorname{Im}\langle\partial_x u\vert\eta\vert\partial_y u\rangle$.
Both signs of the Bogoliubov spectrum enter
the velocity sum. Curvature has units of squared model length.

The independent `plaquette` method takes minus the phase of the product
of metric overlaps around a reciprocal plaquette, including basis phases
at the zone seam. A group uses the determinant of each overlap matrix.
The returned density is anchored at the lower grid corner of each face.
`solver.chern_number({0,1}, {0,2}, 3)` integrates the group's flux
divided by $2\pi$ over axes 0 then 2, at index 3 on axis 1. Interchanging
the two axes reverses the sign. The default plane is {0,1} at slice 0.

The intrinsic harmonic Hall response uses the
[Matsumoto, Shindou and Murakami formula](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.89.054420).
With $\tau=k_{\mathrm B}T$ and $k_{\mathrm B}=\hbar=1$, Swim evaluates

$$
\begin{aligned}
\kappa &=-\frac{\tau}{N V}\sum_{\mathbf k n}
c_2\!\left(\frac{\varepsilon_{\mathbf k n}}{\tau}\right)\Omega_{\mathbf k n},\\[1em]
c_2(x)&=\int_x^\infty \frac{t^2\,e^{-t}}{(1-e^{-t})^2}\,\mathrm{d}t.
\end{aligned}
$$

$V$ is the cell area for one layer in 2D or the absolute cell volume in
3D. The positive-band sum uses the weight that vanishes at zero
temperature. A constant shift of the weight integrates to zero for the
complete positive subspace in the continuum. The spectrum includes the
grid weights, so summing its rows gives the total. At a crossing the
velocity method combines equal-energy contributions in the trace.

Use plaquettes for dipolar models in **both 2D and 3D**. The
layer has a unique value at $\Gamma$ but its velocity can depend on
the direction of approach. Only in 3D must you first call
`solver.prepare_harmonic(direction)` with a nonzero Cartesian direction.
Pass `swim::curvature_method::plaquette` to `thermal_hall` or as
the second argument to `thermal_hall_spectrum`.
This quadrature weights each face with the mean of the four corner weights
and requires individually isolated bands. Check grid convergence and, in 3D,
dependence on the chosen direction near a dipolar singularity.

## Finite temperature

Set `settings.temperature` in C++, pass `temperature` to the browser
constructor or Python calculation, or add `-temperature` to the native
command. The parameter is the energy $k_{\mathrm B}T$ in the same units as the
Hamiltonian. For example, `temperature = 0.1` with exchanges in meV means
$k_{\mathrm B}T=0.1\,\mathrm{meV}$. The default is zero. Use a negative lower energy bound to
include energy-gain scattering.

At positive temperature the default quantum calculation uses Bose
occupations in the normal and anomalous contractions, the tadpole, the quartic
self-energy and the spin vertices. Pair creation and annihilation have
weight $1+n_1+n_2$ in the retarded response, with opposite signs. Scattering
between thermally occupied modes adds poles at energy differences.
The `edges` and `dos` diagnostics still describe the kinematics of the
two-particle sum continuum. Scattering can extend below its lower edge.

The returned TT, LL and TL arrays already contain thermal populations.
Apply no further Bose factor. The solver imposes detailed balance on the
spectral measure before Lorentzian broadening. This retains the connected
zero-frequency fluctuation of a degenerate transition. The disconnected
Bragg peak is excluded from the spectrum. The [static structure factor](#static-structure-factor)
returns it separately. After broadening, intensities at opposite energies
need not obey the unbroadened ratio point by point. At exactly zero
temperature the [broadening setting](#spectral-broadening) determines
when the solver selects positive transitions.

Use a stable ordered state with strictly positive harmonic energies.
Temperature changes the response about that order. Classical minimization
still minimizes the classical energy. The approximation becomes unreliable
when the thermal spin reduction is large. The native `-linear` mode
populates the harmonic peaks directly. For [quartic self-consistency](#quartic-self-consistency)
at finite temperature use Python or C++. Both
[command-line iterations](#command-line-self-consistency) require zero
temperature.

### Classical statistics

```cpp
swim::settings options;
options.statistics = "classical";
options.temperature = .016;  // k_B T in exchange units
options.spin = 1.;
options.size = {40, 40, 1};
options.self_consistent = "quartic";
options.mu = .1;
options.mf_tol = 1.e-12;
```

Classical statistics require positive temperature. They work with
linear spectra, perturbative cubic and quartic terms, and the quartic
iteration on CPU and CUDA. This example omits the cubic vertex.
`mu` shifts the initial quadratic Hamiltonian only. Use `quasiparticles`
to read the converged bands. The continuous `modes` call stays harmonic.

The response includes thermal weights and the connected zero-frequency
contribution from degenerate transitions. It excludes the disconnected
Bragg peak. See [classical spin waves](classical.md) for the contractions
and the compass-model gap. For standard command-line spectra, use
`-statistics classical -temperature 0.016`.

## Swim website

### Project units

Choose **Units** in the header, set the units and select **Apply**.
You can do this while viewing a result. Swim redraws the plots and
converts the readouts without running the solver again. The examples
below use the defaults in the middle column.

| Setting | Default | Other choices |
| --- | --- | --- |
| Length | $\text{Å}$ | $\mathrm{nm}$. Cartesian momentum, path distance and powder radius then use $\mathrm{nm}^{-1}$. Fractional positions and reciprocal lattice units stay the same. |
| Energy | $\mathrm{meV}$ | $\mathrm{\mu eV}$, $\mathrm{eV}$, $\mathrm{THz}$ or $\mathrm{GHz}$. Frequencies use $E=h\nu$, so $1\,\mathrm{THz}$ corresponds to about $4.135668\,\mathrm{meV}$. |
| Temperature | $\mathrm K$ | **Energy** lets you enter $k_{\mathrm B}T$ in the selected energy unit. |
| Field | $\mathrm T$ | $\mathrm{mT}$, $\mathrm{\mu T}$, $\mathrm G$ or $\mathrm{kG}$ for $B$. $\mathrm{Oe}$ and $\mathrm{kOe}$ specify $H$ using the vacuum equivalent $\mu_0 H$. For example, $5\,\mathrm{kOe}$ corresponds to $0.5\,\mathrm T$. |
| Angles | Degrees | Radians for cell angles. |

Changing **Length** preserves the physical lattice. For example,
K₂IrCl₆ has $a=9.663$ Å or $0.9663$ nm. Cartesian wavevectors and
manual Ewald splitting both scale inversely with length, so
$0.46\,\text{Å}^{-1}$ reads $4.6\,\mathrm{nm}^{-1}$.
To change the physical lattice, go to **Model**, open **Units → Model
scale** and edit **One model length**. This changes the reciprocal
lattice and the strength of any dipolar coupling.

The project JSON stores your choices in `displayUnits`. Older project
files without these choices open with the defaults. Plots and CSV
files use the displayed units. The solver and [exported Python script](python.md#python-scripts-from-the-website)
keep their original units. See [how the response scales](#units-in-plots-and-exports).

### Start a model

Choose **New** in the header for an empty 2D cell and a fresh
calculation plan. **Undo** returns to the previous draft. Saved runs
stay in [**Results → History**](#reopen-a-calculation).

On a phone, drag or tap the drawer handle to change its height.
Tap the active tab to close or reopen the editor. Scroll inside the
drawer for more settings. **Layers** controls what the model view shows.

Under **Model → Lattice**, choose 2D or 3D and switch to **Symmetry**
before adding sites. Swim starts with a group that fits the empty
lattice. Choose the layer or space group you want. You can also stay
in **No symmetry** mode to enter sites and bonds individually.
For a worked example, see [the K₂IrCl₆ parent](#compare-notebook-07).

Choose **Add site** or **Add exchange** below the corresponding list.
The new item opens in place. Use **Preview** to see it in the model,
then press **Add site** or **Add exchange** at the bottom of the form
to save it in one undoable step. Close the form with × to leave the
model unchanged.

### Compare exchange networks

In **Model → Lattice**, **Bonds → Strongest** keeps the full cell
visible and fades weaker exchanges. Choose **All** to show all bonds
without ranking them or **Off** to hide them. On a phone, open
**Layers** for the **Bonds** menu.

Studio ranks each exchange class by the largest singular value among
its active bond tensors. For scalar exchange this is $|J|$. Bonds cut
by open edges do not count. With exactly two nonzero classes, Studio
highlights both. With more, it highlights the second only if it reaches
at least a quarter of the strongest and exceeds the third. Ties stay
together. If three or more classes tie for first, the legend gives
their count and they share a neutral colour.

To compare two classes of equal strength, try
**Examples → Spin-wave models → ZnCr₂Se₄**.

1. Under **Model → Lattice**, $J_1$ stands out. You can choose
   **Remove spiral** to simplify the view. This edits the model,
   so use **Undo** after the comparison to restore the helix.
2. Open **Exchanges**, select $J_{3a}$ and press **+** beside $J_{3b}$.
   Both rows show the same distance, 7.4225 Å. **Bonds → Network**
   shows the two classes in different colours.
   The small diagrams in the list rotate with the model.
3. Choose **Bonds → One site** and set **Centre** to **A1**.
   Six bonds of each colour meet there. The list counts each pair
   once, giving $4 \times 6 / 2 = 12$ bonds per class per cell. See the
   [two third-neighbour orbits](symmetry.md#two-third-neighbour-orbits).

**Centre** lists sites touched by both classes. If they have no site
in common, **One site** is unavailable. Press **−** to drop the second
class from the comparison.
The bond display choices leave the calculation and saved model unchanged.

### Set the spin length

Open **Model → Sites**. Under **Spin · All sites**, enter a positive
number or a fraction such as `5/2` beside **S =**. This sets one spin
length for the whole model. **Spin direction** changes the selected
site's unit vector. **Find minimum** and **Domains** are under
**Model → Magnetic order**.

**Magnetic ion** selects a common [form factor](#magnetic-form-factor)
for all sites. Where available, the separate **Doublet** row applies
to the selected orbit and defaults to **Generic spin**. Changing the
doublet projects the g tensor, single-ion anisotropy and reference
exchanges onto the allowed components and leaves S unchanged.

### Site symmetry and local axes

Open **Yb₂Ti₂O₇** and choose **Model → Sites**. Under **Wyckoff
positions**, the selected 16d orbit shows its site symmetry and
multiplicity of 16 per conventional cell. **Primitive cell** lists
the four sites used in the calculation.

Select the first site, then the second. **Local axes** shows the
directions at the selected site. Here the local z axis changes from
[1, 1, 1] to [1, −1, −1], each normalized to unit length.

Expand **Edit directions** to change the reference axes. Swim generates
the other sites' [local axes](symmetry.md#axes-and-moments) by symmetry.
Under **g tensor**, edit the independent coefficients at the reference
site. Expand **Tensor at** to inspect the selected site's matrix.
In **No symmetry** mode, edit each site's **Site frame** directly.

### Set a magnetic field

Under **Lattice** or **Sites**, enter **Field** along the laboratory
x, y and z axes in the [selected field unit](#project-units) (T by
default). **Global** applies the vector to
every site. **Local** lets you vary the field from site to site.
Both use the same laboratory axes, even
when the site's local spin axes are rotated. Returning to **Global**
copies the selected site's field to all sites.

The saved project stores $\mu_{\mathrm B}\mathbf B$ in meV, with $\mu_{\mathrm B}=0.05788382\,\mathrm{meV/T}$.
The [Python export](python.md#magnetic-fields) makes this conversion
explicit in `0.05788382 * field_tesla`. For isotropic g the Zeeman
energy is $h=g\mu_{\mathrm B} B$. For example, **Square in a field** has $g=2$.
Its 62.19355 T field along z gives a stored field of 3.6 meV and
$h=7.2\,\mathrm{meV}$, 90% of saturation. Use the unrounded value
`3.6 / 0.05788382` to reproduce the field.

**Starting lattices** and ideal spin-only models use $g=2$. Sites
added to a blank model start with an identity moment frame. These
cubic material presets use the conventional lattice constant $a$.
The titanate components refer to the local trigonal axis.

| Fresh preset | $a$ (Å) | Moment frame |
| --- | ---: | --- |
| K₂IrCl₆ | 9.663 | Isotropic $g=1.79$ from [high-field ESR](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.104.184404) |
| Lu₂V₂O₇ | [9.94](https://arxiv.org/abs/cond-mat/0610680) | Spin-only estimate $g=2$ with [Mena et al. exchange parameters](https://doi.org/10.1103/PhysRevLett.113.047202) |
| Yb₂Ti₂O₇ | 10.026 | $g_\perp=4.17$, $g_\parallel=2.14$ |
| Er₂Ti₂O₇ | 10.0727 | $g_\perp=5.97$, $g_\parallel=2.45$ |
| [ZnCr₂Se₄](#a-helix-on-the-pyrochlore-lattice) | [10.497](https://doi.org/10.1103/PhysRevX.7.041049) | Isotropic $g=1.996$ from [high-temperature ESR](https://arxiv.org/pdf/cond-mat/0607811#page=4) |

For the [Cs₂CuCl₄ layer](#a-spiral-in-a-copper-layer), one model
unit is $b=7.607$ Å. The other conventional length is $c=12.394$ Å.
The diagonal moment frame is $(2.08,2.30,2.20)$ along $(b,c,a)$,
using [Povarov et al.](https://arxiv.org/pdf/1101.5275#page=1).

Saved projects keep their frames and fields, including older K₂IrCl₆
projects with $g=2$. Open a fresh example for the values above.

With dipoles off and h fixed, replacing an identity frame by $g=2$
keeps the spin directions, excitation energies and spin correlations
unchanged. Each moment contributes one factor of g, so the
[moment intensity](#units-in-plots-and-exports) is four times as large.

### Dipolar interactions on the website

Open **Model → Exchanges → Dipolar interactions** and choose **On**.
The default is **Off**. Studio sums over the directions that still
repeat after you set [**Open edges**](#edit-a-supercell). Count the
periodic translations to determine the boundary conditions.

| Periodic translations | Example | Dipolar limit at $\Gamma$ |
| --- | --- | --- |
| One | **Isolated chain**, including a strip cut from a layer | Unique |
| Two | **Isolated layer**, including a slab cut from a crystal | Unique |
| Three | Bulk crystal | Choose a direction in **Solver settings** |

For example, to model a slab three cells thick, open **Model → Lattice →
Supercell**, set the repeats to 1 × 1 × 3 and select **c** under
**Open edges**. Apply the supercell. Sites in all three cells interact
at their actual heights. The slab repeats
along **a** and **b** only. Leaving **c** periodic and setting its grid
length to 1 would still give a bulk calculation.

Leave at least one direction periodic. Turn dipoles off to make a fully
open cluster or apply a [spiral](#spirals-on-the-website). Check the
physical lattice scale and site moment frames before running. For
isotropic moments the dipolar coupling scales as $g^2/r^3$, so changing
g can shift the bands even at zero applied field.

The material presets start with dipoles off. Before adding them to
fitted effective exchanges, especially for Yb₂Ti₂O₇ and Er₂Ti₂O₇,
check how the fit treated dipoles. An explicit Ewald sum can count
a contribution twice if the fitted exchange already includes it.

- **Ewald cutoff** defaults to 8. This positive integer limits the
  real and reciprocal lattice sums. Increase it to check convergence,
  especially when comparing equivalent reciprocal images.
- **Splitting** $\lambda$ defaults to **Auto**. It uses the repeat
  length of a chain, the periodic area of a layer or the volume of a
  bulk cell. See [splitting and cutoff](#preparing-the-ewald-grid).
  Choose **Manual** to enter a positive value in the project's inverse
  length unit. Check that changing the splitting leaves the result
  stable at your chosen cutoff.
- **Bulk only.** Under **Calculation → Solver settings → Dipolar Γ
  limit**, choose Cartesian **x** (default), **y**, **z** or **Custom**.
  Studio normalizes a nonzero custom vector. It uses this direction for
  internal sums and every segment of a path. In a [domain average](#magnetic-domains-on-the-website)
  the direction rotates with each domain.

At physical $\mathbf Q=0$ the neutron projector always uses laboratory x.
This choice is independent of the dipolar limit in every dimension.

Check the magnetic order after changing the interactions.
[**Find minimum**](#relax-the-order-on-the-website) can select another
state. The order check and classical minimization use the static
dipolar tensor at exactly zero momentum. For a chain or layer the
[pinning check](#order-pinning-on-the-website) uses the same tensor
at Γ. For bulk fluctuations it uses the selected direction. **Results →
Run details** lists the cutoff and splitting. The Γ limit appears only
for bulk. Save the model and plan together or export a Python script
to keep these settings. **Solver cell** text omits them.

**Ewald sums** counts completed grid points before the pinning scan or
calculation. For example, a $6^3$ grid has 216 points across all workers.
When memory permits, Studio divides the grid into contiguous blocks and
keeps the last completed table on the open page. A pinning scan, an
inelastic spectrum and a static measurement can use the same table.

- Keep the boundaries, grid, cell vectors, physical length scale,
  site positions in input order, cutoff and splitting fixed. Changing display
  units leaves the geometry unchanged.
- Changing the spin directions, g tensors, exchanges, fields, temperature,
  measurement or **Dipolar Γ limit** can reuse the geometry. Swim still
  applies the current magnetic parameters and limit to the calculation.
  [Quartic solutions](#reuse-a-quartic-solution) and
  [Bragg sums](#reuse-the-bragg-sum) have their own reuse rules.

The page keeps a table of at most 128 MiB. The device memory and
worker count can lower this limit. If the table does not fit, workers
compute rows as needed on the same grid. Reloading clears the cache.
Projects and History omit the table.

For the K₂IrCl₆ type-III example, keep the supplied order and Gaussian response
to compare the same branch with and without dipoles. At cutoff 8 with
the x limit on the 12³ grid, the dressed gap at (001) changes from
0.655303 to 0.655483 meV. With dipoles on, the bare order has negative
stiffness at Γ. The preset linear reference and automatic pinning are
unsuitable for that unstable bare state.

Check the grid and pinning when the total equal-time intensity is
negative. For example, reducing Er₂Ti₂O₇ to 8³ at the preset pinning
of 0.00001 meV gives an unphysical negative nonlinear response even
with dipoles off. A negative total here signals that the perturbative
result is unreliable.

**Check an isolated chain.** Open **Examples → Starting lattices →
Chain ferromagnet**. Use a 1 Å spacing, $S=1/2$, $g=2$ and zero field.

1. In **Sites**, point A along +x, parallel to the chain.
2. In **Exchanges → Matrix**, set $J_{zz}=-1$ meV so the three diagonal
   entries of J1 are equal. Turn **Dipolar interactions** on.
3. Choose **Linear** at zero temperature with **Order pinning** set to
   zero. On a path through Γ with grid length 8, the
   [band energy](#bands-and-the-two-magnon-continuum) at Γ is
   0.774339 meV. The chain needs no Γ direction. See the
   [Python check](python.md#match-a-dipolar-website-result).

**Check the bulk limit.** Open **Examples → Starting lattices →
Simple cubic ferromagnet**. Use $S=1/2$, a 1 Å cube, zero field,
order along z and nearest-neighbour exchange
$\mathrm{diag}(-1,-1,-1.1)$ meV. Select **Linear** spin waves at zero
temperature on a $6^3$ grid with zero pinning. Read the
[band energy](#bands-and-the-two-magnon-continuum) at $\Gamma$
with the default Ewald cutoff and splitting.

| Site frame | Dipoles off | Dipoles on, x limit | Dipoles on, z limit |
| --- | ---: | ---: | ---: |
| $2I$ (starter) | 0.300000 meV | 0.703384 meV | 0.300000 meV |
| $I$ | 0.300000 meV | 0.437250 meV | 0.300000 meV |

For the second row, set all three diagonal entries of **Model → Sites →
Site frame** to 1. Changing only the frame or limit lets Studio reuse
the same Ewald grid for all four dipolar entries. See the
[matching Python calculation](python.md#match-a-dipolar-website-result).

### Set single-ion anisotropy

Select a site under **Model → Sites** and choose **Single-ion anisotropy
→ Add**. Enter the symmetric matrix K in $\mathbf S_i^{\mathsf T}K\mathbf S_i$, in meV. **Spin**
shows the solver spin axes. **Local** shows the same tensor in the
site's **Local axes**. Switching views leaves the interaction unchanged.

- In **No symmetry** mode you edit six entries on one site. For
  example, editing Kxy also sets Kyx.
- In **Symmetry** mode you edit the independent entries allowed by
  site symmetry. Shaded entries follow automatically. The edit applies
  to the entire Wyckoff orbit and every magnetic copy. See the
  [four local easy axes on 16d](symmetry.md#single-ion-anisotropy).

To reproduce the [spin-3/2 example](python.md#single-ion-anisotropy),
open **Examples → Starting lattices → Chain ferromagnet**.

1. Under **Exchanges**, remove J1 to leave independent ions.
2. In **Sites**, set S to `3/2`. Keep the spin along +z and the
   preset $g=2$. Set the z component of **Field** to `0.8 / 0.05788382` T
   (about 13.82079 T) for $h=1.6\,\mathrm{meV}$. Add the anisotropy in **Spin**
   axes and set only $K_{zz}$ to −0.18 meV.
3. Run the inelastic path at zero temperature with pinning off.
   **Linear** gives a flat band at 2.14 meV. **Nonlinear** with
   **Self-consistency → Off** shifts the peak to 1.96 meV.

For a quantum spin-½ doublet, omit this interaction. A symmetric K
contributes only a constant.

### Choose an observable

Open **Calculation → Measurement → Observable**. Keep the same model,
grid and scan to compare different quantities.

| Observable | What the result shows |
| --- | --- |
| **Inelastic spectrum** (default) | Energy-resolved scattering on a path, an energy integral on a plane, or either output for powder. All three give connected scattering. |
| **Equal-time structure factor** | Connected fluctuations summed over all energy transfers, including zero. Choose **Bragg peaks → Include** to add the product of the ordered moments. |
| **Static susceptibility** | Equilibrium response to a weak field at fixed temperature, in squared moments per meV with the default operators. This includes the variance of conserved components and excludes Bragg peaks. |
| **First moment** | Each transition contributes its signed energy times its weight. Neutron energy loss counts positively, gain negatively. Zero transfer, including Bragg scattering, contributes zero. |

Equal time, susceptibility and the first moment give a curve for
**Path** or **Powder** and a map for **Plane**. Swim evaluates these
directly, without an energy range, bin count or linewidth.

For **First moment**, choose **Form** before running.

- **Ordered** (default) keeps the order of the two operators. It gives
  $M_1(\mathbf Q)=\int E\,S(\mathbf Q,E)\,\mathrm dE$ over both signs of energy before broadening.
- **Symmetrized** gives $F(\mathbf Q)$, the average of $M_1(\mathbf Q)$ and the transpose
  of $M_1(-\mathbf Q)$. For quantum spins this equals half the expectation of the
  [double commutator](first_moment.md).
  To see the difference, compare **Im xy** in the
  [square ferromagnet](python.md#match-a-static-website-result).

[**Static susceptibility**](#static-susceptibility) and
[**First moment**](#first-energy-moment) support both
[one-loop choices](#quartic-iteration-on-the-website). Use a positive
reference spectrum. Only the older **Gaussian response only** setting
pauses when you select either observable. In that case the calculation
uses the bare modes until you select a one-loop option. Returning to
the spectrum or equal-time measurement restores a paused Gaussian
setting if **Nonlinear** is still selected.

To integrate the connected spectrum only within an
[energy window around zero](python.md#elastic-scattering-and-static-observables),
choose **Inelastic spectrum** and use a plane or
[integrated powder scan](#integrate-a-plane-or-powder-scan).

Under **Operators**, keep **Moments** for laboratory measurements.
**Spins** uses the input spin axes before applying the site moment
frames. If the axes differ between sites, a sum of spin components
has no common laboratory direction.

The default **Component**, **Transverse to Q**, sums the two components
perpendicular to the physical scattering vector. At $\mathbf Q=0$ the website
uses laboratory +x, so this gives yy + zz. For the susceptibility along
an applied z field, choose **zz**. **Trace** sums all three diagonals.
The off-diagonal choices give the real or imaginary part of one entry.
For example, **Im xy** retains the sign of the ordered xy correlation.

For a nonlinear run, use **Results → Contribution** to inspect **TT**,
**LL** or **TL** relative to the ordered spins. Each uses the component
chosen before the run. For equal time, **Bragg peaks → Exclude** is the
default. **Total** then gives the connected sum TT + LL + TL.
Choose **Include** before running to add the ordered moment product
to **Total** and see **Connected** and **Bragg** separately. Some
nonlinear runs then start with a [Bragg sum](#bragg-sum-progress).

Paths use exact grid points between the
[effective waypoints](#pitch-and-waypoint-sampling).
For a plane, **Match grid** puts every
sample on the grid when possible. **Grid cells** uses the nearest
grid point for the tensor, basis phases, projection and optional form
factor. This gives one intensity per cell in a fully periodic model.
Nonperiodic momentum components remain continuous. Each domain uses
its own grid, so an average can show boundaries from multiple grids.

On an exact tie, Swim compares the primitive grid
indices from left to right before periodic wrapping. It chooses the
larger value at the first difference, consistently selecting one point
across the shared face without interpolation.

Planes with **Linear interpolation** and all powder scans
[combine physical tensors at neighbouring grid points](#sampling-between-grid-points).
Powder averages over directions at each radius. With Bragg peaks included,
the sampling can spread a peak across several pixels. Use an exact grid
point to check its weight.

Choose **Results → Export → Curve data** or **Plane data** for numerical
values. The CSV includes **TT**, **LL** and **TL**, plus separate
connected and Bragg columns when Bragg peaks are included. For the first
moment, the total column names the operators, component and form.
For example, `first_moment_moment_perpendicular_ordered_meV` uses
**Moments**, **Transverse to Q** and **Ordered**.
See [matching a static result in Python](python.md#match-a-static-website-result).

### Sampling between grid points

Each plane pixel or powder direction specifies a detector momentum
$\mathbf Q$. For **Linear interpolation** on a plane and for powder
scans, Studio uses the following rule for both inelastic and static
observables, including **Spectrum** and **Integrated** powder output.

1. Locate the surrounding grid points in each domain. Keep the full
   momentum $\mathbf Q_c$ of each corner, even across a zone boundary.
   For a chain or layer, keep the requested components perpendicular to
   the periodic directions. Only the lookup indices wrap around.
2. At each corner, multiply the tensor for each site pair $a,b$ by its
   [basis phase](normalization.md#fourier-convention)
   $e^{-i\mathbf Q_c\cdot(\mathbf r_a-\mathbf r_b)}$ and sum over sites.
   This gives the physical tensor at that corner.
3. Interpolate those tensors linearly along each periodic reciprocal
   axis. Use the requested $\mathbf Q$ for the neutron projection and
   the optional [magnetic form factor](#magnetic-form-factor).

For example, on a chain with $L=4$, $h=7/8$ lies halfway between
$h=3/4$ and $h=1$. Give the two tensors equal weight. The second
uses solver index 0, but its basis phase uses $h=1$. For sites half a
period apart this gives a phase of $-1$, whereas $h=0$ gives $+1$.
See the [two-site Python check](python.md#check-an-interpolated-sample).

Moving a site to an equivalent cell and adjusting its bond offsets
leaves each corner tensor unchanged. The basis phase cancels the change
in phase of the corresponding site blocks. A uniform shift of the origin
also leaves all pair separations unchanged.

The finite grid alone does not determine a unique value between nodes.
Check convergence by increasing the solver grid lengths. For powder,
also increase the number of directions. Adding plane pixels alone
samples the same interpolation more finely.

Paths use exact points. **Grid cells** selects one nearest point per
domain. The native Python [`sw.powder` shell average](python.md#momentum-windows-and-powder)
uses grid points within a shell.

### Bragg sum progress

For **Equal-time structure factor** with **Bragg peaks → Include**,
the progress bar can start with **Bragg sum · x / y**. This happens
when a nonlinear calculation with cubic interactions needs the origin
of the magnetic grid. A nonzero magnetic reciprocal vector also maps
to this point. The two [one-loop choices](#quartic-iteration-on-the-website)
can require this sum too. Linear and Gaussian-only runs skip this
stage, as do runs with a cached correction.

For a [spiral](#spirals-on-the-website), several laboratory momenta
can reach the rotating origin. The solver handles the Bragg term at
those points within each worker. The separate progress stage and
page cache described here apply to ordinary periodic orders.

The Bragg intensity contains a product of ordered moments. A correction
of order $1/S$ in one factor multiplies the leading spin S in the other,
giving a contribution of order one. Swim includes corrections to both
the [length and direction of the moment](equal_time.md#bragg-tensor-and-the-spin-direction).

Swim computes this correction once for the origin. On a 4³ grid,
**Bragg sum · 32 / 64** means that 32 of the 64 internal momenta
have been processed. Each requires a sum over all 64 points. For N
grid points the work scales as $O(N^2)$, even for a single requested Q.

**Calculation → Solver settings → Workers** limits how many workers
share the sum. With one worker or several, Swim adds the results in
the original momentum order. The same progress bar then tracks the
solver points. You can use **Stop** during the sum.

For connected fluctuations alone, leave **Bragg peaks → Exclude**
selected. This skips the sum and keeps the
[connected weight at zero energy](python.md#elastic-scattering-and-static-observables).

### Reuse the Bragg sum

For a quick check, open **Yb₂Ti₂O₇**, keep its nonlinear path and set
the grid length L to 4. Choose **Equal-time structure factor** and
**Bragg peaks → Include**. Run once, then turn off the
[Yb³⁺ form factor](#magnetic-form-factor) and run again. Look for
**Bragg sum reused** under **Results → Run details**. Swim recalculates
the connected response and removes the form factor from both contributions.

Each page keeps only the most recent completed Bragg sum in memory.
Reloading the page clears it.

- You can switch between paths, planes and powder scans or change the
  projection, domain average, worker count or symmetry reuse setting.
- The model, including moment frames, fields and spin directions, must
  match. So must S, temperature, pinning, the grid length along
  each axis and the choice of reference and corrections, including
  any quartic iteration settings. With [dipoles](#dipolar-interactions-on-the-website),
  the Ewald settings must match, including the Γ limit in bulk.

### Magnetic form factor

The material examples below start with **Magnetic form factor** on.
Their preview plots use the same setting.

| Example | Magnetic ion |
| --- | --- |
| Kagome antiferromagnet (iron jarosite layer) | Fe³⁺ |
| [Cs₂CuCl₄](#a-spiral-in-a-copper-layer) | Cu²⁺ |
| K₂IrCl₆ | Ir⁴⁺ |
| Lu₂V₂O₇ | V⁴⁺ |
| Yb₂Ti₂O₇ | Yb³⁺ |
| Er₂Ti₂O₇ | Er³⁺ |
| [ZnCr₂Se₄](#a-helix-on-the-pyrochlore-lattice) | Cr³⁺ |

Blank projects, starting lattices and the other examples start with the
factor off. Opening a saved project keeps its original setting.

1. In **Model → Sites → Magnetic ion**, choose one ion for all sites.
   This sets the radial form factor. The spin length, doublet and g
   tensor stay unchanged.
2. Under **Calculation → Measurement**, check **Magnetic form factor**
   to apply it or clear the box for unweighted results. Click the ion name or
   **Choose ion** beside the checkbox to go directly to **Sites**.

This option applies to **Inelastic spectrum** and **Equal-time
structure factor** on paths, planes and powder scans. **Static
susceptibility** and **First moment** hide the control and keep
your choice for when you switch back.

In any project you can choose from the
[80 Python entries](python.md#form-factors-and-kinematics) and the
four-Gaussian Ir⁴⁺ fit from [notebook 07](../notebooks/07_k2ircl6.ipynb).

Swim uses the full $\lvert\mathbf Q\rvert$ in $\text{Å}^{-1}$, including the reciprocal
lattice translation. Each sample gets one factor of
$\lvert F(Q)\rvert^2$ for every projection and channel, including any Bragg weight.
With **Grid cells**, Swim evaluates this factor at each domain’s nearest
grid point before averaging. For [interpolated planes and powder](#sampling-between-grid-points),
it uses the requested pixel momentum or powder radius. Band energies
and ordered moments stay the same.

Try the [K₂IrCl₆ equal-time calculation](#compare-notebook-07) in the
Z domain. The path starts at (001). The distance along the path is
zero there, but $\lvert\mathbf Q\rvert$ is 0.650231 $\text{Å}^{-1}$. The connected intensity is
**5.019189 $\mu_{\mathrm B}^2$** per magnetic cell with the preset Ir⁴⁺ factor and
**5.536431 $\mu_{\mathrm B}^2$** with the box cleared.
The [Python example](symmetry.md#iridium-form-factor) compares
(001) and (003) in two different zones.

For this run, **Results** and **History** show **Ir⁴⁺ form factor**
and the CSV filename includes `ir4+`. The saved project stores the ion
in `model.ion` and the checkbox in `plan.form_factor`. If the checkbox
value is `false` or absent, the factor is off. Opening an older project
moves `plan.ion` to `model.ion`. Earlier results remain readable in
[History](#reopen-a-calculation).

### Integrate a plane or powder scan

Under **Calculation → Measurement**, choose **Inelastic spectrum**.
A **Plane** always gives a map integrated over the selected energy
window. For **Powder**, choose **Output** based on what you want to keep.

| Output | Result | How to change the window |
| --- | --- | --- |
| **Spectrum** (default) | Energy versus momentum magnitude | Select **Window integral** below the map and crop the energy range. The full spectrum stays available. |
| **Integrated** | One intensity per momentum magnitude | Set **Integration window** before running. Run again to change it. |

For example, set **Min (incl.)** to 0.1 meV, **Max (excl.)** to 0.4 meV and **Points**
to 30. Swim sums the densities sampled at 0.10, 0.11, …, 0.39 meV
and multiplies by 0.01 meV. The interval includes the lower edge and
excludes the upper edge.
The integral uses the sampled spectrum and the chosen broadening $\delta$.
Increase **Points** at fixed limits to check convergence.

A cropped spectrum keeps its original samples. A bin that straddles a
window edge contributes only its overlap width times its density.
Running a new window sets a new energy grid. To compare the two outputs
directly, use identical limits, point count and broadening, then take
the full window in **Spectrum**.

In nonlinear calculations, including quartic iteration, Swim calls
[`solver.bands`](#frequency-samples-and-energy-bands) once per distinct
grid node. Linear calculations sum the sampled pole contributions.
For neutron intensity, both apply the projection at each requested
momentum before averaging over powder directions. Static observables
have no energy window.

For integrated powder, **Results → Export → Curve data** writes
`Q_A^-1,lo_meV,hi_meV,total,TT,LL,TL`. At positive temperature,
`kBT_meV` follows `hi_meV`. **Spectrum data** keeps the energy-resolved
values even when the lower plot shows a window integral. The
[Python export](python.md#python-scripts-from-the-website) also follows
the output chosen before the run.

### Ordering vectors and waypoints

Choose coordinates under **Lattice → Supercell → Ordering vector**
when setting a magnetic period, or under **Waypoints** when entering a
path. **Primitive** becomes **Supercell** after enlarging a symmetry
model. **Conventional** stays tied to the parent space or layer group
and is available in **Symmetry** mode.

| Website coordinates | What to enter | Python path `frame` |
| --- | --- | --- |
| **Primitive** or **Supercell** | h, k, l in the reciprocal basis of the current cell | `"primitive"` |
| **Conventional** | H, K, L in the parent group's conventional basis | `"hkl"` for a model built from that crystal |
| **Cartesian** | Laboratory Q in $\text{Å}^{-1}$ or $\mathrm{nm}^{-1}$ | `"inverse_angstrom"` after converting to $\text{Å}^{-1}$ |

For example, open [K₂IrCl₆](#compare-notebook-07) and find the (010)
waypoint. Switch from **Conventional** to **Supercell**. The numbers
change from `[0 1 0]` to `[0 -1 -1/2]`. In **Cartesian** the same point
is `[0 0.650231… 0]` $\text{Å}^{-1}$ for the cubic lattice constant of 9.663 Å.
Choose **Units → Length → nm** to read `[0 6.50231… 0]` $\mathrm{nm}^{-1}$.

Swim stores wavevectors in the current cell's reciprocal basis.
Switching coordinates preserves the physical momenta, grid and exact
path samples. In **Results**, use **Path coordinates** to change the
waypoint labels, linked cut readout and momentum columns of the CSV
without rerunning the calculation. Path distances use the reciprocal
[length unit](#project-units) in every coordinate view. The
[Python export](python.md#python-scripts-from-the-website) specifies
its own frame. [Planes](#momentum-planes-on-the-website) have separate
controls.

### Pitch and waypoint sampling

In **Calculation**, look below the grid lengths. Choose **Exact**
(default) or **Nearest** independently for **Spiral pitch** $q$ and
**Path waypoints** $Q$. The pitch sets how the spins rotate between
cells. The waypoints set where you measure. The [Cs₂CuCl₄ preset](#a-spiral-in-a-copper-layer)
starts with both choices on **Nearest**.

| Quantity | Exact | Nearest |
| --- | --- | --- |
| [Spiral pitch](#spirals-on-the-website) $q$ | Keep the requested pitch. The grid must support the shifts needed by the measurement. | Use a pitch that closes on this grid. |
| [Path waypoints](#edit-a-momentum-path) $Q$ | Require the requested points to be on the grid. | Round each waypoint before sampling the segments. |

You can use **Nearest** for a path even without a spiral. It leaves
plane and powder sampling unchanged. For a [domain average](#magnetic-domains-on-the-website),
each effective waypoint must represent the same physical momentum on
every active grid.

**Nearest** works along each periodic primitive reciprocal axis. Swim
keeps the reciprocal lattice translation and rounds the fractional
part to a grid step. Half steps go to the even index. On a ten-cell
chain, $Q=1.25$ becomes $1.2$. The basis phases, neutron projection
and form factor use the full $1.2$. In an oblique cell, the nearest
point in Cartesian distance can differ.

The editor keeps the requested values. Changing the grid always
starts from those values. Expand **waypoints adjusted** to compare
requested and used coordinates in **Calculation** or **Results →
Run details**. If adjacent waypoints round to the same point, increase
the grid length or edit the path. Plots, CSV and the
[Python script](python.md#python-scripts-from-the-website) use the
effective path. To keep the requested endpoints, leave waypoints
on **Exact** and choose a compatible grid.

### Edit a momentum path

Under **Waypoints**, drag a row by its handle or focus the handle and
press ↑ or ↓. Use the trash can at the end of a row to remove a
waypoint or break.

**Add break** appends a divider. Add new points below it or move it
between existing points to skip the line connecting them. Each segment
needs at least two waypoints. Delete the divider to reconnect the path.

For example, open [K₂IrCl₆](#compare-notebook-07) and move a break
between the first (000) and (010). Keep the remaining waypoints, the
Z domain and the 12³ grid. The first segment runs from (001) to (000)
and contains 13 samples. The second starts at (010) and contains 25.

Swim skips the jump from (000) to (010) when adding up the distance.
Both endpoints appear at 0.650231 $\text{Å}^{-1}$ with their own intensities.
The saved plan records `"path_breaks": [2]` because (010) is waypoint
index 2, counting from zero. For paths with breaks, the CSV adds a
`segment` column after `distance_A^-1`. Segment numbers start at 1 in
both the CSV and the [Python export](python.md#python-scripts-from-the-website).
Here (000) ends segment 1 and (010) starts segment 2.

### Momentum planes on the website

A new plane starts in Cartesian XY through $\mathbf Q=0$. Both axes run from
$-2\pi/\ell$ to $+2\pi/\ell$ in $\text{Å}^{-1}$, where $\ell$ is the length of one model unit in Å.
Saved inputs, examples with their own planes and cuts through a slab
keep their chosen geometry.

The **Plane coordinates** panel offers the same choices as
[waypoints](#ordering-vectors-and-waypoints). **Primitive** or
**Supercell** uses the current cell. **Conventional** uses the parent
space or layer group's HKL. **Cartesian** uses laboratory Q in $\text{Å}^{-1}$ or $\mathrm{nm}^{-1}$.
Changing the basis converts the origin O and both directions u and v.
The sampled momenta **$\mathbf Q=\mathbf O+H\mathbf u+K\mathbf v$** stay the same. H and K
measure steps along u and v, which can point in any two independent
directions.

**Ranges → Linked** uses the H limits for both directions. This is
the default for new planes and for older projects. Choose **Separate**
to start K at the same limits and then edit either range. Switching
back to **Linked** uses H for both again.

**Pixels per axis** sets one sample count for both directions, including
the endpoints. The spacings can differ. When available, **Match grid**
uses both spans to find the largest common count that puts every
sample on the solver grid.

To set new directions, choose a shortcut. In **Conventional**, **HK**,
**HL** and **KL** set u and v to unit steps along the named parent
axes and keep the origin. Try the cubic (H, K, 1) plane in
[K₂IrCl₆](#compare-notebook-07).

1. Choose **Equal-time structure factor** and **Plane**. Keep the
   single Z domain, **Moments**, **Transverse to Q** and Bragg peaks excluded.
2. Select **Conventional** and click **HK**. Set O to `[0 0 1]`.
3. Keep **Linked**, set the range from −1 to 1 and **Pixels per axis**
   to 13. All 169 points fall on the preset 12³ grid. Run the calculation.
   The centre (001) gives **5.019189 $\mu_{\mathrm B}^2$** per magnetic cell with the
   [Ir⁴⁺ form factor](symmetry.md#iridium-form-factor).

The [solver counts](#symmetry-reuse-on-the-website) can be much smaller
than the 169 pixels in this plane.

For a cut along the face diagonal, keep O and set u to `[1 1 0]` and
v to `[0 0 1]`. Choose **Separate**, keep H from −1 to 1 and set K
from −0.5 to 0.5. The plane is now **(H, H, 1+K)**. All 13 × 13
samples still fall on the grid. At $H=1$ and $K=-0.5$, the momentum
is (1, 1, 0.5).

In the HKL basis used at setup, each axis label gives Q with the other
scan variable set to zero. Here the horizontal label is `[H, H, 1]` and
the vertical label is `[0, 0, 1+K]` in reciprocal lattice units. The
plot accounts for the reciprocal lengths of u and v. In this cubic
example the horizontal span is $2\sqrt{2}$ times the vertical span.

**Results** opens in **Conventional** if you chose it at setup and
in **Cartesian** otherwise. Switch views above the map without
recalculating. A different HKL basis displays the two components with
the largest projected area and labels the corresponding directions.
**Cartesian** preserves distances and angles, including for oblique cuts.
On phones, pull up the drawer for **Site averages** and the plane coordinates.

Hover over a pixel to read its full Q in the selected basis. With
**Grid cells**, an off-grid pixel also shows the nearest solver point
as **Grid** in that basis. The solver grid always follows the current
cell's reciprocal vectors.

**Export → Plane data** writes the displayed coordinates in the first
three CSV columns. In the default units, `lo_meV` and `hi_meV` give the
integration limits for an inelastic plane.

| View | CSV columns |
| --- | --- |
| **Primitive** or **Supercell** | `h,k,l` |
| **Conventional** | `H_conventional,K_conventional,L_conventional` |
| **Cartesian** | `Qx_A^-1,Qy_A^-1,Qz_A^-1` |

The [Python script](python.md#python-scripts-from-the-website) keeps
the original sampling order and evaluates the plane in Cartesian coordinates.

### Colour scales and exports

Try **Examples → Spin-wave models → Triangular Heisenberg** with its
120° order. Choose **Equal-time structure factor** and **Plane**, then
run the Cartesian XY plane. In **Results → Colour scale**, the default
**Cubehelix (rev.)** shows zero intensity in white and the top of the
scale in black. Select **Cubehelix** to reverse the direction. **Batlow**
and **Batlow (rev.)** give two more choices. All four work offline.

Signed maps such as **TL** and **Re xy** start with **Blue–red**.
Swim remembers their colour scale separately. Edit the limits beside
the colour bar or choose **Auto** to reset them.

- **Plane** uses the 90th percentile of all sampled pixels, including
  zeros. For a shared scale in **Compare**, Swim pools the pixels
  from both planes. For signed maps it uses absolute values and sets
  symmetric limits about zero.
- **Path** and **Powder** spectra use the 60th percentile of positive
  column peaks within the visible energy range.

For planes, Swim interpolates between ranked pixels as in
`np.percentile(values, 90)`. If the result is nonpositive, Swim uses
the largest positive value, or 1 if there is none. It rounds the upper
limit to three significant figures. **Log** keeps the same upper limit
and spans four decades for positive intensity. Signed maps use a
symmetric logarithmic scale.

On a path or powder spectrum, **Linear** and **Log** also change the
linked cut, including the powder window integral and both panels in
**Compare**. The cut keeps its own limits for each contribution and
scale. Positive log cuts put zero at the lower edge. The mixed channel
and cuts with significant negative values use a symmetric logarithmic
scale so both signs remain visible. PDF and PNG follow the displayed
scale. Cursor values and CSV keep the original intensities.

[PDF and PNG plots](#export-a-plot)
keep the current colours. The [Python script](python.md#python-scripts-from-the-website)
uses Matplotlib's `cubehelix_r` for intensity maps and `RdBu_r` for
off-diagonal static components. Changing the palette leaves the values
in the CSV and Python arrays unchanged.

### Bands and the two-magnon continuum

On an inelastic momentum path, **solid lines** mark harmonic energies
and **dashed lines** mark dressed energies. A band can have zero neutron
intensity. To show the harmonic bands, choose **Bands** in a linear run
or **LSWT** in an ordinary nonlinear run. With
[quartic iteration](#quartic-iteration-on-the-website), Swim uses
thinner lines when you show both sets of bands together.

**Continuum** shades the region between the lowest and highest energies
for creating two magnons at each Q. Swim takes the extrema of
$\varepsilon_i(\mathbf q)+\varepsilon_j(\mathbf Q-\mathbf q)$ over all band pairs and internal grid momenta.
This outer envelope can contain gaps and regions of zero intensity.
At finite temperature, scattering can also occur outside it. When
available, **Onsets** adds short dashes at the lower thresholds for
individual band pairs.

On the map and the linked energy cut, a thin solid outline marks the
edges of the continuum. A faint translucent fill spans the interval.
Swim uses light lines and shading on mostly dark maps, and dark lines
with pale grey shading on light maps and white cuts.
[PDF and PNG exports](#export-a-plot) use the same conventions.
These overlays leave the calculated intensity unchanged.

### Export a plot

On the [K₂IrCl₆ path](#compare-notebook-07), set **Path coordinates**
to **Conventional** and select (001). Open **Results → Export →
Export plot…** and choose **Spectrum + energy cut**. A small red
triangle above the spectrum points down at the selected momentum.
Turn on both [band overlays](#bands-and-the-two-magnon-continuum) to
compare the dashed dressed bands with the solid harmonic bands.
The figure uses the selected contribution, colour scale and energy
range. **Spectrum data** keeps all sampled energies even if you crop
the plot.

- **PDF** (default) uses STIX lettering and keeps axes, curves and bands as
  vectors. The intensity map is an RGB raster image. If a custom label
  contains characters outside the embedded font, Swim saves that label
  as an image.
- **PNG** renders the entire figure at **600 dpi** (default) or **300 dpi**.
  A single-column figure at 600 dpi is 2025 pixels wide.

PDF and PNG preserve the original cells of the displayed spectrum or
plane. Each cell uses the RGB colour of its sample, with no interpolation
between samples. At a [path break](#edit-a-momentum-path), the two
endpoints keep their own colours even though they share a distance.
The triangle points to the shared distance from the selected side of
the break. Increasing the export resolution leaves the sampling grid
unchanged.

Choose **APS single column** (3.375 in), **APS two columns** (7 in) or
**Custom** to enter a width in inches. You can edit the height for any
width. The preview updates as you change the size, colour bar or
available overlays. If the preview warns that some waypoint labels
were omitted, increase the width. **Save PDF** or **Save PNG** downloads
the figure and remembers your choices in this browser. **Reset** restores
the defaults, including PDF and single-column width.

For an inelastic path or powder spectrum, choose the spectrum, the
current cut or both. The triangle appears only above a spectrum paired
with its energy cut. For powder it marks the selected radius $\lvert\mathbf Q\rvert$.
Cut captions use **r.l.u.** for reciprocal lattice coordinates and
**$\text{Å}^{-1}$** or **$\mathrm{nm}^{-1}$** for Cartesian coordinates and powder radii.

To export a powder integral as the cut, select **Window integral**
below the map and set the energy range before opening the dialog.
**Spectrum + integral** has no triangle because the curve covers all
radii. A powder run with
[**Output → Integrated**](#integrate-a-plane-or-powder-scan) already
gives a single curve. Static curves and momentum planes each export
as one plot.

In [**Compare**](#compare-saved-calculations), **Both** (default)
places **(a)** and **(b)** next to the plot frames. Swim puts A above B
for a single column and A to the left of B for two columns.
For **Custom** widths, the panels sit side by side at 6.75 in
or wider and stack below that width, regardless of screen size.
The **Colour bar** option follows the [comparison layout](#compare-saved-calculations).
Choose **A** or **B** to export one run alone. For the data or a
[Python script](python.md#python-scripts-from-the-website), choose
the corresponding entry directly from **Export**.

### Spirals on the website

Open **Model → Lattice → Spiral** to describe a single propagation
vector with one reference cell. Set the spin directions at the origin
under **Sites**. Translation rotates all of them about the same axis.
Include any relative phases between sites in the reference directions.
Use a [supercell](#magnetic-supercells-on-the-website) if different
copies need independent directions.

Enter the pitch in the [selected coordinates](#ordering-vectors-and-waypoints).
Each primitive component counts turns per translation. **Spin plane**
sets the right-handed rotation axis in solver spin coordinates. **XY**
uses +z, **YZ** uses +x and **ZX** uses +y. For **Custom**, enter a
nonzero **Signed normal**. Reversing either the normal or the pitch
reverses the winding. A component along the normal stays fixed, so
a tilted spin traces a cone.

**Try a quarter turn on a chain**

1. Open **Examples → Starting lattices → Chain ferromagnet**.
   In **Sites**, point A along +x. Keep $S=1/2$ and the field at zero.
2. In **Exchanges**, select **Matrix** in **Global** Cartesian axes.
   For the starter bond from A to A at shift `[-1, 0, 0]`, set
   $J_{xy}=1$, $J_{yx}=-1$ and $J_{zz}=-0.8$ meV. Set the other
   entries to zero. The [Python chain](../spinwaves/README.md#calculate-a-spiral-in-one-cell)
   uses the reverse bond, so its matrix is the transpose.
3. Open **Lattice → Spiral**. Choose **XY** and enter `1/4` for the
   first **Primitive** component. Under **Translated cells**, select
   0, 1, 2 and 3 in turn. The spin should point along +x, +y, −x and −y.
   Choose **Apply spiral**. Select a copy to inspect its phase and
   direction. **Edit reference** opens the spin at the origin.
4. In **Calculation**, set **Grid length** to 12 and **Solver settings →
   Order pinning** to 0.2 meV to gap the soft mode. Leave both
   [grid choices](#pitch-and-waypoint-sampling) at **Exact** and run the
   inelastic path. Try the other settings below.
   **Results → Run details** reports the pitch in the selected pitch
   coordinates, showing requested and effective values when they differ.

| Grid length | Pitch policy | What happens |
| --- | --- | --- |
| 12 | **Exact** | Three complete turns. The spectrum uses shifts of 0 and ±3 grid steps. |
| 10 | **Exact** | The quarter turn requires shifts of ±2.5 grid steps. The full spectrum cannot be sampled on this grid. |
| 10 | **Nearest** | Two complete turns. The effective pitch is 0.2, or 72° per cell. |

**Exact** (default) keeps the requested pitch, even if the spins twist
across the boundary. **Nearest** rounds each primitive component for
the entire calculation. In the ten-cell example, 2.5 steps round to
the even integer 2. Changing the grid starts from the original request.
For a size study at $1/4$, keep **Exact** and use multiples of four.
Choose **Use compatible grid** when offered to keep the requested pitch.

For a path from $0$ to $1/4$ on ten cells, setting the pitch alone
to **Nearest** leaves the endpoint off the grid. Set the waypoints
to **Nearest** as well to measure from $0$ to $1/5$. Returning to
twelve cells restores both the pitch and endpoint to $1/4$.

The model preview and [classical minimization](#relax-the-order-on-the-website)
use the requested pitch. **Minimize F** uses the effective pitch from
**Calculation**. Both searches vary only the reference spins. If
rounding changes the pitch, check that the order is still stationary.
To minimize the classical energy at the rounded value, enter that
pitch explicitly in the model first.

A laboratory spectrum can need $\mathbf Q$ and $\mathbf Q\pm\mathbf k$
for pitch $\mathbf k$. This explains the three harmonic bands for
one site in the chain. At a half turn the two shifted momenta coincide
modulo a reciprocal vector. Swim combines their amplitudes before
calculating intensities. At an exact point, the basis phases, neutron
projector and form factor use the physical $\mathbf Q$. For
[interpolation](#sampling-between-grid-points), combine the spiral
contributions at each grid corner first. Weights are per reference cell.
To compare the chain with a four-site supercell on the same twelve
spins, use three grid points for the supercell and divide its intensity
by four for the [same normalization](normalization.md#rotating-frames).
The chain starter uses $g=2$ and the Python example uses $g=1$.
With matching settings the starter's moment intensity is four times as large.

**Compatibility checks**

Set the pitch to zero along open directions. For each primitive translation,
the same rotation must act on every site in solver spin coordinates.
That rotation must preserve every exchange and single-ion tensor.
A half turn can preserve anisotropies that a quarter turn would change. Each effective field $g_a^{\mathsf T}B_a$ must
vanish or point along the rotation axis. Check the site g tensor if a
laboratory field along the normal fails this test.

Turn off **Dipolar interactions** before applying a spiral. Calculations
use a single domain and direct solves. If the plan retains a domain
average, choose **Use single domain**. To change the pitch or plane, use
**Edit** and **Update spiral**. To change the supercell, remove the spiral
first. See the [Python conditions and limits](python.md#conditions-and-limits)
and [how to export the calculation](python.md#python-scripts-from-the-website).

### A spiral in a copper layer

Open **Examples → Spin-wave models → Cs₂CuCl₄** and run the
**Single-layer spiral** path. The preset uses **Nonlinear** spin waves
without quartic iteration. Select **Q** and turn on [**LSWT**](#bands-and-the-two-magnon-continuum)
to compare the harmonic energies with the nonlinear spectrum.
There is one $S=1/2$ Cu²⁺ ion per primitive cell. The three branches
come from the rotating-frame momenta $\mathbf Q$ and
$\mathbf Q\pm\mathbf q$ sampled by a laboratory measurement.

The model describes one $bc$ layer. The solver axes $(x,y,z)$
correspond to crystal $(b,c,a)$, so **XY** is the spiral plane.
The plot labels use crystal indices $(0,k,l)$. Enter $(k,l)$
in the layer's **Conventional** coordinates.

| Path label | Layer coordinates used | Python column |
| --- | --- | ---: |
| $\Gamma$ | $(0,0)$ | 0 |
| **Q** | $(26/47,0)$ | 52 |
| (010) | $(1,0)$ | 94 |
| (011) | $(1,1)$ | 188 |
| $\Gamma$ | $(0,0)$ | 376 |

**Check the pitch.** The [chain and zigzag exchanges](symmetry.md#zigzag-exchange-in-a-copper-layer)
give a classical minimum at $q_b\simeq0.553280526$. Each primitive
step advances by $b/2$ along the chain. On the $188^2$ grid,
[**Spiral pitch** and **Path waypoints**](#pitch-and-waypoint-sampling)
both start on **Nearest**. Each rounds $q_b/2$ to $52/188=13/47$.
The resulting $q_b=26/47$ puts the ordering vector and the marked
point on the same grid node. Switching either control to **Exact**
leaves its original request off this grid.

At zero field and zero temperature the calculation includes the
two-magnon continuum and the [Cu²⁺ form factor](#magnetic-form-factor).
The energy range is $[0,0.55)$ meV with 300 bins and a Lorentzian half
width of 0.008 meV. The [pinning field](#order-pinning-on-the-website)
of $5\times10^{-6}$ meV sets the lowest **harmonic** energy at **Q**
near 0.00163 meV. Switch to **Plane** for the 0.14–0.18 meV window
on a $189\times189$ grid over $-1\le k,l\le1$.

**Why are some intensities negative?** The finite-order spin-wave
corrections can outweigh the leading intensity in some bins. This
is a limitation of the approximation. Use the linked cut, CSV or
[Python array](python.md#python-scripts-from-the-website) to inspect
the signed values. Clipping them to zero changes integrated intensities.
For a linear comparison, select **Linear** and keep the same pinning.

The calculation keeps the classical pitch rounded to the grid. It
omits the quantum shift of the pitch and interlayer coupling.
[Veillette, James and Essler](https://arxiv.org/pdf/cond-mat/0506667#page=3)
report a measured pitch near 0.530.

### A helix on the pyrochlore lattice

Open **Examples → Spin-wave models → ZnCr₂Se₄**. The **Incommensurate
helix** example selects one domain with $S=3/2$ spins in the xy plane
and propagation along [001]. Run the default **Nonlinear** calculation
at zero field and zero temperature, without quartic iteration.
Follow the continuous path in the cubic $(H,0,L)$ plane. With $q=8/17$
the path has three legs.

| From | To | Direction |
| --- | --- | --- |
| $(-q,0,q)$ | **G** $(0,0,q)$ | Approach the Goldstone mode along $H$. |
| **G** $(0,0,q)$ | **P** $(q,0,0)$ | Follow the diagonal to the pseudo-Goldstone mode. |
| **P** $(q,0,0)$ | $(q,0,-q)$ | Leave P along $-L$. |

The outer legs are transverse to the respective wavevectors.
On the $34^3$ grid each leg has eight intervals. Counting each
junction once gives 25 points.

**Compare the peaks.** Select G and then P on the path. With the preset
Lorentzian half width $\delta=0.042$ meV the intensity peaks at
$0.030$ meV at G and $0.580$ meV at P.
The preset sets [**Order pinning**](#order-pinning-on-the-website)
to `0.00018429229367437078` meV, the value suggested for this $34^3$
grid. If you change the grid, use **Set sensible pinning field** to
check the new scale. Test the peaks' sensitivity to pinning, broadening
and grid size. [Tymoshenko et al.](https://doi.org/10.1103/PhysRevX.7.041049)
measured a gap of $0.166(7)$ meV. The peak at P does not reproduce that gap.

**Compare with unpinned linear theory.** Under **Calculation →
Measurement → Spin waves**, choose **Linear**. Under **Solver settings**,
set **Order pinning** to `0`. Run again and turn on **Bands**.
Both G and P reach zero energy. Broadening can move the intensity
maximum above zero even for a gapless mode. The **LSWT** overlay on
the nonlinear run uses its finite pinning.

**Check the pitch.** The measured helix has $q_z\simeq0.468$.
The preset uses the nearby rational value $8/17$ in **Conventional** coordinates.
This gives $(4/17,4/17,0)$ in **Primitive** coordinates, or eight grid
steps along each of the first two axes on the $34^3$ grid. Keep
**Exact** and use multiples of 17 for those two grid lengths. The
[four reference spins](symmetry.md#two-third-neighbour-orbits) already
include the phase between Cr planes inside the cell.
You can also [compare the two third-neighbour networks](#compare-exchange-networks)
around one Cr site.

**Try a different grid.** For a quick comparison, stay in **Linear**
with **Order pinning** set to `0`. Set both [grid choices](#pitch-and-waypoint-sampling)
to **Nearest** and try $48^3$. The primitive pitch becomes $(11/48,11/48,0)$, giving
$q_z=11/24$ in conventional coordinates. Each leg now has 11 intervals,
giving 34 points. While the reference spins match the ideal helix,
the preset adjusts the phases between Cr planes to follow the
effective pitch. If you edit those spins away from the ideal helix,
Studio keeps your directions. General spirals also keep the
directions you entered.

On $40^3$ the effective $q_z=9/20$ fits the grid, but the helix
has negative stiffness. Check the order and pitch if a run stops
for this reason.

Reopen the preset to restore the pinned nonlinear run on $34^3$ with
both grid settings on **Exact**. Switch to **Plane** to see the $(H,0,L)$
slice integrated from 0.18 to 0.22 meV. The [Cr³⁺ form factor](#magnetic-form-factor) is included.
Intensities are per cell of four Cr ions. Divide by two for one formula unit.

### Saving and reopening a spiral

Studio normally uses project format 4 for spiral drafts and **Model
and plan** JSON files and format 3 for other models. Plans with
[one-loop corrections or the vertex product](#quartic-iteration-on-the-website)
use format 5, including spirals. Open the file in a build that supports
its settings. Older versions that read only formats 1–3 reject spiral
files saved in either newer format.

[History](#reopen-a-calculation) stores completed runs separately from
the draft. Use a build with the spiral editor to reopen a spiral run.
Check the pitch and signed normal in **Run details**. Choose **Results →
Export → Model and plan** to keep the run’s inputs without replacing
your draft.

**Early previews.** An older page without spiral support can display
a stored spectrum from an early preview, yet **Load inputs** can
overwrite the draft and a rerun can silently use the parent model.
The same loss of rotation can affect format 3 spiral files and Python
exports from that page.

In a build with the spiral editor, open the original JSON or load the
original run’s inputs from History. Check the pitch and normal under
**Lattice** and the **Spiral pitch** policy under **Calculation**.
For the [quarter-turn chain](#spirals-on-the-website), **Translated
cells → 1** should show +y. Save a new copy with **Save → Model and plan**.

### Magnetic supercells on the website

Open **Lattice → Supercell** to preview the cell and initial spins.

- **Repeats** is the default. It repeats the current cell and spin
  directions along the primitive axes.
- **Matrix** in two or three dimensions takes integer rows in the
  current direct basis. The square-lattice rows (1, 1) and (−1, 1)
  give two copies with the original spin directions.
- **Ordering vector** takes k in the [selected coordinates](#ordering-vectors-and-waypoints).
  With one vector of period two the editor reverses the entire translated spin.
  For longer periods it converts the laboratory axis (initially +y)
  to solver spin coordinates and rotates each copy by $2\pi\mathbf k\cdot\mathbf T$.
  These directions are starting values for editing or minimization.
- Use **+** to enter several vectors. They determine the smallest common
  cell. For example, (½, 0) and (0, ⅓) give six copies. The editor copies
  the original order. Set the desired directions in **Sites**.

**Apply supercell** remaps bonds and copies the frames, fields and
single-ion tensors. Subscripts distinguish copies of a site. For
example, two copies of A are labelled A₁ and A₂.
In **Symmetry** mode the **Parent cell** retains the space or layer
group, Wyckoff positions and independent exchanges. Edit a coefficient
once to update all its images. **Magnetic cell** shows the enlarged
translations. In **Sites** you can change each copy's spin direction
and local field independently. To break the parent constraints on the
bonds, switch to **No symmetry**.

Paths and planes keep their physical momenta. The solver grid length
stays the same. Review the domain populations if the orbit changes.
**Undo** restores the original model and plan.

See the version 1 browser requests for the
[geometry](symmetry.md#request-a-magnetic-supercell) and
[parent operations](symmetry.md#parent-operations-in-a-magnetic-cell).
The [Python export](python.md#python-scripts-from-the-website) uses
[`model.supercell`](python.md#magnetic-supercells) to repeat the parent.

### Square and triangular examples

Open **Examples → Spin-wave models → Square J₁–J₂**. Under **Model →
Lattice**, the square **Parent cell** has one spin. **Edit supercell**
shows the doubling along the first lattice vector. Close the preview
with **Cancel**. In **Exchanges**, select $J_1$ and press **+** beside
$J_2$ to [compare the networks](#compare-exchange-networks).
Edit $J_1$ (1 meV) once for all four edge bonds or $J_2$ (0.8 meV)
once for all four diagonals in the stripe cell.

The two Néel models start from Wyckoff position 1b in layer group 61.
The stripe model uses 1a in the same group. Both triangular models use
1a in layer group 80. The rows below give the magnetic translations in
the one-site parent basis. Each bond counts once.

| Spin-wave model | Supercell rows | Order | Bonds per magnetic cell |
| --- | --- | --- | --- |
| Square Heisenberg | (1, −1), (1, 1) | Néel | 4 edges |
| Square in a field | (1, −1), (1, 1) | Canted Néel | 4 edges |
| Square J₁–J₂ | (2, 0), (0, 1) | Stripes | 4 edges and 4 diagonals |
| Triangular Heisenberg | (2, 1), (−1, 1) | 120° | 9 nearest-neighbour bonds |
| Triangular plateau | (2, 1), (−1, 1) | Up–up–down | 9 nearest-neighbour bonds |

[**Waypoints**](#ordering-vectors-and-waypoints) opens in **Conventional**
coordinates. The two Néel examples have a rotated parent cell, so
their coordinates for X and M differ from those of the stripe model.

- Both **Néel** paths use $X=(0,-1/2)$ and $M=(1/2,-1/2)$.
- The **stripe** path uses $X=(1/2,0)$, $M=(1/2,1/2)$ and $Y=(0,1/2)$.
- Both **triangular** paths use $K=(1/3,1/3)$ and $M=(1/2,0)$.

Switch to **Supercell** to see the same physical momenta in the
magnetic basis. For example, triangular $K$ reads $(1,0)$.

Both triangular models use a single $J_1=+1\,\mathrm{meV}$. In **Sites**,
compare the three spin directions in **Triangular Heisenberg** ($S=5/2$)
with those in **Triangular plateau** ($S=1/2$).
The **Triangular ferromagnet** under **Starting lattices** has just
one spin per cell. Changing the exchange alone leaves every translated
spin parallel.

**Model → Magnetic order → Find minimum** varies only the spins in
the current cell. **No lower energy found** means the search converged
without lowering the energy in that cell. To search a longer period
with independently adjustable spins, apply a supercell first. See the
[triangular example in Python](../spinwaves/README.md#find-the-triangular-order).

Earlier saved projects keep their original cells and exchange entries.
Open a fresh example to use the editable parent and supercell. The two
Néel examples retain both magnetic site positions in their original
order, $(0,1/2)$ followed by $(1/2,0)$ in fractional coordinates.

### Edit a supercell

Open **Supercell** below the cell parameters in **Model → Lattice**.
Use **Open edges** to cut bonds that cross a selected boundary.
With [dipoles](#dipolar-interactions-on-the-website), this also removes
all periodic copies across that boundary.
New repeats start at 1, so you can change the boundaries alone.
For an enlarged cell, **Edit supercell** opens its current settings.

To shrink an 8 × 1 supercell to 3 × 1, open **Model → Lattice → Edit supercell**.
Under **Repeats**, set a to 3 and b to 1. Choose **Update supercell**
to replace the last step using the same parent cell. **+ Add step**
builds on the current cell. Adding a 3 × 1 step to 8 × 1 gives 24 × 1.

When you change the repeat counts along the parent axes, each copy
that stays at the same translation keeps its spin directions and local
fields. In this example, copies 1 to 3 keep their edits. If you enlarge
the cell again, new copies take their spins and fields from copy 1.

There are two ways to return to the parent cell. Both use the first
copy's spins and fields.

- To keep the current **Open edges** settings, set every repeat to 1
  and choose **Update supercell**. You can also enter the identity
  matrix or one or more ordering vectors that give the identity
  transformation. Swim removes the last step without adding a new one.
- To restore the parent's previous boundary settings, choose **Remove**.

Open [K₂IrCl₆](#compare-notebook-07) and choose **Edit supercell**.
The **Conventional** ordering vector is `[1 0 1/2]`.
Leave **Spin directions → Keep** selected to preserve the four edited
spins (+,+,−,−) and their local fields. To try a two-site cell, enter
`[1 0 0]` and choose **Update supercell**. **Undo** restores the four sites.

Changing an ordering vector or a general transformation matrix rebuilds
the copies from the first copy's spins and fields. With a single
ordering vector, **Regenerate** does this even if the vector is unchanged.
Edits specific to later copies are lost.

You can edit existing **Symmetry** supercells and new **No symmetry**
supercells whose repeated sites and bonds still match. Older explicit
models without a saved construction have no step to reopen.

### Relax the order on the website

After changing an exchange, applying a field or opening a boundary,
open **Model → Magnetic order → Minimize**. Choose the energy to
minimize before running a measurement.

**Classical** is the default. Click **Find minimum** to minimize the
classical energy $E$ per cell. Swim tries five starts in the current
cell. It begins with the displayed order, perturbs that order for
the second trial and uses three random starts with seed 19. Each trial
allows 10,000 steps with a scaled torque tolerance of $10^{-14}$.

The browser runs the same [minimizer](python.md#minimization) as Python
in a separate worker. It includes the static
[dipolar interaction](#dipolar-interactions-on-the-website) when enabled.
At a stationary point the minimizer checks whether the spins can
lower the energy together. If an instability remains unresolved, the
editor warns you and keeps your order. A minimum in this cell can still be unstable at another wavevector.

**Gaussian** varies the directions to minimize the centred
[quartic free energy](python.md#relax-the-order-at-fixed-pitch) $F$
per cell. Set the grid, temperature, pinning and iteration settings
under **Calculation** first. For bulk dipoles check the Γ direction.
For a spiral check the effective pitch.

1. Start from the displayed order. Choose **Gaussian → Minimize F**.
   Each trial solves the quartic equations again. A stationary
   order also needs a curvature check, so further iterations near
   convergence are normal.
2. Inspect the updated directions and free energy. A successful change
   is one undoable model edit. A failed search leaves the order intact.
   This is a local search. Compare different starting orders at the
   same settings if several minima are possible.
3. Choose a response in **Calculation** and click **Run**. This keeps
   the directions fixed. A Gaussian minimum can have a classical
   torque, so check the order before using a bare calculation.

**Quartic + tadpole** updates a displacement in the response calculation.
It leaves the model's spin directions alone. **Minimize F** uses the
centred reference even if that response is selected.

### Magnetic domains on the website

Open **Model → Magnetic order → Domains** to inspect the orientations
of the current order. If a new orientation needs a different magnetic
cell, Swim rotates the cell, moment frames and exchanges together.
It changes the path and plane coordinates to keep the laboratory
momenta fixed. **Undo** restores the previous model and scan.

For enlarged periodic cells, Swim looks for chemical translations
among the site offsets. It checks the resulting point operations against
the sites, moment frames, effective fields and directed exchanges. Orders
related by a chemical translation count as one orientation. Open boundaries
limit the search to the specified cell. Singular moment frames can limit
the search too. It does not enumerate continuous degeneracies or unrelated
minima. At zero effective field, **Include time reversal** adds distinct
reversed orders to this viewer only.

To average over domains, open **Calculation → Measurement → Domains**.
The same controls apply to every observable on paths, planes and powder scans.

| Choice | What contributes |
| --- | --- |
| **Single domain** (default) | The current order. |
| **Domain average** | Distinct orientations generated by spatial symmetries of the Hamiltonian. |
| **2-, 3-, 4- or 6-fold rotation** | Successive rotations about a Cartesian axis. Swim checks that the rotation preserves the Hamiltonian. |

Populations start equal. For example, weights of 2, 1 and 1 give 50%,
25% and 25%. A zero weight excludes that domain. Weights must be
nonnegative with at least one positive entry. **Equal** resets them.
If an edit changes the orbit, use **Refresh** and check the populations.

For each rotation $R$, Swim looks up the reference domain at $R^{\mathsf T}\mathbf Q$.
Each grid point retains its full momentum for the basis phases, even
when the solver reuses a point from another zone. At $\mathbf Q=0$ the
neutron projection axis is laboratory x. A path contains only momenta on
every active domain's grid. This also applies to [rounded waypoints](#pitch-and-waypoint-sampling).
For planes and powder, Swim rotates each sample before grid lookup.
[Interpolation](#sampling-between-grid-points) uses that domain's
corners and the requested laboratory direction for the neutron projection.

The spectrum and its CSV export contain the weighted intensity.
Band overlays show each active domain. The
[shaded continuum](#bands-and-the-two-magnon-continuum) spans the
outer bounds across all active domains. Site averages describe the
reference order. Projects and run history retain the domain settings.
For Python, see
[selecting rotations and weights](python.md#domains).

### Symmetry reuse on the website

Under **Calculation → Solver settings**, **Symmetry reuse** starts
**On**. With [dipoles](#dipolar-interactions-on-the-website) enabled,
Studio solves each distinct periodic grid point directly. Only in
bulk does **Dipolar Γ limit** replace the switch.
[Spirals](#spirals-on-the-website) also
use direct solves. For ordinary finite-range models, reuse works for
[every observable](#choose-an-observable) and component on paths,
planes and powder scans, including full spectra and integrated
intensities. The internal momentum sums stay unchanged.

For example, open **Kagome antiferromagnet** with DM and switch to
**Plane**. The 257 × 257 preview reads **4,976 grid points → 1,281 solves**.
The first number counts distinct periodic grid points for all 66,049
pixels. The second counts the responses Swim needs to calculate after
symmetry checks. Open **Grid details** for the spacing, memory estimate
and number of pixels on the grid. Large planes may defer counting until
the run. Progress counts solves. Open **Results → Run details** to see
the actual reduction and worker count.

For **Quartic**, the preview marks the estimate with **≈**. Each worker
must check that the converged correction preserves each operation.
The final count can increase if a check fails. This applies even when
Swim [reuses a quartic solution](#reuse-a-quartic-solution) from an
earlier run. Try the [13 × 13 K₂IrCl₆ plane](#momentum-planes-on-the-website).

| Domains | Pixels | Distinct grid points | Direct solves with reuse |
| --- | ---: | ---: | ---: |
| Single Z domain | 169 | 72 | 16 |
| Domain average, equal populations | 169 | 116 | 23 |

Choose **Off** (`"symmetry_reuse": false` in a saved plan) to check
small intensity differences near a [soft mode](#soft-modes-and-numerical-precision).
Swim still groups periodic copies, giving 72 or 116 direct solves here.

On a path, Swim reads the [harmonic and dressed band energies](#bands-and-the-two-magnon-continuum)
at each requested momentum, even when it reuses a symmetry-related response.
Both settings keep every pixel, every powder direction and both
endpoints of a [path break](#edit-a-momentum-path). Reuse preserves
the [sampling rule](#choose-an-observable), including the separate
momenta for [corner phases and detector projection](#sampling-between-grid-points).

An operation must preserve the Hamiltonian, prepared spin order,
magnetic cell and whole finite grid. Opposite momenta share a solve
only if an accepted unitary symmetry relates them.
[Domain averaging](#magnetic-domains-on-the-website) still uses the
populations you selected. If Swim cannot verify a mapping, it evaluates
that point directly.

The [exported Python script](python.md#python-scripts-from-the-website)
uses direct evaluation.

### Order pinning on the website

If a run stops with `Unregulated zero mode`, Studio shows the error
beside **Order pinning**. Open **Calculation → Solver settings** and
click **Set sensible pinning field**. Studio scans the unpinned harmonic
grid once. If it finds a positive estimate, it fills in **Order pinning**
in the project's energy units and shows the trial gap at the affected
points. Review or edit the value, then run the calculation separately.
Repeat the check if you change the grid, order, temperature or observable.

At zero temperature a regular ferromagnetic zero can be harmless for
a spectrum. **Static susceptibility** requires a gap even then, as do
thermal populations at positive temperature. If no pinning is needed,
the scan finds no positive stiffness, or any stiffness is negative,
Studio leaves the current value unchanged. For negative stiffness,
check the order and applied fields first.

Pinning acts along each ordered spin, even for a singular moment
frame. It leaves the applied field and all grid points in place.
The estimate shifts the stiffness by $S\eta$, 5% of the smallest
resolved positive stiffness. For the
[isotropic diamond antiferromagnet](../spinwaves/README.md#check-a-zero-mode)
with $J=1$ meV, $S=1/2$ and an $8^3$ grid, $\eta=0.01130$ meV gives a
trial gap of $0.15046$ meV at $\Gamma$. Check smaller fields and finer
grids before interpreting a low-energy feature. If Studio warns that
the affected points alone exhaust the spin, their contribution to the
boson density already reaches $S$ on at least one site.

The estimate uses the bare modes even for
[quartic iteration](#quartic-iteration-on-the-website). The solver
checks the dressed modes separately. **Initial shift** affects only
the start of iteration. **Order pinning** persists throughout the run.

**Why can an instability outside the path stop a run?** If a zero
mode prevents normalization anywhere on the grid, Studio checks for
negative stiffness before returning a broadened linear spectrum.
This extra check applies to finite-range models with integer bond
shifts, more than one grid point and no quartic iteration. It includes
the current **Order pinning**. The run reports the first unstable
point it finds. For an unstable bare order, **Set sensible pinning field**
reports the minimum on the unpinned grid. The two indices can differ.

If the grid passes this check, a zero-temperature **Linear** inelastic
run evaluates the finite-width resolvent at the required momenta.
You can still show **Bands** on a path. Site averages, **Continuum**
and **Onsets** require normalized modes. A **Nonlinear** run without
quartic iteration stops with `Unregulated zero mode` in this case.

**When does Studio save memory?** For these models with pinning off,
Studio checks $\Gamma$ first. If normalization fails there, it checks
the remaining grid without storing the full spin-wave tables.
If normalization fails later or with pinning on, Studio checks
stability after the usual grid setup.

To try this on the [ZnCr₂Se₄ path](#a-helix-on-the-pyrochlore-lattice),
choose **Linear** and set **Order pinning** to `0`. Run on $34^3$ and
then $68^3$. The path grows from 25 to 49 points. In this comparison
the intensities at the shared points agree and both runs check the
entire grid without storing the full tables.
Studio uses the **Full grid** estimate to check grid sizes and choose
the automatic worker count. See **Results → Run details** for the
peak heap per worker.

### Quartic iteration on the website

Open **Calculation → Measurement** and select **Nonlinear** under
**Spin waves**. Use **Self-consistency** to choose the reference for
any observable on a path, plane or powder scan. **Off** is the usual
default. Switching to **Linear** turns off the iteration.

| Choice | What happens during the calculation |
| --- | --- |
| **Off** | Evaluate ordinary nonlinear spin waves starting from the harmonic modes. |
| **Quartic** | Iterate the static quartic correction. Include the tadpole once after convergence. |
| **Quartic + tadpole** | Include the tadpole in each iteration of the static correction. |

The tadpole describes a shift of the mean spin transverse to the
reference order. Both new quartic choices evaluate the remaining
[one-loop corrections](python.md#one-loop-response-on-a-quartic-reference)
on the converged modes. This includes cubic interactions from exchanges
and dipoles. The frequency-dependent cubic bubble stays outside the
iteration. Inspect the spectrum separately for instabilities, even if
the static calculation converges.

**Gaussian response only** identifies earlier quartic plans and the
[K₂IrCl₆ preset](#compare-notebook-07). These keep the original response
without cubic interactions. Choose **Use one loop** to add the
corrections with a perturbative tadpole. Selecting **Quartic** from
**Off** also requests one loop.

**Vertex product** is an independent experimental option for nonlinear
inelastic spectra. It starts off. Enabling it includes the product of
corrections to both external spin vertices. It can change intensities
while leaving the modes and the iteration unchanged. It does not
guarantee positive weights or improve sum rules. See the
[Python comparison](python.md#product-of-corrected-spin-vertices).

Open **Iteration settings** to choose **Anderson** (default),
**Broyden** or **Linear mixing**. Linear mixing is an update rule
for a nonlinear calculation.

| Website control | Default | [Python `solver` key](python.md#quartic-self-consistency) |
| --- | --- | --- |
| Solver | Anderson | `quartic_solver` |
| Max iterations | 1000 | `quartic_max_iter` |
| Initial shift $\mu$ | 0 meV | `initial_shift` |
| Mixing | 0.5 | `mixing` |
| Tolerance | $10^{-8}$ meV | `quartic_tol` |

Swim keeps explicit solver choices. A plan with no method or with
`"auto"` uses **Anderson**. For a completed run in **History** with no
recorded method, Swim shows and exports **Linear mixing**, the method
used for those results. Changing methods starts a fresh solve. Compare
the converged energies too, since the same equations can have several
solutions.

The shift initializes the iteration and drops out of the converged
equations. K₂IrCl₆ starts with **Quartic** enabled and a 0.1 meV initial shift.

The zero-field square Néel and stripe examples offer suggested
starting values after you select **Quartic**. **Run** holds the
spin directions fixed. To change them first, see
[Relax the order](#relax-the-order-on-the-website). In **Results**,
expand the convergence summary or choose **Export → Convergence**
for a CSV with the residual at each iteration.

The iteration count includes every completed grid solve, even when
Anderson or Broyden rejects the result because the residual grew.
An invalid trial caught before diagonalization adds no iteration.
For a Python run, [`calc.convergence()`](python.md#quartic-self-consistency)
also reports `rejected`, `backtracks` and `restarts`. Restarting the
accelerator leaves the residual record intact.

On an inelastic momentum path, select either or both
[band overlays](#bands-and-the-two-magnon-continuum).

- **Dressed bands** (dashed) show the converged reference energies.
  One-loop spectral peaks can move away from these lines.
- **Linear spin-wave bands** (solid) show the original harmonic
  energies at the same order and pinning, excluding the initial shift $\mu$.
  The lines break where the harmonic state is unstable.

### Reuse a quartic solution

Run the default [K₂IrCl₆ path](#compare-notebook-07), then switch to
**Plane** and run again on the same 12³ grid. Swim automatically reuses
the converged quartic solution and calculates the new map. **Results**
and **History** mark the second run as reused. Its 14 iterations and
residuals describe the original solve.

Each open page keeps the most recent converged solution in memory.

- The same solution works for paths, planes and powder, across inelastic
  and static measurements that support the chosen reference.
  You can change domain averaging, projection, energy window, bins,
  broadening, vertex product or worker count.
- **Use one loop** can reuse a Gaussian solution. Switching to or
  from **Quartic + tadpole** changes the static equations and requires
  a new solve.
- Swim solves again if you change the model, including moment frames,
  fields or spin directions. The spin length S, effective grid,
  temperature, pinning, solver method and [iteration settings](#quartic-iteration-on-the-website)
  must also match. For dipolar calculations this includes the Ewald
  settings, including the Γ limit in bulk. Each open direction counts
  as one grid point.

Before reuse, Swim checks that the quadratic Hamiltonian is positive
and that the residual satisfies the tolerance. If either check fails,
Swim repeats the iteration. If the browser lacks memory to keep the
solution, the next quartic run solves again. Linear spin waves and
ordinary nonlinear runs skip the iteration.

### Compare notebook 07

Open **Examples → Spin-wave models → K₂IrCl₆** and run the supplied path.
The [cubic parent](symmetry.md#type-iii-order-on-the-fcc-lattice) has
space group 225, one Ir orbit (4a) and one nearest-neighbour exchange.
The ordering vector (¼, ¾, ½) in the primitive basis is (1, 0, ½) in
cubic coordinates. It gives four magnetic sites and 24 nearest-neighbour
bonds. Saved models built in the tetragonal setting keep their original
sites and exchange parameters. Open a fresh example and choose
[**Edit supercell**](#edit-a-supercell) to inspect the cubic ordering vector.

To build the same magnetic order by hand, start with **New**.

1. Under **Lattice**, choose 3D and **Symmetry**. Select space group
   225. In **Units → Model scale**, set **One model length** to
   9.663 Å. In **Lattice**, check that the conventional $a$ reads
   9.663 Å (one model unit).
2. Under **Sites**, add the 4a orbit. Choose Ir⁴⁺ under **Magnetic ion**,
   set S to `1/2` and the spin direction to `[0 0 1]`.
   Under **g tensor**, set gₓₓ to 1.79. Cubic symmetry fixes
   the other diagonal entries. The manually added site starts with $g=1$.
3. Under **Exchanges**, use the [nearest-neighbour orbit](symmetry.md#type-iii-order-on-the-fcc-lattice)
   with $J=0.79$, $\Gamma_{xx}=0.10$ and $\Gamma_{yz}=0\,\mathrm{meV}$ on the reference bond
   parallel to the first primitive translation.
4. Under **Lattice → Supercell → Ordering vector**, choose **Conventional**
   and enter `[1 0 1/2]`. Switch to **Primitive** to check that the same
   vector reads `[1/4 3/4 1/2]`. Set the Cartesian axis to `[0 0 1]`. Choose
   **Apply supercell**. Rotation about z leaves all four spins along z.
   In **Sites**, choose **Flip spin** for A₃ and A₄ to obtain +,+,−,−.

These steps build the model. To use the supplied path and calculation
plan, open the **K₂IrCl₆** preset. It starts in **Nonlinear** with
**Quartic** enabled and marked **Gaussian response only**. Keep
**Anderson** selected, pinning off, the initial shift at 0.1 meV
and mixing at 0.5. At zero temperature on the supplied
12³ grid, look for **14 iterations**, a **0.655303 meV** gap in
**Dressed bands** at (001) and a spin reduction of **0.09224** per site.
**Linear mixing** reproduces the earlier 50 iterations. **Broyden**
takes 15. All three give the same gap to the precision shown.

Check **Linear spin-wave bands** to see the gapless branch at the same
point. For a separate harmonic calculation, open **Calculation →
Measurement → Iteration settings** and choose **Use linear settings**.
This applies $10^{-9}$ meV pinning.
Selecting **Quartic** here starts a one-loop calculation. To recover
the original Gaussian response, reopen the preset.

For an equal-time check in the initial Z domain, set **Observable** to
**Equal-time structure factor**. Keep **Moments**, **Transverse to Q**
and Bragg peaks excluded. The first of 43 points is (001), with a
connected weight of **5.019189 $\mu_{\mathrm B}^2$** per magnetic cell. Turn off
**Magnetic form factor** to get **5.536431 $\mu_{\mathrm B}^2$**. With the factor
still off, select **Spins** for **1.727921** in spin units. The moment weight
before the form factor is $1.79^2=3.2041$ times the spin weight.

Return to **Inelastic spectrum**. Under **Calculation → Measurement →
Domains**, select **Domain average** and run again. The 48 spatial
operations give three orientations after grouping translated orders.
The default 12³ path has 31 points common to all three grids. At cubic
(001), check the lowest dressed energy in each orientation.

| Domain | Lowest energy (meV) |
| --- | ---: |
| Z | 0.655303 |
| X | 0.906160 |
| Y | 0.906160 |

On the same 12³ grid, a direct `sw.path` calculation in Python has
35 rows for the three domains. It keeps both approach directions at
the four interior waypoints. The website and its exported Python script
count each junction once.

The intensities are averaged with the chosen populations. The energies
remain distinct. For a comparison with the notebook, start with the band
energies. The website uses $g=1.79$ and 0.07 meV Lorentzian broadening.
The preset uses the notebook's [Ir⁴⁺ form factor](#magnetic-form-factor).
If you turned it off for the check above, turn it back on for this comparison.
The notebook uses unit moment frames and reports weight per Ir.
It uses a 0.005 meV Lorentzian width and a Gaussian resolution with
$\sigma=0.07\,\mathrm{meV}$ and averages over finite momentum windows.

### Edit a model and restore symmetry

In [Swim](https://jeffrau.github.io/swim/), open **Examples → Spin-wave
models → Er₂Ti₂O₇**. Choose **Lattice → No symmetry** to edit individual
sites and bonds. Select a site, choose **Flip spin**, then return to
**Lattice → Symmetry**. The exchange controls return, the spin stays
flipped and the calculation plan stays in place. The group constrains
the interactions while each spin direction remains independent.

The draft and project JSON remember the original group. Swim checks
your edits against it when you switch back. If the fit fails, your edits
stay intact. Correct the edit, use **Undo** or, for generic spins, try
**Find another group**. Restoring the group keeps its declared doublets.

When there is no remembered group, **Lattice → Symmetry** looks for
chemical translations inside the magnetic cell. It tries different
primitive bases and origins. For example, Swim can recover the
[one-site cubic parent of K₂IrCl₆](symmetry.md#recover-the-cubic-parent)
while keeping all four magnetic sites, their indices, spin directions
and fields. The exchange controls then refer to the parent.

Swim checks the rebuilt positions, local axes, moment tensors and
directed exchanges, including transposes on reversed bonds. If the
parent cannot reproduce an explicit axis, a zero bond or a particular
site image, Swim also tries subgroups in the supplied basis. If no
group fits, the draft stays unchanged.

### Find doublets on the website

To test which doublets fit an existing layer or crystal, choose
**Lattice → No symmetry → Find doublets**. Swim checks the moment
tensors and exchanges in the specified axes. A unique fit restores
the symmetry controls. If several assignments fit, choose a key for
each listed site and click **Apply**. Each site represents a whole
orbit. Swim checks the choices together because exchange can couple
the orbits. **Cancel** leaves the explicit model as it was.

For example, the ytterbium titanate preset gives `G4g`. In K₂IrCl₆
both `G6g` and `G7g` fit the tensors. Deciding between them requires
additional information about the ion. See the
[Python search options](python.md#doublet-search).

### Units in plots and exports

Plots, CSV files and Python exports report **per magnetic cell**.
Count the sites in the model after any supercell expansion. To quote
weight per spin, divide the result by that count. A domain average
already includes the normalized populations.

With moment maps in $\mu_{\mathrm B}$ and energy in meV, use these units.

| Result | Units per magnetic cell |
| --- | --- |
| Inelastic path or powder spectrum | $\mu_{\mathrm B}^2/\mathrm{meV}$ |
| Inelastic plane, integrated powder curve or window integral | $\mu_{\mathrm B}^2$ |
| Equal-time curve or plane | $\mu_{\mathrm B}^2$ |
| Static susceptibility curve or plane | $\mu_{\mathrm B}^2/\mathrm{meV}$ |
| First moment curve or plane, either form | $\mathrm{meV}\,\mu_{\mathrm B}^2$ |

Changing [project units](#project-units) rescales plots and CSV values.
For example, a peak at 0.5 meV with height 2 $\mu_{\mathrm B}^2/\mathrm{meV}$ appears at
500 $\mathrm{\mu eV}$ with height 0.002 $\mu_{\mathrm B}^2/\mathrm{\mu eV}$. Its integrated weight stays the same.
Switching from meV to $\mathrm{\mu eV}$ divides susceptibility by 1,000 and
multiplies the first moment by 1,000.

Read the column names before comparing CSV files. With **nm** and
**$\mathrm{\mu eV}$**, a spectrum along a path has `distance_nm^-1` and `energy_ueV`.
At positive temperature the CSV gives `kBT_ueV` even when the temperature
control uses kelvin. The [Python export](python.md#python-scripts-from-the-website)
always uses $\text{Å}^{-1}$ and meV for these quantities.

For bare spins, replace $\mu_{\mathrm B}^2$ by $\mathrm{spin}^2$. The optional
[magnetic form factor](#magnetic-form-factor) is dimensionless.
Plots and exports already include it when selected. Swim omits the
absolute cross-section prefactor.
For the [Thompson example](normalization.md#example-with-four-yb-ions),
divide by four to compare per Yb or by two to compare per formula unit.

### Reopen a calculation

**Results → History** automatically keeps completed path, plane and powder
calculations. Select a run to inspect it without recalculating or changing
your draft. After a reload, **Results** reopens the last run you viewed.
Plans with one-loop corrections or the experimental vertex product
use format 5 for projects and format 6 for History. Use a current
Studio build to reopen either. This prevents an older page from
silently dropping the extra terms. A saved Gaussian-only run retains
its original settings.

For a [reused quartic solution](#reuse-a-quartic-solution), History
retains the original convergence record. The solution itself lives
only in the open page. Reloading clears it, so the next quartic run
solves again even if you load the same inputs.

An offline preview with an embedded project keeps its own draft and last
viewed result. On first opening it, **Results** stays empty until you
run the project or select a saved calculation from **History**.

The number by **Swim** is the package version currently loaded in
the browser. Hover over it to see the source revision when available.
Each new run records these details and the SHA-256 hashes of the four
worker bundles. Search **History** by version or revision to find runs
from a particular build. Reopening a result preserves its original
record. Runs saved without build information remain unversioned.

Each History row shows the estimated size of the saved spectra and inputs.
Use the trash button to remove a run. **Undo** restores it while History
is open. Open **•••** for the full timestamp and build.
Browser storage overhead and compression can change
the actual disk usage. Runs saved before the linear comparison was
added need a new calculation to include those bands.

- **Load inputs** replaces the draft model and plan with those of the
  displayed run. **Undo** brings back the previous draft. Before loading
  a [spiral from an early preview](#saving-and-reopening-a-spiral), check
  that the current build has the spiral editor.
- **Export → Model and plan** downloads the displayed run’s inputs as
  JSON. The main **Save** menu uses the current draft. Use **Open** to
  edit either JSON project in Swim. For spiral files, check the
  [project format](#saving-and-reopening-a-spiral).
- To keep the numerical data as CSV, choose **Spectrum data**, **Curve
  data** or **Plane data** under **Export**.
- To save a figure, choose [**Export → Export plot…**](#export-a-plot).
- To repeat the calculation in Python, choose **Export → Python script**.
  This keeps the original sampling for older planes and powder scans.
  **Save → Python script** uses the current draft and the current
  sampling rule. See
  [which build the script records](python.md#python-scripts-from-the-website).

For [interpolated planes and powder scans](#sampling-between-grid-points),
**Load inputs** followed by a new calculation uses each corner's own
basis phases. Off-grid intensities can differ from an older saved run.
Older Studio tabs cannot reopen these new **History** entries. Reload
Studio to view them. The project file format is unchanged.

**Clear all** removes every saved run, including runs hidden by a search.
To restore them, choose **Undo** before closing **History**. The current
plot stays in memory and your draft stays intact.

History lives in IndexedDB for this site and browser profile. It does
not sync across devices. Clearing site data or browser eviction can
remove runs. If the storage quota is full, export the open result or
free space and choose **Save result** to try again.

### Compare saved calculations

Choose **Results → Compare**. The displayed run stays in A. Choose
another run with the same geometry type for B. Both runs must be
static or both inelastic. For inelastic powder runs, compare two
spectra or two integrated curves. When comparing different static
observables, check the [units](#units-in-plots-and-exports) on each plot.

For the [first moment](#choose-an-observable), **$M_1$** labels the
ordered result and **F** the symmetrized result. If the two forms
share a vertical axis or colour bar, its label reads **$M_1$, F**.
The panel headings identify each run as **Ordered** or **Symmetrized**.

For an inelastic example, compare the linear and quartic paths in
[notebook 07](#compare-notebook-07). The spectra share a colour scale.
Paths and powder spectra also share an energy range. Hatching marks
energies outside a run's window. If either run is linear, both panels
show total intensity.

On screen and in exported figures, side-by-side maps with the same
units and colour limits share one colour bar on the right. Where the
vertical axes align, read their labels on the left. Stacked maps each
show a colour bar.

For inelastic spectra, matching paths or powder radius ranges link
the cursors to the nearest samples, even when grid spacings differ.
At a [path break](#edit-a-momentum-path), the two endpoints share a
distance. Opening **Compare** keeps the selected side of the break
on both matching paths. Other routes keep independent cursors. The
cuts start on the same intensity scale. **Fit cut** adjusts only its
own panel.

Use [**Export plot…**](#export-a-plot) for a combined PDF or PNG,
or choose one run. CSV and Python exports remain separate for A and B.
**Open** shows either run alone. **Done** returns to A. The draft stays
unchanged.

## Browser

For inelastic spectra in your own page, load the standalone `swim.js`
library. The Swim website builds two [calculation workers](#website-calculation-workers)
from the same CPU solver sources.

### Standalone spectrum worker

Run `make -C web worker -j4` with Emscripten, Eigen, GNU Make and Python 3.
Set `EIGEN=/path/to/eigen3` on the command line if needed. Load
`build/web/swim.js` as a classic script. It embeds the worker, which
initializes WebAssembly with `swim_module()`. The page must permit blob
workers and WebAssembly.

```html
<script src="swim.js"></script>
<script type="module">
  const solver = new swim.solver({
    model: 0, params: [1, 1.5], spin: .5, grid: 36,
    lo: 0, hi: 2.5, nw: 256, delta: .025
  });
  try {
    const point = await solver.point([6, 3, 0], {raw: true});
    console.log(point.q, point.ws, point.neutron[0], point.raw);
  } finally {
    solver.close();
  }
</script>
```

One worker prepares one model at its first query. It handles queued points
in order. Closing it cancels pending work. An error in the worker rejects
pending requests and closes the instance. Create a new solver when changing
the model, grid or frequency settings.

| Model | Input |
|---|---|
| 0 | Honeycomb `params: [K, B]` with B in energy units |
| 1 | Pyrochlore `params: [Jzz, Jpm, Jpp, Jpz]` in meV. Thompson defaults are `[.026, .074, .048, -.159]` |
| 2 (default) | `custom` holds the native model text described below |

- `indices` are the requested integer coefficients of b₁/L, b₂/L and b₃/L.
  Supply zero along unused directions. `q` and `sites` are Cartesian. `ws`,
  `energies` and `edges` give the sample frequencies, linear energies and
  two-magnon energy bounds.
- `trace` and `neutron` each hold four Float64Arrays in total, TT, LL, TL
  order. These are densities per magnetic cell per unit energy.
  `trace` sums all three Cartesian components. `neutron` sums the two
  perpendicular to Q. At Q = 0 it uses +x as the direction of approach.
- With `raw: true`, `raw` is a flat Float64Array with shape
  `[3, nw, 3*ns, 3*ns, 2]` in C order. The axes are TT/LL/TL, frequency,
  row, column and real/imaginary. These are unphased site blocks in
  the [iS convention](normalization.md#low-level-conventions). To recover
  the scalar channels, multiply each block ab by exp[−i q·(rₐ−rᵦ)],
  take its imaginary part, sum over a and b and contract with the
  identity or I − q̂q̂ᵀ.

### Website calculation workers

In the development repository, run `make -C web/studio workers -j4`
to rebuild both workers from the current checkout. They link the same
compiled C++ solver objects. Each worker prepares its own model and
has its own WebAssembly memory.

| File in `web/studio` | Calculation |
| --- | --- |
| `spin-waves.js` | Inelastic spectra, including quartic iteration and comparison bands |
| `swim-static.js` | [Equal-time structure factor, static susceptibility and first moment](#choose-an-observable), plus the [pinning estimate](#order-pinning-on-the-website) |

Both Studio workers accept `dipolar: {cutoff: 8, lambda: 0}` for a
chain or layer with the periodic coordinates first. With open edges,
Studio sets `axes` in `dipolar` to the zero-based indices of the surviving
translations in the editor. For example, opening **a** in a 3D cell
gives `axes: [1, 2]`. The worker maps the requested indices to the
packed grid for **b** and **c**, preserving the laboratory positions.
For a fully periodic 3D model add a nonzero Cartesian
direction, for example `dipolar: {cutoff: 8, lambda: 0, approach: [1, 0, 0]}`.
Omit `dipolar` to turn the interaction off. Zero selects automatic
splitting. A positive `lambda` uses inverse model length units.
Supply `on_ewald(done, total)` for progress over grid points.
The standalone `swim.js` interface has no dipole option.

For the full editor, run `make -C web/studio -j4`. This also builds the
symmetry and minimization modules and the offline reference. In addition
to the standalone dependencies, install the nlohmann JSON headers and
the Python packages `markdown-it-py`, `beautifulsoup4` and `Pygments`.
Reload the page after rebuilding.

After rebuilding an individual worker, run `make -C web/studio bundle`
to refresh `build-info.js` before using the editor. This file records
the version from `pyproject.toml`, the Git revision when available and
the SHA-256 hash of each of the four bundles. A `-dirty` suffix means
the checkout had edits to tracked files at build time. Builds from a
source archive can still identify the worker files by their hashes.

### Quartic settings in the website worker

Load the website's `spin-waves.js` for this example. For an ordinary
calculation omit `self_consistent`. Quartic iteration requires `custom` model text,
`linear: false` (the default) and the [iteration settings](#quartic-iteration-on-the-website).
The example below keeps the Gaussian response. Add `corrections: "one_loop"`
and `tadpole: "perturbative"` or `tadpole: "iterate"` to reproduce the two
new quartic choices. For inelastic nonlinear calculations the worker
also accepts `vertex_product: true`.

This module script runs a ferromagnetic chain with unit exchange in a
field of 0.75. With Anderson it converges in five grid solves and
gives a zone-boundary energy of about 2.65460.

```js
const chain = [
  "1 1 1 2",
  "1 0 0",
  "0 0 0   1 0 0 0 1 0 0 0 1   0 0 .75   0 0 1",
  "0 0   1 0 0   -1 0 0 0 -1 0 0 0 -1",
  "0 0  -1 0 0   -1 0 0 0 -1 0 0 0 -1"
].join("\n");
const solver = new swim.solver({
  custom: chain, grid: 6, spin: .5, temperature: .5,
  lo: -2, hi: 4, nw: 48, delta: .125,
  self_consistent: "quartic", quartic_solver: "auto", mu: 0, mixing: .5,
  mf_iter: 1000, mf_tol: 1e-8, pinning: 0,
  on_iteration: (i, residual) => console.log(i, residual)
});
try {
  const point = await solver.point([3, 0, 0]);
  console.log(point.energies);
} finally {
  solver.close();
}
```

The first request starts the iteration. Omitting `quartic_solver` or
setting it to `"auto"` selects `"anderson"`. You can also choose
`"broyden"` or use `"mixing"` to reproduce the earlier 28 solves.
The optional `on_iteration` callback receives the one-based iteration
number and the largest absolute residual matrix element in energy units
before mixing or extrapolation. The
worker stops when the residual is at most `mf_tol`. A failed solve
rejects the request. Subsequent points on a converged worker reuse
the same grid. The returned `energies` are the converged bands.
For a quartic point request without map projection, `linear_energies`
contains the original harmonic energies at the same momentum. An
unstable harmonic matrix gives `NaN` entries for that comparison.

### Browser order minimization

The website runs the [classical search](#relax-the-order-on-the-website)
in a dedicated worker. **Minimize F** uses the static worker.
The website bundle includes `swim-minimum.js` for **Find minimum**.
To rebuild just this module, run `make -C web/studio minimum` from the
repository root. The spectrum worker takes the resulting order as input.

### Browser symmetry module

The website uses the [standalone symmetry library](#standalone-crystal-symmetry)
for crystal construction and domain maps. To use it on its own, build
`build/web/swim-symmetry.js` with `make -C web -f symmetry.mk`. The build
needs Emscripten, Eigen and the nlohmann JSON headers. Load the file as
a classic script. It embeds WebAssembly and answers synchronously, so
you can expand a crystal before starting the spectral worker.

```html
<script src="swim-symmetry.js"></script>
<script>
  const reply = swim_symmetry.request({
    version: 1, op: "expand_orbits",
    dimension: 3, group_number: 227, params: {a: 1},
    orbits: [{letter: "d"}]
  });
  if (!reply.ok) throw Error(reply.error.message);
  console.log(reply.result.sites.length);  // 4
</script>
```

See [Browser requests](symmetry.md#browser-requests) for group lookup,
supercells, tensor projection, metric fitting, recovery and domain operations.
In the development repository, run `make -C web/studio test-symmetry`
to check saved models and both Wyckoff catalogues. This target also
copies the browser module into `web/studio` before running
`tests/symmetry_wasm.cjs` and the website tests.

Swim builds the native library, Python extension and browser module from
the same pinned `vendor/crystal-symmetry` sources. The snapshot includes
the group and doublet records. Run
`node vendor/crystal-symmetry/tools/symmetry_catalogue.cjs --check`
at the repository root to compare the compiled tables with those records
offline. Make catalogue changes upstream and update the whole snapshot.

### Native model text

Pass the text as `custom` and omit `model` to supply your own cell.
The same format works with the native command-line reader.
All entries are whitespace-separated numbers. Matrices are row-major, indices
are zero-based, positions are Cartesian, and bond offsets are cell indices.

1. Write dimension, length unit, site count and directed exchange count.
2. Give one Cartesian three-vector per periodic translation. Keep
   these in the same order as the bond offsets and grid lengths.
3. For each site write the position (3), frame including g (9), laboratory
   field in energy units (3) and unit order vector in spin coordinates (3).
   In meV, use `0.05788382 * B` for a field B in tesla.
4. For every directed exchange write the two site numbers, offset (3)
   and exchange matrix (9). For distinct spins include the reverse
   with the transposed matrix. For Sᵢᵀ K Sᵢ write **one** entry with
   both indices equal to i, zero offset and matrix 2K.

The bridge checks stationary order for this input. The standalone
`swim.js` worker accepts 1–8 sites, up to 4096 directed exchanges,
up to 1 MiB of model text and 2–2048 frequencies. It caps L at 256.
For n sites and N = Lᵈ cells it additionally
requires N n² ≤ 262144 and N n⁴ ≤ 2000000 to limit the tables and residues
within a 1 GiB wasm32 heap.

The website's spectrum worker checks the sizes of the grid tables and
response arrays against its heap limit. The website builds allow up to
4 GiB per calculation worker. Actual capacity depends on the browser,
available memory and the number of simultaneous workers.

Each Studio calculation worker uses the serial double-precision CPU solver with
fixed order. With dipoles enabled, Studio rejects estimates above
512 MiB per worker for the Ewald lattice sums. In a chain or layer an
extreme manual splitting can make one of the sums very large. Try
**Auto** first. Reducing the cutoff or site count reduces the estimate.
Check convergence again after changing the cutoff or splitting. The separate
[page cache](#dipolar-interactions-on-the-website) holds the resulting
momentum grid when it fits.
To relax the order first, use [**Find minimum**](#relax-the-order-on-the-website)
in the model editor. Check the stability of the order and
[when zero modes need pinning](#order-pinning-on-the-website).
The Hamiltonian check covers the sampled momenta only. Near zero
frequency at Γ, small Thompson grids (lengths 3 and 4) have shown sensitivity
to rounding in the transverse channel.

## Command line

Build the reader with `cmake --build build/cpu --target main-model`. Put
`build/cpu` on your path and open a fresh directory containing your
[model file](#native-model-text), here named `cell.txt`.

For a layer with known order, the first command prepares a 16 × 16 grid.
The second computes a spectrum at grid indices (4, 2, 0).

```sh
main-model.out -model cell.txt -l1 16 -l2 16 -prep -ansatz
main-model.out -model cell.txt -l1 16 -l2 16 -q1 4 -q2 2 -nw 256 -del .025
```

Add `-refine_green` to the spectrum command to enable
[Green function refinement](#soft-modes-and-numerical-precision).
Omit it for the default calculation. You can compare the two using
the same prepared tables and different `-prefix` values.

The reader writes the prepared order, exchange tables and spectra in the
working directory. Change `-q1` and `-q2` to reuse the tables at another
momentum. Use a distinct `-prefix` for each spectrum you want to keep.
During `-prep`, `-ansatz` uses the supplied order as written. Omit
`-ansatz` to minimize the classical energy starting from that order.
The search varies the spin directions within the supplied cell.
