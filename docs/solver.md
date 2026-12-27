# Vertex solver

The C++ and browser interfaces return the full complex spin response at a
single momentum. The [Python interface](../spinwaves/README.md) adds energy
binning, paths, domain averages, neutron observables and file storage.

## C++

Link to `vertex::solver` in CMake and include `<vertex/solver.hpp>`. This
example uses a one-site square lattice with unit ferromagnetic exchange.

```cpp
#include <vertex/solver.hpp>

vertex::spectrum square() {
  heisenberg_model model;
  model.cell = unit_cell(vec3(1,0,0), vec3(0,1,0));
  model.cell.add_site(vec3::Zero());
  model.fields = {vec3(0,0,.5)};
  for (auto bond : neighbours(model.cell, 1)) {
    auto term = bond_to_term<mat3>(bond, -mat3::Identity());
    model.exchanges.push_back(term);
    model.exchanges.push_back(conjugate(term));
  }
  vertex::settings options;
  options.size = {16, 16, 1};
  options.spin = .5;
  vertex::solver solver(model, {vec3(0,0,1)}, options);
  return solver.point({4, 2, 0}, 0., 6., 256, .025);
}
```

Supply a stationary order in local spin coordinates and both directions
of every exchange. The reverse uses the transposed matrix. The solver
copies the model, builds the tables and prepares the modes at the first
request. Reuse the instance for successive points. Make one call at a time
on an instance. The returned spectra own their arrays.

- `settings.size` sets the three grid lengths. Set unused lengths to one.
  `threads` defaults to one. `pinning` defaults to zero.
- For dipoles set `dipolar = true`. The default `ew_lambda = 0` selects
  √(π/|cell volume|). The default `ew_cutoff` is 8. Call
  `solver.prepare(approach)` to specify or change the Cartesian direction
  of approach to the zone center.
- `point(indices, lo, hi, samples, delta)` samples the half-open interval
  [lo, hi) at uniform spacing with positive broadening delta. The three
  integer indices are coefficients of the reciprocal primitive vectors
  divided by their respective grid lengths. The solver wraps the internal
  momentum and preserves the requested Cartesian `q` across zones.
- Each of `tt`, `ll` and `tl` contains one complex matrix per frequency
  before basis phases. Rows and columns use index `3*site + component`.
  The result includes `frequencies`, linear `energies` and two-magnon
  `edges`. A sixth argument from 2 through the sample count requests
  density-of-states bins in `dos` and on-shell `shifts`.
- `vertex::solver::backend()` reports `cpu`, `cuda` or `wasm`.

## Native observables

These C++ and Python calls use the order, grid and temperature of the
calculation. The harmonic operations run on the host with either backend.
They need no frequency grid or nonlinear response. The direct self-energies
and mode shifts use the selected nonlinear backend.

### Thermodynamics

`solver.thermodynamics()` returns four double-precision energies **per
magnetic cell**. Call `total()` on the result for their sum. For grid
size N, positive energies ε and τ = k_B T, the terms are

| Member | Contribution |
| --- | --- |
| `classical` | Exchange, field and any pinning energy of the supplied order |
| `normal_ordering` | −Σₖ tr A(k)/(2N) plus the on-site transverse contraction |
| `zero_point` | Σₖₙ εₖₙ/(2N) |
| `thermal` | (τ/N) Σₖₙ log(1 − exp(−εₖₙ/τ)), zero at τ = 0 |

A is the particle block of the harmonic Hamiltonian, including S. For a
directed on-site exchange tensor J the extra contraction is
S(Jxx + Jyy)/4 in the local frame of the ordered spin. Pinning contributes
−S² times the pinning parameter per spin to the classical energy.
`solver.zero_point_energy()`, `solver.thermal_free_energy()` and
`solver.free_energy()` return the half-sum, thermal part and total,
respectively. Supply each order separately to compare a family of states.
Use a stable spectrum with positive energies. No zero mode is dropped.

### Direct diagnostics

```cpp
auto modes = solver.quasiparticles({4, 2, 0}, .025);
auto sigma = solver.self_energy({4, 2, 0}, {0., .5, 1.}, .025);
```

The indices and broadening follow `point`. The first call gives `bare`,
complex on-shell `shifts`, `energies = bare + Re(shifts)` and
`linewidths = −Im(shifts)` (half widths). Within a degenerate harmonic
subspace the projected correction is diagonalized before sorting the shifts
by their real parts. The second call gives `normal` and `anomalous` site
matrices evaluated at each ω + iδ in the local boson basis. Both include
the static corrections. Neither call computes a neutron spectrum.

### Berry curvature and thermal Hall conductivity

```cpp
auto omega = solver.berry_curvature();
double c = solver.chern_number({0});
auto kappa = solver.thermal_hall();
auto by_band = solver.thermal_hall_spectrum();
auto flux_density = solver.berry_curvature({0}, vertex::curvature_method::plaquette);
```

The last three components are Cartesian (yz, zx, xy), with only xy active
in a two-dimensional cell. A matrix row is indexed by grid point (last
primitive index fastest), then positive band in ascending energy. A
nonempty list of zero-based bands gives one sum per point. Combine
touching bands, for example `solver.berry_curvature({0,1})`. The solver
checks for degeneracies on the sampled grid. Check gaps between samples
and refine the mesh before interpreting an integer.

The default `velocity` method differentiates the exchange Hamiltonian using
the full bond displacement, including the basis. With connection
A = i u†η∇u, η = diag(1, …, 1, −1, …, −1), the curvature is
Ωxy = −2 Im ⟨∂x u | η | ∂y u⟩. Both signs of the Bogoliubov spectrum enter
the velocity sum. Curvature has units of squared model length.

The independent `plaquette` method takes minus the phase of the product
of metric overlaps around a reciprocal plaquette, including basis phases
at the zone seam. A group uses the determinant of each overlap matrix.
The returned density is anchored at the lower grid corner of each face.
`solver.chern_number({0,1}, {0,2}, 3)` integrates the group's flux
divided by 2π over axes 0 then 2, at index 3 on axis 1. Interchanging
the two axes reverses the sign. The default plane is {0,1} at slice 0.

The intrinsic harmonic Hall response uses the
[Matsumoto, Shindou and Murakami formula](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.89.054420).
In units with k_B = ℏ = 1, the code evaluates

    κ = −τ/(N V) Σₖₙ c₂(εₖₙ/τ) Ωₖₙ
    c₂(x) = ∫ₓ^∞ t² exp(−t) / (1 − exp(−t))² dt

V is the cell area for one layer in 2D or the absolute cell volume in
3D. The positive-band sum uses the weight that vanishes at zero
temperature. A constant shift of the weight integrates to zero for the
complete positive subspace in the continuum. The spectrum includes the
grid weights, so summing its rows gives the total. At a crossing the
velocity method combines equal-energy contributions in the trace.

For Ewald dipoles call `solver.prepare_harmonic(direction)` with a
nonzero Cartesian direction before using the plaquette methods. The
velocity at Γ has no unique limit. Pass `vertex::curvature_method::plaquette`
to `thermal_hall` or as the second argument to `thermal_hall_spectrum`.
This quadrature weights each face with the mean of the four corner weights
and requires individually isolated bands. Check grid and direction
dependence near a dipolar singularity.

## Finite temperature

Set `settings.temperature` in C++, pass `temperature` to the browser
constructor or Python calculation, or add `-temperature` to the native
command. The parameter is the energy k_B T in the same units as the
Hamiltonian. For example, `temperature = 0.1` with exchanges in meV means
k_B T = 0.1 meV. The default is zero. Use a negative lower energy bound to
include energy-gain scattering.

At positive temperature the fixed-order calculation uses Bose occupations
in the normal and anomalous contractions, the tadpole, the quartic
self-energy and the spin vertices. Pair creation and annihilation have
weight 1 + n₁ + n₂ in the retarded response, with opposite signs. Scattering
between thermally occupied modes adds poles at energy differences.
The `edges` and `dos` diagnostics still describe the kinematics of the
two-particle sum continuum. Scattering can extend below its lower edge.

The returned TT, LL and TL arrays already contain thermal populations.
Apply no further Bose factor. The solver imposes detailed balance on the
spectral measure before Lorentzian broadening. This retains the connected
zero-frequency fluctuation of a degenerate transition. The disconnected
Bragg peak is excluded. After broadening, intensities at opposite energies
need not obey the unbroadened ratio point by point. Exactly zero temperature
preserves the original positive-frequency projection, including its
finite-width convention.

Use a stable ordered state with strictly positive harmonic energies.
Temperature changes the response about that order. Classical minimization
still minimizes the classical energy. The approximation becomes unreliable
when the thermal spin reduction is large. The native `-linear` mode
populates the harmonic peaks directly. The self-consistent options remain
restricted to zero temperature.

## Browser

Run `make -C web worker -j4` with Emscripten, Eigen, GNU Make and Python 3.
Set `EIGEN=/path/to/eigen3` on the command line if needed. Load
`build/web/vertex.js` as a classic script. It embeds the WebAssembly
module and worker. The page must permit blob workers and WebAssembly.

```html
<script src="vertex.js"></script>
<script type="module">
  const solver = new vertex.solver({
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
  order. Multiply each block ab by
  exp[−i q·(rₐ−rᵦ)], take its imaginary part and sum over a and b. Contract
  with the identity or I − q̂q̂ᵀ. At q = 0 the latter uses q̂ = +x.
- With `raw: true`, `raw` is a flat Float64Array with shape
  `[3, nw, 3*ns, 3*ns, 2]` in C order. The axes are TT/LL/TL, frequency,
  row, column and real/imaginary. The data precede the basis phases.

### Native model text

Pass the text as `custom` and omit `model` to supply your own cell.
The same format works with the native command-line reader.
All entries are whitespace-separated numbers. Matrices are row-major, indices
are zero-based, positions are Cartesian, and bond offsets are cell indices.

1. Write dimension, length unit, site count and directed exchange count.
2. Give one Cartesian three-vector per primitive translation. Use x for a
   chain and xy for a layer.
3. For each site write the position (3), frame including g (9), field in
   energy units (3) and unit order vector in spin coordinates (3).
4. For every directed exchange write the two site numbers, offset (3)
   and exchange matrix (9). Include the reverse with the transposed matrix.

The bridge checks stationary order for this input. The browser accepts 1–8
sites, up to 4096 directed exchanges, up to 1 MiB of model text and 2–2048
frequencies. It caps L at 256. For n sites and N = Lᵈ cells it additionally
requires N n² ≤ 262144 and N n⁴ ≤ 2000000 to limit the tables and residues
within a 1 GiB wasm32 heap. Actual memory use depends on the spectrum and
the browser. These guards apply only to the browser interface.

The worker uses the serial double-precision CPU solver with fixed order.
It omits Ewald dipoles and classical minimization. Use stable, gapped
models. The Hamiltonian check covers the sampled momenta only. Near zero
frequency at Γ, small Thompson grids (lengths 3 and 4) have shown sensitivity
to rounding in the transverse channel.
