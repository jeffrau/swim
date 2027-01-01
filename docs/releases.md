# Swim 0.10.0

## One-loop response on a quartic reference

You can now converge a static quartic reference and evaluate the
remaining interactions once on its modes. In [Python](python.md#one-loop-response-on-a-quartic-reference)
or [C++](solver.md#one-loop-response-in-c), use
`self_consistent="quartic"` and `corrections="one_loop"`. Choose
`tadpole="perturbative"` to include the transverse displacement
after convergence or `tadpole="iterate"` to update it during each
iteration. The latter changes the reference itself. See the
[derivation and stability checks](static_reference.md).

In [Studio](solver.md#quartic-iteration-on-the-website) these choices
are **Quartic** and **Quartic + tadpole** under **Nonlinear**.
Both allow cubic interactions and support spectra, equal-time
correlations, static susceptibility and the first energy moment.
Ordinary nonlinear calculations still start with **Off**.

**Existing calculations.** Specifying `self_consistent="quartic"`
alone keeps the Gaussian response. Older Studio projects and the
K₂IrCl₆ preset retain it too. Choose **Use one loop** to add
corrections. Reload Studio to read new projects and History entries
that use the new options.

## Relaxing the order

[`calc.relax_order()`](python.md#relax-the-order-at-fixed-pitch) minimizes
the centred Gaussian free energy locally at fixed pitch. In Studio
choose **Model → Magnetic order → Minimize → Gaussian → Minimize F**.
This changes the reference spin directions. Iterating the tadpole
alone keeps them fixed.

In Python, `order="quartic_minimize"` runs the search before the
measurement. Saved results retain the search history and curvature
diagnostics in `result.relaxation`. For a quartic calculation, plan
and result summaries show the resolved corrections and tadpole.

## Experimental vertex product

[`vertex_product=True`](python.md#product-of-corrected-spin-vertices)
retains the product of the corrections at both ends of the dynamical
spin response. In Studio select **Vertex product** for nonlinear
inelastic spectra. It defaults to off. It changes intensities
without changing the propagator. Check stability and sum rules
independently.

# Swim 0.9.0

## Classical and quantum spiral pitch

In Python, [`spiral.minimize_pitch()`](python.md#minimize-a-classical-pitch)
relaxes both the pitch and the reference spins at a fixed rotation axis.
It returns a new model. The existing `spiral.minimize()` keeps the
pitch fixed.

Start from a stable classical minimum with continuous spin rotation
symmetry about the chosen axis. At zero temperature,
[`calc.quantum_pitch()`](python.md#quantum-pitch-shift) estimates the
leading correction in $1/S$. Use `calc.quantum_pitch(order=2)` on a
nonlinear calculation without quartic iteration to include the
$1/S^2$ correction. Both use derivatives at the classical pitch.
The calculation keeps its original order and pitch. Check convergence
in grid size and pinning before interpreting a shift.

The [derivation and Cs₂CuCl₄ example](quantum_pitch.md) reconstruct
the two shifts. Two standalone programs check the
[finite-grid sums](../examples/check_quantum_pitch.py) and
[unpinned continuum limit](../examples/check_pitch_continuum.py).
For the single-layer model with zero DM coupling, the latter gives a
second shift of about −0.02349 turns along the chain. The
[disagreement with the published value](quantum_pitch.md#grid-convergence-and-literature-comparison)
remains open.

## Studio planes and powder scans

Studio now [combines physical scattering tensors](solver.md#sampling-between-grid-points)
at neighbouring grid points. Moving a site to an equivalent cell and
adjusting its bond offsets leaves the result unchanged. The neutron
projection and form factor still use the requested detector momentum.

Recalculating a powder scan or a linearly interpolated plane can give
different off-grid values. Exact grid points and saved results retain
their values. Use **Results → Export** on a saved run to reproduce its
original sampling. Reload Studio in older tabs to read new interpolated
History entries. The project file format is unchanged.

# Swim 0.8.0

## Isolated dipolar chains and layers

Swim now sums dipole interactions along the translations you supply.
One translation gives an isolated chain, two give an isolated layer
and three give periodic bulk. A buckled layer or a finite stack can
have sites at different heights. Give all those sites in one
two-dimensional cell.

Explicit Python cells accept translations in any Cartesian orientation.
You can export an oblique strip or a tilted layer from Studio without
rotating its fields or moment tensors. The GLC converter still uses
the x axis for chains and the xy plane for layers.

Use `dipolar=True` in [Python](python.md#dipoles-in-chains-layers-and-bulk)
or enable **Dipolar interactions** under
[Exchanges in Studio](solver.md#dipolar-interactions-on-the-website).
The uniform dipolar tensor of an isolated chain or layer equals the
limit at the zone centre. Only bulk needs a dipolar approach direction.
The neutron projection still needs a direction at physical zero momentum.

The [derivation and checks](ewald.md) explain why vacuum padding and
a grid length of one can give a different answer. The
[standalone comparison](../examples/check_reduced_ewald.py) reproduces
the difference with NumPy and SciPy.

## Other additions since 0.7.0

- [Dynamic susceptibility and ESR](python.md#dynamic-susceptibility)
  give the complex response and polarization-resolved absorption.
- [Rotating frames](python.md#rotating-frames) support single-pitch
  magnetic spirals. Studio lets you round the pitch and path waypoints
  independently on a finite grid. Dipolar interactions remain unavailable
  for rotating-frame models.
- [Zero-mode diagnostics](python.md#zero-modes-and-pinning) distinguish
  unregulated modes from negative stiffness. Pinning defaults to zero.
  Choose `pinning="auto"` to apply the grid estimate.

## Upgrading to 0.8.0

Rebuild the model and solver modules together. Saved spectra keep
their stored values. Recomputing a one- or two-dimensional model with
dipoles now uses isolated boundary conditions. Recheck the order and
stability before comparing spectra. Start with automatic Ewald splitting
and cutoff 8, then check convergence. If you intended a periodic array
of wires or sheets, give all three physical translations explicitly.
The bulk summation convention is unchanged.

# Swim 0.7.0

Swim now calculates polarized magnetic Raman spectra. This release also
brings together the first energy moment, thermodynamic derivatives, faster
quartic iteration and shared crystal geometry with GLC.

## Magnetic Raman scattering

The Python and C++ interfaces return the full optical tensor. Change the
polarizations without repeating the calculation. In this square magnet,
crossed diagonal polarizations select a pure two-magnon signal.

```python
import numpy as np
import swim as sw

layer = sw.layer_group(61)
layer.add_orbit("a")
layer.add_exchange(0, 0, [1, 0, 0], tensor=np.diag([-.8, -1.2, -1.]))
model = layer.model(fields=[[0, 0, 1]], order=[[0, 0, 1]])
calc = sw.calculation(model, spin=.5, grid=8, energy=(0, 10), bins=500, delta=.02)
r = calc.perturbative_raman()
crossed = r.project(incoming=[1, 1, 0], outgoing=[1, -1, 0])
print(crossed.zeroth_moment)
```

- [Harmonic Raman](python.md#harmonic-raman-scattering) separates one magnon,
  pairs and thermal scattering. Connected zero-energy weight is reported
  separately from the broadened spectrum.
- [Perturbative Raman](python.md#perturbative-raman-scattering) keeps all
  terms through $S^2$ in integrated weight for the exchange Loudon–Fleury
  operator. When the linear optical vertex is active, this includes
  the correction to the $S^3$ line and interference between direct and
  indirect pair creation. When it vanishes, the $S^2$ result is the bare
  pair response. Pair rescattering at order $S$ remains outside the calculation.

Both methods use the bare reference order with quartic iteration off.
The example gives a zeroth moment of about 0.00664909 meV² per cell.
See the [derivation](raman.md) and [worked example](../examples/raman.py).

## Moments and thermodynamics

- [First energy moment](python.md#first-energy-moment) gives the signed
  energy-weighted sum over all transitions, independent of the plotted
  energy range. The ordered and symmetrized tensors are available separately.
- [Internal energy, entropy and heat capacity](python.md#internal-energy-entropy-and-heat-capacity)
  are available for the harmonic and perturbative free energies.
- [Quartic free energy](python.md#self-consistent-quartic-free-energy)
  includes the mean-field counterterm. The [self-consistent heat capacity](python.md#self-consistent-heat-capacity)
  includes the response of the mean fields at fixed spin directions.
  The response can become singular near an instability.

## Models and measurements

- [Neighbour shells](python.md#neighbour-shells) now include all physical
  neighbours even in highly sheared cells. Pass a scalar exchange for a
  collection of bonds with `model.add_exchange(cell.neighbours(), -1.)`.
  The optional `tolerance` sets an inclusive distance tolerance.
- Swim shares pinned Crystal Geometry and Crystal Symmetry sources with
  other projects. [Import a GLC model](python.md#models-from-glc) using
  `sw.spin_model.from_glc`. The converters require uniform physical spins
  with bilinear intersite exchange. GLC is optional.
- The [website](solver.md#swim-website) adds first moments, integrated
  powder spectra, magnetic form factors, reusable quartic solutions,
  [symmetry reuse](solver.md#symmetry-reuse-on-the-website), editable
  supercells, disconnected paths and [figure export](solver.md#colour-scales-and-exports).

## Upgrading to 0.7.0

Rebuild the model and solver modules together. Quartic self-consistency
remains optional. When selected, the default `quartic_solver="auto"`
uses Anderson acceleration. Choose `"mixing"` for the previous fixed
mixing iteration or `"broyden"` for the other accelerated method.
Saved older recipes without a solver selection replay with mixing.

# Swim 0.6.0

Calculate equal-time correlations and the response to a static field
on the same momentum grid. Swim also supports single-ion anisotropy,
the leading interaction correction to the free energy and automatic
recovery of crystal symmetries and doublets.

## Equal-time correlations and static response

A single spin in a field illustrates the distinction. Its longitudinal
moment is conserved, but thermal fluctuations still give a nonzero
longitudinal susceptibility.

```python
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
ion = sw.spin_model(cell, fields=[[0, 0, 1]], order=[[0, 0, 1]])
calc = sw.calculation(ion, spin=1.5, grid=4, kbt=.6)
q = [0, 0, 0]
corr = calc.static_structure_factor(q, include_bragg=False)
chi = calc.static_susceptibility(q)
print(corr.connected[2, 2].real.round(8))  # 0.28707868
print(chi.total[2, 2].real.round(8))   # 0.47846446
```

Here the connected longitudinal variance is k_B T times the response.
This relation need not hold for other components of a quantum spin.

- The [static structure factor](python.md#static-structure-factor)
  includes both signs of energy transfer. Python includes the Bragg
  contribution by default. Use `include_bragg=False` for the connected
  result shown by default on the website.
- The [static susceptibility](python.md#static-susceptibility) gives the
  isothermal response, including fluctuations at exactly zero transfer.
  Both static observables use the finite grid directly, independently
  of energy bins and linewidths.
- The [normalization guide](normalization.md) explains the units per
  magnetic cell and how to convert intensities to a per-ion basis.
- On the [website](solver.md#choose-an-observable), choose an observable
  for a path, plane or powder average. New planes use Cartesian XY.
  Intensity plots start with reversed Cubehelix.

## Energies and magnetic order

- [Single-ion anisotropy](python.md#single-ion-anisotropy) uses
  `model.add_single_ion(i, K)` for the energy Sᵀ K S. The equivalent
  directed on-site exchange is one entry with matrix 2K. The nonlinear
  calculation includes the normal-ordering corrections.
- [Free energy](python.md#free-energy) includes the leading interaction
  correction with `calc.free_energy(interacting=True)`. The default
  remains harmonic. The perturbative correction and static susceptibility
  use a fixed reference order without quartic self-consistency.
- The [fixed-cell minimizer](python.md#minimization) is shared by the
  native solver and website. It checks for unstable directions at
  stationary points and can escape saddles. It searches within the
  supplied cell and cannot certify a global minimum.

## Symmetry and doublets

- Use `sw.symmetry.detect(model)` for Hamiltonian operations and
  `sw.symmetry.recover(model)` for an [editable parent crystal](symmetry.md#recover-a-group-from-an-explicit-model).
  The former spelling `domain_orbit` still works.
- [Doublet search](symmetry.md#which-doublet-fits) is optional. Pass
  `doublets="auto"` to test the catalogue in the fitted setting.
  If several assignments fit, the error lists the choices and shows
  how to specify an orbit by input site.
- Inspect the [allowed exchange matrix](symmetry.md#check-an-exchange-matrix-from-a-paper)
  or [moment tensor](symmetry.md#check-a-g-tensor) before entering it.
  Swim reports violated constraints when checking a supplied matrix.
- The [notebooks](../notebooks/) now build magnetic supercells from
  one-site chemical parents for the square and triangular antiferromagnets
  and K₂IrCl₆.

## Upgrading to 0.6.0

Rebuild the native Python modules after updating the source.
The CPU and CUDA builds no longer need GSL. Keep the default symmetry
module enabled for doublet search and the notebook examples.

# Swim 0.5.0

Find a candidate ordering wavevector, build a magnetic unit cell and
check which spin fluctuations lower the energy. The same C++ library
constructs the cell in Python and on the website.

## From exchange to magnetic order

This triangular antiferromagnet has one spin in the chemical cell.
A rotation about z gives the three-sublattice 120° order.

```python
import swim as sw

crystal = sw.layer_group(80, a=1., acute=True)
crystal.add_orbit("a")
crystal.add_exchange(0, 0, [1, 0, 0], coefficients={"J": 1.})
parent = crystal.model(order=[[1, 0, 0]])

candidate = parent.luttinger_tisza_minimum(grid=16)
ordered = parent.supercell(q=candidate.hkl, axis=[0, 0, 1])
print(len(ordered.order))  # 3
print(ordered.energy(spin=1.) / len(ordered.order))  # approximately -1.5
```

- [Luttinger–Tisza analysis](python.md#ordering-wavevectors-and-stability)
  accepts individual wavevectors or a grid. At zero effective field,
  `luttinger_tisza_minimum` uses a grid to start a continuous search for
  finite-range exchange. Check the spin length on every site.
- [Magnetic supercells](python.md#magnetic-supercells) accept repeats,
  an integer matrix or commensurate wavevectors in the parent model's
  reciprocal coordinates. One wavevector plus an axis rotates the
  parent spins. Several wavevectors determine a common cell. Supply
  the spin pattern separately for a multi-q order.
- [Classical stability](python.md#check-an-order) reports the torque and
  energy curvature of a trial order. Use [`calc.stability`](python.md#static-stiffness)
  to compare harmonic, quartic and dressed static stiffness on the
  calculation grid. [Symmetry sectors](python.md#symmetry-sectors) show
  how much of each spin distortion lies in each representation.

## Energy cuts and soft modes

- [`symmetry_reuse=True`](python.md#symmetry-reuse) on `calc.run` or
  `calc.plan` lets CPU and CUDA calculations share equivalent responses
  for selected energy bins and windows. The default is off. Full spectra
  and Ewald calculations continue to solve each distinct momentum directly.
- The symmetry library preserves isotropic exchange exactly under a
  common spin rotation. Ordered symmetry operations now keep the
  translation and site map that realize each sign of the order.
- Both backends improve the harmonic modes and one-point correction
  near soft modes. For a sensitive cubic response, pass
  [`refine_green=True`](solver.md#soft-modes-and-numerical-precision)
  to `sw.calculation`. This optional check can add CPU time on either
  backend. The finite grid, pinning and broadening conventions are unchanged.

## Parent symmetry in magnetic supercells

On the website, [Apply supercell](solver.md#magnetic-supercells-on-the-website)
keeps the parent Wyckoff positions and exchange constraints. Edit one
exchange to update all its images. Each copy has its own spin direction
and local field.

The [Python export](python.md#python-scripts-from-the-website) builds the
parent once and calls `parent.supercell`. Periodic symmetry supercells
use conventional parent `hkl` for path waypoints. These scripts require
a Python build with `spin_model.supercell` and the native symmetry extension.

Open [K₂IrCl₆](solver.md#compare-notebook-07) for a cubic parent with
one Ir orbit and one nearest-neighbour exchange. The example starts in
the Z domain with quartic self-consistency enabled. Saved tetragonal
models keep their original parameterization.

## Upgrading to 0.5.0

Rebuild the native extensions after updating the Python package.
Keep the default symmetry extension enabled for supercells, symmetry
sectors and scripts exported from the new website. Explicit spin models
still work with `-Dswim_symmetry=OFF`. Existing HDF5 files remain readable.

# Swim 0.4.0

Build a model from a space or layer group, choose its magnetic domains
and calculate several energy cuts in one run. All [eight notebooks](../notebooks/)
now use the shared symmetry library.

## Crystal symmetry and exchange

The [symmetry guide](symmetry.md) covers 230 space groups and 80 layer
groups in their standard settings. Specify a Wyckoff orbit, choose an
ordinary spin or a site doublet, and inspect the allowed magnetic moments
and exchanges. The same C++ library runs in Python and in the browser.
The [standalone C++ example](../examples/symmetry.cpp) needs only Eigen.

This honeycomb layer has three independent spherical coefficients on
the reference bond.

```python
import swim as sw

c = sw.layer_group(80)
c.add_orbit("b")
bond = c.bond(0, 1, spin_basis="local", form="spherical")
print(bond.basis.labels)  # ['zz', '+-', '++']
c.add_exchange(0, 1, spin_basis="local", form="spherical",
               coefficients={"zz": -1.2, "+-": -0.5})
model = c.model()
```

`spin_basis` selects the axes. `form` selects Cartesian or spherical
components. The labels depend on the bond, site representations and axes.
Spherical inputs are signed coefficients in the Hamiltonian. Here
`"+-"` multiplies S⁺ᵢ S⁻ⱼ, with the conjugate coefficient on S⁻ᵢ S⁺ⱼ.
Swim also accepts a full exchange matrix and checks the bond symmetry.
Existing calls retain their original coefficient conventions.

The website’s [Python export](python.md#python-scripts-from-the-website)
keeps each Wyckoff orbit and independent exchange in symmetry models.
Edit one bond’s coefficients to update all its symmetry images. These
scripts require the native symmetry extension. Unconstrained models
still export explicit sites and matrices.

## Domains and energy cuts

- Use [`calc.domains()`](python.md#domains) to inspect the distinct
  orientations of the prepared order. Pass `domains="average"` to average
  them, or select domain objects and supply `domain_populations`.
  Omitting `domains` still uses the supplied order.
- Pass [`energy_windows`](python.md#energy-cuts) to integrate several
  intervals over the same momenta on CPU or CUDA. Each window keeps its
  own weights, including where intervals overlap. The [K₂IrCl₆ notebook](../notebooks/07_k2ircl6.ipynb)
  uses one call for four maps.

## Upgrading to 0.4.0

Rebuild the native extensions before using the updated Python package.
Leave the default symmetry build enabled for the notebooks. Explicit
spin models can still use a build with `-Dswim_symmetry=OFF`.
The [Python reference](python.md#earlier-python-names) lists the new
keyword names and supported aliases. Existing HDF5 measurements remain
readable.

A C++ linkage conflict could silently produce incorrect neighbour shells
in unoptimized binaries. If you used such a binary to generate exchanges,
check the bond counts and distances and regenerate affected models after
rebuilding. The equality tolerance is unchanged.

# Swim 0.3.0

The [eight example notebooks](../notebooks/) each start from a spin
Hamiltonian and include the calculated figures. Try the
[square antiferromagnet](../notebooks/01_square_neel.ipynb) for a first
spectrum or [K₂IrCl₆](../notebooks/07_k2ircl6.ipynb) for a comparison
with neutron scattering across three magnetic domains.

## Magnetic domains

`calc.symmetries()` now finds spatial symmetries of the Hamiltonian
even when they rotate the magnetic translation cell into a different
orientation. Use `calc.symmetries(grid_compatible=True)` to restrict
the result to operations that preserve the whole momentum grid.

To average over [distinct spatial domains](python.md#domains), use
`calc.run(path, rotations=calc.domain_rotations())`. This gives equal
weight to each orientation and counts chemically translated copies
only once. Without `rotations`, Swim still uses the supplied order.
Exact sampling continues to require an allowed momentum in each domain.

## Spectra and plotting

- On CPU and CUDA, `diagrams="auto"` skips the cubic bubble sum for
  [paired models without cubic terms](solver.md#nonlinear-diagrams).
  The transverse response retains the static corrections and the
  longitudinal two-magnon continuum is included. Use `diagrams="full"`
  for a comparison.
- [Custom magnetic form factors](python.md#form-factors-and-kinematics)
  accept four Gaussian pairs and a constant, as well as the original
  three-pair fits. Notebook 07 uses the four-pair fit for Ir⁴⁺.
- Python intensity maps now use `turbo`. Pass `cmap="magma"` to restore
  the previous colours.

## Upgrading

Rebuild the native extensions after updating the source. Existing HDF5
measurements retain their original metadata and can be opened with
`sw.load`. The public C++ entry point is `<swim/solver.hpp>`. The old
on-shell and pole iteration routines in `spin-waves.hpp` have been
retired. The [quartic iteration](solver.md#quartic-self-consistency)
remains available through `self_consistent="quartic"`.
