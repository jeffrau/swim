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
