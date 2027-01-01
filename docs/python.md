# Swim Python API

[Installation](../spinwaves/README.md#installation) · [Worked examples](../spinwaves/README.md) · [Solver conventions](solver.md)

Import Swim with `import swim as sw`. Build a model once, then use the
same calculation for as many momenta, energy cuts and plots as you need.

- [First calculation](#first-calculation)
- [Unit cells and bonds](#unit-cells-and-bonds) · [Crystal symmetry](#crystal-symmetry) · [Magnetic supercells](#magnetic-supercells) · [Rotating frames](#rotating-frames) · [Spin models](#spin-models) · [GLC](#models-from-glc) · [Single-ion anisotropy](#single-ion-anisotropy) · [Minimization](#minimization)
- [Ordering wavevectors and stability](#ordering-wavevectors-and-stability) · [Classical pitch](#minimize-a-classical-pitch) · [Quantum pitch shift](#quantum-pitch-shift) · [Static stiffness](#static-stiffness) · [Symmetry sectors](#symmetry-sectors)
- [Calculation settings](#calculation-settings) · [Spin vertices](#product-of-corrected-spin-vertices) · [Dipoles](#dipoles-in-chains-layers-and-bulk) · [Zero modes and pinning](#zero-modes-and-pinning) · [Observation window](#observation-window) · [Classical spin waves](#classical-spin-waves) · [Linear spin waves](#linear-spin-waves) · [Quartic self-consistency](#quartic-self-consistency) · [One-loop response](#one-loop-response-on-a-quartic-reference) · [Relax the order](#relax-the-order-at-fixed-pitch)
- [Momentum coordinates](#momentum-coordinates)
- [Points, paths, planes and volumes](#points-paths-planes-and-volumes)
- [Plans and measurements](#plans-and-measurements) · [Energy cuts](#energy-cuts) · [Symmetry reuse](#symmetry-reuse) · [What to keep](#what-to-keep)
- [Momentum windows and powder](#momentum-windows-and-powder)
- [Form factors and kinematics](#form-factors-and-kinematics) · [Domains](#domains)
- [Result arrays](#result-arrays) · [Polarization](#polarization) · [Plots and images](#plots-and-images)
- [Python scripts from the website](#python-scripts-from-the-website) · [Saving, loading and queues](#saving-loading-and-queues)
- [Harmonic modes and equal-time correlations](#harmonic-modes-and-equal-time-correlations)
- [Dynamic susceptibility](#dynamic-susceptibility) · [Electron spin resonance](#electron-spin-resonance)
- [Harmonic Raman scattering](#harmonic-raman-scattering) · [Perturbative Raman scattering](#perturbative-raman-scattering)
- [Elastic scattering and static observables](#elastic-scattering-and-static-observables)
- [Static structure factor](#static-structure-factor) · [Static susceptibility](#static-susceptibility) · [First energy moment](#first-energy-moment)
- [Site averages](#site-averages) · [Perturbative averages](#perturbative-averages)
- [Energies and linewidths](#energies-and-linewidths) · [Free energy](#free-energy)
- [Internal energy, entropy and heat capacity](#internal-energy-entropy-and-heat-capacity) · [Self-consistent heat capacity](#self-consistent-heat-capacity)
- [Berry curvature and thermal Hall conductivity](#berry-curvature-and-thermal-hall-conductivity)
- [Earlier Python names](#earlier-python-names)

## First calculation

This spin-½ square-lattice ferromagnet has one site per cell. The exchange
is −1 meV and the field along z opens a 0.5 meV gap. Run this block once
before trying the examples below. In the signatures, arguments after
`*` are keyword-only.

```python
import numpy as np
import swim as sw

cell = sw.unit_cell(
    a1=[1, 0, 0], a2=[0, 1, 0],
    sites=[[0, 0, 0]], angstrom_per_unit=3.0,
)
model = sw.spin_model(
    cell, fields=[[0, 0, 0.5]], order=[[0, 0, 1]],
)
model.add_exchange(cell.neighbours(), -1.0)

calc = sw.calculation(
    model, grid=8, energy=(0, 5),
    bins=100, delta=0.025, threads=2,
)
line = sw.path(
    [(0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0)],
    labels=["Γ", "X", "M"],
)
cut = calc.run(line)
print(cut.intensity().values.shape)  # (10, 100)
print(cut.tensor().shape)            # (10, 100, 3, 3)
```

`cut.intensity().values` is a spectral density **per magnetic cell**.
This cell has one spin with an identity moment frame, so the units are
$\mathrm{spin}^2/\mathrm{meV}$ per spin. For a larger cell, see [how to convert the result
to a per-spin or per-formula-unit value](normalization.md).

Each segment contains five momenta. X appears twice so that each segment
has its own endpoint. Use [`calc.harmonic_modes(q)`](#harmonic-modes-and-equal-time-correlations)
for bare energies and weights at any momentum, or
[`calc.quasiparticles(line)`](#energies-and-linewidths) for energy shifts
and linewidths on the grid.

## Unit cells and bonds

```text
sw.unit_cell(a1, a2=None, a3=None, *,
             sites=None, frames=None, angstrom_per_unit=None, hkl_basis=None)
sw.unit_cell(vectors, sites=None, frames=None, *,
             angstrom_per_unit=None, hkl_basis=None)
cell.add_site(position, frame=1.0)
cell.neighbours(shell=1, *, tolerance=None)
sw.neighbours(cell, shell=1, *, tolerance=None)
cell.delta(bond)
```

Supply one to three independent Cartesian translations, individually or as
rows of `vectors`. For explicit cells and spin models, a chain or layer
can have any orientation in three-dimensional space. Give all positions
and translations as Cartesian triples. The order of the translations
sets the order of bond shifts, grid lengths and primitive coordinates.

For example, `sw.unit_cell([0, 1, 0], [0, 0, 1])` is a layer in the yz
plane. The shift `[1, 0, 0]` advances by one cell along laboratory y.
The [GLC import](#models-from-glc) has its own orientation convention.

- `sites` has shape `(n, 3)` for **n** magnetic sites. Positions are Cartesian
  in the same units as the translations. `add_site` returns the new site index.
- `frames` has shape `(n, 3, 3)`. Each matrix maps a local spin to a
  Cartesian magnetic moment. Its columns can include the g tensor.
  A scalar frame multiplies the identity. The default is the identity.
- `angstrom_per_unit` gives the length of one model unit in Å. For positions
  already in Å, use `angstrom_per_unit=1`.
- `hkl_basis` sets the three conventional reciprocal basis vectors as rows in
  radians per model length. See [momentum coordinates](#momentum-coordinates).

Read the geometry from `cell.dim`, `cell.a1`, `cell.a2`, `cell.a3`,
`cell.vectors`, `cell.cartesian_positions`, `cell.frames`, `cell.reciprocal`,
`cell.volume`, `cell.angstrom_per_unit` and `cell.hkl_basis`. Unused direct axes are
`None`. The reciprocal basis has three rows even for a chain or layer.
The number of translations determines which directions repeat in
the [dipole sum](#dipoles-in-chains-layers-and-bulk).

### Neighbour shells

`cell.neighbours(shell=1)` and `sw.neighbours(cell, shell=1)` return one
distance shell, with one bond per reverse pair. Both accept the spelling
`neighbors`. Shell numbers run from 1 (nearest) through 100. Swim and
GLC share the Crystal Geometry search. The default in Swim groups
distances that differ from the shortest in a shell by **less than**
$10^{-12}$ model length units. Set `tolerance=1.e-8` to use GLC’s
default. An explicit tolerance includes the boundary, both for ties
and for excluding zero-length bonds. It must be positive, finite and
smaller than half the shortest primitive vector length.

```python
rectangle = sw.unit_cell([1, 0, 0], [0, 1 + 5.e-9, 0], sites=[[0, 0, 0]])
print(len(rectangle.neighbours()))                  # 1
print(len(rectangle.neighbours(tolerance=1.e-8)))  # 2
```

For the one-site square cell above, `cell.neighbours(1)` returns two bonds
along the square edges, each of length 1. `cell.neighbours(2)` returns
two diagonals of length $\sqrt{2}$. Each shell gives four directed exchanges
when added with the default `reverse=True`.

- `bond.i` and `bond.j` are zero-based site indices.
- `bond.shift` gives the three integer coefficients of the translation
  to the cell containing j. Only periodic directions can have nonzero shifts.
- `cell.delta(bond)` is the Cartesian displacement from i to the translated j.
  Its length includes all three components, including any height
  difference between sites in a layer.

A short bond can have a large shift. These primitive vectors describe
the same square lattice as above. The horizontal step is
$\mathbf a_1-7\mathbf a_2=(1,0,0)$.

```python
import swim as sw

skew = sw.unit_cell([1, 7, 0], [0, 1, 0], sites=[[0, 0, 0]])
square = sw.spin_model(skew)
for b in skew.neighbours():
    print(b.shift, skew.delta(b))
    square.add_exchange(b, -1.)
print(len(square.exchanges))  # 4
```

The shifts are `(0, 1, 0)` and `(-1, 7, 0)` up to reversal. The search
bounds the distance in Cartesian space, so it finds both unit steps.
The order and orientation of equal-length bonds can vary with the
basis, cell size or C++ standard library. For a sign-sensitive coupling
such as Dzyaloshinskii–Moriya exchange, specify the directed bond with
[`model.add_exchange(i, j, shift, exchange)`](#spin-models).
Reversing it swaps the sites, negates the shift and transposes the matrix.
See also [C++ shells and cutoffs](solver.md#neighbour-shells-and-cutoffs).

## Crystal symmetry

Use `sw.space_group` or `sw.layer_group` when you know the symmetry of
the lattice. Supply one site per Wyckoff orbit and one exchange tensor
per family of equivalent bonds. Call `c.model()` to pass the expanded
model to `sw.calculation`. To check parameters from a paper, start with
[an exchange matrix](symmetry.md#check-an-exchange-matrix-from-a-paper)
or [a g tensor](symmetry.md#check-a-g-tensor). See the
[symmetry guide](symmetry.md) for doublets, fitting, recovery and magnetic domains.

The [standard build](../spinwaves/README.md#installation) includes
`crystal-symmetry`. Use `sw.symmetry` through the usual `import swim as sw`.
Rebuild `spinwaves_python` when updating the native bindings.

### Choose a setting

```text
sw.symmetry.catalogue(number, *, dimension=3)
sw.space_group(number, **kwargs)
sw.layer_group(number, **kwargs)
sw.symmetry.crystal(dimension, number, *, origin=(0, 0, 0),
                    orientation=None, acute=False, spin_axes=None,
                    angstrom_per_unit=None, **params)
```

The two constructors select dimension 3 (space groups 1–230) or 2
(layer groups 1–80). Swim uses the standard Moyo settings. Look up a
group with `sw.symmetry.catalogue(227)` or read `c.info` on a crystal.
Use `.hm` for the symbol, `.hall` for the Hall number and `.parameters`
for the independent lattice parameters. For instance, space group 227
accepts `a` alone. Supply lengths in model units, `angstrom_per_unit` in Å per
model unit and angles `alpha`, `beta`, `gamma` in degrees.

- `c.conventional` and `c.vectors` hold the conventional and primitive
  lattice vectors as Cartesian rows. `orientation` right-multiplies the
  conventional rows by an orthogonal matrix. `acute=True` chooses a 60°
  primitive basis for a primitive hexagonal layer.
- `c.from_conventional` acts on a column of conventional fractional
  coordinates. Swim adds `origin` in primitive fractional coordinates.
  Only periodic components wrap. The height of a layer stays unwrapped.

### Sites and magnetic moments

```text
c.expand(letter, xyz=(0., 0., 0.))
c.add_orbit(letter, xyz=(0., 0., 0.), *, doublet=None, local_axes=None,
            g=None, spin_basis="solver", form=None)
c.moment_basis(site, *, spin_basis="solver", form=None)
c.unit_cell(*, hkl_basis=None, spin_basis="solver", primitive=False)
```

Choose a `.letter` from `c.info.positions`. For `16d` pass `"d"`.
`c.info.position("d")` gives the conventional multiplicity, coordinate
expression, site symmetry and available doublets. Pass free Wyckoff
parameters in the conventional `(x, y, z)` slots. If they reduce the
multiplicity, choose the corresponding special position.

`expand` previews sites with a primitive fractional `.position` and an
integer `.offset`. `add_orbit` appends them and returns their zero-based
indices. In the primitive cell, `cell.cartesian_positions` equals
`c.fractional_positions @ c.vectors`. A crystal built from a space or
layer group uses conventional reciprocal coordinates for `frame="hkl"`.
A recovered crystal keeps the input model's reciprocal labels.
Pass `hkl_basis` as three Cartesian reciprocal vectors in rows to
keep chemical momentum labels when the magnetic cell is larger.
`c.orbits` lists the seeds and `c.sites[i].orbit` points back to the
seed that generated site `i`.

By default a spin transforms as an axial vector. For a pseudospin,
pass the `.key` of a doublet from the chosen position's `.doublets`.
`.key` and `.label` use the same case-sensitive plain text. A plus sign
joins the two parts of a pair. Use `.kramers` to distinguish Kramers
and non-Kramers doublets.

```python
import swim as sw

c = sw.space_group(227)
print([d.key for d in c.info.position("d").doublets])  # ['G4g', 'G5g+G6g', 'Eg']
a = c.add_orbit("d", doublet="Eg")
b = c.add_orbit("c", doublet="G5g+G6g")
print(c.bond(a[0], b[0]).basis.labels)  # ['Jxx', 'Jxy']
```

On these sites, `G4g` is the conventional Kramers doublet, `G5g+G6g`
the dipolar–octupolar doublet and `Eg` the non-Kramers doublet.
If you enter an invalid key, Swim lists the choices for that site.
The website converts older keys when it opens a saved model.
In Python and C++, use the plain keys shown by the catalogue.

`local_axes` gives the right-handed orthonormal local triad as rows at the
reference site. The crystal-wide `spin_axes` gives the solver spin axes
as columns in laboratory coordinates. Choose the doublet explicitly
even when supplying axes.

`g` maps a spin or pseudospin to a magnetic moment. Pass a full 3 × 3
matrix at the first site, a dictionary of independent coefficients or a
flat sequence in `moment_basis(...).labels` order. A doublet's moment
matrix can be nonsymmetric. For a local 16d `G4g` doublet, the transverse
entries must agree.

```python
yb = sw.space_group(227)
yb.add_orbit("d", doublet="G4g", spin_basis="local",
             g=np.diag([4.17, 4.17, 2.14]))
print(yb.moment_basis(0, spin_basis="local"))
```

Here `g={"xx": 4.17, "zz": 2.14}` gives the same frames. To see the
allowed matrix before supplying values, add the orbit on a trial crystal
with `g=None`. Print the basis or call `basis.allowed_g()` for the text.
Use the same axes and `form` when adding the orbit on the final crystal.

In the default solver basis a full matrix maps solver spin components
to laboratory moments, exactly as in `c.frames[i]`. In local axes both
indices are local. Use real Cartesian entries or, with `form="spherical"`,
the full [ladder-operator matrix](#cartesian-and-spherical-components).
For a non-Kramers doublet at 16d only local zz survives.

```python
ising = sw.space_group(227)
ising.add_orbit("d", doublet="Eg", spin_basis="local", g={"zz": 6.})
print(ising.moment_basis(0, spin_basis="local").labels)  # ['zz']
```

Swim checks the matrix against site symmetry, the doublet action and
time reversal before adding any sites. An incompatible matrix raises
`ValueError` with the Wyckoff position, allowed form and failed relation.
See [g tensors in local axes](symmetry.md#check-a-g-tensor).
With `g=None`, a bare spin has unit response. For a doublet, Swim projects
the identity onto the allowed moment tensors.

`c.operations` gives the declared group actions. Each acts on a
primitive fractional column `p` as `op.w @ p + op.t`. `op.r` is the
Cartesian rotation, `op.sites[i]` the target site and cell shift, and
`op.spin[i]` the transformation of spin components. The expanded
Hamiltonian can have different symmetry once you add fields or set
some couplings to zero.

### Exchange tensors

```text
c.bond(i, j, shift=(0, 0, 0), *, spin_basis="solver", form=None)
c.add_exchange(i, j, shift=(0, 0, 0), *, coefficients=None, tensor=None,
               spin_basis="solver", form=None)
c.add_single_ion(i, tensor=None, *, coefficients=None, spin_basis="solver", form=None)
c.model(*, fields=None, order=None, hkl_basis=None, spin_basis="solver", primitive=False)
```

`c.bond` inspects the bond from site `i` to site `j` in cell `shift`,
an integer triple in the primitive basis. Use zero for the third
component in a layer. One distance shell can contain several bond
orbits. Print the bond to see the allowed matrix in the requested axes.
`bond.allowed_exchange()` returns the same text.

```python
compass = sw.layer_group(61)
compass.add_orbit("a")
unit = compass.unit_cell()
b = next(b for b in unit.neighbours(1) if np.allclose(abs(unit.delta(b)), [1, 0, 0]))
print(b.i, b.j, b.shift, unit.delta(b))
print(compass.bond(b.i, b.j, b.shift))
j, k = 1., 5.
compass.add_exchange(b.i, b.j, b.shift, tensor=np.diag([-j-k, -j, -j]))
```

The x bond couples the x components more strongly. A quarter turn
generates the y bond. The rows of `tensor` refer to site `i` and the
columns to the translated site `j`. If the listed bond points opposite
to the one in your source, transpose the source matrix before passing it.
See the [honeycomb example](symmetry.md#check-an-exchange-matrix-from-a-paper)
for a rejected matrix and an explicit fit.

Choose the input axes and components independently. These options apply
to `add_orbit`, `moment_basis`, `bond`, `add_exchange` and `add_single_ion`
for each call.

| Option | Meaning |
| --- | --- |
| `spin_basis="solver"` | Use the crystal's solver spin coordinates. This is the default. |
| `spin_basis="local"` | Use the local triad at each site. For a g tensor both indices use the site's local axes. |
| `form=None` | Keep the original symmetry labels in solver coordinates. In local coordinates use Cartesian components. |
| `form="cartesian"` | Name independent matrix entries such as `xx`, `xy` and `zz`. |
| `form="spherical"` | Name independent real and imaginary parts of ladder-operator coefficients. |

```python
bond = ising.add_exchange(
    0, 1, spin_basis="local", form="spherical", coefficients={"zz": -.10},
)
print(bond.basis.labels)  # ['zz', '+-', '++']
```

Supply one of the following inputs.

- `coefficients` accepts a dictionary of independent real entries or a
  sequence in `bond.basis.labels` order. Missing keys give zero. Unknown
  keys raise an error. The same convention applies to `g` and `evaluate`.
- `tensor` takes a full 3 × 3 matrix in the requested axes. Use a real
  Cartesian matrix by default or a complex coefficient matrix for
  `form="spherical"`. Swim converts it to Cartesian solver coordinates and
  checks the bond symmetry. For both exchange and g matrices, a relative
  mismatch above `1.e-10` in the Frobenius norm raises `ValueError`.
  Swim preserves accepted entries and adds no images on failure.

Inspect `c.bond(i, j, ...).basis.labels` before choosing components.
Site symmetry, time reversal, bond direction and the choice of axes
can all affect which entries are independent. `basis.tensors` holds one
Cartesian matrix per label. `basis.evaluate(values)` gives the reference
matrix and `bond.evaluate(values)` gives one per member of the orbit.
`basis.project(matrix)` fits coefficients by least squares. The matrix
returned by `evaluate` or passed to `project` is always Cartesian. Use
solver coordinates for exchange and lab coordinates for moments. For a
lab moment tensor `G` and solver-axis matrix `U`, the reference site's
exported frame is `G @ U`. Pass that frame to `g=` for a full matrix
in solver axes. With `spin_basis="solver"` and an explicit
`form`, the moment labels refer to this frame. The default `form=None`
keeps the original lab tensor labels.

`add_exchange` stores the orbit and returns it. Each member's `.link`
gives `i`, `j` and `shift`. In the order of `c.operations`,
`bond.member_index` identifies the image bond and `bond.reversed` records
whether its direction was reversed. Swim adds the transposed tensor for
each distinct reverse bond on export. Adding an equivalent bond twice
raises an error.

For [single-ion anisotropy](#single-ion-anisotropy), `c.add_single_ion`
expands one site's tensor K to all equivalent sites and returns the orbit.
Supply either `tensor` or `coefficients`. Inspect `c.bond(i, i).basis.labels`
with the same `spin_basis` and `form` to see the allowed coefficients of K.
The Cartesian tensor must be symmetric and obey the site symmetry.
See the [local-axis example](symmetry.md#single-ion-anisotropy).

`c.model()` returns a [spin model](#spin-models). Supply
`fields` and `order` separately as arrays of shape `(ns, 3)` in site order.
For a [recovered crystal](#recover-a-group-and-inspect-domains), both
`c.unit_cell()` and `c.model()` use the original input cell by default.
Pass `primitive=True` to work with the parent sites instead.

The default `spin_basis="solver"` keeps solver coordinates.
`c.unit_cell(spin_basis="local")` expresses the moment frames in each site's
local axes. `c.model(spin_basis="local")` also transforms every exchange matrix.
Supply `order` in the exported spin axes. Fields remain Cartesian.
An isotropic exchange stays exactly isotropic under a common rotation.
Different [endpoint rotations](symmetry.md#from-one-bond-to-all-its-images)
can give off-diagonal entries in the local basis.
Both methods accept the same `hkl_basis` override. Neither changes the crystal,
so `c.detect(order=...)` still expects the original solver axes.

### Cartesian and spherical components

```text
sw.symmetry.spherical(tensor)
sw.symmetry.cartesian(tensor)
sw.symmetry.exchange_basis(*, form="cartesian", left=None, right=None)
```

`spherical` converts a real Cartesian 3 × 3 matrix to the coefficients
of the spin products with row order `(+, -, z)` and column order
`(-, +, z)`. With $S^\pm=S^x\pm i S^y$, entry `[0, 0]` multiplies $S_i^+ S_j^-$.
`cartesian` inverts the conversion and rejects matrices that would give
complex Cartesian exchange. Neither function rotates the axes.

`exchange_basis` provides all nine real parameters without a crystal.
`left` and `right` are right-handed orthonormal triads as rows, each
defaulting to the identity. For Cartesian exchange `J` the labels describe
components of `left @ J @ right.T`. The returned basis evaluates back to
`J` in the original coordinates.

```python
free = sw.symmetry.exchange_basis(form="spherical")
j = free.evaluate({"+-": .5, "im_+-": .1, "zz": 1.})
np.testing.assert_allclose(j, [[1., .2, 0.], [-.2, 1., 0.], [0., 0., 1.]])
np.testing.assert_allclose(sw.symmetry.cartesian(sw.symmetry.spherical(j)), j)
```

See [signed components and bond phases](symmetry.md#signed-spherical-coefficients)
for the complete convention and a worked Er₂Ti₂O₇ example.

### Recover a group and inspect domains

Use `detect` to find the symmetries of the Hamiltonian in its applied
field. Use `recover` to turn an explicit model into an editable crystal.
For a measurement, choose the orientations with [Domains](#domains).

```text
sw.symmetry.detect(model, *, order=None, tolerance=1.e-7,
                   doublets=None, kramers=None, spin_axes=None)
c.detect(*, fields=None, order=None, tolerance=1.e-7)
sw.symmetry.recover(model, *, spin_axes=None, tolerance=1.e-8,
                    doublets=None, kramers=None)
```

Here the square lattice is written in a skew basis. The translation
`[1, -7, 0]` is one step along Cartesian x. Only two spatial operations
preserve the field, but the square parent still has layer group 61.

```python
skew = sw.unit_cell(a1=[1., 7., 0.], a2=[0., 1., 0.], sites=[[.137, -.205, 0.]])
sample = sw.spin_model(skew, fields=[[.1, .2, .3]])
sample.add_exchange(0, 0, [1, -7, 0], -1.)
sample.add_exchange(0, 0, [0, 1, 0], -1.)
orbit = sw.symmetry.detect(sample)
parent = sw.symmetry.recover(sample)
print(len(orbit.operations), parent.info.number)  # 2 61
```

`recover` fits sites, moment frames and paired directed exchanges. It
ignores fields and order. It looks for hidden translations and tries
different primitive bases and origins in standard settings. It can
return a subgroup or fail. See [Doublet search](#doublet-search) for
models with pseudospins.

- `parent.info`, `parent.sites`, `parent.frames`, `parent.bond` and
  `parent.add_exchange` refer to the primitive parent. Choose bonds
  from `parent.unit_cell(primitive=True).neighbours(1)`.
- `parent.input_sites[i]` gives the parent index of input site `i`.
  The integer rows of `parent.input_transform` express the input
  lattice vectors in parent translations.
- `parent.model(fields=sample.fields)` restores the input cell, site
  indices, directed bond shifts and reciprocal labels. If the input
  had an order, pass `order=sample.order` too. See the
  [K₂IrCl₆ example](symmetry.md#recover-the-cubic-parent).

`detect` uses the order to group equivalent orientations. It takes
`model.order` when present unless you supply `order`. For a crystal,
`sw.symmetry.detect(c, order=...)` calls `c.detect(order=...)`.
Use `c.detect(fields=..., order=...)` to include fields. The earlier
name `domain_orbit` remains an alias in both forms.

For [singular moment frames](symmetry.md#singular-moment-frames), Swim
needs the action on spin components that carry no moment. An ordinary
axial spin can use `c.detect` on its crystal. A declared doublet model
keeps this information in memory.

- `orbit.operations` contains one mapping per distinct spatial rotation,
  identity first. `orbit.translations` lists the chemical translations
  within the supplied cell. `orbit.chemical_vectors` gives the parent basis.
- `orbit.representatives` indexes `orbit.operations`, once per orientation
  of the supplied order modulo translations. Without an order the only
  representative is the identity.
- For a mapping `op`, `op.rotation` and `op.translation` act in Cartesian
  space. Site `i` maps to `op.sites[i].site` with integer cell shift
  `op.sites[i].shift`. Its spin becomes `op.spin[i] @ order[i]`.
  `orbit.zero_field` reports whether the effective fields vanish.

With an order, **both flags describe the mapping shown**, including
its translation. Swim prefers a mapping that preserves the order, then
one that reverses it, then the first valid Hamiltonian mapping.

| Question | Python |
| --- | --- |
| Does this mapping preserve the order? | `op.fixed` |
| Does this mapping give the time-reversed order? | `op.opposite` |
| Can this rotation reverse the order with any allowed translation? | `op.opposite_mapping is not None` |

When available, `op.opposite_mapping` gives the complete reversing
operation. Use its own `translation`, `sites` and `spin` together. It can
coincide with the primary mapping or use a different translation for
the same rotation. Without an order, `opposite_mapping` is `None` and
the flags carry no information about a spin pattern. See the
[K₂IrCl₆ example](symmetry.md#two-translations-for-one-rotation).

### Doublet search

For a model built directly from arrays, `detect` and `recover` assume
ordinary axial spins by default. If you declared a doublet, `c.model()`
keeps the declaration in memory, including for local spin coordinates,
`model.copy()` and `model.supercell(...)`. Swim checks the current
moment frames and exchange tensors each time. Saved numerical arrays
alone do not carry the declaration.

Try the [16d Ising model](#crystal-symmetry) from above.

```python
local_ising = ising.model(spin_basis="local", order=[[0, 0, 1]]*4)
fit = sw.symmetry.recover(local_ising)
print(fit.orbits[0].doublet)  # Eg
print(len(sw.symmetry.detect(local_ising).representatives))  # 2
```

To identify a doublet from tensors, use the same keywords on
`sw.symmetry.recover` or `sw.symmetry.detect`.

| Input | Effect |
| --- | --- |
| `doublets="auto"` | Search the catalogue for each orbit, reopening any declared choices. |
| `doublets={0: "Eg"}` | Fix the orbit containing input site 0. Search the remaining orbits. |
| `doublets={0: None}` | Require an ordinary axial spin on that orbit. |
| `kramers=True` or `False` | Restrict the candidates to Kramers or non-Kramers doublets. On a plain model this starts a search. On a declared model add `doublets="auto"` to reconsider the labels. |
| `spin_axes=rotation` | Supply the common solver axes as columns in laboratory coordinates. For a search on a plain model, use this with `doublets="auto"` or site choices. |

Use **zero-based input site indices**, even for a supercell. Each
choice applies to all equivalent sites. The search uses one fitted or
declared parent setting and the catalogue's pseudospin axes. It does
not optimize independent changes of pseudospin basis.

If several assignments fit, `ValueError` lists the viable choices by
orbit and gives one complete assignment. Couplings between orbits can
constrain their choices jointly. See [how to resolve an ambiguity](symmetry.md#which-doublet-fits).

On the website, [**Find doublets**](solver.md#find-doublets-on-the-website)
starts the same search as `doublets="auto"`. Selecting a key for a
representative site corresponds to passing a dictionary such as
`doublets={0: "Eg"}`.

### Magnetic supercells

```text
model.supercell(transform=None, *, q=None, axis=None, full_output=False)
```

Create a new spin model with a larger periodic cell. This requires the
native symmetry extension, including when you built `model` from arrays.
Choose exactly one of `transform` and `q`. The parent model stays unchanged.

For a square lattice with unit spacing, the Néel wavevector needs only
two sites. Both diagonal translations preserve the checkerboard pattern.
Two independent stripe wavevectors need four sites.

```python
square = sw.layer_group(61, a=1.)
square.add_orbit("a")
square.add_exchange(0, 0, [1, 0, 0], coefficients={"J": 1.})
parent = square.model(order=[[0, 0, 1]])
neel = parent.supercell(q=[.5, .5], axis=[1, 0, 0])

both = parent.supercell(q=[[.5, 0, 0], [0, .5, 0]])
print(len(neel.cell.sites), len(both.cell.sites))  # 2 4
```

**Specify the cell directly.** For d periodic axes, supply d positive
integer repeats or a nonsingular d × d integer matrix. Each row gives
one new direct vector in the parent lattice basis. You can also use
three repeats or a 3 × 3 matrix if unused axes stay unchanged.

```python
rectangle = parent.supercell([2, 3])
diagonal = parent.supercell([[1, 1], [-1, 1]])
print(diagonal.cell.vectors)  # rows (1, 1, 0) and (-1, 1, 0)
```

**Specify the periods.** Supply a commensurate `q` or one row per
wavevector in the parent model's `frame="hkl"` coordinates. Each row
has d or three components. Missing components are zero. The wavevectors
must lie along periodic directions. Swim finds the smallest number of
parent cells for which every new translation advances every wave by
a whole number of cycles. The basis of that lattice need not be unique.
Swim checks commensurability at the supplied precision, independently
of the calculation grid. Use `1/3` for a third instead of a short
decimal approximation. An unresolved period raises `ValueError`.

In the [FCC example](symmetry.md#type-iii-order-on-the-fcc-lattice),
`chemical.supercell(q=[1, 0, .5])` uses cubic coordinates. These match
**Conventional** on the website. Swim passes the equivalent **Primitive**
values `[1/4 3/4 1/2]` to the native symmetry library.

**Choose the spin directions.** In `neel`, a half turn about x takes
the second spin from +z to −z. With `axis=None`, the default, each copy
inherits the parent's order. All four spins in `both` therefore point
along +z until you assign `both.order`. An absent order stays absent.
All copies keep their fields, moment
frames and exchange tensors. Swim remaps bonds across boundaries and
keeps the length scale and `hkl_basis`.

**Start a spiral.** Supply one commensurate `q` and an `axis` when the
parent already has a unit spin on every site. The axis is a finite,
nonzero three-vector in **solver spin coordinates**. Swim normalizes it
and rotates all spins in each copy by the same right-handed angle,
$2\pi$ times that copy's phase in cycles. The parent sets the relative
directions of sites within a cell. The component along the axis stays
fixed, so a tilted spin gives a cone.

```python
tilted = parent.copy()
tilted.order = [[.6, 0, .8]]
cone = tilted.supercell(q=[1/3, 0, 0], axis=[0, 0, 1])
print(cone.order.round(4))
# [[ 0.6     0.      0.8   ]
#  [-0.3     0.5196  0.8   ]
#  [-0.3    -0.5196  0.8   ]]

half = tilted.supercell(q=[.5, 0, 0], axis=[0, 0, 1])
np.testing.assert_array_equal(half.order[1], [-.6, 0, .8])
```

For a spiral phase that exactly matches the double-precision value of
a multiple of 1/12 of a turn, Swim uses the known sine and cosine values.
This keeps the y component exactly zero in the half-turn above. A nearby
phase does not trigger the identity.

At period two, a $\pi$ rotation reverses only the perpendicular components.
In [notebook 02](../notebooks/02_square_field.ipynb) this keeps the
magnetization along the field.
When you generate spins from a single period-two **Ordering vector**
[on the website](solver.md#magnetic-supercells-on-the-website), Studio
reverses the whole spin. The [canted square example](solver.md#square-and-triangular-examples)
sets the two directions explicitly so both keep the same component along
the field.

[Notebook 03](../notebooks/03_triangular.ipynb) uses a three-site period
to build the triangular 120° state. For multiple wavevectors or a
prescribed transform, omit `axis` and set the desired order explicitly. See
[the chain example](../spinwaves/README.md#build-a-spiral-from-a-mode)
for choosing the rotation sense and checking stability.
For a common rotation that preserves the Hamiltonian, you can also
[keep the original cell](#rotating-frames).

**Inspect the mapping.** With `full_output=True`, the result has the
following attributes. Let m be the number of copies, n the number of
parent sites and k the number of supplied wavevectors.

| Attribute | Shape | Meaning |
| --- | --- | --- |
| `model` | spin model | The new model. This alone is returned by default. |
| `transform` | (3, 3) | Integer rows, padded with identity on inactive axes. The absolute determinant is m. |
| `translations` | (m, 3) | Representatives in parent lattice steps, starting with the zero translation. |
| `parent` | (m × n,) | Parent site index of each new site. All n sites of one copy precede the next copy. |
| `offsets` | (m × n, 3) | New-cell lattice steps subtracted to wrap each translated site into the new cell. |
| `phases` | (m, k) | Translation phases in cycles modulo one, with columns in input order. For an explicit transform k is zero. |

```python
layout = parent.supercell(q=[.5, .5, 0], full_output=True)
print(layout.phases[:, 0])  # [0.  0.5]
print(layout.parent)        # [0 0]
```

For one wavevector the copies follow increasing phase. Each phase
belongs to the translation of the entire parent cell and excludes the
position of the site within it. Multiply by $2\pi$ for radians. See
[type-III order on the FCC lattice](symmetry.md#type-iii-order-on-the-fcc-lattice)
for a four-site example and [the C++ convention](solver.md#magnetic-supercells)
for wavevectors in primitive reciprocal coordinates.

## Rotating frames

```text
model.rotating_frame(*, q, axis, frame="hkl")
sw.calculation(spiral, ..., spiral_q="exact")
```

Use one reference cell when a common spin rotation takes the order
from one cell to the next and preserves the Hamiltonian. A
[magnetic supercell](#magnetic-supercells) gives each copy independent
directions. A rotating frame keeps one direction per site in the original
cell and allows an incommensurate pitch.
On the website, open [Model → Lattice → Spiral](solver.md#spirals-on-the-website).
Compare the [single Cu site in Cs₂CuCl₄](symmetry.md#zigzag-exchange-in-a-copper-layer)
with the [four Cr sites in ZnCr₂Se₄](symmetry.md#two-third-neighbour-orbits).

### Specify the reference cell

```python
import swim as sw

cell = sw.unit_cell([1, 0, 0], sites=[[0, 0, 0], [.5, 0, 0]])
pair = sw.spin_model(cell, order=[[1, 0, 0], [0, 1, 0]])
spiral = pair.rotating_frame(q=[.25], axis=[0, 0, 1])
print(spiral.order_at([1]))
# [[ 0.  1.  0.]
#  [-1.  0.  0.]]
```

Here `order` gives the directions at the origin, +x and +y. Translation
by one cell rotates **both** by a right-handed quarter turn about +z.
The axial component stays fixed, so tilted spins trace cones.
If the order has phase $\mathbf k\cdot(\mathbf R+\mathbf r_a)+\phi_a$,
put $\mathbf k\cdot\mathbf r_a+\phi_a$ into the reference direction once.
Swim adds only the translation phase $\mathbf k\cdot\mathbf R$.

- `q` is one propagation vector. Supply three entries or one per
  periodic direction. The [frame](#momentum-coordinates) can be `"hkl"`
  (default, conventional for a symmetry model), `"primitive"` (turns per
  primitive translation), `"cartesian"` (radians per model length) or
  `"inverse_angstrom"` with a length calibration.
- `axis` is a nonzero three-vector in the supplied **solver spin axes**.
  Swim normalizes it. The same rotation must apply in these coordinates
  on every site. A physical rotation that requires different actions in
  different local or doublet bases is outside this interface.
- The method returns a new spin model. The original is unchanged.
  `spiral.rotation` records `q`, `frame` and `axis`. `spiral.copy()` keeps
  the rotation. `spiral.parent` gives an independent copy without it.
  Inspect the input bonds with `spiral.parent.exchanges`. Use the parent
  for a Luttinger–Tisza search, a supercell or a [GLC conversion](#models-from-glc).
  Direct conversion of the spiral would lose its twist and raises an error.

### Choose a pitch on a finite grid

`calc.requested_q` and `calc.effective_q` are three-component vectors in
the input frame, or `None` on an ordinary model. The grid stays periodic
in the rotating axes. If translation $i$ turns the spins by $u_i$ cycles,
crossing a box of length $L_i$ turns them by $L_i u_i$ cycles.

| `spiral_q` | What happens on changing the grid |
| --- | --- |
| `"exact"` (default) | Keep the requested pitch. A noninteger number of turns gives a twisted boundary in the laboratory. Energies, thermodynamics and local moments still work. A laboratory measurement raises if a required Fourier component is missing. |
| `"nearest"` | Choose a compatible pitch once for the **whole calculation**, including the Hamiltonian, order and observables. Each resize starts from the original request. |

`"nearest"` rounds each **primitive** component separately. On an oblique
lattice this need not give the closest Cartesian vector. Subtract an
integer to put the remainder in $(-1/2,1/2]$, round the remainder
times $L_i$ to the nearest integer with ties to even, divide by $L_i$
and restore the integer offset. Thus a request for 0.25 turns gives
0.2 on ten cells and 0.25 on twelve. The scattering vector Q is never
rounded by this option. For a size study at fixed pitch, choose compatible
sizes or keep `"exact"`.

`spiral.energy()`, `spiral.stability()` and `spiral.order_at(cell)` use
the **requested** pitch. Both `spiral.minimize()` and `sw.minimize(spiral)`
relax the reference directions at that fixed pitch.

In a calculation, `order="ansatz"` keeps the input directions at the
origin, even after rounding. Changing the pitch can leave a torque on
these spins. If preparation warns about a nonstationary order, check
the directions or use `order="minimize"` to relax them at the
**effective** pitch.

### Minimize a classical pitch

```text
spiral.minimize_pitch(*, spin=None, tol=1.e-10, max_iter=1000)
```

Use `spiral.minimize()` to relax the reference spins at a known pitch.
Use `spiral.minimize_pitch()` to vary the pitch and spins together.
The joint search starts from `spiral.rotation.q` and `spiral.order`.
Supply reference directions with at least one spin off the rotation
axis. The axis stays fixed and the Hamiltonian must allow continuous
spin rotations about it.

The search uses damped Newton steps in NumPy. `tol` sets the limit
on the largest component of the spin or pitch gradient relative to a
per-site energy scale. The pitch derivative here is per **radian**.
For higher precision, try `tol=1.e-13`. `max_iter` limits the steps.

After fixing the common spiral phase, Swim requires positive curvature
in the remaining reference directions and in the relaxed pitch.
This is a local test. Try several starting pitches for competing minima
and use [`calc.zero_modes()`](#zero-modes-and-pinning) to check other
momenta on the chosen grid.

`minimum = spiral.minimize_pitch()` returns a **new model**. Read
`minimum.rotation.q` in the input frame and `minimum.order` for the
reference directions. If you omit `spin`, the search uses `spiral.spin`
when set and $1/2$ otherwise. The result carries that length in
`minimum.spin`. Pass `minimum` directly to `sw.calculation`.

### Quantum pitch shift

```text
calc.quantum_pitch(*, order=1)
```

Estimate the propagation vector of a single spiral at zero temperature.
Start at the classical minimum and use `spiral_q="exact"`, the default.
Swim evaluates the energy derivatives **at the classical pitch**, on
the original grid. It needs no spin-wave spectra at neighbouring pitches.
The model, `calc.effective_q` and subsequent spectra stay unchanged.
The [derivation](quantum_pitch.md) follows the
[reference spins](quantum_pitch.md#relaxing-the-reference-spins),
[harmonic modes](quantum_pitch.md#harmonic-derivatives) and
[equal-time correlations](quantum_pitch.md#interaction-derivative)
through both orders. A [worked example](quantum_pitch.md#reconstruct-both-shifts-from-the-example)
reconstructs each shift from the returned derivatives.

- `order=1` gives the leading $1/S$ shift from the harmonic ground-state
  energy, including normal ordering. This also works with `linear=True`.
- `order=2` adds the $1/S^2$ shift. It includes the interaction gradient,
  the harmonic curvature and the third derivative of the classical
  energy. Use `linear=False` and `diagrams="auto"` or `"full"`. The
  interaction gradient uses equal-time correlations and can require a
  double grid sum.

Both shifts already include the spin factors for this calculation.
Each pitch or shift is a three-component vector in the input frame.

| Result | Meaning |
| --- | --- |
| `frame` | The pitch coordinates supplied to `rotating_frame`. |
| `classical_q` | The starting pitch. |
| `shift_1`, `shift_2` | Additive corrections. `shift_2` is `None` at first order. |
| `q` | `classical_q + shift_1`, plus `shift_2` at second order. |
| `pinning` | Numeric pinning used for the spin waves, including the resolved value of `"auto"`. |
| `stiffness` | Hessian of the classical energy after relaxing the reference directions. |
| `harmonic_gradient` | Gradient of the harmonic energy correction. |
| `harmonic_curvature` | Hessian of the harmonic correction, `None` at first order. |
| `interaction_gradient` | Gradient of the interaction correction, `None` at first order. |

The derivatives use energy per reference cell and **turns per primitive
translation**. For $d$ periodic directions, each gradient has $d$ entries
and each Hessian is $d \times d$. Swim fixes the rotation axis and one
common azimuth. Canting and relative phases can relax as the pitch varies.

**Check the starting state.** Use quantum statistics, `kbt=0` and no
quartic iteration.

- The classical energy must be stationary under both rotations of the
  reference spins and changes of pitch. [Minimizing the spins](#minimization)
  at fixed pitch only addresses the first condition. You can
  [optimize both](#minimize-a-classical-pitch) or supply a stationary
  spiral directly. See the [quarter-turn chain](../spinwaves/README.md#does-the-quantum-correction-change-the-pitch).
- The Hamiltonian must allow continuous spin rotations about the chosen
  axis. A discrete half-turn symmetry alone is insufficient. At least
  one spin must have a component perpendicular to the axis.
- The remaining reference directions and the relaxed pitch must have
  positive stiffness. Swim rejects negative unpinned modes on the grid.
  For zero modes, use positive [pinning](#zero-modes-and-pinning) or
  `pinning="auto"`. If `calc.pinning` is still zero, request a
  [field for a gap](#choose-a-field) with
  `calc.pinning_scale(require_gap=True)` and pass it to a new calculation.

**Cs₂CuCl₄.** In this [single layer](symmetry.md#zigzag-exchange-in-a-copper-layer)
the two primitive translations each advance by half a period along the
chain direction $b$. The first component of the conventional layer
vector is $q_b$. Each primitive component is $q_b/2$.

```python
import numpy as np
import swim as sw

half_c = 12.394 / (2 * 7.607)
layer = sw.spin_model([[.5, -half_c, 0], [.5, half_c, 0]], angstrom_per_unit=7.607)
layer.add_site([0, 0, 0], order=[1, 0, 0], frame=np.diag([2.08, 2.30, 2.20]))
layer.add_exchange(0, 0, [1, 1, 0], .374)
for shift in ([1, 0, 0], [0, 1, 0]):
    layer.add_exchange(0, 0, shift, [[.128, -.020, 0], [.020, .128, 0], [0, 0, .128]])

qb = .5532805259770576
cu_spiral = layer.rotating_frame(q=[qb, 0], axis=[0, 0, 1])
cu_calc = sw.calculation(cu_spiral, spin=.5, grid=12, pinning=5e-6, threads=1)

first = cu_calc.quantum_pitch()
second = cu_calc.quantum_pitch(order=2)
print(first.shift_1[0], second.shift_2[0])  # about -0.022899, -0.011413
print(first.q[0], second.q[0])              # about 0.530381, 0.518969
print(cu_calc.effective_q[0])               # still 0.5532805259770576

# Recover the leading shift in primitive coordinates.
du = np.linalg.solve(first.stiffness, -first.harmonic_gradient)
print(du.round(6))  # [-0.01145 -0.01145] in primitive turns
```

These are finite-grid estimates. Here the second shift is about half
as large as the first. Check the dependence on grid size and pinning
even if neither [warning](#pitch-shift-warnings) appears. Before using
an estimated pitch for a spectrum, prepare a new rotating frame and
check its order, stability and [laboratory sampling requirements](#laboratory-measurements).

To find the same classical minimum starting from a guess, reuse
`layer` above. This time both the input and the result use primitive
coordinates. Add the two components to recover $q_b$.

```python
seed = layer.rotating_frame(q=[.275, .275], frame="primitive", axis=[0, 0, 1])
minimum = seed.minimize_pitch(spin=.5)
print(sum(minimum.rotation.q[:2]))  # about 0.553280526
check = sw.calculation(minimum, grid=12, pinning=5e-6, threads=1)
print(sum(check.quantum_pitch().q[:2]))  # about 0.530381
```

#### Pitch shift warnings

`order=2` can return an estimate with a `RuntimeWarning`.

- **Very weak pinning.** With zero modes on the unpinned grid,
  cancellation can cost precision in the second shift. Repeat with
  larger pinning fields and finer grids. If the field is too small to
  resolve the zero modes, either order raises `ValueError`.
- **Second shift at least as large as the first.** Swim compares
  $\delta u_i^\mathsf{T} K\,\delta u_i$ for the two increments in
  primitive turns, with $K$ the relaxed classical `stiffness`. This
  gives more weight to changes along stiff directions. The warning
  ignores second shifts at the numerical noise floor. If the shifts
  remain comparable as you vary the grid and pinning, the expansion
  may be unreliable.

### Laboratory measurements

`calc.order_at(cell)` returns the prepared unit directions at an integer
primitive translation. `calc.site_averages(cell=...)` gives the ordered
spin and moment there, applying the moment map after the rotation.
Omitting `cell` in `site_averages` selects the origin.

For a spiral with angular wavevector $\mathbf k$, a laboratory operator
at $\mathbf Q$ can probe the periodic solver at $\mathbf Q$,
$\mathbf Q-\mathbf k$ and $\mathbf Q+\mathbf k$. These are the axial and
two circular components. Swim combines coincident amplitudes before
forming weights. A half turn has two distinct momenta and zero pitch has one.

- `run`, `static_structure_factor`, `first_moment`, `static_susceptibility`
  and `susceptibility` reconstruct laboratory tensors on the exact grid.
  Basis phases, neutron projection and form factors use the physical Q
  where applicable. Site blocks also include the spin rotation.
  With `moments=False` the spin still rotates, but the site map is omitted.
- `esr` checks only the components excited by the specified drive.
  With identity moment frames an axial drive needs only zero momentum.
  A transverse drive can require both shifted momenta. This is why
  `esr` can succeed when the full `susceptibility` tensor is unavailable.
- `harmonic_modes` and `harmonic_structure_factor` evaluate the bare
  response at continuous momenta. The band rows are grouped by rotating
  momentum. Each group contains one band per reference site.
- `quasiparticles`, `self_energy`, stability and transport refer to the
  periodic problem in rotating axes. A mode at one rotating momentum
  need not be the only line at the same laboratory Q.
- The [Raman operator](#harmonic-raman-scattering) uses the transformed
  exchange on each physical bond at zero rotating momentum.

### Saved spiral spectra

`job.summary()["rotation"]`, `cut.summary()["rotation"]` and
`cut.source["rotation"]` record `requested_q`, `effective_q`, `frame`,
`axis` and `spiral_q`. The plan's `solver_points` counts the rotating
momenta evaluated for each distinct grid point. A saved result's
`spin_model()` restores the original pitch request. Rebuilding the
calculation with `spiral_q="nearest"` on a different grid can change the
effective pitch.

For a full, unaveraged spectrum with a nonzero twist per primitive cell,
read `cut.array("rotation_shifts")`. Subtract each row from the external
grid index before wrapping. The usual order is $\mathbf Q$,
$\mathbf Q-\mathbf k$, $\mathbf Q+\mathbf k$. A half turn combines the last
two shifts. A site frame can also remove a shifted component entirely.
Read the saved rows to see which terms contributed.

- `en0`, `sigma_re` and `sigma_im` concatenate the bands in this order.
  `en2_min` and `en2_max` give the outer limits across all these momenta.
- `cut.array("sector_dos")` keeps one two-magnon histogram per row of
  `rotation_shifts` at each sample. Use this array in place of `cut.dos()`.
  These histograms count states. They carry no laboratory matrix elements.

### Conditions and limits

For each primitive translation, the rotation must preserve the exchange
matrices, single-ion tensors and effective fields. The field to test is
$g_a^{\mathsf T} B_a$, where $B_a$ is the stored `model.fields[a]`.
Swim combines repeated entries on the same directed bond before checking
it. A half turn can preserve a tensor that a general rotation would change.
An anisotropic moment map is allowed if the Hamiltonian passes. Swim
reports incompatible terms during preparation. It never fits them to
the requested symmetry.

The transformation precedes the spin expansion. The ordinary nonlinear
calculation retains the allowed cubic and quartic terms. Linear and
self-consistent quartic calculations keep their usual approximations.
Ewald dipoles and nested rotating frames are unsupported. For a nontrivial
rotation, calculate one domain at a time and leave `symmetry_reuse` off.
Symmetry searches and little-group labels for the rotating state are
unavailable.

See the [worked chain](../spinwaves/README.md#calculate-a-spiral-in-one-cell),
[normalization](normalization.md#rotating-frames), [native projection](solver.md#rotating-frames)
and [derivation](rotating_frame.md).

## Spin models

```text
sw.spin_model(cell, *, fields=None, order=None)
sw.spin_model(vectors, *, angstrom_per_unit=None, hkl_basis=None)
model.add_site(position, *, order=None, frame=1.0, field=(0, 0, 0))
model.add_exchange(bond, exchange, *, reverse=True)
model.add_exchange(bonds, exchange, *, reverse=True)
model.add_exchange(i, j, shift, exchange, *, reverse=True)
model.add_single_ion(i, tensor)
model.copy()
```

Use [`model.supercell`](#magnetic-supercells) to repeat a model by
integer translations or by one or more ordering wavevectors.

`sw.model` is an alias for `sw.spin_model`. The first form copies a cell.
The second starts with an empty cell. When adding sites individually,
supply an order for every site or assign the full array afterwards.

- `model.fields` contains one [laboratory field](#magnetic-fields) per
  site in energy units before applying the moment frame. The default is zero.
- `model.order` contains one **unit vector in local spin coordinates** per
  site. Set the spin length separately.
- `model.spin` is an optional default length. It starts at `None` for
  ordinary Swim models and at the source spin for [GLC imports](#models-from-glc).
  An explicit `spin=` on a calculation, energy, minimization or stability
  check takes precedence. If both are unset, Swim uses ½.
- The fields and order arrays have shape `(n, 3)` when supplied. Assign the complete array
  to change it. The getters return copies. Use `model.copy()` for an
  independent model and `model.cell` for a copy of its cell. Read the
  supplied length scale and conventional basis from `model.angstrom_per_unit` and
  `model.hkl_basis`.

For isotropic exchange, give a scalar J. Positive J favours antiparallel
spins. Use `model.add_exchange(cell.neighbours(), -1.)` to add the same
scalar on a whole shell. A list or generator of Swim bonds works too.
The call validates the collection before inserting any terms. Each
occurrence counts, including repeats, just as in a loop.

For anisotropic exchange, give a real 3 × 3 matrix on **one directed bond**
at a time, or use a symmetry orbit. The matrix is in the local
spin bases at i and j. The default adds the reverse term with translation
`-shift` and matrix `exchange.T`. On-site terms appear once. Use
`reverse=False` when entering both directions yourself. Unused translation
components must be zero.

`model.exchanges` lists the directed terms as `(i, j, shift, exchange)`.
For the square lattice above, two bonds give four directed terms.
To check which symmetry constraints fit a cell and its exchanges in the
browser, see [Edit a model and restore symmetry](solver.md#edit-a-model-and-restore-symmetry).

### Models from GLC

Use the two Python packages in the same process with versions that
provide the following methods. Rebuild the Swim Python modules after
updating. GLC is optional for all other Swim calculations.

```text
sw.spin_model.from_glc(model, *, order=None, angstrom_per_unit=None, hkl_basis=None)
glc.model.from_swim(model, *, spin)
```

Both methods copy the **explicit bilinear Hamiltonian**. See the
[spin-3/2 chain](../spinwaves/README.md#using-a-glc-model) for a round trip.

- **Into Swim.** The GLC model supplies `spin_model_data()`. It must
  describe ordinary quantum spins of one length, with real two-site
  exchange and laboratory fields. The returned Swim model keeps that
  length in `model.spin`. Copies, supercells and saved model recipes
  retain it. Supply `order` here or later, or use `order="minimize"`
  on the calculation. No direction is inferred.
- **Into GLC.** Pass the physical spin explicitly, e.g.
  `glc.model.from_swim(model, spin=1.5)`. GLC requires a positive integer
  or half-integer. For an imported model use `spin=model.spin` to
  preserve it. If you overrode the spin in a calculation, use
  `spin=calc.settings["spin"]` to match that calculation.
- **Fields.** GLC's site field overrides its global field. The conversion
  multiplies the chosen vector by `mu_b` once and copies the g matrix to
  the Swim frame. Going back sets `mu_b=1` and stores per-site field
  energies. Singular and nonsymmetric frames work. Each solver applies
  the transpose of its frame once.
- **Bonds.** The converters use the recorded links, independent of
  neighbour order or tolerance. GLC stores one tensor per physical bond.
  Swim stores both directions. On export to GLC, repeated directed
  terms are summed before checking each reverse against the transpose.
  A missing partner or a mismatch larger than $10^{-11}$ times the
  smaller Frobenius norm raises an error. For an accepted pair the
  physical tensor is the half-sum after transposing the reverse.
  A link from a site to its translated copy is valid.
- **Limits.** Zero-shift self interactions, on-site terms, mixed spins,
  classical GLC spaces, blocks and general operator products are outside
  this conversion. Inputs convert to binary64. The `from_glc` importer
  requires chains along x and layers in xy. Sites keep their full
  Cartesian heights. Order,
  site labels, symmetry declarations, measurement settings, length scale
  and custom reciprocal basis do not travel through GLC. Restore the
  last two with `angstrom_per_unit` and `hkl_basis` where needed.

### Magnetic fields

The [website](solver.md#set-a-magnetic-field) defaults to tesla.
Choose [Units](solver.md#project-units) to change the display. In Python,
supply the laboratory vector $\mu_{\mathrm B}\mathbf B$ in the same
energy units as the exchange. At site `i` the solver uses
`F.T @ model.fields[i]`, where `F = model.cell.frames[i]` maps the
spin to a laboratory moment. The Zeeman energy at that site is
$-\mu_{\mathrm B}\mathbf B^{\mathsf T}F\mathbf S_i$.
Put the g tensor in the frame. Keep the field in laboratory axes even
when you use `spin_basis="local"`.

For example, a 5 T field along z gives a 0.5788382 meV gap for an
isolated spin with isotropic $g=2$.

```python
mu_b = 0.05788382  # meV/T
field_tesla = np.array([[0., 0., 5.]])
chain = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]], frames=[2 * np.eye(3)])
polarized = sw.spin_model(chain, fields=mu_b * field_tesla, order=[[0, 0, 1]])
print(f"{polarized.fields[0, 2]:.7f}")  # 0.2894191 meV
pole = sw.calculation(polarized, grid=1).harmonic_modes([0, 0, 0])
np.testing.assert_allclose(pole.energies, [0.5788382])
```

The project JSON stores the converted field energies. Divide
`model.fields` by `mu_b` to recover the applied fields in tesla.
For an isotropic ion at fixed Zeeman energy h, enter `h / (g * mu_b)`
when the website's field unit is T.

## Single-ion anisotropy

`model.add_single_ion(i, tensor)` adds $\mathbf S_i^{\mathsf T}K\mathbf S_i$ at site `i`. Supply K as
a finite real symmetric 3 × 3 matrix in the site's input spin axes.
For example, negative $K_{zz}$ favours alignment along z. Set the spin length
on the calculation. The default is ½.

```python
ion = sw.spin_model(
    sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]]),
    fields=[[0, 0, 1.6]], order=[[0, 0, 1]],
)
ion.add_single_ion(0, np.diag([0, 0, -.18]))
single = sw.calculation(ion, spin=1.5, grid=1)
gap = single.quasiparticles([0, 0, 0])
np.testing.assert_allclose(gap.reference_energies, [2.14])
np.testing.assert_allclose(gap.energies, [1.96])
```

Here the exact levels are $E(m)=K_{zz}m^2-hm$. The first spin flip costs
$E(S-1)-E(S)=h-(2S-1)K_{zz}$. The harmonic energy is $h-2SK_{zz}$.
Normal ordering supplies the remaining $K_{zz}$ in the nonlinear result.
Even when `single.diagram_path` reports `"harmonic"`, this static shift
survives. See the [C++ example and approximation orders](solver.md#single-ion-anisotropy).
You can also [run this example on the website](solver.md#set-single-ion-anisotropy).

The directed exchange sum has a factor of ½. The call stores **one**
entry with matrix 2K, equivalent to `model.add_exchange(i, i, [0, 0, 0], 2*K)`.
Use either call once. Existing saved exchange lists keep their convention.
A nonzero translation couples distinct spins even if it wraps to the same
index on a finite grid. To apply K to a whole symmetry orbit use
[`c.add_single_ion`](#exchange-tensors).

**Quantum spin ½.** A symmetric K gives only the constant tr(K)/4.
Omit this term in a spin-½ doublet model. Swim uses a large-S expansion
at fixed order and does not impose this identity on general tensors.

## Minimization

```text
model.energy(order=None, *, spin=None, dipolar=False,
             ewald_lambda=None, ewald_cutoff=8)
model.minimize(order=None, *, spin=None, starts=1, seed=0,
               tol=1e-14, max_iter=10000, dipolar=False,
               ewald_lambda=None, ewald_cutoff=8, full_output=False)
```

`model.energy()` returns the classical energy of `model.order` per supplied
cell. Pass an array to evaluate a different order. Both CPU and CUDA builds
include `model.minimize`, also available as `sw.minimize(model, ...)`.
Both energy and minimization include single-ion terms and, with
`dipolar=True`, [Ewald dipoles](#dipoles-in-chains-layers-and-bulk).
The minimizer uses conjugate gradients
on unit spins and checks the constrained Hessian within the supplied cell.
On a rotating frame it keeps the pitch fixed. To adjust the pitch and
order together, use [`spiral.minimize_pitch()`](#minimize-a-classical-pitch).

Try the [square ferromagnet](#first-calculation) with its spin pointing
against the field. The torque vanishes, but tilting the spin lowers the
energy. The minimizer detects the negative curvature and leaves this
stationary point.

```python
best = model.minimize([[0, 0, -1]], full_output=True)
print(best.initial_energy, best.energy)             # -0.25, -0.75 meV per cell
print(best.converged, best.escapes, best.unstable)  # True, 1, False
```

The first trial uses the supplied directions. If you omit `order`, it
uses `model.order` when available and a random start otherwise. `starts`
counts this trial and any additional random starts. Both `starts` and
`max_iter` must be positive integers. A fixed `seed`
reproduces the random starts. The path to a minimum can change between
solver versions. Swim selects the lowest-energy converged trial and keeps
the first in a tie within roundoff. If none converge, it selects the
lowest-energy trial.

By default you get an `(n, 3)` array of unit directions and a
`RuntimeWarning` if no trial converges. With `full_output=True`, check
`converged` before using the order. The diagnostics describe the selected trial,
except for `initial_energy`.

| Attribute | Meaning |
| --- | --- |
| `order`, `start` | Final directions and zero-based trial index |
| `initial_energy` | Energy per cell at the start of trial 0, even if a later trial wins |
| `energy` | Final classical energy per cell of the selected trial |
| `iterations` | Number of steps taken, with `max_iter` applied per trial |
| `max_torque` | Largest torque magnitude over the sites |
| `residual` | Largest ratio of a site's torque magnitude to its field and coupling scale |
| `escapes` | Number of successful downhill steps out of stationary points |
| `unstable` | The fixed-cell stability check left an instability unresolved |
| `converged` | The residual reached `tol` and the fixed-cell stability check passed |

A trial that runs out of iterations before reaching the torque tolerance
can have both `converged=False` and `unstable=False`. Swim also probes
flat directions for a decrease in energy. These checks can miss
higher-order instabilities and cannot establish a global minimum.
For a longer period, build a
[magnetic supercell](#magnetic-supercells) first. Use
[`model.stability`](#ordering-wavevectors-and-stability) to check other
wavevectors.

The input model stays unchanged. Pass `order=best.order` to
`sw.calculation` or assign `model.order = best.order`. Match `spin` and
the dipolar settings when comparing energies and spectra.

## Ordering wavevectors and stability

Use `luttinger_tisza` to find candidate ordering wavevectors at zero
effective field. Use `stability` to check a particular periodic order,
including in a field. Both calls work directly on the spin model and
leave its order unchanged. The [C++ guide](solver.md#ordering-wavevectors-and-stability)
shows the corresponding free functions. To include interaction corrections
at selected momenta, use [`calc.stability`](#static-stiffness).

```text
model.luttinger_tisza(q=None, *, grid=None, frame="hkl", threads=1,
                      vectors=True, dipolar=False, ewald_lambda=None,
                      ewald_cutoff=8, approach=None)
model.stability(order=None, *, q=None, grid=None, frame="hkl", spin=None,
                threads=1, vectors=True, dipolar=False, ewald_lambda=None,
                ewald_cutoff=8, approach=None)
model.luttinger_tisza_minimum(*, grid=16, starts=8, threads=1)
```

For the first two methods, choose how to sample momentum.

- Omit `q` to sample the full unshifted reciprocal cell, including $\Gamma$.
  The default is 32 points along each periodic direction. Set `grid`
  to a single size or a tuple of lengths.
- Supply `q` to evaluate arbitrary continuous momenta directly. Omit
  `grid`. For d periodic directions use shape `(..., d)` or `(..., 3)`.
  A single vector gives one point. For `model.stability` always write
  `q=`, since the first positional argument is the order.
- With explicit momenta, `frame="hkl"` uses the model's reciprocal
  coordinates, `"primitive"` uses primitive reciprocal coefficients
  and `"cartesian"` uses radians per model length. Short vectors use
  the first d basis rows. Use all three components for a tilted plane.

With `dipolar=True` in **3D**, any request containing a zone centre,
including a reciprocal image of $\Gamma$, needs a nonzero **Cartesian**
`approach` even when `q` is in another frame. Chains and layers have
a [unique limit](#dipoles-in-chains-layers-and-bulk). Omit `ewald_lambda`
to use the automatic splitting for the cell. All three methods run on the CPU.

### Find a wavevector

Here is a square antiferromagnet with unit nearest-neighbour exchange.

```python
unit = sw.unit_cell(a1=[1, 0, 0], a2=[0, 1, 0], sites=[[0, 0, 0]])
af = sw.spin_model(unit)
for link in unit.neighbours():
    af.add_exchange(link, 1.)

lt = af.luttinger_tisza(grid=(6, 8))
print(lt.minimum)  # -4.0
print(lt.minima)   # [[0.5 0.5 0. ]]
np.testing.assert_allclose(lt.matrix[3, 4], -4*np.eye(3))
```

The Luttinger–Tisza kernel is the Fourier transform of the exchange,
including dipoles when enabled, with no factor of $S^2$. It requires
`model.cell.frames[i].T @ model.fields[i]` to vanish on every site.
You can run it before specifying an order. A physical spin state must
satisfy the length constraint **on every site**. This may require a
combination of modes. Swim leaves that choice to you.

`minima` lists the sampled wavevectors in the model's `hkl` coordinates.
Check different grid sizes before choosing a period. For a commensurate
candidate you can pass a row to [`model.supercell(q=...)`](#magnetic-supercells).
The [spiral example](../spinwaves/README.md#build-a-spiral-from-a-mode)
shows how to interpret a complex eigenvector.

### Evaluate between grid points

The square model above has six grid points along the first direction.
Evaluate a pair of momenta between them and pass the returned Cartesian
coordinates directly to the classical stability calculation.

```python
probe = af.luttinger_tisza([[.25, .5], [-.25, .5]], frame="primitive")
curvature = af.stability([[0, 0, 1]], q=probe.q, frame="cartesian", spin=.5)
np.testing.assert_allclose(probe.eigenvalues[:, 0], [-2., -2.])
np.testing.assert_allclose(curvature.eigenvalues[:, 0], [-1.5, -1.5])
```

These are independent evaluations at the supplied momenta.
[`calc.stability`](#static-stiffness) still requires exact grid points
at every level.

### Refine an ordering wavevector

Use `model.luttinger_tisza_minimum()` for **finite-range exchange at
zero effective field**. For example, an antiferromagnetic $J_1\text{–}J_2$ chain
can have an incommensurate minimum when $J_2>J_1/4$. The two symmetry-related
solutions obey $\cos(2\pi h)=-J_1/(4J_2)$.

```python
j1, j2 = 1., .61
chain_cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
frustrated = sw.spin_model(chain_cell)
frustrated.add_exchange(0, 0, [1, 0, 0], j1)
frustrated.add_exchange(0, 0, [2, 0, 0], j2)

coarse = frustrated.luttinger_tisza(grid=11)
refined = frustrated.luttinger_tisza_minimum(grid=11)
print(coarse.minimum, refined.minimum)  # about -1.48335, -1.62984
h = refined.hkl[0]
np.testing.assert_allclose(np.cos(2*np.pi*h), -j1/(4*j2), atol=1.e-12, rtol=0.)
```

The result is an [`order_spectrum`](#read-the-modes) at one refined
candidate, here h ≈ 0.317207 or 0.682793. Read `refined.hkl` for the
wavevector, `refined.minimum` for the kernel eigenvalue and
`refined.distortions[0]` for a lowest-mode spin pattern. The eigenvectors
have unit norm overall. You still need to satisfy the spin length on
each site.

The search uses CPU threads for the starting grid (default 16 per
direction). SciPy refines up to `starts` sampled local minima (default
8) with Nelder–Mead in periodic primitive coordinates, then tries a
Hellmann–Feynman derivative step to improve the best wavevector. This
search excludes Ewald dipoles. A finite starting grid can miss a deeper
minimum. Compare several grid sizes and values of `starts`.

The refined wavevector can be incommensurate. Use it directly in
`model.luttinger_tisza(refined.hkl)`. For an allowed common rotation,
use it as the pitch of a [rotating frame](#rotating-frames). Only pass
it to `supercell` when you have established a commensurate period, as in the
[triangular example](../spinwaves/README.md#find-the-triangular-order).

### Check an order

Supply one unit vector per site in solver spin coordinates or omit
`order` to test `model.order`. The calculation accepts zero and negative
curvatures. It does not require a positive-definite spin-wave problem.

```python
trial = af.stability([[0, 0, 1]], grid=(6, 8), spin=.5, vectors=False)
print(trial.max_torque, trial.minimum)  # 0.0 -2.0
print(trial.minima)                     # [[0.5 0.5 0. ]]
```

Check `max_torque` first. A nonzero value beyond numerical error means
the order is not stationary. Here the aligned spins are stationary, but
the negative curvature at (½, ½, 0) identifies a direction that lowers
the energy. A positive minimum indicates local stability against the
sampled fluctuations. A zero mode can reflect a continuous symmetry
or require a higher-order check. This test cannot establish a global
minimum.

`stability` diagonalizes the constrained classical energy Hessian for
small angular changes of unit spins. Exchange contributes with $S^2$ and
the field with S. At a stationary order this is S times the unpinned
harmonic stiffness. The eigenvalues are energy curvatures. For magnon
energies use [`calc.harmonic_modes`](#harmonic-modes-and-equal-time-correlations).

### Read the modes

All three methods return an `order_spectrum`. Write G for the active
grid lengths or the leading shape of the supplied momenta. G is empty
for one vector or one refined minimum. For $n$ sites and b modes, the
result's `level` identifies the component order.

- `"luttinger_tisza"` gives $b=3n$ in site order $(x_1,y_1,z_1,x_2,\ldots)$.
- `"classical"` gives $b=2n$ in transverse order $(x_1,\ldots,x_n,y_1,\ldots,y_n)$.

| Attribute | Shape or meaning |
| --- | --- |
| `q`, `hkl` | `(*G, 3)`, Cartesian radians per model length and model reciprocal coordinates respectively |
| `eigenvalues` | `(*G, b)`, increasing at each momentum |
| `minimum`, `minima` | Smallest eigenvalue and one `hkl` row per minimizing input point, including sampled symmetry partners within $10^{-10}$ times the largest absolute eigenvalue |
| `eigenvectors` | `(*G, b, b)`, one normalized complex **row** per mode |
| `matrix` | `(*G, b, b)`, Hermitian kernel or Hessian reconstructed from the eigenpairs |
| `axes` | `(2*n, 3)`, transverse unit vectors in solver coordinates, all x rows then all y rows |
| `torque`, `max_torque` | `(n, 3)`, direction crossed with the energy gradient at each site, and the largest site norm |
| `distortions` | `(*G, b, n, 3)`, complex spin amplitudes in solver axes, transverse to the order for stability |
| `moments` | Same shape, with each site's moment frame applied, including its g tensor |

`axes`, `torque` and `max_torque` are `None` for Luttinger–Tisza.
The refined minimum includes eigenvectors. For the two scan methods,
set `vectors=False` to save memory.
Then `eigenvectors` is `None` and `matrix`, `distortions`, `moments`
and `project` require rerunning with vectors.

For cell translation R the Fourier factor is $\exp(+i\mathbf q\cdot\mathbf R)$. It excludes
the site position inside the cell. `result.project(patterns)` returns
one squared overlap per mode, shaped like `eigenvalues`. Supply a
`(n, 3)` spin pattern or a stack `(p, n, 3)` in solver coordinates.
Use finite patterns with at least one nonzero component. The projection
uses their span, so repeated patterns count only once.
Sum over degenerate modes to remove dependence on the chosen eigenvectors.

```python
weights = lt.project([[0, 0, 1]])
print(round(float(weights[3, 4].sum()), 6))  # 1.0 across three degenerate modes
```

## Static stiffness

```text
calc.stability(q, *, level=None, frame="hkl", approach=None)
```

Use this to find which transverse spin pattern softens and how interactions
affect it. For the moment response use [`calc.static_susceptibility`](#static-susceptibility)
in equilibrium or [`calc.susceptibility`](#dynamic-susceptibility) for an oscillating field.
Start with `calc` and `line` from the [first calculation](#first-calculation).
See [the C++ API](solver.md#static-stiffness) for the single-point call.

```python
stiffness = calc.stability(line)
print(stiffness.level, stiffness.eigenvalues.shape)  # dressed (10, 2)
print(stiffness.minima)                             # [[0. 0. 0.]]
print(stiffness.distortions[0, 0].shape)           # (1, 3), first point and mode
```

Supply one momentum, an array of shape `(..., 3)` or a point, path,
plane or volume. The [periodic components](#momentum-coordinates) of
every momentum must lie on the grid, including for `level="harmonic"`.
The minimum is over the requested momenta only. For arrays, `approach` uses the same [frame](#momentum-coordinates)
as `q`. For geometries supply `frame` and `approach` on the geometry itself.
Paths use the segment direction. Only 3D dipolar zone centres need
a nonzero approach. Check Ewald cutoff convergence when comparing
reciprocal images of q and −q.

| Calculation | Default with `level=None` | Available levels |
| --- | --- | --- |
| `linear=True` | `"harmonic"` | Harmonic only |
| Ordinary nonlinear | `"dressed"` | Harmonic, quartic, dressed |
| Quartic without a one-loop pass | `"quartic"` | Harmonic, quartic, dressed |
| Quartic with `corrections="one_loop"` | `"dressed"` | Harmonic, quartic, dressed |

- `"harmonic"` uses the original quadratic Hamiltonian, including any
  pinning. It works at a saddle or a zero mode, even before quartic
  iteration. With zero pinning, multiply its `matrix` by S to compare
  with the angular Hessian from [`model.stability`](#check-an-order).
- `"quartic"` on an ordinary nonlinear calculation adds the $H_4$ correction
  once. `"dressed"` also includes the cubic bubble and tadpole where active.
  Both require a usable harmonic reference on the internal grid.
- With `self_consistent="quartic"`, `level="quartic"` tests the accepted
  reference, including any iterated tadpole. With
  [`corrections="one_loop"`](#one-loop-response-on-a-quartic-reference),
  `level="dressed"` also includes the remaining static self-energy at
  zero frequency. Without the extra pass the two levels agree.

The returned [`order_spectrum`](#read-the-modes) has one momentum axis
per input dimension before the mode axes. A single point has none.
For $n$ sites, `nambu` holds the $2n\times 2n$ static inverse response $-G(0)^{-1}$
in the $(a_{\mathbf q}, a^\dagger_{-\mathbf q})$ basis. `matrix` gives the same stiffness in transverse
axes, all x then all y. Swim solves an ordinary Hermitian eigenproblem.
The 2n eigenvalues are stiffnesses in energy units. For magnon energies
and widths use [`calc.quasiparticles`](#energies-and-linewidths).

The response uses zero Matsubara frequency, including the derivative
limit for degenerate thermal terms. It is independent of `delta`.
A negative eigenvalue signals an instability within the chosen
approximation. Check the grid and stationarity separately. `torque` and
`max_torque` are `None` here. Use `model.stability` to check the classical
torque. The model methods leave `nambu` set to `None`.
The [Yb₂Ti₂O₇ example](../spinwaves/README.md#which-mode-softens)
compares all three levels and identifies the soft pattern.

## Symmetry sectors

```text
result.sectors(index=(), *, operations=())
```

Call `sectors` on the result of `model.luttinger_tisza`,
`model.luttinger_tisza_minimum`, `model.stability` or `calc.stability`.
It requires eigenvectors and the native symmetry extension. Omit
`index` for a single point. For a scan, select one
momentum by **array position**, for example `stiffness.sectors((0,))`
on the path above or `lt.sectors((3, 4))` on the square grid.

Each returned sector collects every copy of one irreducible representation
of the Hamiltonian's unitary little group. The group preserves the
supplied translation lattice and the selected wavevector modulo a
reciprocal vector. It includes allowed translations inside the cell.
The chosen order can break some of these symmetries, so one transverse
mode can have weight in several sectors.

| Sector attribute | Meaning |
| --- | --- |
| `dimension`, `multiplicity` | Dimension of one representation and number of copies in the full 3n spin space |
| `basis` | Orthonormal spin patterns of shape `(dimension*multiplicity, n, 3)` in solver axes |
| `weights` | Squared projection onto the sector for each mode at the selected point. The weights sum to one across sectors for each mode. |
| `operations`, `characters` | Ordered operations and the character of one copy for each operation |

Identify a sector by its characters or by comparing `weights` with
`result.project(patterns)` at that point. The sector list has no fixed
label order. For singular moment frames pass compatible site actions in
the model's solver axes. See [declared operations and translation phases](symmetry.md#little-groups-and-spin-patterns).

## Calculation settings

```text
sw.calculation(model, *, grid=32, spin=None, order="ansatz",
               energy=(0.0, 2.0), bins=1024, delta=0.001,
               supersample=2, threads=8, use_gpu=None,
               build_dir=None, dipolar=False, pinning=0.0,
               solver=None, kbt=0.0, diagrams="auto",
               linear=False, self_consistent=None, statistics="quantum",
               broadening="legacy", refine_green=False, spiral_q="exact",
               vertex_product=False, corrections="auto", tadpole="auto",
               order_approach=None)
```

A calculation copies its model. Create a new calculation after changing
the Hamiltonian, order, grid, temperature, statistics or broadening.

- **Spin.** An explicit `spin` overrides [the model default](#spin-models).
  The usual fallback is ½. `calc.settings["spin"]` gives the length in use.
- **Grid.** One integer repeats in every active direction. In 2D,
  `grid=32` gives `calc.grid == (32, 32, 1)`. Use `grid=(32, 24)` for
  different lengths or `(32, 24, 8)` in 3D. Inactive lengths must be 1.
  Internal sums use the full unshifted periodic grid, including $\Gamma$ and
  any other soft points.
- **Spiral pitch.** On a [rotating frame](#rotating-frames), `spiral_q="exact"`
  keeps the input pitch. `"nearest"` adjusts it to the grid before preparing
  the order. Inspect `calc.requested_q` and `calc.effective_q`.
- **Order.** `"ansatz"` uses `model.order`. An array overrides it.
  `"minimize"` runs one [classical minimization](#minimization), starting
  from the stored order or a random state with seed 0.
  `"quartic_minimize"` starts from `model.order` and
  [minimizes the Gaussian free energy](#relax-the-order-at-fixed-pitch)
  at fixed pitch. `calc.order` gives the prepared directions.
- **Pinning.** The default is zero. Use a numerical value in exchange units
  or `pinning="auto"` to [estimate a field on this grid](#zero-modes-and-pinning).
  Read the value used with `calc.pinning`. It acts only in the spin-wave calculation.
- **Energy.** `energy=(lo, hi)` and `bins` define uniform output bins on
  `[lo, hi)`, with at least two bins. `delta` is the positive Lorentzian half width
  in energy units. `supersample` controls the internal frequency spacing,
  approximately `delta / supersample`. `calc.edges` gives output edges and
  `calc.nraw` the internal sample count. Sample `i` contributes to bin
  `i * bins // calc.nraw`. An integer number of samples per bin gives
  uniform coverage. Plot smoothing is separate.
- **Broadening.** `"legacy"` (default) and `"window"` specify when to apply
  the Lorentzian at zero temperature. See [observation window](#observation-window).
- **Temperature.** Supply `kbt` in the same energy units as the exchange.
  For 700 mK and a model in meV use `kbt=0.08617333262 * 0.700`.
  Set a negative lower bound for energy gain. The response already
  includes thermal populations. See [finite temperature](solver.md#finite-temperature).
- **Statistics.** `"quantum"` is the default. [Classical spin waves](#classical-spin-waves)
  use `statistics="classical"`, positive `kbt` and `spin` as the spin length.
- **Backend.** `threads` controls CPU threads. The default uses CUDA when
  both the module and a device are available. `use_gpu=True` requires
  CUDA and `False` requires CPU. `calc.use_gpu` records the choice.
  `build_dir` selects the solver directory. Set `spinwaves_build` before
  importing Swim to locate both the model and solver modules.
- **Green function refinement.** `refine_green=False` skips the sensitivity
  check. Pass `refine_green=True` directly to `sw.calculation` to check
  [soft modes](solver.md#soft-modes-and-numerical-precision) in spectra
  with cubic interactions and coupled particle and hole blocks. Swim
  recomputes only sensitive frequencies on the CPU, including in CUDA
  builds. Harmonic preparation stays automatic. See the
  [triangular example](../spinwaves/README.md#check-a-soft-mode).
- **Solver.** `dipolar=True` enables [Ewald sums](#dipoles-in-chains-layers-and-bulk)
  for a chain, layer or bulk cell. The `solver` dictionary
  accepts `ewald_cutoff` (8), `ewald_lambda` (automatic when omitted),
  `order_max_iter` (1,000,000) and `order_tol` ($10^{-14}$). The last two apply
  to `order="minimize"`. Quartic calculations also accept the iteration
  settings below.
- **Linear spin waves.** Set `linear=True` for the
  [one-magnon response](#linear-spin-waves). The default is nonlinear.
- **Spin vertices.** The experimental [vertex product](#product-of-corrected-spin-vertices)
  changes the weights in nonlinear dynamics. Pass `vertex_product=True`
  directly to `sw.calculation`. It defaults to `False` and requires
  `linear=False`.
- **Self-consistency.** The default `None` leaves the harmonic reference
  unchanged. Set `self_consistent="quartic"` to [iterate the static quartic
  correction](#quartic-self-consistency). This alone gives the
  Gaussian response. To add the [one-loop response](#one-loop-response-on-a-quartic-reference)
  pass `corrections="one_loop"`. Use `tadpole` to choose when to
  include the static displacement. Both keywords default to `"auto"`.
- **Diagrams.** The default `diagrams="auto"` checks number conservation
  and the cubic vertex over the entire prepared grid. Read
  `calc.diagram_path` for the [selected calculation](solver.md#nonlinear-diagrams).
  Use `"number_conserving"` to require number conservation or `"full"`
  to evaluate the same theory without diagram reductions.

For example, a collinear antiferromagnet with diagonal exchange and
spins along z can have pairing and no cubic coupling. In that case
`calc.diagram_path` reports `"longitudinal"`. Only the longitudinal
channel needs a frequency-dependent two-magnon sum. The transverse
response still includes interaction corrections. The mixed channel
vanishes. `"longitudinal"` is a reported result of `"auto"`.

The first request normally prepares the calculation. Automatic pinning
scans the bare grid at construction. `calc.prepare()` prepares the full
calculation early and returns `calc`. Reuse it for successive calls, one at a time.
`calc.close()` releases native tables. A later call prepares them again.
Existing results remain usable.

### Product of corrected spin vertices

Each external spin vertex describes how a spin operator couples to the
propagating modes. By default Swim keeps terms with a correction at
either end of the propagator. `vertex_product=True` also keeps the term
with corrections at **both** ends. The propagator and self-energy stay
the same. Use this experimental option to check how sensitive an intensity
is to this choice.

For a spin ½ with Zeeman energy 1 meV, choose a temperature giving a Bose
occupation $n=0.1$. Compare the [ESR](#electron-spin-resonance) loss at
the same resonance with the same half width.

```python
import numpy as np
import swim as sw

esr_ion = sw.spin_model([[1., 0, 0]])
esr_ion.add_site([0, 0, 0], order=[0, 0, 1], field=[0, 0, 1])
for product in (False, True):
    esr_calc = sw.calculation(esr_ion, grid=4, spin=.5, kbt=1/np.log(11),
                              delta=.05, vertex_product=product)
    esr_line = esr_calc.esr(polarization=[1, -1j, 0], frequencies=[1.])
    print(product, round(float(esr_line.loss[0]), 6))  # False 8.0, True 8.1
```

The default pole weight is $S-n=0.4$. The product gives
$S(1-n/(2S))^2=0.405$. Dividing each by $\delta=0.05$ gives the two
peak losses. At zero temperature this isolated spin has $n=0$, so the
two choices agree.

- The option applies to the dynamical structure factor from `calc.run`,
  including [energy cuts](#energy-cuts), and to
  [dynamic susceptibility](#dynamic-susceptibility) and ESR. It works
  with both [broadening conventions](#observation-window), thermal
  spectra and [classical spins](#classical-spin-waves).
  The switch changes only vertices already present. To include cubic
  diagrams on a [quartic reference](#one-loop-response-on-a-quartic-reference)
  request `corrections="one_loop"` separately.
- Equilibrium quantities, `static_structure_factor`, `static_susceptibility`
  and `first_moment` keep their original expansions. Raman spectra and
  quasiparticle energies are unchanged.
- The product includes only part of the relative $1/S^2$ correction.
  Spectral weight can still be negative, and higher-order sum rules
  can still fail. See the
  [response convention](dynamic_susceptibility.md#approximation-in-swim)
  and [C++ setting](solver.md#product-of-corrected-spin-vertices).

### Dipoles in chains, layers and bulk

Set `dipolar=True` to add the dipole interaction between magnetic
moments. Swim takes the periodic directions from the cell. There is
no separate boundary switch. Use `angstrom_per_unit` to set the
physical scale. The moment at site $i$ is its frame times its spin.

| Translations in the cell | Dipolar system | Limit at $\Gamma$ |
| --- | --- | --- |
| One | Isolated chain, open in both transverse directions | Unique |
| Two | Isolated layer, open along the normal | Unique |
| Three | Periodic bulk | Directional for fluctuations |

For a finite stack, give two translations and put **all** sites of the
stack in the basis at their actual heights. A third translation makes
the stack repeat, even with `grid=(16, 16, 1)`. The number of momentum
points does not change the boundary conditions. All three components
of the separation enter the interaction.

**Check the energy.** These examples have unit spacing in Å, one
spin of length 1, identity moment frames, no field and no exchange.
Compare the energy of the axial chain and the perpendicular square
layer for the specified directions.

```python
import swim as sw

wire = sw.unit_cell([1, 0, 0], sites=[[0, 0, 0]], angstrom_per_unit=1)
sheet = sw.unit_cell([1, 0, 0], [0, 1, 0], sites=[[0, 0, 0]], angstrom_per_unit=1)
axial = sw.spin_model(wire, order=[[1, 0, 0]])
normal = sw.spin_model(sheet, order=[[0, 0, 1]])

D0 = 0.05368151  # meV Å³
for magnet in (axial, normal):
    e = magnet.energy(spin=1, dipolar=True)
    print(f"{2*e/D0:.9f}")  # -4.808227613, 9.033621683
```

The factor of two removes the pair-counting factor in the energy.
These are trial energies. The layer needs a field or anisotropy to
stabilize the perpendicular order. See the [gapped layer example](../spinwaves/README.md#dipoles-in-an-isolated-layer).

**Which direction is needed?** In a chain or layer the uniform dipole
tensor equals the limit at the zone centre. You can evaluate the raw
modes there without `approach`. For a 3D cell supply a nonzero direction
for the fluctuation limit. In **every** dimension the neutron projector
at physical $\mathbf Q=0$ still needs a direction. For example, use
`sw.point([0, 0, 0], approach=[1, 0, 0])` to measure the components
perpendicular to the first reciprocal axis.

**Convergence.** Pass `ewald_cutoff` and `ewald_lambda` directly to
`energy`, `minimize`, `luttinger_tisza` or `stability`. For
`sw.calculation` put them in `solver`, for example
`solver=dict(ewald_cutoff=10)`. Increase the cutoff and vary the
splitting at fixed geometry to check convergence. See the
[automatic splitting rules](solver.md#preparing-the-ewald-grid)
and the [Ewald derivation](ewald.md). The [rotating-frame solver](#conditions-and-limits)
does not support dipoles. On the website, the [open edges](solver.md#dipolar-interactions-on-the-website)
determine which translations remain periodic.

**Earlier calculations.** Older builds used a padded 3D sum for
chains and layers. Recompute those dipolar results to use isolated
boundaries. The 3D convention is unchanged.

## Zero modes and pinning

```text
calc.zero_modes(*, approach=None, require_gap=False)
calc.pinning_scale(*, approach=None, require_gap=False)
calc.pinning
```

If a calculation stops with `Unregulated zero mode`, inspect the
**unpinned harmonic grid** with `calc.zero_modes()`. The scan keeps
every momentum on the original, unshifted grid, including $\Gamma$.
It works even when a zero prevents evaluation of the requested
observable. Scanning leaves any converged quartic solution unchanged.

| Choice | Effect |
| --- | --- |
| `pinning=0.0` (default) | Keep the Hamiltonian unpinned. |
| `pinning=eta` | Apply the same numerical pinning along each site's ordered direction. |
| `pinning="auto"` | Estimate the field once at construction and use it throughout the calculation. Read the value with `calc.pinning`. |

Pinning changes the spin-wave Hamiltonian. It leaves the classical
minimization unchanged. The spectral width `delta` cannot open a gap.

### Read the scan

`report = calc.zero_modes()` diagonalizes the Hermitian harmonic
matrix $H$ at each grid point. Its eigenvalues measure stiffness.
The bosonic mode frequencies come from $\Sigma H$, where
$\Sigma=\mathrm{diag}(I,-I)$.

| Field | Meaning |
| --- | --- |
| `report.minimum`, `report.minimum_index` | Lowest stiffness and its zero-based primitive grid index. |
| `report.unstable` | A stiffness is negative beyond roundoff. Check the [order and its stability](#check-an-order) before choosing a field. |
| `report.points` | Points whose lowest stiffness is zero within the local tolerance. Each entry has `index`, `tolerance`, `nullity` and `singular`. |
| `report.first_positive` | Smallest resolved positive stiffness anywhere on this grid, or zero if none was resolved. |
| `report.suggested`, `report.reason` | Pinning in exchange units, zero if unnecessary, or `None` with an explanation if no estimate is possible. |
| `report.trial_gap` | Smallest positive magnon energy after trial pinning **at the affected points only**. Without a trial this is `None`. |
| `report.trial_density` | Contribution of all bands at those points to each site's boson density, including the full grid normalization. Empty without a trial. Use `site_averages().density` on the pinned calculation for the full density. |

`nullity` counts independent zero directions of $H$. `singular` counts
how many remain null under the bosonic metric restricted to this
subspace. If $Z$ spans the kernel of $H$, this is the nullity of
$Z^\dagger\Sigma Z$. These counts need not equal the number of
positive-frequency bands.

A singular direction prevents ordinary oscillator normalization. The
[diamond antiferromagnet](../spinwaves/README.md#check-a-zero-mode)
has two such directions at $\Gamma$. A regular ferromagnetic zero
(type B) can instead have `nullity=2` and `singular=0`. At zero
temperature observables with a regular limit can use it without a field.
A routine that requires a positive-definite factorization can still
fail at an exact zero. At positive temperature a zero energy makes
the thermal occupation diverge for either choice of statistics.

### Choose a field

`calc.pinning_scale()` returns the suggested number without applying it.
When a gap is needed, Swim chooses $\eta$ so that

$$
S\eta = 0.05\,\lambda_{\min}^{+},
$$

where $\lambda_{\min}^{+}$ is `report.first_positive`. The shift
$S\eta$ is added to the stiffness at **every** grid point.
The resulting magnon gap can be quite different. The 5% bound applies
to positive stiffnesses only. Intensities and occupations can change
by much more. If the trial density alone approaches the spin length,
the expansion is already suspect. Check the observable on finer grids
and with smaller fields. A scan can miss an instability
between grid points. Check the torques separately with
[`model.stability`](#check-an-order).

Both `pinning_scale()` and `pinning="auto"` raise `ValueError` for
negative stiffness or when a required field has no resolved scale.
For example, there is no grid spacing to use when every point has a
zero mode. To read `report.reason` after an automatic estimate fails,
construct the calculation with `pinning=0.` and call `zero_modes()`.
Check for a flat band or an insufficient grid.

For a [static susceptibility](#static-susceptibility) at a zero mode,
the inverse needs a gap even for a regular zero. Use
`require_gap=True` in the **estimate**, then pass the number to a new
calculation. For example, take a ferromagnetic chain at zero temperature.

```python
chain_cell = sw.unit_cell([1, 0, 0], sites=[[0, 0, 0]])
ferro = sw.spin_model(chain_cell, order=[[0, 0, 1]])
ferro.add_exchange(chain_cell.neighbours(), -1.)
probe = sw.calculation(ferro, grid=8, spin=.5)
print(probe.pinning_scale())  # 0.0

eta = probe.pinning_scale(require_gap=True)
gapped = sw.calculation(ferro, grid=8, spin=.5, pinning=eta)
print(f"{gapped.pinning:.8f}")  # 0.02928932
chi_gamma = gapped.static_susceptibility([0, 0, 0])
```

This susceptibility is for the pinned chain. Automatic pinning uses
`require_gap=False`. The option `pinning="auto"` also works for
dipolar chains and layers.

For 3D dipoles the zone-centre limit depends on direction. Supply
a nonzero Cartesian `approach` to the scan or estimate, then use the
numerical field and the same direction for the measurement.
`pinning="auto"` cannot choose a dipolar direction.

The estimate always uses the bare problem. With
[quartic self-consistency](#quartic-self-consistency), the solver checks
the dressed Hamiltonian at each iteration. A bare zero can acquire a
gap from the interactions alone. To study that gap, leave pinning at
zero and use `solver=dict(initial_shift=.1)` if the first iteration
needs a positive shift. The initial shift disappears from the target
equation. Pinning persists.

The website's [Set sensible pinning field](solver.md#order-pinning-on-the-website)
button runs this check once. It uses `require_gap=True` for static
susceptibility and the [selected direction](#match-a-dipolar-website-result)
for dipoles. See also the [C++ interface](solver.md#zero-modes-and-pinning)
and [saved settings](#saving-loading-and-queues).

## Observation window

At zero temperature, the order of projection and broadening changes
the spectrum near zero energy. Choose the convention on `sw.calculation`.

| `broadening` | Zero-temperature spectrum |
| --- | --- |
| `"legacy"` (default) | Broaden the signed response first, then keep nonnegative frequencies. |
| `"window"` | Select the positive-energy transitions first, then broaden them. |

For a spectrum with both signs of energy transfer, use
`sw.calculation(model, grid=8, energy=(-1., 1.), bins=512, delta=.01, broadening="window")`.
For the [square ferromagnet](#first-calculation), the zone-centre mode
at energy 0.5 gives a small negative-frequency tail in window mode.

A finite observation time $\hbar/\delta$ gives a Lorentzian tail below zero even
when the energy-gain pole has zero weight. Integrate both tails and
increase the energy range and resolution when checking a sum rule.
The window preserves the connected weight on the whole real line.

The setting applies to linear, nonlinear and self-consistent quartic
spectra. At positive temperature both choices give the same thermal
projection. At fixed `delta`, changing `broadening` leaves
`quasiparticles()` and `self_energy()` unchanged. A momentum
[window](#momentum-windows-and-powder) on `run` and Gaussian smoothing
with `energy_sigma` are independent choices.

The projection requires a stable response. A harmonic zero mode or a
nonpositive dressed static matrix can cause a failure even when the
legacy calculation returns a spectrum. For an unstable dressed response,
the error gives the grid index reduced modulo the grid lengths and,
when available, the minimum static stiffness. For example, `(0, 0, 0)`
means $\Gamma$ even if the requested Q is in another zone. Check the order,
grid and pinning. Inspect the reported point with
[`calc.stability([0, 0, 0], frame="grid")`](#static-stiffness).
Changing `delta` cannot stabilize the static response.
Selecting the observation window keeps every momentum and leaves
your [pinning choice](#zero-modes-and-pinning) unchanged.
See the [stability examples at $\Gamma$](observation_window.md#stability-and-tests).

`sw.average` requires matching broadening conventions even at positive
temperature. You can [check the setting in a saved run](#saving-loading-and-queues).

## Classical spin waves

Swim evaluates the classical limit directly on CPU and CUDA. Set
`kbt` to the desired $k_{\mathrm B}T$ in exchange units. Increasing the
temperature of a quantum calculation still uses quantum statistics.

For unit-length spins at $k_{\mathrm B}T=0.05$, use
`sw.calculation(model, spin=1., statistics="classical", kbt=.05)`.
In the [square ferromagnet example](#first-calculation)
the zone-centre energy is 0.5, so the occupation is 0.1.

Each loss or gain pole carries $k_{\mathrm B}T/\varepsilon$ for its own positive
excitation energy $\varepsilon$. There is no vacuum contribution. The nonlinear
response includes connected fluctuations at zero frequency from
degenerate transitions. Use the [static structure factor](#static-structure-factor)
to obtain the disconnected Bragg peak separately.

- `linear=True` gives the bare one-magnon spectrum.
- With default nonlinear settings the solver includes the perturbative
  cubic and quartic terms. `perturbative_averages()` and
  [`thermodynamics(interacting=True)`](#free-energy) use the same statistics.
- [Quartic self-consistency](#quartic-self-consistency) by itself omits
  cubic interactions. Add `corrections="one_loop"` to evaluate the
  [remaining diagrams](#one-loop-response-on-a-quartic-reference) using
  the converged classical occupations. For an unpinned zero mode,
  `solver=dict(initial_shift=.1)` gives the first iteration a positive shift.
  Read converged energies with `quasiparticles()`. Both `harmonic_modes()`
  and `thermodynamics()` use the original harmonic spectrum.

The thermal covariance requires positive energies. Check the spin
reduction with `site_averages()`. Large fluctuations undermine the
expansion about the ordered state. For a worked example with a thermally
generated gap, see [the square compass model](classical.md#thermal-gap-of-the-square-lattice-compass-ferromagnet).

Saved classical runs store `"classical"` in the recipe and model
header. Read `cut.source["settings"].get("statistics", "quantum")`
to include files that omit the default.

## Linear spin waves

Use `linear=True` to calculate a one-magnon spectrum for any ordered
model. The same points, paths, planes, volumes, windows, powder averages
and neutron polarization methods work at zero and finite temperature.
For example, reuse the [square lattice and path](#first-calculation).

```python
lswt = sw.calculation(
    model, linear=True, grid=8, kbt=0.2,
    energy=(-5, 5), bins=200, delta=0.025, threads=2,
)
one_magnon = lswt.run(line)
print(lswt.diagram_path)  # linear
print(one_magnon.sf((1, 0, 0)).values.shape)  # (10, 200)
```

For `lswt.run`, Swim solves only the requested grid momenta on the CPU,
even with the CUDA backend. The `diagrams` setting applies only to nonlinear
calculations. The static structure factor, static susceptibility,
first energy moment, [harmonic Raman scattering](#harmonic-raman-scattering),
site averages, thermodynamics, Berry curvature and thermal Hall calculations
prepare the full harmonic grid when needed.

At zero temperature, the default finite-width linear spectrum can
remain well defined at a singular zero through the resolvent. This
does not give normalized modes or a finite thermal occupation.
[Scanning for zero modes](#zero-modes-and-pinning) or choosing
`pinning="auto"` also inspects the full harmonic grid, even on a
linear calculation.

- Only the transverse term (`"tt"`) contributes. The longitudinal
  (`"ll"`) and mixed (`"tl"`) tensors are zero.
  At positive temperature, energy gain and loss already include their
  thermal weights. See the [frequency conventions](solver.md#linear-spin-waves).
- `lswt.quasiparticles(q).energies` equals the bare dispersion. Shifts,
  intrinsic linewidths and both self-energy matrices are zero. The
  spectrum still has the broadening set by `delta`.
- When retained, the two-magnon density of states and continuum edges
  are zero placeholders. Use a nonlinear calculation for these diagnostics.

HDF5 preserves the mode. Check `cut.source["settings"].get("linear", False)`
on a loaded result. Reusing those settings reproduces the same choice.

## Quartic self-consistency

With `self_consistent="quartic"` Swim iterates the static quartic
interaction ($H_4$) to obtain a quadratic reference at zero or finite
temperature. This works even when the model has cubic interactions
($H_3$). The calculation needs positive reference modes on the grid.
Use `linear=False` and `diagrams="auto"` or `"full"`.

**Existing calls keep their meaning.** Without further options the
response uses the converged Gaussian modes and omits $H_3$. Both
diagram choices report `calc.diagram_path == "quartic"` here.
`diagrams="full"` checks the unreduced calculation of the same terms.
Use [`corrections="one_loop"`](#one-loop-response-on-a-quartic-reference)
to include the remaining interactions. To vary the spin directions, see
[relaxing the order](#relax-the-order-at-fixed-pitch).

In [Studio](solver.md#quartic-iteration-on-the-website), selecting
**Quartic** from **Off** adds `corrections="one_loop"` and
`tadpole="perturbative"`. **Quartic + tadpole** instead sets
`tadpole="iterate"`. In Python the default is `self_consistent=None`.
Passing `self_consistent="quartic"` alone reproduces the **Gaussian
response only** setting retained for older projects and the
[K₂IrCl₆ preset](solver.md#compare-notebook-07). To reproduce that
preset in its initial Z domain, see
the [12³ calculation in the symmetry guide](symmetry.md#type-iii-order-on-the-fcc-lattice).

```python
sc = sw.calculation(
    model, grid=6, kbt=0.5, self_consistent="quartic",
    solver=dict(initial_shift=0.1),
    threads=2,
)
history = sc.convergence()
print(history.iterations, history.residual)
x = (0.5, 0, 0)
print(sc.harmonic_modes(x).energies)  # [2.5]
print(sc.quasiparticles(x).energies)  # [2.4522908]
```

```text
calc.convergence(*, approach=None)
```

`run`, `site_averages`, `quasiparticles`, `self_energy` and the
[quartic free-energy calls](#self-consistent-quartic-free-energy)
solve automatically. Use `convergence()` to inspect the iteration.
For 3D dipoles pass a nonzero Cartesian `approach`.

| `solver` key | Default | Meaning |
| --- | --- | --- |
| `initial_shift` | `0.0` | Initial diagonal shift in energy units. A positive value can stabilize the first solve. Only `pinning` adds a persistent pinning field. |
| `quartic_solver` | `"auto"` | How to update the correction. `"auto"` selects `"anderson"`. Other methods are `"broyden"` and `"mixing"`. |
| `mixing` | `0.5` | Fraction of the residual used for linear mixing and for the initial and fallback steps of the accelerated methods. Must be greater than zero and at most one. |
| `quartic_tol` | `1e-8` | Positive absolute tolerance in energy units. |
| `quartic_max_iter` | `1000` | Maximum number of grid solves, a positive integer. |
| `quartic_sum` | `"auto"` | How to evaluate the static quartic correction. Choose `"auto"`, `"fft"` or `"direct"`. |

**Choosing the solver.** Swim uses Anderson when you omit `quartic_solver`
or set it to `"auto"` or `"anderson"`. To try Broyden, use
`solver=dict(quartic_solver="broyden")`. To reproduce the previous
linear mixing iteration, use `solver=dict(quartic_solver="mixing")`.
Keep any other settings in that dictionary, including `initial_shift`.

Linear mixing adds `mixing` times the residual to the current correction.
Setting `mixing=.5` alone still uses Anderson. Type-II Anderson and
Broyden's second method use up to six previous updates. Keep the grid,
starting shift and tolerance fixed when
[comparing methods](symmetry.md#type-iii-order-on-the-fcc-lattice).

**Reading convergence.** `history.residuals` records the largest absolute
element of the proposed change across all momenta and both normal and
anomalous matrices, **before mixing or extrapolation**. This has energy
units. The solver stops when `history.residual <= quartic_tol`.

| Field on `history` | What it counts |
| --- | --- |
| `iterations` | Completed grid solves, including rejected trials. This is the length of `residuals`. |
| `rejected` | Extrapolations discarded because the residual grew. These solves count toward `quartic_max_iter`. |
| `backtracks` | Invalid trial Hamiltonians discarded before diagonalization. These add no residual or iteration. |
| `restarts` | Resets of the acceleration history, including when it fills up or loses rank. The residual record stays intact. |

An accelerated step must have a positive component along the ordinary
mixed step. Otherwise Swim clears the update history and uses mixing.
After a rejected extrapolation it retries mixing from the last accepted
point. If a trial Hamiltonian is invalid, the accelerated methods can
reduce the step. An unstable starting point, failed recovery or exhausted
solve budget raises `RuntimeError`. Check the order and `initial_shift`
if the first solve fails.

**Check which solution you found.** Different methods can reach
different roots even at the same tolerance. For a classical unit spin
along z with $H=-0.4S_z-0.1S_z^2$ and $k_{\mathrm B}T=0.15$, the quartic
gap equation $E=0.6-0.06/E$ has two positive roots, approximately
0.127 and 0.473. Compare the converged energies and site averages
when changing methods.

**Choosing the sum.** `quartic_sum` is independent of `quartic_solver`.
With `quartic_sum="auto"` Swim uses
double-precision complex FFTs for Ewald dipoles (`dipolar=True`) and
on-site and bond correlations for finite-range exchange on a periodic
grid. Pass `solver=dict(quartic_sum="direct")` to check a small grid
against the original momentum sum, or `solver=dict(quartic_sum="fft")`
to force FFTs even for finite-range exchange. Only quartic calculations
accept this key. See the [dipolar example](../spinwaves/README.md#checking-a-dipolar-calculation).

Each iteration diagonalizes the Hamiltonian at every grid point, even
for one requested Q. With N grid points and n sites per cell the FFT
[contraction costs $O(n^2 N\log N)$](solver.md#quartic-contraction).
The choice of sum leaves `ewald_cutoff`, `ewald_lambda` and the 3D directional
limit at $\Gamma$ unchanged.

For the Gaussian calculation above, distinguish two dispersions.

- **Converged.** `quasiparticles(q).reference_energies` and `.energies`, the saved
  `en0` array and `cut.reference_energies()` all use the converged Hamiltonian.
  Additional shifts and intrinsic linewidths are zero. `self_energy`
  gives the static normal and anomalous corrections relative to the
  original Hamiltonian, repeated at every requested frequency.
  Use [`quartic_free_energy()`](#self-consistent-quartic-free-energy)
  for the free energy of this state and
  [`quartic_heat_capacity()`](#self-consistent-heat-capacity) for its heat capacity.
- **Original harmonic.** `harmonic_modes`, `harmonic_structure_factor`,
  `thermodynamics()` and transport still use the original harmonic problem.
  These calls can fail if that problem is unstable, even if the quartic
  iteration converges. For the two meanings of `interacting=True`,
  see [free energy](#free-energy).

With the Gaussian defaults the spectra and
[dynamic susceptibility](#dynamic-susceptibility) have transverse
(`"tt"`) and longitudinal (`"ll"`) channels with the usual `delta`
broadening. The mixed channel (`"tl"`) and `boson_mean` are zero.
The [static structure factor](#static-structure-factor) and site
averages use the converged modes. The Gaussian calculation alone does
not supply the static susceptibility or first energy moment.

### One-loop response on a quartic reference

Choose the quadratic reference and which interactions to evaluate
after it converges. Pass these keywords directly to `sw.calculation`.
The numerical controls in `solver` choose how to solve the fixed point.

| Request | What is iterated | What enters the nonlinear response |
| --- | --- | --- |
| Ordinary calculation, `self_consistent=None` | Nothing | The usual corrections evaluated with harmonic modes |
| `self_consistent="quartic"` alone | Static $H_4$ | Gaussian response with the existing spin-operator corrections |
| Add `corrections="one_loop"` | Static $H_4$ | Remaining static correction, cubic tadpole, frequency-dependent cubic bubble and response vertices |
| Also set `tadpole="iterate"` | Static $H_4$ and the tadpole | The accepted displacement and the remaining one-loop terms |

Explicit correction and tadpole choices require a quartic reference.
The ordinary calculation keeps its own perturbative terms when both
settings are `"auto"`. Read `calc.diagram_path` to distinguish `"quartic"`
from `"quartic_one_loop"`.

A **tadpole** is the static correction due to a shift of the mean
spin transverse to the reference direction. The source includes the
classical force in the chosen frames as well as the fluctuation terms.
The following choices apply on a quartic reference.

- `corrections="auto"` retains the existing `"none"` behavior.
  `tadpole="auto"` selects `"off"` for this Gaussian response and
  `"perturbative"` for `"one_loop"`.
- `tadpole="perturbative"` evaluates the displacement once, after the
  quartic iteration. It requires `corrections="one_loop"`.
- `tadpole="iterate"` updates the displacement and its static insertion
  at each trial. The order directions stay fixed during this solve.
  With `corrections="none"` this gives the iterated static state
  without the extra dynamical pass. The
  [legacy flags](solver.md#command-line-self-consistency) have
  their own conventions. Neither Python choice iterates the cubic bubble.
- `tadpole="off"` suppresses the displacement and its dependent terms.
  With `corrections="one_loop"` the cubic bubble and mixed response can
  still contribute. Use this combination to isolate their effects.
  Check the torque separately if the order is constrained.

The one-loop evaluation uses the converged modes for internal sums
and external lines. Swim subtracts the static correction already in
the reference, including any iterated tadpole. A finite iteration
residual can remain. The spectrum uses a Dyson propagator with that
additional self-energy evaluated once. A converged reference can still
give an unstable corrected response. Compare the
[stiffness](#static-stiffness), grid size and pinning before assigning
a peak to a stable mode. The [derivation](static_reference.md)
shows how to separate the static shift and the dynamical terms.

**Example with a transverse shift.** Consider a chain of isolated
spin-3/2 dimers. A field of 1.1475 along $z$ gives each classical spin
a $z$ component of 0.45 times its length. Keep the spin directions fixed
and compare unpolarized intensities at $Q=(1/2,0,0)$ and energy 1.30.

```python
import numpy as np
import swim as sw

dimer = sw.spin_model([[1., 0, 0]])
for x_site, sign in [(0., 1), (.5, -1)]:
    dimer.add_site([x_site, 0, 0], field=[0, 0, 1.1475],
                   order=[sign*np.sqrt(1-.45**2), 0, .45])
dimer.add_exchange(0, 1, [0, 0, 0], np.diag([1., .4, .7]))

dimer_opts = dict(spin=1.5, grid=4, threads=1, delta=.05,
                  energy=(0., 3.), bins=300, supersample=1,
                  self_consistent="quartic", solver=dict(quartic_tol=1.e-11))
dimer_q = [.5, 0, 0]
centred = sw.calculation(dimer, **dimer_opts)
after = centred.with_corrections()
iterated = sw.calculation(dimer, **dimer_opts,
                          corrections="one_loop", tadpole="iterate")
for pair_calc in (centred, after, iterated):
    pair_cut = pair_calc.run(sw.point(dimer_q))
    print(pair_calc.diagram_path, pair_calc.effective_tadpole,
          round(float(pair_cut.intensity().values.ravel()[130]), 6))
```

| Response | Reference energies | Intensity at 1.30 |
| --- | --- | ---: |
| Gaussian | 1.34924, 1.41870 | 6.271535 |
| One loop, perturbative tadpole | 1.34924, 1.41870 | 4.072707 |
| One loop, iterated tadpole | 1.38148, 1.45152 | 4.793765 |

The first two calculations share the same converged reference.
The third changes the fixed point. The
[on-shell shifts](#energies-and-linewidths) are relative to the
converged modes. `calc.self_energy` reports the total correction
relative to the original quadratic Hamiltonian.

One-loop corrections are also available for the
[static structure factor](#static-structure-factor), including Bragg,
[static susceptibility](#static-susceptibility),
[first energy moment](#first-energy-moment) and
[perturbative averages](#perturbative-averages). The
[vertex product](#product-of-corrected-spin-vertices) is an independent
option for dynamical spin response. The [Raman methods](#harmonic-raman-scattering)
require self-consistency off. A centred one-loop reference also supports
[interacting free energy](#free-energy).

### Inspect and reuse a quartic reference

```text
calc.with_corrections(corrections="one_loop", *, tadpole=None, approach=None)
calc.reference(*, approach=None)
calc.reference_shift(q=(0., 0., 0.), *, frame="hkl", approach=None)
```

`with_corrections` solves the reference if needed and returns a separate
calculation without repeating the iteration. It leaves the original
calculation unchanged. With `tadpole=None` it preserves an iterated
tadpole and otherwise selects `"auto"`. To enter or leave `"iterate"`,
make a new calculation. Compare `after` with
`after.with_corrections(tadpole="off")` to isolate the effect of the
one-point terms on the same dimer reference.

`calc.reference()` separates the complex one-point source by site.
`classical` and `fluctuation` sum to `remaining` **before** solving for
the shift. `displacement` gives the resulting boson mean, or zeros
with the tadpole off. `residual` is the final scalar iteration residual
in energy units. A small residual need not imply a small source.

```python
source_pair = after.reference()
print(np.abs(source_pair.displacement))  # [0.05103123 0.05103123]
print(after.reference_shift(dimer_q).shape)  # (4, 4)
```

`reference_shift` returns the accepted static matrix at one grid
momentum in particle then hole order. For a spiral use rotating
coordinates. For 3D dipoles use a Cartesian `approach` for preparation
and the source diagnostics. The momentum-dependent call follows the
[coordinate conventions](#momentum-coordinates) of its `frame`.

### Relax the order at fixed pitch

`order="minimize"` minimizes the classical energy. For a local minimum
of the **centred Gaussian free energy**, start from a supplied order
and call `relax_order` on a quartic calculation. The search uses
`corrections="none"` and `tadpole="off"` internally. Use a numeric `pinning`,
which defaults to zero. In three-dimensional dipolar calculations
supply a nonzero Cartesian `approach`.

```text
calc.order_gradient(*, approach=None)
calc.relax_order(*, approach=None, tol=1.e-7, max_iter=100)
```

Swim varies the unit spin directions, reconverging the quartic
reference for each trial. The magnetic cell, pitch, temperature,
fields and pinning stay fixed. The result has one direction and
one angular gradient per site in `order` and `gradient`, each with
shape `(n, 3)`. `tol` bounds the largest row norm of the tangent
gradient. `order_gradient()` evaluates it at the current directions
on a centred branch. `energies` includes the starting free energy and
each accepted value per magnetic cell. `energy` gives the last value,
`residuals` records the corresponding inner residuals and `rejected`
counts discarded trials. The original calculation retains its starting
directions. Failure to converge raises an exception.

Near a stationary point the solver checks two kinds of curvature.

- `covariance_probe` estimates the lowest curvature in the Gaussian
  covariance using up to 12 iterations. A resolved negative direction
  rejects the branch. A positive estimate can miss an instability.
- `angular_minimum` is the smallest eigenvalue of the angular Hessian.
  Swim reconverges the inner solve on both sides of each tangent
  direction. It can escape a collective saddle even when individual
  site rotations cost energy. Symmetry can leave a zero eigenvalue.

```python
fit_pair = centred.relax_order()
print(fit_pair.order[:, 2])
print(fit_pair.energies[0], fit_pair.energies[-1])
frozen_pair = sw.calculation(dimer, **dimer_opts, order=fit_pair.order,
                             corrections="one_loop", tadpole="perturbative")
```

Both $z$ components change from 0.45 to about 0.37947. The free energy
falls from $-3.163188$ to $-3.181775$ per dimer. These values test a
local solution. The search need not find the global minimum.

Alternatively, `order="quartic_minimize"` starts at `model.order`.
Swim finds the centred minimum, freezes those directions, then
prepares the requested response. To pass the angular tolerances
use `solver=dict(angular_tol=1.e-7, angular_max_iter=100)`. For
bulk dipoles set `order_approach` to the Cartesian direction used
for minimization. Read the prepared directions from `calc.order`.
After preparation, `calc.relaxation` holds the angular search result.
It is `None` before that search.

```python
auto_pair = sw.calculation(dimer, **dimer_opts, order="quartic_minimize",
                           corrections="one_loop", tadpole="perturbative")
print(auto_pair.order)
```

Iterating a tadpole at the resulting order is a separate fixed-point
calculation. It can move the transverse mean even at a Gaussian minimum.
The Gaussian free energy excludes the cubic vacuum energy. Use its
[thermal derivatives](#self-consistent-heat-capacity) at fixed
directions on the centred branch. Try other seeds when comparing
competing minima. A failed solve alone cannot locate a phase boundary.

## Momentum coordinates

For a measurement, supply three components. Multiply a row vector by
`calc.frame(name)` to convert it to Cartesian radians per model length.

| `frame` | Meaning of the three numbers |
| --- | --- |
| `"hkl"` | Conventional reciprocal coefficients. The default basis is $2\pi$ times the identity. Set `hkl_basis` on the unit cell to override it. |
| `"primitive"` | Coefficients in the reciprocal basis of the current cell, the rows of `calc.basis`. After enlargement these are the supercell coordinates. |
| `"grid"` | Signed grid indices. Each row of `calc.step` is a primitive reciprocal vector divided by its grid length. |
| `"cartesian"` | Cartesian components in radians per model length. |
| `"inverse_angstrom"` | Cartesian components in $\text{Å}^{-1}$. Requires `angstrom_per_unit`. |

`calc.length()` returns the number of Å per model unit and raises
`ValueError` if the scale is missing. For the [square model](#first-calculation), X is
`(0.5, 0, 0)` in `"hkl"`, `(4, 0, 0)` in `"grid"` and $(\pi,0,0)$ in
`"cartesian"`.

The website's **Cartesian** coordinates give laboratory Q in $\text{Å}^{-1}$ or
$\mathrm{nm}^{-1}$. For `sw.path(points, frame="inverse_angstrom")`, copy
[waypoints](solver.md#ordering-vectors-and-waypoints) in $\text{Å}^{-1}$ directly.
Divide values in $\mathrm{nm}^{-1}$ by 10 first. Python's `frame="cartesian"` uses
radians per model length unit.

Individual spectra, `calc.susceptibility`, `calc.static_structure_factor`,
`calc.static_susceptibility`, `calc.first_moment`, `calc.stability`,
quasiparticles and self-energies require grid points along the
**periodic directions only**. An off-grid request reports the nearest
index and Cartesian offset in the periodic directions.

For each translation $\mathbf a_i$ with grid length $L_i$, the number
$L_i\,\mathbf Q\cdot\mathbf a_i/(2\pi)$ must be an integer.
Components perpendicular to the periodic directions are continuous.
For a chain along x these are $Q_y$ and $Q_z$. For a layer in the yz
plane, $Q_x$ is continuous. The open components enter the basis phases
and neutron projection while the periodic Hamiltonian momentum stays
fixed. Use `frame="cartesian"` or
`frame="inverse_angstrom"` to give them in physical units.

For example, the [square model](#first-calculation) has grid length
8 in x and y. In the default frame `[.25, 0, .137]` is allowed.
Moving .137 to the first coordinate would put the point off the grid.

```python
lifted = sw.point([.25, 0, .137])
observed = calc.run(lifted).q.reshape(3)
np.testing.assert_allclose(observed, 2*np.pi*np.array([.25, 0, .137]))
```

[Bare harmonic modes and one-magnon tensors](#harmonic-modes-and-equal-time-correlations)
and the [model-level ordering methods](#evaluate-between-grid-points)
accept continuous momenta. Swim uses the physical Q for basis phases
and neutron projection and treats Q and −Q separately.

## Points, paths, planes and volumes

```text
sw.point(q, *, frame="hkl", approach=None)
sw.path(points, *, frame="hkl", count=None, labels=None)
sw.plane(pattern=None, *, u=None, v=None, u_range, v_range,
         origin=(0, 0, 0), frame="hkl", approach=None)
sw.volume(*, h, k, l, frame="hkl", approach=None)
```

These geometries work with `calc.run`, `calc.plan`, `calc.stability`,
`calc.susceptibility`, `calc.static_structure_factor`, `calc.static_susceptibility`,
`calc.first_moment`, `calc.harmonic_modes` and `calc.harmonic_structure_factor`.
Supply a nonzero `approach` in the
geometry's frame for neutron projection at $\mathbf Q=0$ and for 3D dipolar limits
at any zone centre.
Paths take the direction from each segment.

- **Point.** One momentum gives one spectrum.
- **Path.** Supply two or more waypoints and optionally one label per
  waypoint. The default visits every common grid point on each segment,
  including both ends. `count` sets the number of equally spaced centres on a
  two-point path. A path purely along an open direction visits its
  two endpoints by default. Set `count` to sample the interior.
  The path coordinate is cumulative Cartesian distance.
- **Plane.** Each centre is `origin + x*u + y*v`. Give `u` and `v`
  explicitly, or use a pattern such as `"hk0"` or `"hhk"`. For `"hhk"`,
  the directions are (1, 1, 0) and (0, 0, 1). The two letters in
  alphabetical order select the horizontal and vertical axes. Set
  the limits and sample count independently in `u_range` and `v_range`.
- **Volume.** The three ranges give the first, second and third coordinates
  in the selected frame.

All ranges use `(start, stop, count)` with increasing bounds, both
endpoints included and at least two centres.

```python
gamma = sw.point((0, 0, 0), approach=(1, 0, 0))
print(calc.run(gamma).intensity().values.shape)  # (100,)

plane = sw.plane(
    "hk0", u_range=(-0.5, 0.5, 9),
    v_range=(-0.5, 0.5, 9), approach=(1, 0, 0),
)
peak = calc.run(plane, energy_window=(2.4, 2.6))
print(peak.intensity().values.shape)  # (9, 9)
```

## Plans and measurements

```text
calc.plan(geometry, *, momentum_window=None, momentum_sampling="exact", keep=None,
          energy_bin_at=None, energy_window=None, energy_windows=None, energy_sigma=0,
          form_factor=None, instrument=None, domains=None, domain_populations=None,
          symmetry_reuse=False)
calc.run(geometry, *, momentum_window=None, momentum_sampling="exact", keep=None,
         energy_bin_at=None, energy_window=None, energy_windows=None, energy_sigma=0,
         form_factor=None, instrument=None, domains=None, domain_populations=None,
         symmetry_reuse=False, save=None, scratch=None)
job.summary()
job.source()
job.run(*, save=None, scratch=None)
```

`calc.run` accepts all the options of `calc.plan` and returns a result.
The returned job exposes `momentum_window`, `momentum_sampling`, `energy_bin_at`,
`energy_window`, `energy_windows`, `energy_sigma` and `symmetry_reuse`.
Use a plan first to check grid compatibility and estimate the amount of
work before solving.

```python
job = calc.plan(line, energy_bin_at=2.5)
print(job.summary()["solver_points"])  # 9
fixed = job.run()
print(fixed.edges)  # [2.5  2.55]
```

`job.summary()` reports the eligible and sampled momentum counts, distinct
solver points, batches, grid, backend choice, retention level and estimated
`response_bytes`. This estimate excludes solver tables, diagnostics,
temporary storage and the optional [symmetry cache](#symmetry-reuse).
`job.source()` gives the input model, settings, geometry, sampling
choices and build information.

## Energy cuts

Omit the energy selection to keep a spectrum at every momentum. To
calculate a cut, pass one of these arguments to `calc.plan` or `calc.run`.

| Argument | What you get at each momentum |
| --- | --- |
| `energy_bin_at=2.5` | Spectral density in the bin containing 2.5 |
| `energy_window=(2.4, 2.6)` | Intensity integrated from 2.4 to 2.6 |
| `energy_windows=[(2.4, 2.6), (4.4, 4.6)]` | One integral per interval, in the supplied order |

With energies in meV and moment frames in $\mu_{\mathrm B}$, the first row gives
$\mu_{\mathrm B}^2/\mathrm{meV}$ per magnetic cell. The other two give $\mu_{\mathrm B}^2$ per cell. The
integrals already include the overlap widths of the energy bins.

For a window around zero, see [elastic scattering and static observables](#elastic-scattering-and-static-observables).

Use the plane from [the geometry example](#points-paths-planes-and-volumes)
to plot the second of two maps.

```python
windows = [(2.4, 2.6), (4.4, 4.6)]
maps = calc.run(plane, energy_windows=windows, energy_sigma=.05)
intensity = maps.intensity()
print(intensity.values.shape)  # (9, 9, 2)
image = intensity.energy_window(1).image()
image.plot()
```

`energy_windows` accepts a nonempty list of intervals inside the calculation's
energy range. Each lower bound must be below its upper bound. Intervals
may overlap, repeat or appear out of order. To get the mean density in
each window, divide `intensity.values` by `maps.energy_windows[:, 1] - maps.energy_windows[:, 0]`.

**Sampling.** A bin includes its lower edge and excludes its upper edge.
`energy_bin_at` keeps the original bin and all its raw samples. An integral multiplies
each bin's density by its overlap width. Swim evaluates the union of
the required samples on the original discrete grid, including any
neighbours needed for smoothing. To request unbinned values at specific
frequencies, see [C++ frequency samples](solver.md#frequency-samples-and-energy-bands).

**Energy resolution.** With `energy_window` or `energy_windows`, `energy_sigma` is a Gaussian
standard deviation in energy units. The default is zero. A positive
value uses SciPy and the same zero-padded discrete filter as
`view.integrate(lo, hi, energy_sigma=...)`. Smoothing precedes integration
and leaves the solver's Lorentzian half width `delta` unchanged. To keep
the tails of a peak, extend the calculation's energy range several
standard deviations beyond the windows.
Instrument masks and flux factors still apply at each original bin
centre. With a mask, smoothing fills missing bins with zero and restores
the mask before integration. An interval with no accepted bins gives NaN.

For CPU or CUDA, rebuild the native Python extensions after updating
the source. To try different windows later, keep a full spectrum and
use [`cut.integrate`](#plots-and-images).

## Symmetry reuse

Python solves each distinct requested momentum directly by default
(`symmetry_reuse=False`). To share site responses, pass
`symmetry_reuse=True` to `calc.plan` or `calc.run` with `energy_bin_at`,
`energy_window` or `energy_windows`. This works for points, paths,
planes, volumes and powder, including momentum windows and domain
averages. The option applies only to these energy cuts. Full spectra
and the [static observables](#elastic-scattering-and-static-observables)
keep their usual evaluation.

Compare the two maps above with the same calculation using symmetry.

```python
reuse_job = calc.plan(plane, energy_windows=windows, energy_sigma=.05,
                      symmetry_reuse=True)
print(reuse_job.summary()["solver_points"])  # 64
shared = reuse_job.run()
print(shared.reuse)
np.testing.assert_allclose(shared.array("tensor"), maps.array("tensor"),
                           rtol=2.e-10, atol=2.e-11)
```

The 9 × 9 plane has 81 physical points. Periodic copies reduce this to
64 distinct solver points on the 8 × 8 grid. With native symmetry this
example needs 18 direct solves. The output still contains all 81 points.

`job.summary()["symmetry_reuse"]` reports the request. The plan counts
distinct keys before symmetry, including any separate 3D dipolar approach
directions. After a run with reuse requested, `shared.reuse` and
`shared.summary()` report three fields.

| Field | Meaning |
| --- | --- |
| `solver_points` | Distinct requested solver keys, the same count as in the plan |
| `direct_solves` | Number evaluated directly. Subtract this from `solver_points` to count saved solves. |
| `reuse_reason` | Empty string if any solves were saved. Otherwise the reason for direct evaluation. |

**Which points can share a response?** The [C++ planner](symmetry.md#plan-equivalent-momenta)
checks unitary operations at tolerance `2e-12`. Each must preserve the
Hamiltonian, prepared order, magnetic cell and entire finite grid.
For example, a quarter turn of a square lattice preserves an 8 × 8
grid. On an 8 × 12 grid it would send some points off the grid.
Quartic iteration also requires
the [converged correction](solver.md#checking-a-quartic-symmetry) to
respect the operation. Antiunitary operations are excluded. Opposite
momenta share a solve only if an accepted operation relates them.

Swim starts from a directly evaluated site response and applies the
rotation, site permutation and translation phases once. Each physical Q
keeps its basis phases, neutron projection, form factor and instrument weights.
Averages use the original accumulation order. [Domain averaging](#domains)
is a separate choice.

To test a small difference between symmetry-related points, leave
`symmetry_reuse=False`. The mapping tolerance checks the inputs. It
does not bound the difference between independently computed spectra
near a [soft mode](solver.md#soft-modes-and-numerical-precision).

**When does Python solve an energy cut directly?** Dipolar calculations,
fewer than two distinct keys, missing native symmetry, ambiguous moment
frames or no equivalent requests all use direct evaluation. The cache
holds up to 128 MiB of representative site responses per run. When it is
full, additional groups are solved directly. Partial reuse is possible.
For example, a single point with a [momentum window](symmetry.md#reuse-with-a-domain-average)
can still contain many equivalent requests.

## What to keep

Every choice retains unpolarized intensity split into three contributions.

| `keep` | What you can recover |
| --- | --- |
| `"tensor"` | Default for a crystal. The full complex 3 × 3 response at individual Q, or the mean projected matrix for a window. Choose the neutron spin axis later. |
| `"channels"` | Scalar intensities only. Required and selected automatically for powder. |
| `"sites"` | Complex matrices with both site indices. Also supports the tensor and polarization methods. Requires individual Q and a single unrotated state. |

A full tensor costs 456 bytes per momentum and energy bin including
the three scalar intensities. For 99 momenta and 1,024 bins that is
about 44 MiB before diagnostics and metadata. Site matrix storage grows
as the square of the number of sites.

## Momentum windows and powder

```text
sw.box(*directions, axes=None, half_width=None)
sw.sample(n, seed=0)
sw.powder(*, q_range, q_bins)
```

A box moves with each measurement centre. Pass one to three
`(direction, half_width)` pairs in the geometry's frame. One direction
gives a line, two a rectangle and three a volume. The axes must be
perpendicular in Cartesian reciprocal space. An omitted direction has
zero thickness. You can also give `axes` and a scalar or list of half-widths.

```python
scan = sw.path([(0, 0, 0), (0.5, 0, 0)])
window = sw.box(((0, 1, 0), 0.25))
mean = calc.run(scan, momentum_window=window)
sampled = calc.run(
    scan, momentum_window=window, momentum_sampling=sw.sample(3, seed=57),
)
print(mean.array("drawn"))  # [5 5 5 5 5]
print(sampled.stderr().values.shape)  # (5, 100)
```

Here each $h$ averages five $k$ values from $-0.25$ to $0.25$ inclusive at $l=0$.
Widths measure distance along the normalized direction in the chosen
coordinates. Multiplying a direction by two leaves the box unchanged.
Window centres can fall between nodes. A grid window varies only
periodic components and holds open components at the centre.
To scan an open direction, vary the centres themselves. For a path
with off-grid endpoints, give an explicit `count`.

`momentum_sampling="exact"` averages every eligible grid point. `sw.sample(n, seed)`
draws up to n points uniformly without replacement per centre or shell.
All energy bins use the same draws. Phases, neutron projection, form
factors and kinematic acceptance are evaluated at each physical Q
before averaging. The result is a mean over accepted momenta at each
energy. Increasing the sample count or adding equally populated domains
requires no extra division.

For powder, pass a positive radial interval in $\text{Å}^{-1}$ and the number of
equal-width shells. Each shell includes its lower edge and excludes
its upper edge. Use a 3D cell with `angstrom_per_unit`, `dipolar=False` and no
additional window.

```python
cubic = sw.unit_cell(
    a1=[1, 0, 0], a2=[0, 1, 0], a3=[0, 0, 1],
    sites=[[0, 0, 0]], angstrom_per_unit=3.0,
)
bulk = sw.spin_model(
    cubic, fields=[[0, 0, 0.5]], order=[[0, 0, 1]],
)
for bond in cubic.neighbours():
    bulk.add_exchange(bond, -1.0)

calc3 = sw.calculation(
    bulk, grid=4, energy=(0, 7), bins=70, delta=0.05, threads=2,
)
shells = sw.powder(q_range=(0.4, 1.6), q_bins=4)
powder = calc3.run(shells)
print(powder.intensity().values.shape)  # (4, 70)
```

To keep one integrated value per shell, pass `energy_window`. Here the
bins are 0.1 meV wide. The window includes half of each end bin and
two full bins. Integrating the saved spectrum gives the same values.

```python
window = (1.45, 1.75)
curve = calc3.run(shells, energy_window=window).intensity()
print(curve.values.shape)  # (4,)
np.testing.assert_allclose(curve.values, powder.integrate(*window).values)
```

To reproduce a [website powder scan](solver.md#integrate-a-plane-or-powder-scan),
use its [Python export](#python-scripts-from-the-website). The website
samples directions at fixed radii. `sw.powder` averages grid points
within shells of finite width.

## Form factors and kinematics

```text
sw.ions
sw.ion(name, *, g=None)
sw.form_factor(j0, source, j2=None, g=2.0, name="custom")
sw.direct(ei, two_theta_range_deg=(0.0, 180.0), flux=None)
instrument.weights(q, energy)
```

`sw.ions` lists available names. `sw.ion("fe2+")` returns a callable
amplitude $F(\lvert\mathbf Q\rvert)$ with a `.source` record. Pass a name or an amplitude
as `form_factor` to apply a common $\lvert F\rvert^2$ once. Set `angstrom_per_unit` on the cell.

`calc.run` applies the factor at each momentum before averaging over
a window. For `corr = calc.static_structure_factor(q)`, multiply
`corr.intensity()` by the squared amplitude at each momentum. Use
`np.linalg.norm(corr.q, axis=-1) / cell.angstrom_per_unit` for the
radii in $\text{Å}^{-1}$. See the [Ir⁴⁺ example](symmetry.md#iridium-form-factor).

For a custom amplitude, supply three or four Gaussian pairs followed
by a constant and give a source string. With Q in $\text{Å}^{-1}$ and
$x=(Q/(4\pi))^2$, the tuple `(A, a, B, b, C, c, D)` gives

$$
R(x)=A e^{-ax}+B e^{-bx}+C e^{-cx}+D.
$$

For a fourth Gaussian, insert its amplitude and exponent before the final constant.
The amplitude is $R_0(x)+(2/g-1)xR_2(x)$. Supply `j2` when `g != 2`.
See the [coefficient sources and ion defaults](../spinwaves/README.md#form-factors).

```python
instrument = sw.direct(ei=4.0, two_theta_range_deg=(5, 135), flux="kf_ki")
measured = calc.run(line, instrument=instrument, form_factor="fe2+")
print(measured.coverage().values.shape)  # (10, 100)
```

Use meV for `ei` and all model energies. Positive energy transfer means
neutron energy loss. `two_theta_range_deg` bounds the full scattering angle in degrees.
`weights` accepts radii in $\text{Å}^{-1}$ and energy transfers in meV and returns a
Boolean acceptance mask and a flux multiplier.

Swim tests acceptance at bin centres. Rejected points contribute to
neither sum nor count. `"kf_ki"` multiplies accepted intensities by kf/ki
without changing the count. For a band, each energy gets its own average
before integration. Empty bins contain NaN and plot blank.

## Domains

`calc.run(line)` uses the prepared magnetic order. Pass `domains="average"`
to average over its distinct spatial orientations with equal populations.
The same options work on `calc.plan`. The default build uses the native
symmetry library. Builds with `-Dswim_symmetry=OFF` use `spglib` for
domain discovery.

```python
point = calc.run(sw.point([1, .5, 0]), domains="average")
domains = calc.domains()
print(domains[0].order)
```

The field in the first example leaves one orientation. With the K₂IrCl₆
calculation in notebook 07, the same call averages three domains.
For that model, use `domain_populations=[2, 1, 1]` to give the reference
domain half the population, or select two domains explicitly.

```text
calc.run(line, domains="average", domain_populations=[2, 1, 1])
calc.run(line, domains=[domains[0], domains[2]], domain_populations=[.7, .3])
calc.run(line, domains=domains[1])
```

Populations follow the supplied order, or the order of `calc.domains()`
for `"average"`. Swim normalizes finite nonnegative values with a positive
total. Zero populations drop out before grid selection and window sampling.
Inspect `job.domain_rotations` and `job.domain_populations` for the active
matrices and normalized fractions.

```text
calc.symmetries(*, grid_compatible=False)
calc.domains()
calc.domain_rotations()
sw.average(results, weights=None)
```

`calc.symmetries()` returns Cartesian 3 × 3 point operations of the
Hamiltonian. Swim finds the chemical translations, including those
hidden by an enlarged magnetic cell. It checks the translated sites,
moment frames, fields and directed exchanges in the original basis.
Use `grid_compatible=True` to keep only operations that map the entire
momentum grid onto itself. Both `calc.symmetries()` and `calc.domains()`
use doublet declarations on the input model, including for singular
moment frames. For a model from arrays, first [resolve its doublets](#doublet-search)
and export the recovered crystal with the fields and order. To inspect the underlying maps,
see [Recover a group and inspect domains](#recover-a-group-and-inspect-domains).
For the web controls, see
[Magnetic domains on the website](solver.md#magnetic-domains-on-the-website).

`calc.domains()` returns a tuple with the reference domain first.
Orders related by a chemical translation count once. The search excludes
independent spin rotations, time reversal as a separate operation and
unrelated minima. Each member `d` exposes the following quantities.

| Attribute | Meaning |
| --- | --- |
| `d.rotation`, `d.translation` | Cartesian spatial operation $\mathbf r'=R\mathbf r+\mathbf t$ with `t` in model units |
| `d.cell` | Magnetic unit cell, reoriented when the operation changes the magnetic translation lattice |
| `d.order` | Local unit spin directions in the site order of `d.cell` |
| `d.moments` | Cartesian magnetic moments per unit spin, including each site's moment frame |

`calc.domain_rotations()` returns just the rotation matrices in the same
order. You may also pass a sequence of Cartesian 3 × 3 matrices as `domains`.
Swim checks each against the Hamiltonian, evaluates inverse-rotated
momenta in the reference state and rotates each response back. See the
[worked example](../spinwaves/README.md#symmetry-related-domains).

Existing scripts can still pass `rotations` and `weights` together. These
names also remain in saved recipes. In that older interface every supplied
rotation constrains the grid, even at zero weight.

**Exact momenta.** Each point must match the periodic components
of every selected grid in that domain's coordinates. A path with no `count` takes the common grid points along each
segment, keeping both visits to an interior waypoint. With an explicit
`count`, all requested momenta must be available.

**Momentum windows.** The box stays fixed in the laboratory. Swim
enumerates or samples it on each rotated grid, applies the neutron
projection, form factor and acceptance, then forms each domain's mean
before applying its population. A denser grid in the box gives that
domain more samples with the same population. A bin with no accepted
samples in a populated domain gives NaN. For unsmoothed integrals,
each domain must contribute somewhere in the interval. With Gaussian
smoothing and a kinematic mask, Swim smooths the combined spectrum
with its per-bin mask. For powder the radial shell rotates with the domain.

For different grids, check `cut.available` for `domain_iq` at exact
momenta. Window results instead store `sample_domain` for each draw,
and `domain_eligible` and `domain_drawn` by domain and measurement row.
`domain_accepted` records the counts used in a mixed window average.

For independently calculated states use `sw.average([a, b], weights=[2, 1])`.
It returns a new result. Use matching tensor or channel data with the same
coordinates, energy bins, sampling, temperature, statistics, broadening,
`refine_green`, `vertex_product`, self-consistency, correction and
tadpole settings, and acceptance in a common Cartesian frame.
Keep the originals to change the populations later. Both interfaces
normalize nonnegative weights with positive sum and default to equal
populations.

## Result arrays

**Intensities are per magnetic unit cell.** Divide by the number of spins
in the input cell for a per-spin result. For a supercell, divide by the
number of parent copies to quote weight per parent cell. Swim already
includes the Fourier normalization for the `np.prod(calc.grid)` cells
in the periodic system. See [structure factor normalization](normalization.md)
for units, projections and a doubled-cell check.

`calc.run`, `job.run` and `sw.load` return a result, called `cut` here.
`cut.shape` describes only the momentum axes. A full spectrum appends
the energy axis. A tensor appends two more axes in Cartesian x, y, z order.

| Measurement | `cut.intensity().values.shape` for a spectrum |
| --- | --- |
| Point | `(bins,)` |
| Path | `(rows, bins)` |
| Plane | `(nu, nv, bins)` |
| Volume | `(nh, nk, nl, bins)` |
| Powder | `(shells, bins)` |

With `energy_bin_at` or `energy_window`, drop the final `bins` dimension. A point then gives
a scalar value with shape `()`. With `energy_windows`, replace `bins` by the
number of intervals, even for a single interval. Index a scalar channel
with `cut.intensity().values[..., i]`. For retained tensors, use
`cut.tensor()[..., i, :, :]` or `cut.projected_tensor()[..., i, :, :]`.

- `cut.kind`, `cut.axes` and `cut.labels` identify the geometry.
  `cut.q` gives Cartesian centres with shape `cut.shape + (3,)`.
  For powder it gives the radial centres in $\text{Å}^{-1}$.
- `cut.edges` gives the retained energy bounds. `cut.energy` gives bin
  centres, including a length-one array for `energy_bin_at`. An integrated window has only bounds.
- For `energy_windows`, `cut.energy_windows` and `cut.edges` give the same `(n, 2)` array of
  bounds, including after `sw.load`. Otherwise `cut.energy_windows` is `None`.
- `cut.summary()` reports shape, energy range, bins, retention level,
  elapsed seconds and file size. `cut.source` holds the recipe and
  `cut.model` the solver header. If [symmetry reuse](#symmetry-reuse)
  was requested, `cut.reuse` gives the solve counts and fallback reason.
- `cut.available` lists stored keys. `cut.array(key, row=None)` reads
  a dataset or a selection directly. Raw response arrays use flattened
  momentum rows, then part, then energy bin or band, even for a single
  energy.
  For site matrices each final index is `3 * site + component`.
  The dynamical `cut.array("sites")` blocks use the
  [raw iS convention](normalization.md#low-level-conventions) before
  basis phases. `cut.tensor()` already returns the physical tensor.

```text
cut.intensity(part=None, *, scale=None, form_factor=None, angstrom_per_unit=None)
cut.tensor(part=None, *, row=None, scale=None)
cut.projected_tensor(part=None, *, row=None, scale=None)
cut.coverage()
cut.stderr()
cut.reference_energies()
cut.dos()
```

`intensity()` sums the two polarizations perpendicular to Q. Access
its NumPy array with `.values`. Swim omits the absolute neutron
cross-section prefactor. For individual momenta with no previous
form factor you can apply one to this view, supplying `angstrom_per_unit` if missing.

`tensor()` returns the complex NumPy array S including the moment frames
and site phases. `projected_tensor()` returns P S P with P the projector perpendicular
to Q. A window retains the mean of P S P and supports `projected_tensor()` only.
Use `row` to read one flattened momentum row without loading the full array.

```python
xy = cut.tensor("tt", row=2)[:, 0, 1]
print(xy.imag.shape)  # (100,)
projected = cut.projected_tensor()
np.testing.assert_allclose(
    projected.trace(axis1=-2, axis2=-1).real,
    cut.intensity().values, atol=1e-12,
)
```

`part` selects transverse–transverse (`"tt"`), longitudinal–longitudinal
(`"ll"`) or mixed (`"tl"`) terms relative to the ordered spins. Omit it
to add all three once. `"tl"` already includes both mixed orders.
These channels are separate from neutron polarization.

Spectra default to density per unit energy. Use `scale="native"` for the
solver's bin sums. Integrated results have no native spectrum scale.

For the [first spectrum](#first-calculation), integrate each row over
the saved energy range. The bin widths are the only energy factors.

```python
area = cut.intensity().values @ np.diff(cut.edges)
np.testing.assert_allclose(area, cut.integrate(cut.edges[0], cut.edges[-1]).values)
per_spin = area / len(cut.model["sites"])
```

This gives the connected weight inside the saved range. A finite range
can miss tails and energy-gain scattering. For masked data use
`cut.integrate`, which skips unavailable bins and returns NaN where
none contribute. See [equal time, susceptibility and the first moment](#elastic-scattering-and-static-observables)
for calculations without an energy grid.

- `coverage()` gives the accepted fraction of draws, weighted by energy
  overlap for a band. For raw counts read `eligible`, `drawn` and `accepted`.
  For integrated cuts with an instrument, `accepted_bins` identifies the
  original energy bins in the last axis of `accepted`.
- `stderr()` estimates the sampling error of total unpolarized intensity
  for a single sampled domain. It is unavailable for a band with an
  instrument mask. A fully enumerated nonempty sample has zero sampling
  error. Otherwise fewer than two accepted draws give NaN.
- `cut.reference_energies()` reads the energies saved in `en0` along a path. These
  are harmonic by default and converged for [quartic self-consistency](#quartic-self-consistency).
  `dos()` gives the two-magnon density of states with its own histogram
  edges. These diagnostics require a full, unaveraged spectrum from one domain.
  Related datasets include `en0`, `sigma_re`, `sigma_im`, `en2_min` and
  `en2_max`. At total momentum k, the last two give the smallest and
  largest sums of mode energies over pairs (q, k − q) and all band
  combinations. Linear calculations store zeros for these bounds.
  For a spiral, see [saved spiral spectra](#saved-spiral-spectra) for the
  band order and separate histograms in `sector_dos`.
  Check `cut.available` before reading optional data.

## Polarization

```text
cut.sf(axis, *, part=None, incident=None)
cut.nsf(axis, *, part=None)
cut.chiral(axis, *, part=None)
```

These methods return views and require tensor or site data. Use a nonzero
Cartesian vector for the neutron quantization axis. Swim normalizes it.
Use `axis="q"` to follow each scattering vector, including each draw
within a window.

```python
axis = (1, 0, 0)
sf = cut.sf(axis).values
nsf = cut.nsf(axis).values
np.testing.assert_allclose(sf + nsf, cut.intensity().values, atol=1e-12)
```

The default spin-flip signal averages over the two incident signs.
`incident="+"` selects incident polarization along the axis and
`incident="-"` selects the opposite direction. The signed chiral
signal is half their difference.

```python
along_z = calc.run(sw.point((0, 0, 0), approach=(0, 0, 1)))
plus = along_z.sf("q", incident="+").values
minus = along_z.sf("q", incident="-").values
chiral = along_z.chiral("q").values
np.testing.assert_allclose(chiral, (plus - minus) / 2, atol=1e-12)
```

The two non-spin-flip intensities coincide for purely magnetic scattering.
These channels exclude nuclear scattering and nuclear–magnetic interference.

## Plots and images

```text
cut.integrate(lo, hi, *, energy_sigma=0)
cut.image(energy_sigma=0)
cut.plot(ax=None, *, energy_sigma=0, **kwargs)
view.integrate(lo, hi, *, energy_sigma=0)
view.energy_window(index)
view.slice(**where)
view.image(energy_sigma=0)
view.plot(ax=None, *, energy_sigma=0, **kwargs)
image.plot(ax=None, **kwargs)
sw.plot(data, ax=None, **kwargs)
```

`cut.plot()` and `cut.image()` use `cut.intensity()`. Python library plots
default to `"turbo"`. Use `cut.plot(cmap="cubehelix_r", vmin=0)` for
the [website's default intensity colours](solver.md#colour-scales-and-exports).

A view contains `values`, `axes`, `kind`, `edges`, `energy_windows`, `labels` and `aspect`. For
`energy_windows` select a zero-based index before plotting, for example
`maps.intensity("tt").energy_window(0).plot()`. Use
`view.integrate` to integrate a particular channel. The return is a
new view with the energy dimension removed. A positive `energy_sigma` smooths
along energy with a Gaussian of that standard deviation in energy units
before display or integration.

```python
import matplotlib.pyplot as plt

plt.style.use("default")
image = cut.sf((1, 0, 0)).image(energy_sigma=0.05)
fig, ax = plt.subplots()
mesh = ax.pcolormesh(
    image.x_edges, image.y_edges, image.data, cmap="turbo",
)
ax.set_xticks(image.ticks, image.labels)
ax.set_ylabel("Energy (meV)")
fig.colorbar(mesh, ax=ax)
fig.tight_layout()
fig.savefig("spin-flip.png")
```

To match the guide figure, set `plt.rcParams["font.family"] = "STIXGeneral"`
and `plt.rcParams["mathtext.fontset"] = "stix"` after `plt.style.use("default")`.

`image.data` is a masked array in **vertical, horizontal** order. For the
example it has shape `(100, 10)`. The two edge arrays are one element
longer than their respective dimensions. Path and plane cells are centred
on the requested coordinates and clipped at the endpoints. At each path
corner, the two half-cells meet on the tick. For manual `imshow` plots,
use the [segment data and extents](../spinwaves/README.md#control-every-pixel)
in `image.panels`.

`sw.plot(cut, ax=ax)`, `cut.plot(ax=ax)` and `view.plot(ax=ax)` return
Matplotlib axes. Omit `ax` to create a figure. Pass styling arguments to
the underlying `pcolormesh`, `plot` or `stairs` call. For a plane, select
an energy or integrate a band first. For a volume, select one exact
coordinate to obtain a plane. This example uses [the cubic calculation](#momentum-windows-and-powder).

```python
cube = sw.volume(
    h=(-0.5, 0.5, 5), k=(-0.5, 0.5, 5),
    l=(-0.5, 0.5, 5), approach=(0, 0, 1),
)
volume = calc3.run(cube, energy_window=(2.4, 2.6))
layer = volume.intensity().slice(l=0)
print(layer.values.shape)  # (5, 5)
```

## Python scripts from the website

**Plots, CSV files and exported Python arrays use the same
[per-cell normalization](normalization.md#units-and-energy-bins).**
An inelastic path or powder **Spectrum** gives density per meV.
An inelastic plane or [**Integrated** powder scan](solver.md#integrate-a-plane-or-powder-scan)
gives the integral over its energy window. Divide by the window width
in meV to compare with a mean density.

On the [Swim website](https://jeffrau.github.io/swim/), choose **Save →
Python script** for the current draft. To reproduce a completed
calculation, open it in **Results** and choose **Export → Python script**.
This uses the inputs saved with the run, even if you have since
edited the model. During a [comparison](solver.md#compare-saved-calculations),
choose A or B in the export menu.

**Check the units before comparing arrays.** CSV files and figures use
the [project units](solver.md#project-units) selected in the header.
The Python script uses meV for energies and `kbt`, tesla for
`field_tesla` and $\text{Å}^{-1}$ for Cartesian momenta. To compare directly,
select **Å** and **meV** before exporting the CSV. You can change
units in Results without running the calculation again. See
[how to convert densities and integrated weights](solver.md#units-in-plots-and-exports).

The comments at the top of the script identify the browser build.
**Save** records the current build. **Results → Export** records the
build that produced the selected result, even after a website update.
Look for the package version, source revision when available, and the
SHA-256 hash of `spin-waves.js` for inelastic calculations or
`swim-static.js` for equal time, susceptibility and the first moment.
If the saved run predates these records, the header says
`Solver revision not recorded.`
Running the script uses your installed Swim library.

Under **Model → Sites**, the [spin length](solver.md#set-the-spin-length)
in **Spin · All sites** becomes the `spin` argument of `sw.calculation`.
For example, entering `5/2` exports `spin=2.5`. The rows of `order` give
the individual unit directions.

For the [square and triangular examples](solver.md#square-and-triangular-examples),
the script builds the one-site parent with `sw.layer_group`, declares
each independent exchange once and calls `parent.supercell`. It then
sets `model.fields` and `model.order` for the magnetic sites. In
**Square J₁–J₂**, the two `crystal.add_exchange` calls generate eight
bonds in the stripe cell, or 16 directed entries in `model.exchanges`.

The default inelastic paths use `sw.path(..., frame="hkl")` in the
parent's conventional coordinates. Keep the exported `orientation`
to preserve the laboratory direction of each momentum. The first
parent vector lies at $+45^\circ$ to the x axis in both Néel examples
and $-30^\circ$ in both triangular examples. In the stripe model
it points along +x.

For a [spiral](solver.md#spirals-on-the-website), these directions
belong to the reference cell. The script calls
[`model.rotating_frame`](#rotating-frames) with the requested pitch in
`frame="primitive"` and the normal in solver spin axes. It passes
`spiral_q="exact"` or `"nearest"` to `sw.calculation`. For the chain
example, inspecting `calc.requested_q` and `calc.effective_q` on ten
cells with **Nearest** gives `[0.25, 0, 0]` and `[0.2, 0, 0]`.
Use [Model and plan](solver.md#saving-and-reopening-a-spiral) or the
Python script to save the spiral. **Solver cell** text cannot represent
the rotation. If a script for a spiral lacks `model.rotating_frame`,
reopen the original project in a build with the spiral editor and
export the script again.

To change the applied field in the exported script, edit `field_tesla`.
Each row is a laboratory vector in tesla. The script multiplies it by
`0.05788382` to set [`model.fields` in meV](#magnetic-fields). The **Square
in a field** preset gives a stored z component of 3.6 meV. Its $g=2$
then gives $h=7.2\,\mathrm{meV}$.

Save the file as `spectrum.py` beside your notebook. With the
[Python interface](../spinwaves/README.md#installation) installed, run
`python3 spectrum.py` to calculate and plot the result. Importing the
file calculates the arrays without opening a figure. For an inelastic
spectrum or a plane showing intensity, use the exported script's default
colour map.

```python
import matplotlib.pyplot as plt
import spectrum

x, y = spectrum.x, spectrum.y
fig, ax = plt.subplots()
mesh = ax.pcolormesh(
    x, y, spectrum.intensity, shading="nearest", cmap="cubehelix_r", vmin=0,
)
fig.colorbar(mesh, ax=ax, label="Intensity")
plt.show()
```

For a static plane showing an off-diagonal component such as **Re xy**,
the script uses `cmap="RdBu_r"` and omits `vmin`. For other
[first moment](#first-energy-moment) planes, it uses `cubehelix_r`
with `vmin=min(0, intensity.min())` so negative values remain visible.
Both colour maps come with Matplotlib. The exported script uses STIX
for labels, ticks and equations. To keep the browser palette, use
[**Results → Export → Export plot…**](solver.md#export-a-plot) for a PDF
or PNG. To change the script's colours, edit `cmap` in `ax.pcolormesh`.
The colour limits only affect the plot. Negative values remain in `intensity`.

The interactive map and its PDF and PNG exports show each sampled
cell in a single colour. The `shading="nearest"` example above likewise
keeps the cells separate. Increasing the figure resolution leaves the
samples in `spectrum.intensity` unchanged.

On the website, both spectra and [static observables](solver.md#choose-an-observable)
use a WebAssembly build of the CPU solver.
When comparing results, use the same Swim revision and allow for
floating-point rounding.

The website enables [symmetry reuse](solver.md#symmetry-reuse-on-the-website)
by default. Exported scripts keep Python's direct evaluation, so the
number of solves can differ. In Python you can opt in to
[symmetry reuse for energy cuts](#symmetry-reuse).

The [material examples](solver.md#magnetic-form-factor) enable
**Magnetic form factor** by default. Whenever this option is on
for an inelastic or equal-time run, the exported `intensity` already
includes $\lvert F(Q)\rvert^2$ once per sample. The script uses `sw.ion` for the
80 tabulated entries. Notebook 07's Ir⁴⁺ fit is outside `sw.ions`,
so the script supplies its coefficients to `sw.form_factor`.

For example, the Yb₂Ti₂O₇ project has `model.ion` set to `"yb3+"`
and `plan.form_factor` set to `true`. The script uses `ion = sw.ion("yb3+")`.
For a direct inelastic scan, use `calc.run(line, form_factor="yb3+")`.
For equal time, see [how to weight the static intensity](#form-factors-and-kinematics).

For a static run, `intensity` contains the selected tensor component,
summed over TT, LL and TL. For equal time this is the connected response
by default. **Bragg peaks → Include** adds the Bragg weight. The script
reproduces **Total** even if you display one **Contribution** in Results.

For a map `intensity` has shape `(len(y), len(x))`. Integrated powder
scans, static paths and static powder scans give a one-dimensional
curve with no `y` array. Use `plt.plot(spectrum.x, spectrum.intensity)`
for a continuous curve. To read the existing numbers or individual
contributions without a new calculation, export CSV.

| Measurement | `x` | `y` |
| --- | --- | --- |
| Path | Distance along the path in $\text{Å}^{-1}$ | Energy in meV for inelastic spectra only |
| Plane | H along u | K along v for all observables |
| Powder | Momentum magnitude in $\text{Å}^{-1}$ | Energy in meV only for **Output → Spectrum** |

For a [path with breaks](solver.md#edit-a-momentum-path), the script
uses one `sw.calculation` for all segments. At a break, consecutive
entries of `x` share a distance but can represent different momenta.

- `spectrum.breaks` lists the zero-based **waypoint indices** where new
  segments start. For example, `[2]` puts a break before the third waypoint.
- `spectrum.segment` gives the **segment number** of each sampled point,
  starting at 1 as in the CSV. To extract the second segment, set
  `keep = spectrum.segment == 2` and use `spectrum.x[keep]` and
  `spectrum.intensity[..., keep]`. Plot static curves one segment at a
  time so the line skips the jump.

For a plane, `x` samples the H range and `y` samples the K range.
Both have **Pixels per axis** entries. In the
[K₂IrCl₆ example with separate ranges](solver.md#momentum-planes-on-the-website),
`x` runs from −1 to 1 and `y` from −0.5 to 0.5. The last column of
the first row, `intensity[0, -1]`, gives **1.239937 $\mu_{\mathrm B}^2$** per magnetic
cell at (1, 1, 0.5) in conventional HKL. Turning off the Ir⁴⁺ form
factor gives **1.546297 $\mu_{\mathrm B}^2$**.

The script stores `origin`, `u` and `v` in Cartesian $\text{Å}^{-1}$ even for HKL
input. The momentum at `intensity[j, i]` is `origin + x[i]*u + y[j]*v`.
Switching the plane view changes the axes, cursor and CSV coordinates.
The Python arrays keep the same sampling order. To compare the momentum
components directly, export the CSV in **Cartesian** with **Length** set to Å.

See [matching a static website result](#match-a-static-website-result)
for Bragg peaks, tensor components and sampling.

For **Symmetry** models, the script creates a crystal with `sw.space_group`
or `sw.layer_group`. Each Wyckoff representative has one `crystal.add_orbit`
call. Each independent bond has one `crystal.add_exchange` call. Edit the
named `coefficients` to change all symmetry-related bonds together.

Fresh **Cs₂CuCl₄** and **ZnCr₂Se₄** projects both export `linear=False`
without quartic iteration. Each script uses the numeric pinning stored
in the plan. Saved projects and earlier runs keep their own settings.

The [Cs₂CuCl₄ example](solver.md#a-spiral-in-a-copper-layer) exports
`sw.layer_group(35, ...)` and [two exchange calls](symmetry.md#zigzag-exchange-in-a-copper-layer).
In the script, `spiral_q="nearest"` rounds the pitch at calculation
setup. The path already contains the sampled waypoints. On the preset
$188^2$ grid, `calc.effective_q` and `waypoints[1]` both give
$(13/47,13/47,0)$ in primitive coordinates. The path has
`intensity.shape == (300, 377)`. At the marker Q, `intensity[:, 52]`
includes the Cu²⁺ form factor and `q[52]` gives the laboratory momentum
$(0.456922,0,0)$ in $\text{Å}^{-1}$. With `pinning=5e-6`, the nonlinear
spectrum includes negative samples. For example, `intensity[182, 31]`
is about $-8.70986$ at `y[182]` $\simeq 0.33367$ meV. The default plot
uses `vmin=0`. Use `vmin=intensity.min()` to see the negative range
and keep the signed values when integrating.

To [estimate the quantum pitch shift](#quantum-pitch-shift), make a
separate calculation with the original classical pitch and
`spiral_q="exact"`. The preset uses `"nearest"` to put the spiral and
the marked path point on the same finite grid.

The [ZnCr₂Se₄ example](solver.md#a-helix-on-the-pyrochlore-lattice)
exports five exchange calls for four neighbour shells. The two
[third-neighbour orbits](symmetry.md#two-third-neighbour-orbits) have
equal initial values and can be edited independently. The exported
pitch `[4/17, 4/17, 0]` is in the primitive frame. The default
$34^3$ grid gives one continuous path with `intensity.shape == (200, 25)`.
Use `intensity[:, 8]` at the Goldstone point G and `intensity[:, 16]`
at the pseudo-Goldstone point P. With the preset `pinning=0.00018429229367437078`
and `delta=0.042` in meV, `y[np.argmax(intensity[:, 16])]` gives a peak
at 0.580 meV. The corresponding maximum at G is 0.030 meV.
At zero energy, cancellation at G can leave tiny residuals of
opposite signs in Studio and Python. On this grid each is below
$10^{-13}$ of the peak height at G.

For a fast linear comparison, set **both** `linear=True` and `pinning=0`
in `sw.calculation`. With `grid=[68, 68, 68]`, G and P move to columns
16 and 32 of 49. To try $48^3$, choose **Nearest** for both grid
settings in Studio before exporting. The script then uses the effective
waypoints and adjusts the ideal Cr directions for the rounded pitch.
G and P are at columns 11 and 22 of 34.

In these unpinned linear runs, the residual at zero energy at P is
below $10^{-12}$ of the column maximum in Studio and Python.
Use the band energies to locate the soft modes.

For [single-ion anisotropy](#single-ion-anisotropy), a symmetry model
uses `crystal.add_single_ion(i, coefficients=...)` once per affected
orbit. An explicit model uses `model.add_single_ion(i, K)` at
each affected site. Both forms use K in the model's spin axes, even
if you edited it in **Local** view. Each call stores 2K in the
directed exchange list.

For magnetic supercells, install a Python build with the native symmetry
extension and [`spin_model.supercell`](#magnetic-supercells). The script
restores any custom parent site ordering and calls `parent.supercell`
in the same sequence as the editor. If the editor
[recovered a parent](solver.md#edit-a-model-and-restore-symmetry) from
an explicit magnetic cell, the script also puts the expanded sites
back in the original order and adjusts bond shifts for translated
images. It removes bonds across open edges only after the final
expansion, then sets each site's field and spin direction.
**No symmetry** models keep explicit sites and exchange matrices.

For example, the [K₂IrCl₆ script](symmetry.md#type-iii-order-on-the-fcc-lattice)
builds the cubic parent from space group 225, Wyckoff position 4a and one
nearest-neighbour exchange. `parent.supercell(q=[1, 0, .5])` gives four
sites. The script then sets `model.order` to the collinear Z domain.
To change the exchange throughout the cell, edit the parent coefficients
and rerun the construction.

The script preserves the order, grid, temperature, pinning,
linear or nonlinear treatment, quartic iteration settings and active
domain populations. Python chooses the backend and thread count.
Studio saves and exports [Order pinning](solver.md#order-pinning-on-the-website)
as a number in meV, including values set by the button. Changing `grid`
in the script keeps that field fixed. To estimate it again, see
[Zero modes and pinning](#zero-modes-and-pinning).

The script preserves the reference and its corrections. For a new
[quartic choice](#one-loop-response-on-a-quartic-reference), look for
`self_consistent="quartic"`, `corrections="one_loop"` and the selected
`tadpole`. Gaussian-only runs omit the last two keywords. A nonlinear
inelastic export includes `vertex_product=True` if enabled. After
[Gaussian relaxation](solver.md#relax-the-order-on-the-website), the
script uses the resulting spin directions directly. To repeat that
search from the original order, see [`relax_order`](#relax-the-order-at-fixed-pitch).

For quartic runs the script always writes the method selected under
[**Iteration settings → Solver**](solver.md#quartic-iteration-on-the-website).
**Anderson** (default), **Broyden** and **Linear mixing** give
`quartic_solver="anderson"`, `"broyden"` and `"mixing"` respectively.
An older **History** result with no recorded method exports `"mixing"`.
Project files and Python scripts omit the converged quartic solution.
The script solves the equations in Python even when the website
[reused an earlier solution](solver.md#reuse-a-quartic-solution).

For a path, the script uses the [effective waypoints](solver.md#pitch-and-waypoint-sampling)
from Studio, including any rounding for the chosen grid. This also
applies to paths without a spiral. The Studio plan key `waypoint_q`
controls path sampling. In Python, `spiral_q` controls only the
[rotating frame](#rotating-frames). To sample a new grid with
**Nearest**, update the grid in Studio and export again.

For inelastic spectra, the script also matches these sampling choices.

- **Energy sampling.** The browser takes one sample at the lower edge
  of each bin. The script matches it with `calc.nraw = bins` and
  `omega = calc.edges[:-1]`. For planes and integrated powder,
  `energy_window=(lo, hi)` sums the sampled density over `[lo, hi)`
  with the bin widths included. The script sets `lo` and `hi` from
  **Integration window**.
- **Paths.** With dipoles off, the script uses one `sw.path` per
  continuous segment. Waypoints use the parent's conventional `hkl`
  coordinates for periodic symmetry supercells and `primitive`
  coordinates otherwise. [Dipolar paths](#match-a-dipolar-website-result)
  use `sw.point` at each sampled momentum, with a fixed dipolar limit
  in bulk. Both exports keep one copy of each junction within a segment
  and use laboratory x for neutron projection at zero momentum.
- **Planes and powder.** The script calls `calc.run` with `sw.point` and
  `keep="sites"` at each distinct grid node. It applies the browser's
  momentum sampling, phases and projection to the site tensors.
  Powder averages use equally weighted Fibonacci directions at each
  radius, including the two endpoints of the radial range.
  New **Grid cells** planes and their scripts use the same
  [nearest-point rule for ties](solver.md#choose-an-observable).
  Export again after changing the lattice or grid to update the cell
  boundaries.

### Check an interpolated sample

For **Linear interpolation** on planes and for powder scans, the
[sampling rule](solver.md#sampling-between-grid-points) is the same for
inelastic and static data. In the script, `q` is the requested Cartesian
momentum in the reference domain and `g` gives its grid coordinates.
For each corner `node`, the script uses
`phase_q = q + (node - g) @ step` for the site phases. Only the lookup
index wraps with `node % lengths`. The projection and optional form
factor use the requested detector momentum. Since the same linear
projection applies to every corner, the script can project each
corner's contribution before adding it to the sample.

To check a sample at $h=7/8$ on a four-cell chain, average the two
neighbouring physical tensors. Here `t` moves the second site by whole
periods. The two exchange shifts compensate that move. The interpolated
$\chi_{xx}$ is the same for both choices of cell.

```python
import swim as sw

def midpoint(t):
    model = sw.spin_model([[1., 0, 0]])
    for x in (0., .5 + t):
        model.add_site([x, 0, 0], order=[0, 0, 1], field=[0, 0, 1])
    model.add_exchange(0, 1, [-t, 0, 0], -1.)
    model.add_exchange(0, 1, [-1 - t, 0, 0], -.4)
    calc = sw.calculation(model, grid=4, spin=.5, linear=True, threads=1)
    return sum(calc.static_susceptibility([h, 0, 0]).total[0, 0].real
               for h in (.75, 1.)) / 2

print(round(midpoint(0), 9), round(midpoint(1), 9))  # 0.440068959 0.440068959
```

**Replaying an older result.** Open the run from **History** and choose
**Results → Export → Python script** to keep its original sampling. Older
interpolated planes and powder scans used the requested momentum for
the site phases at every corner. For older **Grid cells** planes,
the grid readout and script retain the original tie rule, and the
script keeps the original momenta for projection and form factors.
To use the current rules, choose **Load inputs** and run again, or
export the draft with **Save → Python script**.

### Match a dipolar website result

With [**Dipolar interactions**](solver.md#dipolar-interactions-on-the-website)
enabled, the exported script passes `dipolar=True` and sets
`ewald_cutoff` in `solver`. The periodic translations determine whether
Swim sums over a chain, a layer or a bulk crystal.
**Auto** uses the default splitting. For **Manual**, the exporter converts
the splitting to inverse model length units for `ewald_lambda`. For
example, $0.46\,\text{Å}^{-1}$ with `angstrom_per_unit=3.5` gives
`ewald_lambda=1.61`.

**Chain or layer.** The raw modes have a unique limit at $\Gamma$.
With open edges, the script keeps the surviving translations in their
original order. For example, open **a** in a crystal. The resulting
slab has `model.cell.dim == 2`. Its first two translations are **b**
and **c**, so a retained shift `[0, 1, -1]` becomes `[1, -1, 0]`.
All sites keep their Cartesian positions, moment frames and fields.
A third translation with a single grid point would still repeat the
slab. Use Swim 0.8.0 or later for [isolated dipoles](ewald.md).

Here is the [chain check](solver.md#dipolar-interactions-on-the-website)
with isotropic ferromagnetic exchange and the spin along the chain.

```python
import numpy as np
import swim as sw

chain = sw.unit_cell([1, 0, 0], sites=[[0, 0, 0]], frames=[2*np.eye(3)],
                     angstrom_per_unit=1.)
axial = sw.spin_model(chain, order=[[1, 0, 0]])
axial.add_exchange(0, 0, [1, 0, 0], -1.)
wire = sw.calculation(axial, spin=.5, grid=8, linear=True, dipolar=True)
gap = wire.harmonic_modes([0, 0, 0]).energies[0]
print(f"{gap:.6f}")  # 0.774339 meV
```

For neutron intensity at physical $\mathbf Q=0$ use
`wire.run(sw.point([0, 0, 0], approach=[1, 0, 0]))` to match Studio's
laboratory x projector. This direction has no effect on the chain gap.

**Bulk.** Studio uses one Cartesian `gamma_direction` in the reference
domain. A Python `sw.path` takes its limit from each segment's tangent. To
reproduce Studio even at corners, the inelastic script evaluates
`sw.point` at each exact momentum with `frame="cartesian"` and
`approach=gamma_direction`. The static script passes this direction to
the tensor method. Plane and powder scripts use `frame="grid"` and
convert the direction with `gamma_direction @ np.linalg.inv(calc.step)`.
Studio's powder export interpolates the surrounding grid points for
each direction. The separate [`sw.powder` shell average](#momentum-windows-and-powder)
requires `dipolar=False`.

Check the zone-centre band of the **Simple cubic ferromagnet** starter.
To repeat the calculation with an identity site frame, change `g`
from 2 to 1 and keep the lattice scale fixed.

```python
import numpy as np
import swim as sw

g = 2.
cubic = sw.unit_cell(np.eye(3), sites=[[0, 0, 0]], frames=[g * np.eye(3)],
                     angstrom_per_unit=1.)
ferro = sw.spin_model(cubic, order=[[0, 0, 1]])
for bond in cubic.neighbours():
    ferro.add_exchange(bond, np.diag([-1., -1., -1.1]))

bulk = sw.calculation(ferro, spin=.5, grid=6, linear=True, dipolar=True)
for direction in ([1, 0, 0], [0, 0, 1]):
    centre = sw.point([0, 0, 0], frame="cartesian", approach=direction)
    print(f"{bulk.harmonic_modes(centre).energies[0]:.6f}")  # 0.703384 then 0.300000
```

The [Ewald grid](solver.md#preparing-the-ewald-grid) depends on geometry,
grid momenta, cutoff and splitting. Successive calculations in the same
Python process and backend can share it automatically, up to 64 MiB.
For example, changing `g` to 1 and rebuilding the model gives
0.437250 meV along x and 0.300000 meV along z with the same geometry.
The static uniform tensor stays separate from the directional limit.

The limit also affects internal sums away from the zone centre.
For [domain averages](#domains), the script uses the same direction
in the reference domain and applies the neutron projector in laboratory
coordinates. At $\mathbf Q=0$ Studio sums the laboratory yy and zz
entries, even for a z dipolar limit. For that last point,
`bulk.run(centre).intensity()` would sum xx and yy. To keep the
website's projector, use the tensor directly.

```python
response_at_z = bulk.run(centre).tensor()
studio_neutron = (response_at_z[:, 1, 1] + response_at_z[:, 2, 2]).real
```

This selects the same components. To match the energy samples too,
use the [exported script](#python-scripts-from-the-website).
See also the [quartic check](../spinwaves/README.md#checking-a-dipolar-calculation).

### Match a static website result

Choose the Python call that matches the website's
[Observable](solver.md#choose-an-observable). Both interfaces default
to **Moments**. For **Spins**, pass `moments=False`.

| Website selection | Python tensor |
| --- | --- |
| Equal-time structure factor, **Exclude** Bragg peaks (default) | `calc.static_structure_factor(q, include_bragg=False).connected` |
| Equal-time structure factor, **Include** Bragg peaks | `calc.static_structure_factor(q).total` |
| Static susceptibility | `calc.static_susceptibility(q).total` |
| First moment, **Ordered** (default) | `calc.first_moment(q).total` |
| First moment, **Symmetrized** | `calc.first_moment(q, symmetrized=True).total` |

Python includes Bragg peaks by default for equal time. The website
starts with them excluded. Susceptibility always uses the connected
response.

For the [first moment](#first-energy-moment), the script passes
`symmetrized=False` for **Ordered** and `True` for **Symmetrized**.
The array `intensity` holds the selected component in $\mathrm{meV}\,\mu_{\mathrm B}^2$ per cell
for moments in $\mu_{\mathrm B}$. Paths and powder scans give one value per `x`.
A plane gives `intensity[j, i]` at `x[i]`, `y[j]`.

At $\mathbf Q=0$ the website uses +x for **Transverse to Q**.
This leaves the yy and zz entries. The [first Python example](#first-calculation)
uses an 8 × 8 grid, $h=0.5\,\mathrm{meV}$, spin ½ and an identity frame.

```python
origin = sw.point((0, 0, 0), frame="cartesian", approach=(1, 0, 0))
corr = calc.static_structure_factor(origin, include_bragg=False)
response = calc.static_susceptibility(origin).total
print(corr.intensity())                          # 0.25
print((response[1, 1] + response[2, 2]).real)   # 1.0 per meV
```

Including the Bragg peak raises the first value to 16.25. The second
value sums responses to two perpendicular fields. Choose **zz** for
the response to a field along z alone, here zero. For **Im xy**, use
`corr.connected[0, 1].imag`, here +0.25.

To compare with **Starting lattices → Square ferromagnet**, set
the exchange to −1 meV on all three diagonal entries and use the
same grid and spin. Keep $g=2$ and enter `0.25 / 0.05788382` T
along z (about 4.319 T). Choose **Spins** for the numbers above.
With **Moments**, the connected intensity is 1 $\mu_{\mathrm B}^2$ per cell,
the total including Bragg is 65 $\mu_{\mathrm B}^2$ and the transverse susceptibility
is 4 $\mu_{\mathrm B}^2/\mathrm{meV}$. The susceptibility is a response to a field in energy
units, independent of the unit chosen for the field control.

To see what **Form** changes, choose **First moment** and **Im xy**.
At $\Gamma$ the spin has a single pole with energy 0.5 meV and imaginary xy
weight 0.25. Reversing the operator order changes the sign of that
weight, so the symmetrized result vanishes.

```python
ordered = calc.first_moment(origin)
fsum = calc.first_moment(origin, symmetrized=True)
print(ordered.total[0, 1].imag)  # 0.125
print(fsum.total[0, 1].imag)     # 0.0
```

These values match **Spins**. With $g=2$, **Moments** gives 0.5 $\mathrm{meV}\,\mu_{\mathrm B}^2$
for **Ordered** and zero for **Symmetrized**.

All three Python calls require exact grid points. The exported script
handles the website's sampling for you.

- **Path.** The script converts magnetic primitive waypoints to Cartesian
  Q and visits each junction once within a segment. A direct `sw.path`
  call visits each interior waypoint twice and uses each segment's
  direction at $\mathbf Q=0$.
- **Plane and powder.** The script requests unphased blocks with
  `sites=True` at the required grid points. It [sums over sites](solver.md#sampling-between-grid-points)
  using each point's own phases, rotates the tensor into the laboratory
  frame and projects it onto the selected component. Powder averages use
  Fibonacci directions. To compare a plane directly with `sw.plane`, use
  **Match grid** on the website when available. Transpose the `(u, v)`
  scalar map from `sw.plane` to match the exported `(v, u)` array.

## Saving, loading and queues

```text
cut.save(path)
sw.load(path, *, supersample=None, powder=None)
sw.info(path)
cut.spin_model()
sw.queue(jobs, *, out, scratch=None)
```

`cut.save` writes a new HDF5 file. Use `calc.run(..., save=path)` to write
as you go. Both refuse to overwrite an existing file. `sw.info` returns
the summary and `sw.load` opens a result with data read on demand. You
can inspect and plot HDF5 results without a native build.

With [`pinning="auto"`](#zero-modes-and-pinning) the recipe records
`cut.source["pinning_requested"] == "auto"`. The resolved number is in
`cut.source["settings"]["pinning"]` and `cut.model["pinning"]`.
Reusing the saved settings keeps that field fixed. To estimate it again
after changing the grid, pass `pinning="auto"` in place of the saved value.

For [quartic self-consistency](#quartic-self-consistency),
`cut.source["settings"]["solver"]["quartic_solver"]` records the method
used. The default and `"auto"` both save `"anderson"`. When an older
quartic result lacks this key, `sw.load` supplies `"mixing"` in memory
so you can replay the original iteration. The file stays unchanged.

For a [quartic reference](#one-loop-response-on-a-quartic-reference),
`cut.source["settings"]` and `cut.model` record the requested
`corrections` and `tadpole` when either differs from `"auto"`.
Missing keys mean `"auto"`. Thus older quartic results replay with
the Gaussian response. Use matching saved settings for `sw.average`.

To see what the calculation actually uses, read the **resolved**
choices in `calc.plan(measurement).summary()` or `cut.summary()`.
On a quartic calculation both include `self_consistent`, `corrections`
and `tadpole`. For the [dimer](#one-loop-response-on-a-quartic-reference),
the same request for an automatic tadpole gives different answers.

```python
for pair_calc in (centred, after):
    summary = pair_calc.plan(sw.point(dimer_q)).summary()
    print(summary["corrections"], summary["tadpole"])
# none off
# one_loop perturbative
```

A single result from `order="quartic_minimize"` retains the
[search diagnostics](#relax-the-order-at-fixed-pitch) in `cut.relaxation`
even after `sw.load`. Inspect `cut.relaxation.energies` to see how the
free energy changed. `cut.relaxation` is `None` for runs without
a recorded search. A domain average keeps each search under its own
`domains/i/order_relaxation` in HDF5.

Replaying the saved recipe repeats the search from the original input
directions. For a calculation at the prepared order
instead, pass `cut.array("prepared_order")` as `order` and omit
`order_approach`, `solver["angular_tol"]` and `solver["angular_max_iter"]`.
The latter two are specific to the angular search.

With `symmetry_reuse=True` the HDF5 recipe records the request and
`sw.load(path).reuse` restores the run's counts and reason, including
when all points were solved directly. With the default settings or
an older file, `cut.reuse` is `None` and the recipe omits this option.
Read `cut.source.get("symmetry_reuse", False)` for either format.

New Python results record `"legacy"` or `"window"` explicitly in both
`cut.source["settings"]["broadening"]` and `cut.model["broadening"]`.
`sw.load` treats a missing convention in older files as `"legacy"`.
For a recipe read directly from an older file, use
`settings.get("broadening", "legacy")`.

Python saves `refine_green=True` in the calculation settings and the
model header. Read `cut.source["settings"].get("refine_green", False)`
or `cut.model.get("refine_green", False)`. The key is absent by default
and in older files. It records the request, even if no frequency
needed refinement.

For the [experimental vertex product](#product-of-corrected-spin-vertices),
read `cut.source["settings"].get("vertex_product", False)` or
`cut.model.get("vertex_product", False)`. Python records the key only
when enabled. Older files use the default. `sw.average` rejects a mix
of the two settings.

The [website’s calculation history](solver.md#reopen-a-calculation)
is separate. Open exported **Model and plan** JSON files in the website
editor. `sw.load` cannot read these projects or the website’s CSV exports.

```python
cut.save("square.h5")
saved = sw.load("square.h5")
np.testing.assert_allclose(saved.tensor(), cut.tensor())
print(saved.source["settings"]["broadening"])  # legacy

restored = saved.spin_model()
finer = sw.calculation(
    restored, grid=16, **saved.source["settings"],
)
print(finer.plan(line).summary()["samples"])  # 18
```

`spin_model()` reconstructs the input model and initial order from a
single measurement and requires the native model module. When the solver
ran, `cut.array("prepared_order")` gives the actual directions used.
A fully inaccessible measurement may have no prepared order.

Small unsaved results live in memory. Above an estimated 128 MiB for the
response and working arrays, Swim uses temporary files. Pass `scratch`
to choose a temporary directory. The final HDF5 file is staged beside
its destination on a filesystem that supports hard links.

**ZIP import.** The initial 0.2.0 release raises `UnboundLocalError`
when opening ZIP archives. HDF5 files are unaffected. In builds with the
ZIP fix, `sw.load` imports a numbered path into temporary HDF5.
Give the original `supersample` to recover density units. For a complete
powder grid, pass a `powder` dictionary with `qmin`, `qmax`, `bins`,
`angstrom` and `form_factor` (`"none"` or `"Yb3+"`). These two import
options apply only to ZIP files.

```python
jobs = {
    "path": calc.plan(line),
    "point": calc.plan(sw.point((0.5, 0, 0))),
}
results = sw.queue(jobs, out="measurements")
print(results["point"].intensity().values.shape)  # (100,)
```

The queue runs named plans sequentially and returns a dictionary of
results. It writes `<name>.h5` under `out` and reuses prepared tables
for adjacent plans on the same calculation. A second call skips complete
files with matching recipes and builds. A conflicting file raises
`FileExistsError`. An interrupted measurement starts over.

## Harmonic modes and equal-time correlations

```text
calc.harmonic_modes(q, *, frame="hkl", approach=None)
calc.harmonic_structure_factor(q, *, frame="hkl", approach=None)
```

Both calls solve the bare harmonic problem directly at Q, including in
quartic mode. They use no energy bins or broadening. For example, these
two momenta lie between nodes of the [square lattice grid](#first-calculation).

```python
q = np.array([[0.137, 0, 0], [0.271, 0, 0]])
poles = calc.harmonic_modes(q)
print(poles.energies.shape)     # (2, 1)
print(poles.intensity()[:, 0])  # neutron weight of the first band

equal_time = calc.harmonic_structure_factor(q)
np.testing.assert_allclose(equal_time, poles.equal_time)
```

Pass a single three-vector, an array of shape `(..., 3)`, or a point,
path, plane or volume. For arrays, `approach` uses the same [frame](#momentum-coordinates)
as `q`. For geometries, set both on the geometry. Use `count` on a straight
path to sample between grid nodes. The default path follows the grid.

`calc.harmonic_modes` returns the following arrays. Momentum axes come first.
For `n` sites there are `n` bands per momentum. A single Q has no leading
momentum axes. In a [rotating frame](#rotating-frames), Swim stacks
the band rows for each distinct rotating momentum in the order $\mathbf Q$,
$\mathbf Q-\mathbf k$, $\mathbf Q+\mathbf k$. Sorting is within each group.
`x` and `y` keep `n` site columns in rotating axes. The amplitudes and
weights are in laboratory axes and `equal_time` remains a single tensor.

| Field | Shape at one Q | Meaning |
| --- | --- | --- |
| `q`, `approach` | `(3,)` | Cartesian Q and unit approach direction, or a zero direction if omitted. |
| `energies`, `gain_energies` | `(n,)` | Positive loss energies $\varepsilon(\mathbf Q)$ and negative gain energies $-\varepsilon(-\mathbf Q)$, each sorted by increasing magnitude. |
| `x`, `y` | `(n, n)` | Particle and hole components of each positive mode, with bands in rows and sites in columns. Each row has $\lVert x\rVert^2-\lVert y\rVert^2=1$. |
| `amplitudes` | `(n, 3)` | Complex Cartesian amplitudes of the positive modes before thermal weighting. |
| `weights`, `gain_weights` | `(n, 3, 3)` | Complex loss and gain tensors per band, including site frames, basis phases and Bose or equipartition factors. |
| `equal_time` | `(3, 3)` | Sum of the loss and gain tensors over all bands. |

`poles.intensity()` projects each loss tensor perpendicular to Q and takes
the trace. Use `poles.intensity(gain=True)` for gain. Both return one
unpolarized weight per band without a magnetic form factor. Gain weights
vanish at zero temperature. Each weight is a pole area per magnetic cell.
Sum the areas directly, with no energy-bin width or factor of $2\pi$.
For a nonreciprocal band, the gain and loss
energies at the same Q can differ in magnitude.

Use `calc.harmonic_structure_factor(q)` when you only need the connected
equal-time one-magnon tensor. If you already have the modes, read
`poles.equal_time` to avoid a second solve. Both exclude elastic Bragg
peaks, the longitudinal continuum, form factors and neutron projection.
For the interacting tensor or Bragg scattering, use
[`calc.static_structure_factor`](#static-structure-factor).

At $\mathbf Q=0$, `intensity()` needs an approach direction. For 3D dipoles, supply
one at every zone centre, even for the raw modes. At a degeneracy only
the sum of the weights over the degenerate bands is unique. If a zero
mode prevents normalization, check the order and
[estimate a pinning scale](#zero-modes-and-pinning). The scan checks
only the specified grid, even when you request continuous modes.

## Dynamic susceptibility

```text
calc.susceptibility(q=(0, 0, 0), frequencies=None, *, frame="hkl",
                    approach=None, sites=False, moments=True)
```

Use this for the complex response to an oscillating field. For a
perturbation $-\mathbf b\cdot\mathbf M$, the entry $\chi_{ij}$ gives the
response of moment $i$ to a field along $j$. At each momentum Swim
evaluates the retarded tensor at $E+i\delta$, where `delta` is the
positive broadening set on the calculation.

For the [square ferromagnet](#first-calculation), the modes at Γ, X
and M have energies 0.5, 2.5 and 4.5 meV. They occur at path indices
0, 4 and 9. Sample their resonances and project onto a circular drive.

```python
chi = calc.susceptibility(line, frequencies=[0., .5, 2.5, 4.5])
drive = chi.project([1, -1j, 0])
print(chi.total.shape)    # (10, 4, 3, 3)
print(drive.loss.shape)   # (10, 4)
print(drive.loss[[0, 4, 9], [1, 2, 3]])  # [20. 20. 20.]
```

- **Momentum.** The default is uniform ($\mathbf Q=0$). Supply a vector,
  an array of shape `(..., 3)` or a [point, path, plane or volume](#points-paths-planes-and-volumes)
  on the exact grid. For arrays, `approach` uses the frame of `q`.
  For a geometry, set the frame and direction on the geometry.
  A 3D dipolar zone centre requires a nonzero approach.
- **Frequency.** Pass a nonempty vector of finite real energies $E=\hbar\omega$
  in exchange units. Negative values, repeats and the input order are
  preserved. A single sample takes a list such as `frequencies=[0.]`.
  Omitting the argument samples the calculation's bin centres. These
  are point values, independent of `supersample` and the neutron
  `broadening` prescription.
- **Axes.** The complex arrays `tt`, `ll`, `tl` and `total` have the momentum
  shape followed by `(len(chi.energy), 3, 3)`. The total adds all three
  channels once. `tl` includes both mixed orders. With `sites=True` the
  final axes are `(3*n, 3*n)` for $n$ sites, before the basis phases.
  The default sum uses the full Q for these phases. Set `moments=False`
  for spin coordinates. See [site and moment conventions](#static-structure-factor).
- **Coordinates.** `chi.q` holds the full Cartesian momenta in radians
  per model length. `chi.approach` contains unit directions or zeros.
  `chi.energy` gives the sampled energies. `chi.sites` and `chi.moments`
  record the two switches.

The dissipative tensor `chi.loss` is $(\chi-\chi^\dagger)/(2i)$.
Taking `chi.total.imag` element by element generally gives the wrong
off-diagonal entries. Use `chi.project(b)` with `sites=False` to compute
$b^\dagger\chi b$ for a normalized real or complex three-vector. Choose
the drive in laboratory axes for moments and in the supplied spin axes
for `moments=False`. The projected arrays end in the energy axis.

The response is per magnetic cell in squared moments per energy.
Temperature enters the state and internal sums. Swim applies no external
Bose factor, neutron projector or magnetic form factor. For neutron
intensities use [`calc.run`](#plans-and-measurements).

The calculation follows the spectral solver on CPU and CUDA for quantum
and classical spins. Linear mode keeps only TT. The ordinary nonlinear
calculation uses the Dyson propagator and the active TT, LL and TL terms.
The [vertex product](#product-of-corrected-spin-vertices) affects these
terms before projection onto the drive.
The Gaussian [quartic response](#quartic-self-consistency) gives
zero TL. With [one-loop corrections](#one-loop-response-on-a-quartic-reference)
the mixed terms can contribute on the converged modes.
A sample at zero energy omits the equilibrium
variance of a conserved component. For that contribution use
[static susceptibility](#static-susceptibility).

## Electron spin resonance

```text
calc.esr(*, polarization, frequencies=None, approach=None)
```

ESR projects the uniform moment response onto the microwave field.
For the [square ferromagnet](#first-calculation) this selects the
0.5 meV resonance at Γ.

```python
esr = calc.esr(polarization=[1, -1j, 0], frequencies=[.5])
print(esr.loss)        # [20.]
print(esr.absorption)  # [10.]
```

Use a finite nonzero laboratory three-vector for a drive
$\mathrm{Re}[\mathbf b\,e^{-i\omega t}]$. A 3D dipolar calculation requires
a Cartesian `approach`. To compare several drives, compute
`calc.susceptibility(frequencies=energies)` once and call `project` on the result.
For a [spiral](#laboratory-measurements) on an incompatible grid, call
`esr` directly if the drive needs only the available momenta.

Both projections return the normalized `polarization`, `q`, `approach`,
`energy`, `moments` and the complex `tt`, `ll`, `tl` and `total`.
The scalar loss at each sample is `total.imag`. The absorption curve is
`energy * loss`, with the squared field amplitude and power conversion
factors left out. Keep the signs of both quantities.

See the [two circular polarizations](../spinwaves/README.md#electron-spin-resonance),
[C++ calls](solver.md#dynamic-susceptibility-and-esr) and
[response convention](dynamic_susceptibility.md).

## Harmonic Raman scattering

```text
calc.harmonic_raman(*, approach=None)
r.project(*, incoming, outgoing)
r.contract(coefficients)
```

Call `harmonic_raman` once at zero photon momentum transfer. The result
stores the full complex optical tensor. Change the light polarizations
on that result without repeating the spin-wave calculation.

```python
import numpy as np
import swim as sw

layer = sw.layer_group(61)
layer.add_orbit("a")
layer.add_exchange(0, 0, [1, 0, 0], tensor=np.diag([-.8, -1.2, -1.]))
magnet = layer.model(fields=[[0, 0, 1]], order=[[0, 0, 1]])
raman = sw.calculation(magnet, spin=.5, grid=8, energy=(0, 10), bins=500, delta=.02)
r = raman.harmonic_raman()
crossed = r.project(incoming=[1, 1, 0], outgoing=[1, -1, 0])
difference = r.contract([1, -1, 0, 0, 0, 0])
print(r.total.shape, crossed.total.shape)  # (500, 6, 6) (500,)
np.testing.assert_allclose(crossed.total, crossed.magnon_pair, atol=1.e-14)
np.testing.assert_allclose(difference.total, 4 * crossed.total, atol=1.e-14)
```

The fourfold rotation takes the x bond into the y bond, interchanging
the two in-plane couplings. At zero temperature the crossed signal here
comes entirely from magnon pairs. For a one-magnon line see the
[polarized ferromagnet](../spinwaves/README.md#harmonic-raman-scattering).

`project` normalizes each nonzero real or complex laboratory three-vector
and conjugates the outgoing one. For circular polarizations, for example,
pass `incoming=[1, 1j, 0]` and `outgoing=[1, -1j, 0]`. The optical axes
stay fixed in the laboratory when the spin axes change.

`contract` keeps the scale of six real or complex coefficients in
`r.components` order, `("xx", "yy", "zz", "xy", "xz", "yz")`.
Each off-diagonal coefficient includes both products, for example
$c_{xy}=e_{\mathrm{out},x}^*e_{\mathrm{in},y}+e_{\mathrm{out},y}^*e_{\mathrm{in},x}$.
The crossed diagonals above select $(R_{xx}-R_{yy})/2$, giving one
quarter of the intensity of the unnormalized difference.

| Field | Optical tensor | After projection | Meaning |
| --- | --- | --- | --- |
| `energy`, `edges` | `(bins,)`, `(bins+1,)` | Same | Bin centres and boundaries. Positive energy is photon energy loss. |
| `one_magnon` | `(bins, 6, 6)` | `(bins,)` | Creation or removal of one zone-centre magnon. |
| `magnon_pair` | `(bins, 6, 6)` | `(bins,)` | Creation or removal of two magnons at opposite momenta. |
| `thermal_scattering` | `(bins, 6, 6)` | `(bins,)` | Transfer between modes at the same momentum with different energies. |
| `total` | `(bins, 6, 6)` | `(bins,)` | Sum of the three densities above. |
| `zero_energy_weight` | `(6, 6)` | Scalar | Connected area at exactly zero transfer, kept separate from `total`. |
| `zeroth_moment`, `first_moment` | `(6, 6)` | Scalar | Full connected area and its signed energy-weighted integral. |
| `mean` | `(6,)` | Complex scalar | Expectation of the exchange Raman operator per cell. |

The spectral and moment matrices are Hermitian. A projection gives
real weights $c^\dagger I c$ and a mean $c^{\mathsf T}\langle R\rangle/N$
for $N$ magnetic cells. The disconnected product of means is excluded.
With exchanges in meV, densities are in meV per magnetic cell, areas
in $\mathrm{meV}^2$ and the first moment in $\mathrm{meV}^3$ per cell.

`crossed.total @ np.diff(r.edges)` integrates the displayed spectrum.
Each nonzero transition has a Lorentzian profile with half width `delta`.
Swim averages it over each bin. A bin containing zero still receives lines and
their tails. Exact zero transfer stays unbroadened. Both moments use
all lines at both signs **before** broadening and window selection.
The zeroth moment includes `zero_energy_weight` even outside the window.
The first moment gives it zero weight.

The Loudon–Fleury operator counts each physical exchange bond once,
including bonds to a periodic image of the same site. It uses unit
bond directions and the full exchange matrix, including Dzyaloshinskii–Moriya
couplings. Fields, single-ion terms, pinning and dipoles affect the modes
only. There is no neutron projection, moment tensor or magnetic form factor.

Use a stable bare harmonic grid with `self_consistent=None`. For 3D dipoles
supply a nonzero Cartesian `approach` to the zone centre. Both settings
of `linear` give the same Raman response, including the quadratic terms
of the optical operator. Quantum and [classical](classical.md#harmonic-raman-scattering)
statistics are supported. `supersample` and the neutron `broadening` setting
have no effect. The harmonic calculation omits interaction corrections.
In particular, a one-magnon amplitude followed by cubic conversion
can interfere with direct pair creation at the same order in $1/S$.
Use [`perturbative_raman`](#perturbative-raman-scattering) to include this interference.
See the [derivation](raman.md) and [C++ interface](solver.md#harmonic-raman-scattering).

## Perturbative Raman scattering

```text
calc.perturbative_raman(*, approach=None)
```

Compute the connected exchange Raman spectrum at zero momentum transfer
through order $S^2$ in **integrated weight**. The accuracy depends on
the chosen polarizations.

- If light can excite a single magnon, the leading weight is $S^3$.
  Swim includes the full first relative $1/S$ correction.
- If the linear optical vertex vanishes, the pair response can start at
  $S^2$. Swim gives that leading response. Its first relative correction
  would require the order $S$ terms.

The [square lattice above](#harmonic-raman-scattering) illustrates the
second case. Check the two calculations in the same polarization.

```python
p = raman.perturbative_raman()
pair = p.project(incoming=[1, 1, 0], outgoing=[1, -1, 0])
np.testing.assert_allclose(pair.order_s3, 0., atol=1.e-14)
np.testing.assert_allclose(pair.order_s2, crossed.magnon_pair, atol=1.e-14)
```

For the first case, see the [change in the one-magnon line](../spinwaves/README.md#perturbative-raman-scattering).
The result keeps the same six optical components, `project` and `contract`
as `harmonic_raman`. Each density has shape `(bins, 6, 6)` before projection
and `(bins,)` afterwards.

| Density | What it includes |
| --- | --- |
| `order_s3` | Bare one-magnon spectrum, equal to the harmonic `one_magnon`. |
| `order_s2` | Direct pair and thermal transfer terms, both orderings of the interference with cubic conversion, static and dynamical self-energies, and corrections to the optical vertices. |
| `total` | `order_s3 + order_s2`. The harmonic pair and transfer terms are already included. |

Swim includes the powers of $S$ in the arrays. They label areas at fixed
$h/S$ and $k_{\mathrm B}T/S$. The densities retain the same units and
bin averages as the harmonic result. **Keep the signs.** Expanding a
shifted line produces a derivative of its profile. At small `delta` even
`total` can have negative bins near a peak. Clipping them changes the
spectral weight.

`zero_energy_weight` is the separate connected zero-transfer area.
`zeroth_moment` and `first_moment` use the full signed response before
broadening and window selection. `mean` includes the fluctuation-induced
displacement of the spins through order $S$. All quantities are per
magnetic cell.

Use `linear=False` and `self_consistent=None` with a stationary order
and positive bare modes. Quantum and classical statistics both work.
For 3D dipoles pass a nonzero Cartesian `approach`. See the
[expansion and checks](raman.md#strict-expansion-through-order-s-squared)
and [C++ interface](solver.md#perturbative-raman-scattering).

## Elastic scattering and static observables

An elastic line has zero energy transfer. It can contain both the
Bragg peak from the ordered moments and connected fluctuations, for
example fluctuations of a conserved magnetization at finite temperature.
Swim keeps these contributions separate.

| Quantity | What to use |
| --- | --- |
| Connected scattering near zero transfer | `calc.run(q, energy_window=(-width, width))` integrates a window that can also admit nearby inelastic weight. |
| Disconnected Bragg weight | `calc.static_structure_factor(q).bragg` at a magnetic reciprocal vector. |
| Equal-time fluctuations | `calc.static_structure_factor(q).connected` sums both signs of the energy transfer and zero. Use `.total` to include Bragg weight. |
| Response to an oscillating field | [`calc.susceptibility(q, frequencies)`](#dynamic-susceptibility) samples the complex retarded response. A zero-frequency sample excludes conserved thermal variance. |
| Equilibrium response to a static field | `calc.static_susceptibility(q).total` gives the change in moment per unit field at fixed temperature. |
| [First energy moment](#first-energy-moment) | `calc.first_moment(q).total` weights every transition by its signed energy. Zero transfer contributes nothing. |

Use the same [geometry](#points-paths-planes-and-volumes) for these calls.
The spectrum excludes the Bragg peak. `energy_bin_at=0` gives a
broadened density in one bin. Its height depends on the linewidth and
sampling. Neither a bin nor a finite window isolates the connected
elastic line. Swim evaluates the equal-time tensor, static susceptibility
and first moment directly, without sampling a spectrum.

See [choosing a website observable](solver.md#choose-an-observable)
and the [Python comparison](#match-a-static-website-result).

## Static structure factor

```text
calc.static_structure_factor(q, *, frame="hkl", approach=None,
                             include_bragg=True, sites=False, moments=True)
```

Use this call for the equal-time correlation at each Q. Swim evaluates
the ordered product $\langle M^\alpha(-\mathbf Q) M^\beta(+\mathbf Q)\rangle$ per magnetic cell. The first operator
carries the phase $\exp(-i\mathbf Q\cdot\mathbf r)$. The order matters for quantum spins, so the
off-diagonal entries can be imaginary. The calculation uses no energy
grid, broadening or magnetic form factor. To match a website run with
the factor enabled, see the [equal-time Ir⁴⁺ example](symmetry.md#iridium-form-factor).

With moment frames in $\mu_{\mathrm B}$, the result is in $\mu_{\mathrm B}^2$ per magnetic cell.
The [Fourier convention](normalization.md#fourier-convention) includes
$1/\sqrt{N}$ for each operator on a grid of N cells. The basis sum includes
all site pairs with no division by the number of sites.

For the [square ferromagnet](#first-calculation), the 8 × 8 grid represents
64 cells. At zero temperature the Bragg weight at $\Gamma$ is $64S^2=16$. The
transverse fluctuations survive even away from $\Gamma$.

```python
static = calc.static_structure_factor(line)
print(static.total.shape)          # (10, 3, 3)
print(static.bragg[0, 2, 2].real)  # 16.0
np.testing.assert_allclose(static.tt[0, 0, 1], 0.25j)
diffuse = static.intensity("connected")
np.testing.assert_allclose(diffuse, 0.25)
```

Supply a single vector, an array of shape `(..., 3)`, or a point, path,
plane or volume. The periodic components of Q must lie on the
[finite grid](#momentum-coordinates).
For arrays, `approach` uses the same frame as `q`. For a geometry, set both
on the geometry. Projection at $\mathbf Q=0$ needs a direction. With 3D dipoles,
supply one at every zone centre, even for the raw tensor.

Momentum axes precede each tensor's last two axes.

| Field | Meaning |
| --- | --- |
| `q`, `approach` | Cartesian Q in radians per model length and unit approach direction, or a zero direction if omitted. |
| `tt`, `ll`, `tl` | Transverse, longitudinal and mixed fluctuations relative to the ordered spins. `tl` includes both operator orders. |
| `connected` | `tt + ll + tl`, including connected variance at zero energy transfer. |
| `bragg` | Disconnected product of the means. Its weight scales with the number of grid points. |
| `total` | `connected + bragg`. |

Bragg weight requires reciprocal coordinates of the magnetic cell
that are integers along every periodic direction. In a layer,
this allows a [Bragg rod](normalization.md#fourier-convention) along
the normal. The basis phases can modulate its intensity.

The equal-time tensor, static and dynamic susceptibilities and first
moment use the same two switches for $n$ sites.

| Site resolution | `moments=True` (default) | `moments=False` |
| --- | --- | --- |
| `sites=False` (default) | 3 × 3 Cartesian moment tensor | 3 × 3 spin tensor in the supplied spin axes |
| `sites=True` | 3n × 3n Cartesian moment blocks | 3n × 3n spin blocks in each site's own axes |

With `sites=False`, Swim sums over sites with the basis phases at the
full Q. With `sites=True` it leaves out the phases and indexes each
matrix by `3*site + component`. Use `sites=True, moments=False` for the
[local spin sum rule](../spinwaves/README.md#equal-time-spin-sum-rule).
Keep `moments=True` for a laboratory field or neutron projection.
If sites have different local axes, summing their raw spin components
mixes different physical directions.

`static.intensity(part=None)` projects perpendicular to Q and takes the
real trace. It returns one number per Q, with only the momentum axes.
Choose `"tt"`, `"ll"`, `"tl"`, `"connected"`, `"bragg"` or
`"total"`. Projection requires `sites=False`. The default is `"total"`.
For diffuse scattering alone, call `calc.static_structure_factor(line, include_bragg=False)`.
Then `bragg` is `None`, `total` raises `ValueError` and `intensity()`
defaults to `"connected"`.

The default nonlinear calculation keeps terms through absolute order $S^0$.
`linear=True` stops at order S, with only the one-magnon term in
`connected`. `self_consistent="quartic"` alone uses the converged
Gaussian contractions and gives zero `tl`. With
[`corrections="one_loop"`](#one-loop-response-on-a-quartic-reference)
the connected and Bragg terms use the converged modes, with the
remaining corrections included once. Use a stationary order with
positive internal mode energies. Near an instability, check the size of
the corrections. A truncated expansion can give negative weights.

For [single-ion anisotropy](#single-ion-anisotropy) the strict quantum
calculation includes the [extra terms from normal ordering](equal_time.md).
The quartic reference keeps the quadratic $H_4$ contacts. The
`tadpole` setting controls the one-point source from $H_3$.

Both builds evaluate this observable on the CPU. With cubic terms, the
first Bragg calculation at a reciprocal vector can require a double sum
over N grid points, $O(N^2)$. Swim caches the result for the prepared grid.
`include_bragg=False` skips this step. The website can
[share this sum across workers](solver.md#bragg-sum-progress) and
[reuse it across scans](solver.md#reuse-the-bragg-sum).
See the [derivation and independent checks](equal_time.md) and the
[C++ interface](solver.md#static-structure-factor).

## Static susceptibility

```text
calc.static_susceptibility(q, *, frame="hkl", approach=None,
                           sites=False, moments=True)
```

Use this call for the response of the moment to a weak static field
at fixed temperature. For a single Q, `chi.total[i, j]` gives the change
in moment component i per unit field along j at that wavevector. $\mathbf Q=0$
gives the uniform response. The units are squared moments divided by
energy, per magnetic cell. Use the field convention of [`model.fields`](#spin-models).
For example, the [four-Yb calculation](normalization.md#example-with-four-yb-ions)
gives $\mu_{\mathrm B}^2/\mathrm{meV}$ per cell. Divide by four for the response per Yb or by two
for the response per Yb₂Ti₂O₇ formula unit.

For a spin 3/2 in a unit field along z, the longitudinal component is
conserved. It still fluctuates at positive temperature.

```python
polarized = sw.spin_model(
    sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]]),
    fields=[[0, 0, 1]], order=[[0, 0, 1]],
)
ion_calc = sw.calculation(polarized, spin=1.5, grid=4, kbt=.6)
chi = ion_calc.static_susceptibility([0, 0, 0])
print(chi.total.diagonal().real.round(8))  # [1.26714348 1.26714348 0.47846446]
ac = ion_calc.susceptibility(frequencies=[0.])
print(abs(ac.total[0, 2, 2]))              # 0.0
```

Write $\tau=k_{\mathrm B}T$ and $n=1/(\exp(h/\tau)-1)$ for a field $h$ along $z$.
At this order the transverse response is $(S-n)/h$ and the longitudinal
response is $n(1+n)/\tau$. The latter comes from the variance at zero
energy transfer. Swim integrates the connected imaginary-time correlation
at zero Matsubara frequency, retaining this term even though the retarded
commutator of the conserved component vanishes. This explains the zero
in the [dynamic calculation](#dynamic-susceptibility). The isothermal
calculation has no disconnected Bragg peak, frequency grid or linewidth.

At positive temperature, the susceptibility weights the unbroadened
connected spectrum by $(1-e^{-E/\tau})/E$, with limit $1/\tau$ at $E=0$.
The [equal-time sum](#static-structure-factor) integrates the spectrum
without this factor. See the [field derivative check](../spinwaves/README.md#check-the-field-derivative).

Pass a single vector, an array of shape `(..., 3)`, or a point, path,
plane or volume on the [exact grid](#momentum-coordinates). For arrays,
`approach` uses the same frame as `q`. For geometries set both on the
geometry. A 3D dipolar zone centre needs a nonzero approach direction.

- `chi.q` gives Cartesian momenta in radians per model length.
  `chi.approach` holds unit directions of approach, or zeros where
  omitted. `chi.sites` records the choice of site resolution.
- `chi.total` is `chi.tt + chi.ll + chi.tl`. The channels are transverse,
  longitudinal and mixed relative to the ordered spins. `tl` includes
  both mixed orders. Momentum axes precede the matrix axes.
- [Site and moment choices](#static-structure-factor) match the
  equal-time calculation. For a real Cartesian unit vector `b`, use
  `(b @ chi.total @ b).real` with the defaults for the response along
  the applied field. The field direction is independent of Q and
  `approach`. See the [plane example](../spinwaves/README.md#neutron-and-susceptibility-maps).

The default nonlinear calculation keeps the first relative $1/S$
correction. Use a stationary order with positive reference modes
across the grid. The response holds the domain population and any pinning
fixed. `linear=True` gives only the leading transverse term.
For a quartic reference this call requires
[`corrections="one_loop"`](#one-loop-response-on-a-quartic-reference).
It evaluates a perturbative response on the accepted state. It does
not reoptimize the mean fields or the order under the probe.

A zero at the requested momentum makes the static inverse singular.
Even for a regular ferromagnetic zero at zero temperature, use
[`calc.pinning_scale(require_gap=True)`](#choose-a-field) to estimate
a field and pass it explicitly to a new calculation.

For classical spins, $k_{\mathrm B}T$ times `chi.total` equals the connected
[equal-time tensor](#static-structure-factor). Quantum spins generally
require the two observables separately. See the [worked example](../spinwaves/README.md#static-susceptibility),
[C++ interface](solver.md#static-susceptibility) and
[derivation](static_susceptibility.md).

## First energy moment

```text
calc.first_moment(q, *, frame="hkl", approach=None, sites=False,
                  moments=True, symmetrized=False)
```

Use this call for the signed integral $M_1(\mathbf Q)=\int E\,S(\mathbf Q,E)\,\mathrm dE$ over the
full spectrum before broadening. Neutron energy loss contributes with
a positive sign and gain with a negative sign. The factor E removes both
Bragg peaks and connected fluctuations at zero transfer. With energies
in meV and moments in $\mu_{\mathrm B}$, the units are $\mathrm{meV}\,\mu_{\mathrm B}^2$ per magnetic cell.
There is no form factor, bin width or extra factor of $2\pi$.
On the website, choose [**First moment**](solver.md#choose-an-observable).
The [Python export](#match-a-static-website-result) keeps the selected
**Form**.

For the [polarized spin above](#static-susceptibility), the ordered
tensor has an imaginary xy component. Use `symmetrized=True` for the
quantum f-sum, half the thermal expectation of the double commutator.

```python
origin = sw.point([0, 0, 0], approach=[0, 0, 1])
first = ion_calc.first_moment(origin)
fsum = ion_calc.first_moment(origin, symmetrized=True)
print(first.total[0, :2].round(8))  # [0.63357174+0.j  0.+0.92863436j]
print(first.intensity())           # 1.26714348...
np.testing.assert_allclose(first.total[0, 0], .63357174)
np.testing.assert_allclose(fsum.total[0, 1], 0., atol=1e-14)
```

For a field $h$ along $z$, write $\tau=k_{\mathrm B}T$ and $n=1/(\exp(h/\tau)-1)$.
At this order the xx entry is $h(S-n)/2$ and the xy entry is
$i(1+2n)$ times the xx entry. Symmetrization uses the **transpose at
the opposite momentum**, exchanging the two operator indices.

$$
F(\mathbf Q)=\tfrac12\bigl[M_1(\mathbf Q)+M_1(-\mathbf Q)^{\mathsf T}\bigr].
$$

The result
can still be complex at nonzero Q. See the
[nonreciprocal chain](../spinwaves/README.md#first-energy-moment).

Pass a vector, an array of shape `(..., 3)`, or a point, path, plane
or volume on the [exact grid](#momentum-coordinates). For arrays,
`approach` uses the same frame as `q`. For geometries set both on the
geometry. 3D dipolar zone centres require a nonzero approach.

- `first.q` and `first.approach` hold Cartesian momenta in radians per
  model length and unit directions (zero when omitted). `first.sites`,
  `first.moments` and `first.symmetrized` record the three switches.
- `first.total` is `first.tt + first.ll + first.tl`. The mixed channel
  includes both operator orders. Momentum axes come first. The last
  two axes are 3 × 3 by default, or 3n × 3n for `sites=True` before
  basis phases. `moments=False` omits the site moment tensors. See the
  [site and moment conventions](#static-structure-factor).
- `first.intensity(part="total")` returns the real trace perpendicular
  to Q for `"tt"`, `"ll"`, `"tl"` or `"total"`. Use `sites=False` and
  common Cartesian axes. Projection at $\mathbf Q=0$ requires `approach`.

Use a stationary order with positive reference modes. `linear=True` uses the
bare one-magnon poles. The default nonlinear calculation retains the
first relative $1/S$ correction. A numerical integral of `calc.run` can
differ because of the resummed propagator, broadening and finite energy
range. On a quartic reference use
[`corrections="one_loop"`](#one-loop-response-on-a-quartic-reference).
The Gaussian-only calculation rejects this call.
Both CPU and CUDA builds evaluate the contractions on the host.

For classical spins the symmetrized tensor vanishes. The ordered
moment can still have an imaginary antisymmetric part. See the
[classical example](classical.md#first-energy-moment),
[C++ interface](solver.md#first-energy-moment) and
[derivation and checks](first_moment.md).

## Site averages

```text
calc.site_averages(*, approach=None, cell=None)
```

Swim averages over the full internal grid to calculate the ordered spin
and magnetic moment at each site. For 3D dipoles, supply a nonzero **Cartesian**
`approach`.
With a [rotating frame](#rotating-frames), `cell` selects an integer
translation from the origin (the default). The spin rotates before
the site frame acts on it. Local boson averages stay the same. Omit
`cell` on ordinary models.

```python
warm = sw.calculation(model, grid=8, kbt=0.2, threads=2)
sites = warm.site_averages()
print(sites.longitudinal_fraction[0])  # fraction of S along the ordered direction
print(sites.moment[0])    # Cartesian magnetic moment
```

- `density` is the mean boson number $\langle a^\dagger a\rangle$. The ordered component
  `longitudinal` is `S - density` and `longitudinal_fraction` is `longitudinal / S`.
- `boson_mean` and `boson_pair` are the complex local averages $\langle a\rangle$ and $\langle aa\rangle$. The
  cubic interaction contributes a transverse spin correction through
  `boson_mean`. It vanishes in linear mode and for the default Gaussian
  calculation. On a quartic reference, the [tadpole choice](#one-loop-response-on-a-quartic-reference)
  controls this displacement.
- These five arrays have shape `(n,)`. The vectors `spin` and `moment`
  have shape `(n, 3)`. For site `i`, `spin[i]` uses the same coordinates
  as the order and `moment[i]` is `cell.frames[i] @ spin[i]`.

For the next correction to the **length** of the ordered spin, use
[`perturbative_averages`](#perturbative-averages). The two calls return
separate results.

## Perturbative averages

```text
calc.perturbative_averages(*, matrices=False, approach=None)
```

Compute the ordered spin magnitude, boson density and local pair average
through absolute order $1/S$. The calculation uses no energy bins or
spectral broadening. Use a stable nonlinear calculation with
`linear=False`. For a quartic reference include
[`corrections="one_loop"`](#one-loop-response-on-a-quartic-reference).
For 3D dipoles, pass a nonzero
Cartesian `approach`. If the model has a cubic interaction, start with
a small grid. The double momentum sum uses CPU threads on both backends.
With `diagrams="auto"`, Swim skips that sum when exact bond symmetries
forbid all cubic terms. [The symmetry checks](../spinwaves/README.md#number-conserving-harmonic-models)
preserve small physical couplings.

Reuse `warm` and `sites` from [site averages](#site-averages).

```python
corrected = warm.perturbative_averages(matrices=True)
print(corrected.magnitude[0])  # about 0.497064
print(corrected.normal.shape)  # (8, 8, 1, 1)
np.testing.assert_allclose(
    corrected.magnitude, sites.longitudinal + corrected.magnitude_correction,
)
```

Each site array has shape `(n,)` for $n$ sites. The totals already include
the corrections in the last column.

| Total | Starting value from `site_averages()` | Additive correction |
| --- | --- | --- |
| `magnitude`, ordered spin length | `longitudinal` | `magnitude_correction` |
| `density`, $\langle a^\dagger a\rangle$ | `density` | `density_correction` |
| `boson_pair`, $\langle aa\rangle$ | `boson_pair` | `boson_pair_correction` |

`boson_mean` is the leading complex $\langle a\rangle$ from `site_averages()`. The spin length
before applying the g tensor is `S - density + abs(boson_mean)**2`. The last
term removes the disconnected part of the density. Only the leading
$\langle a\rangle$ is needed for the magnitude at this order. The call returns no
corrected spin direction. See [which terms enter the expansion](solver.md#perturbative-averages).

### Momentum matrices

By default `normal`, `anomalous`, `normal_correction` and
`anomalous_correction` are `None`. With `matrices=True` each is a complex
array with the active grid axes followed by `(n, n)`. A 2D grid has two
momentum axes. The last two indices i and j label sites.

The `_correction` arrays hold the additive changes to the harmonic
matrices. At $\Gamma$ both the totals and the corrections include a disconnected
term proportional to the number of grid points N.

| Matrix element | Average | Disconnected term at $\Gamma$ |
| --- | --- | --- |
| `normal[..., i, j]` | $\langle a_{\mathbf k i}^\dagger a_{\mathbf k j}\rangle$ | `N * one[i].conj() * one[j]` |
| `anomalous[..., i, j]` | $\langle a_{\mathbf k i}a_{-\mathbf k j}\rangle$ | `N * one[i] * one[j]` |

Averaging the diagonals over momentum gives `density` and `boson_pair`. The
same operation on the corrections gives `density_correction` and
`boson_pair_correction`. See the [four-site example](../spinwaves/README.md#perturbative-averages).

### Ordered moment at zero temperature

Two checks illustrate how to interpret `magnitude_correction` for
nearest-neighbour Heisenberg antiferromagnets in zero field.

- **Square lattice.** The absolute order $1/S$ correction vanishes even
  though the magnon energies shift. The harmonic spin reduction remains.
- **Triangular lattice, 120° order.** Extrapolating to zero field and
  infinite size gives approximately $+0.011026/(2S)$. For $S=\tfrac12$ this
  gives an ordered spin length of about 0.249723.

On matched grids, the triangular result agrees with independent direct
and FFT evaluations of the vacuum-energy derivative. The FFT check is
specific to this model.

[Chernyshev and Zhitomirsky, Eq. (53)](https://arxiv.org/pdf/0901.4803#page=9)
report $+0.011045(5)/(2S)$. The difference in the numerator, about
$1.9\times10^{-5}$, exceeds their quoted uncertainty. Its cause is unresolved.

## Energies and linewidths

```text
calc.quasiparticles(q, *, frame="hkl", approach=None)
calc.self_energy(q, frequencies, *, frame="hkl", approach=None)
```

Use these calls when you need individual modes or self-energies without
a neutron spectrum. Pass a three-vector, point, path, plane or volume.
For geometry objects set `frame` and `approach` on the geometry. Both
methods use exact grid points and the calculation's `delta`.

```python
modes = calc.quasiparticles((0.5, 0, 0))
print(modes.energies)  # [2.5]
sigma = calc.self_energy(line, [0.5, 1.0, 2.5])
print(sigma.normal.shape)  # (10, 3, 1, 1)
```

Mode arrays have the momentum axes followed by a band axis. `reference_energies`
contains the harmonic energies by default or the converged energies
for [quartic self-consistency](#quartic-self-consistency).
With `corrections="one_loop"` the shifts are **additional** corrections
to these energies, whereas `self_energy` includes the reference shift.
For the original harmonic dispersion use `calc.harmonic_modes(q).energies`.
`shifts` contains complex on-shell
corrections. The corrected `energies` are `reference_energies + shifts.real` and the
half widths `linewidths` are `-shifts.imag`.

Supply a nonempty vector of real frequencies for the retarded self-energy.
The complex `normal` and `anomalous` matrices use the local boson basis
and end in `(frequency, site, site)`.

## Free energy

```text
calc.thermodynamics(*, approach=(0, 0, 0), interacting=False, derivatives=False)
calc.free_energy(*, approach=(0, 0, 0), interacting=False)
calc.zero_point_energy(*, approach=(0, 0, 0))
calc.thermal_free_energy(*, approach=(0, 0, 0))
```

All energies are **per magnetic cell**. Use `calc.free_energy()` for the
harmonic value or `calc.free_energy(interacting=True)` to include the leading
interaction correction. For a converged quartic state, use
[`calc.quartic_free_energy()`](#self-consistent-quartic-free-energy).
To inspect the bare or perturbative contributions, call
`thermodynamics` once and read `total` from the result. For 3D dipoles,
pass a nonzero Cartesian `approach` to specify the limit at $\Gamma$.

For the [square ferromagnet](#first-calculation) the cubic interaction
vanishes. The entire correction comes from the quartic term.

```python
warm = sw.calculation(model, grid=16, kbt=0.5, threads=2)
f = warm.thermodynamics(interacting=True)
print(f.harmonic, f.correction, f.total)  # about -0.769249, -0.000266, -0.769515
np.testing.assert_allclose(f.harmonic, warm.free_energy())
np.testing.assert_allclose(f.correction, f.quartic)
```

The following fields apply with `derivatives=False`, the default. For
[internal energy, entropy and heat capacity](#internal-energy-entropy-and-heat-capacity)
pass `derivatives=True`.

`thermodynamics()` returns `classical`, `normal_ordering`,
`zero_point`, `thermal` and their sum `total`. The `classical` field is
the energy of the chosen order for either choice of statistics.
`zero_point_energy()` returns the harmonic half-sum and
`thermal_free_energy()` the harmonic thermal term.

With `interacting=True` the same four contributions are available.
Their sum is now `harmonic`. All entries are scalars.

| Field | Contribution |
| --- | --- |
| `quartic` | Harmonic expectation of $H_4$, including single-ion normal ordering in the quantum case. |
| `tadpole` | Energy change from the linear source left by contracting two legs of $H_3$. |
| `three_magnon` | Remaining second-order contribution from two cubic vertices. |
| `cubic` | `tadpole + three_magnon` |
| `correction` | `quartic + cubic` |
| `total` | `harmonic + correction` |

The interacting result keeps terms through absolute order $S^0$. Supply
a stationary order with positive bare energies on the full grid.
This strict expansion uses `linear=False` and `self_consistent=None`.
No energy mesh or spectral broadening enters the result.

On a **centred [one-loop reference](#one-loop-response-on-a-quartic-reference)**,
`thermodynamics(interacting=True)` instead evaluates the energy on the
converged modes. Here `harmonic` is the dressed Gaussian subtotal and
`quartic` is its counterterm. Their sum gives `quartic_free_energy()`.
The total also includes the residual source energy (`tadpole`, zero
when switched off) and the connected cubic vacuum diagram (`three_magnon`).
For the canted dimer at the original directions, try

```python
loop_energy = after.thermodynamics(interacting=True)
print(loop_energy.tadpole, loop_energy.three_magnon)  # -0.01162849 -0.01442558
print(loop_energy.total)  # -3.18924248
```

This total is available with `after.free_energy(interacting=True)`.
The [order search](#relax-the-order-at-fixed-pitch) minimizes the
Gaussian part only. Interacting temperature derivatives still require
self-consistency off. An iterated tadpole has no centred energy.

With [classical statistics](classical.md#interacting-free-energy),
`normal_ordering` and `zero_point` vanish. The thermal term is
$\frac{\tau}{N}\sum_{\mathbf k n}\log(\varepsilon_{\mathbf k n}/\tau)$ for $\tau=k_{\mathrm B}T$ and N grid points. The interaction
terms use equipartition.

Start with a small grid when the three-magnon term is active. It sums
over two independent momenta on the selected CPU or CUDA backend.
See the [Yb₂Ti₂O₇ example](../spinwaves/README.md#interacting-free-energy),
[C++ interface](solver.md#interacting-free-energy) and [derivation](free_energy.md).

### Self-consistent quartic free energy

```text
calc.quartic_thermodynamics(*,
    approach=None, derivatives=False,
    response_tol=1.e-11,
    response_max_iter=200)
calc.quartic_free_energy(*, approach=None)
```

With `self_consistent="quartic"`, use `quartic_free_energy()` for the
variational free energy per magnetic cell. To see how much the counterterm
contributes, reuse the [6 × 6 square ferromagnet](#quartic-self-consistency).

```python
fq = sc.quartic_thermodynamics()
print(fq.gaussian, fq.counterterm, fq.total)
np.testing.assert_allclose(fq.total, sc.quartic_free_energy())
```

The Gaussian subtotal is −0.77001416. Adding the counterterm of
+0.00028452 gives −0.76972964 per cell.

With `derivatives=False`, the default, `fq` has the following fields.
With [`derivatives=True`](#self-consistent-heat-capacity), read the
same breakdown from `fq.energy`.

| Field | Contribution |
| --- | --- |
| `classical` | Energy of the fixed spin configuration. |
| `normal_ordering` | Dressed quadratic trace term plus the original single-ion constant. |
| `zero_point`, `thermal` | Zero-point energy and thermal free energy of the converged modes. |
| `gaussian` | Sum of the four terms above, including `classical`. |
| `counterterm` | Correction for interaction energy already counted in `gaussian`. |
| `total` | `gaussian + counterterm`. |

Both calls solve on demand and reuse the converged state. For 3D dipoles,
pass the same nonzero Cartesian `approach` as for `convergence()`.
This centred Gaussian functional holds the prepared directions fixed.
Adding `corrections="one_loop"` to the response leaves the objective
unchanged. `tadpole="iterate"` changes the fixed point and precludes
this Gaussian free energy and its thermal derivatives.
At an exact fixed point the counterterm subtracts the expectation of
the normal-ordered four-boson interaction. Quadratic single-ion terms
enter the dressed modes once. At finite tolerance Swim also uses the
final residual to evaluate the energy of the accepted state.

The converged grid must have positive energies. The bare spectrum can
be unstable, as in the [classical compass model](classical.md#thermal-gap-of-the-square-lattice-compass-ferromagnet).
With classical statistics `normal_ordering` and `zero_point` vanish.
`sc.free_energy()` still uses the bare modes. For a centred calculation
with `corrections="one_loop"`, see [interacting free energy](#free-energy).
See the [derivation](free_energy.md#self-consistent-quartic-free-energy)
and [C++ example](solver.md#self-consistent-quartic-free-energy).

## Internal energy, entropy and heat capacity

```text
calc.thermodynamics(*, approach=(0, 0, 0), interacting=False, derivatives=False)
calc.internal_energy(*, approach=(0, 0, 0), interacting=False)
calc.entropy(*, approach=(0, 0, 0), interacting=False)
calc.heat_capacity(*, approach=(0, 0, 0), interacting=False)
```

Use `calc.heat_capacity()` for the harmonic heat capacity or
`calc.heat_capacity(interacting=True)` to include the leading interaction
correction. For several quantities at the same temperature, request them
together. Here is the [square ferromagnet](#first-calculation) at
$k_{\mathrm B}T=0.5$ meV.

```python
warm = sw.calculation(model, grid=16, kbt=.5, threads=2)
t = warm.thermodynamics(derivatives=True, interacting=True)
print(t.harmonic.heat_capacity)
print(t.correction.heat_capacity)
print(t.heat_capacity)
np.testing.assert_allclose(
    t.internal_energy,
    t.free_energy + warm.kbt * t.entropy,
)
```

The harmonic heat capacity is $0.259959\,k_{\mathrm B}$ per cell.
The quartic interaction adds $0.019419\,k_{\mathrm B}$, giving
$0.279378\,k_{\mathrm B}$ per cell. The cubic terms vanish for this order.

Swim takes analytic temperature derivatives at fixed spin directions,
fields and couplings. With $\tau=k_{\mathrm B}T$ (`kbt`), the four
scalars are **per magnetic cell**.

| Field | Value | Units |
| --- | --- | --- |
| `free_energy` | $F$ | Exchange energy |
| `internal_energy` | $U=F+\tau\,\mathcal S/k_{\mathrm B}$ | Exchange energy |
| `entropy` | $\mathcal S/k_{\mathrm B}=-\partial F/\partial\tau$ | $k_{\mathrm B}$ |
| `heat_capacity` | $C/k_{\mathrm B}=\partial U/\partial\tau$ | $k_{\mathrm B}$ |

`t.total` is an alias for `t.free_energy`. Each of `t.harmonic`,
`t.quartic`, `t.tadpole`, `t.three_magnon`, `t.cubic` and `t.correction`
has the same four fields. For each quantity, `cubic` combines `tadpole`
and `three_magnon`, and `correction` combines `quartic` and `cubic`.
For example, `t.three_magnon.entropy` is the three-magnon contribution
to the entropy. Inactive terms are zero. With
[`derivatives=False`](#free-energy) the contributions are scalar energies.

Quantum and [classical](classical.md#entropy-and-heat-capacity)
calculations on CPU and CUDA require positive bare modes across the
grid. For 3D dipoles pass a nonzero Cartesian `approach`. At zero temperature
the quantum entropy and heat capacity vanish. Classical calculations
require positive `kbt`.

The strict perturbative option `interacting=True`
requires stationary order, `linear=False` and `self_consistent=None`.
An active three-magnon term can require a double momentum sum. Read all
four quantities from `t` to avoid repeating that work.
On a self-consistent calculation these default calls still give bare
harmonic values. Use the [quartic methods](#self-consistent-heat-capacity)
for quantities on the converged branch.

See the [Yb₂Ti₂O₇ example](../spinwaves/README.md#heat-capacity),
[C++ interface](solver.md#temperature-derivatives) and
[derivation](free_energy.md#temperature-derivatives).

## Self-consistent heat capacity

Use these methods on the centred [quartic branch](#quartic-self-consistency)
for quantum or classical spins. The ordered directions and Hamiltonian
parameters stay fixed. The self-consistent quadratic correction can
change with temperature. Cubic interactions are omitted.

```text
calc.quartic_thermodynamics(*,
    approach=None, derivatives=False,
    response_tol=1.e-11,
    response_max_iter=200)
calc.quartic_internal_energy(*, approach=None)
calc.quartic_entropy(*, approach=None)
calc.quartic_heat_capacity(*,
    approach=None, response_tol=1.e-11,
    response_max_iter=200)
```

On the same [16 × 16 square ferromagnet](#internal-energy-entropy-and-heat-capacity),
compare the heat capacity with the dressed energies held fixed and
with the modes allowed to respond.

```python
sc16 = sw.calculation(
    model, grid=16, kbt=.5,
    self_consistent="quartic",
)
tq = sc16.quartic_thermodynamics(
    derivatives=True,
)
print(tq.fixed_heat_capacity)
print(tq.response_heat_capacity)
print(tq.heat_capacity)
np.testing.assert_allclose(
    tq.internal_energy,
    tq.free_energy + sc16.kbt * tq.entropy,
)
```

Holding the **dressed** energies fixed gives $0.267777\,k_{\mathrm B}$
per cell. Their response adds $0.014404\,k_{\mathrm B}$, giving
$0.282181\,k_{\mathrm B}$ per cell. `sc16.heat_capacity()` uses the
**bare** modes and gives $0.259959\,k_{\mathrm B}$ per cell.

`tq.energy` holds the [free-energy terms](#self-consistent-quartic-free-energy).
`tq.free_energy`, `tq.total` and `tq.energy.total` give the same free energy.
`tq.internal_energy` uses the same energy units. `tq.entropy` and all
three heat capacities are in $k_{\mathrm B}$ per magnetic cell.

At a stationary solution the dressed oscillators give the entropy
directly. Thus `quartic_entropy()` and `quartic_internal_energy()`
skip the linear response solve. The heat capacity measures how that
entropy changes with temperature. `quartic_heat_capacity()` and
`quartic_thermodynamics(derivatives=True)` solve for the response of the
dressed modes. For 3D dipoles pass the same nonzero Cartesian `approach`
as for `convergence()`. Check convergence with `ewald_cutoff`
separately from the two solver tolerances.

### Checking the thermal response

Swim solves the linearized quartic equation $Ax=b$ using restarted
GMRES. Here $b$ is the thermal drive and $x$ is the resulting change
in the quadratic correction. Read the diagnostics from `tq`.

| Field | Meaning |
| --- | --- |
| `response_iterations` | Iterations of the response solver. |
| `response_residual` | Relative residual $\lVert Ax-b\rVert_2/\lVert b\rVert_2$. |
| `response_gain` | Amplification of this drive, $\lVert x\rVert_2/\lVert b\rVert_2$. |

For zero drive, including the quantum limit at zero temperature, all
three diagnostics and `response_heat_capacity` are zero.

Use `0 < response_tol < 1` and set `response_max_iter` to a
positive integer on the method call. The original quartic iteration
uses `quartic_tol` in energy units and `quartic_max_iter` in `solver`.
The response can fail even after the quartic iteration converges.
Swim raises an error if it encounters a singular response or cannot
reach the requested residual.

The gain measures sensitivity only along the thermal drive. A small
gain cannot establish stability, as the [two solutions for one spin](classical.md#two-solutions-for-one-spin)
illustrate. Near a merger of two solutions, tighten `quartic_tol` as
well as `response_tol` and check which branch the iteration reaches.

See the [classical compass example](classical.md#self-consistent-heat-capacity),
[C++ interface](solver.md#self-consistent-temperature-derivatives) and
[derivation](free_energy.md#self-consistent-temperature-derivatives).

## Berry curvature and thermal Hall conductivity

`thermal_hall` and `thermal_hall_spectrum` require quantum statistics.

```text
calc.berry_curvature(bands=None, *, method="velocity", approach=None)
calc.chern_number(bands, *, axes=(0, 1), slice=0, approach=None)
calc.thermal_hall(*, si=False, method="velocity", approach=None)
calc.thermal_hall_spectrum(bands=None, *, si=False,
                           method="velocity", approach=None)
```

Use a 2D or 3D cell. Cartesian components are ordered **(yz, zx, xy)**.
For a layer, the curvature and Hall vectors are normal to the plane.
Only xy can be nonzero for a layer in the xy plane. In the yz plane
read yz (index 0). For a tilted layer, project the three components onto
a chosen unit normal. For the [first model](#first-calculation), use
the normal set by the order of the translations.

```python
warm = sw.calculation(model, grid=16, kbt=.5, threads=2)
unit_normal = np.cross(model.cell.a1, model.cell.a2)
unit_normal /= np.linalg.norm(unit_normal)
hall_per_layer = warm.thermal_hall() @ unit_normal
```

- `berry_curvature()` gives squared model lengths. Its axes are the
  active grid lengths, band, then component. For the square example
  this gives `(8, 8, 1, 3)`.
- `bands=0` selects the lowest positive band. A list such as
  `bands=[0, 1]` sums a group. Either selection removes the band axis
  in the curvature and Hall spectrum. Group touching bands together.
- `chern_number` returns the oriented Chern number of one band or group.
  `axes` selects two ordered primitive directions. Reversing their order
  changes the sign. In 3D, `slice` is the grid index on the remaining axis.
- `thermal_hall()` gives three components. `thermal_hall_spectrum()`
  includes grid weights. Sum over the grid and band axes for the total.
  The default sets $k_{\mathrm B}=\hbar=1$. With energies in meV, `si=True` returns
  W/K per layer in 2D or W/(K m) in 3D. The 3D conversion needs `angstrom_per_unit`.

```python
parts = warm.thermal_hall_spectrum()
np.testing.assert_allclose(
    parts.sum(axis=(0, 1, 2)), warm.thermal_hall(), atol=1e-12,
)
```

The default method uses analytic velocities. Use `method="plaquette"`
for a mesh-based check. Chern numbers always use plaquettes.
With dipoles, use plaquettes in both 2D and 3D. Only 3D dipoles
require a nonzero Cartesian `approach`.
Plaquette Hall sums require individually isolated bands. Check convergence
on finer grids. See the [sign and normalization conventions](solver.md#berry-curvature-and-thermal-hall-conductivity).

## Earlier Python names

Earlier Python scripts and saved measurements still work. Use one spelling
per argument. Rebuild the Python extensions and restart any open kernels
before using the new names for unit cells and bonds. The units, defaults and array shapes are unchanged. Saved
recipes retain the original keys so that `sw.calculation(model, **settings)`
can replay them. The C++ settings and browser options keep their own names.

| Earlier spelling | Current Python spelling |
| --- | --- |
| `local=True` or `False` on crystal export | `spin_basis="local"` or `"solver"` |
| `axes` on `add_orbit` | `local_axes` |
| `hkl`, `angstrom` on a model or cell | `hkl_basis`, `angstrom_per_unit` |
| `values` on `add_exchange` | `coefficients` |
| `a, b, shift` or `i, j, index` on bonds | `i, j, shift` |
| `temperature`, `build` | `kbt`, `build_dir` |
| `mu`, `mf_tol`, `mf_iter` | `initial_shift`, `quartic_tol`, `quartic_max_iter` |
| `order_iter`, `ew_lambda`, `ew_cutoff` | `order_max_iter`, `ewald_lambda`, `ewald_cutoff` |
| `window`, `method` on measurements | `momentum_window`, `momentum_sampling` |
| `at`, `band`, `bands` on measurements | `energy_bin_at`, `energy_window`, `energy_windows` |
| `sigma` on measurements and plots | `energy_sigma` |
| `q`, `bins` on `powder` | `q_range`, `q_bins` |
| `angle` on `direct` | `two_theta_range_deg` |
| `calc.modes(q)` | `calc.harmonic_modes(q)` |
| `quasiparticles(q).bare`, `cut.modes()` | `quasiparticles(q).reference_energies`, `cut.reference_energies()` |
| `cut.magnetic()` | `cut.projected_tensor()` |
| `cut.bands`, `view.band(i)` | `cut.energy_windows`, `view.energy_window(i)` |
| `one`, `pair`, `pair_correction`, `fraction` | `boson_mean`, `boson_pair`, `boson_pair_correction`, `longitudinal_fraction` |

`bands` on a Berry or thermal Hall calculation still selects magnon branches.
`frame="hkl"` still selects conventional reciprocal coordinates.
