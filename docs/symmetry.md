# Crystal symmetry in Swim

A single magnetic site and one nearest-neighbour bond specify a pyrochlore
Ising model. We will build it from space group 227, check the allowed
exchange, then calculate its four excitation energies. The same library
also finds the spatial symmetries of a Hamiltonian supplied as arrays.

Follow the Python blocks in order after [installation](../spinwaves/README.md#installation),
or run the [Python example](../examples/pyrochlore_doublets.py).
The [C++ example](../examples/symmetry.cpp) uses just the symmetry library
and Eigen. See [the Python reference](python.md#crystal-symmetry) for signatures.

## Choose the lattice

```python
import numpy as np
import swim as sw

group = sw.symmetry.catalogue(227)
print(group.hm, group.hall, group.parameters)  # F d -3 m 526 ['a']
site = group.position("d")
print(site.multiplicity, site.coordinates)     # 16 1/2,1/2,1/2
c = sw.space_group(227, a=1, angstrom_per_unit=10.)
```

Swim includes the standard Moyo settings for the 230 space groups and
80 layer groups. Supply the group number. The Hall number identifies
the setting used by the catalogue. Check the origin and axes before
copying coordinates from a paper. The Wyckoff letters refer to that
setting.

`group.parameters` gives the independent lengths and angles. Lengths
use model units. Angles use degrees. Here one model unit is 10 Å.
For a layer use `sw.symmetry.catalogue(80, dimension=2)` and
`sw.layer_group(80)`. With a primitive hexagonal layer, `acute=True`
selects a 60° primitive basis while the conventional basis stays at 120°.

## From a Wyckoff site to the primitive cell

A Wyckoff position specifies sites related by the group. Pass the
letter alone. `expand` previews the sites before adding them.

```python
preview = c.expand("d")
print(len(preview))  # 4
p = site.representative([0, 0, 0])
print(p @ c.conventional)
print((c.from_conventional @ p) @ c.vectors)
```

Both lines give the Cartesian point `[.5, .5, .5]`. The conventional
face-centred cell contains four primitive cells, so `16d` contributes
four spins per primitive cell.

| Quantity | Convention |
|---|---|
| `c.conventional`, `c.vectors` | Conventional and primitive lattice vectors in Cartesian rows |
| `xyz` in `expand` or `add_orbit` | Free parameters in the conventional Wyckoff expression |
| `c.fractional_positions` | Primitive fractional coordinates, one row per site |
| `c.fractional_positions @ c.vectors` | Cartesian coordinates in the exported cell |
| Bond `shift` | Three integers in the primitive basis, with the last zero for a layer |
| `frame="hkl"` | Conventional reciprocal coordinates of the exported crystal |

For a position written `(x, x, z)`, pass `xyz=(x, 0, z)`. The coordinate
expression supplies the repeated x. If the parameters put a site on
a special position, use its lower-multiplicity letter. Overlapping
orbits are rejected.

`orientation` right-multiplies the conventional lattice rows. Swim adds
`origin` in primitive fractional coordinates and wraps periodic components.
A site's `offset` records the integer translation removed on wrapping.
Layer heights stay unwrapped. For a declared operation, the fractional
image of site `i` is `op.w @ c.fractional_positions[i] + op.t`. It equals the
position of `op.sites[i].site` plus `op.sites[i].shift`.

Swim uses integer arithmetic to transform catalogue operations into
the primitive basis. The fractional rotation `op.w` has integer entries,
even on a skew lattice. For Cartesian geometry, site and doublet actions
and tensor construction, the library uses extended precision internally
where available. Model arrays and results still use double precision.

## Choose a spin or a doublet

Omit `doublet` for an ordinary axial spin. A spatial operation with
Cartesian matrix R acts on that spin as det(R) R in laboratory axes.
For a doublet, the action depends on the representation of the site
symmetry group. Read the choices from the site itself.

```python
for d in site.doublets:
    print(d.key, d.kramers, d.parity.astype(int))
```

| Key at 16d | Doublet | Time reversal in the natural local basis |
|---|---|---|
| `G4g` | Conventional Kramers | −x, −y, −z |
| `G5g+G6g` | Dipolar–octupolar Kramers | −x, −y, −z |
| `Eg` | Non-Kramers | +x, +y, −z |

Keys are case-sensitive. `G5g+G6g` is one choice. The two Kramers
doublets have the same time-reversal parities but different spatial
actions. For `Eg` only the local z component is odd under time reversal,
so only that component can couple linearly to a magnetic field.

## Axes and moments

Take `Eg` with a longitudinal g factor of 6. In the default orientation
the first local z axis lies along [111]. Give the longitudinal response
directly as `zz` in the local frame. Swim generates all four moment frames.

```python
indices = c.add_orbit("d", doublet="Eg", spin_basis="local", g={"zz": 6.})
z = np.array([s.axes[2] for s in c.sites])
u = c.sites[0].axes
print(c.moment_basis(0, spin_basis="local").labels)  # ['zz']
print((u @ c.frames[0] @ u.T).round(6))
print((u @ c.sites[0].time @ u.T).round(6))
```

The first local matrix is diagonal with entries (0, 0, 6). The second
is the time-reversal action, with entries (1, 1, −1). In the lab the
moment matrix is 6 z zᵀ, so the equivalent default coefficient on the
first site is `gxx = 2`.

- `local_axes` on an orbit supplies the reference site's right-handed local
  triad as **rows**. It changes the reported axes. The doublet still
  uses the catalogue's natural representation.
- `spin_axes` on the crystal gives the solver basis as **columns** in
  laboratory coordinates. The default is the identity. With a different
  basis U, the rows of an order specified along the local z axes become
  `z @ U`. To express a solver exchange J in local axes use
  `axes_i @ U @ J @ U.T @ axes_j.T`.
- `c.frames[i] @ order[i]` is the Cartesian moment per unit spin.
  `c.sites[i].time @ order[i]` is the time-reversed spin in solver
  coordinates. A spatial operation acts by `op.spin[i]` and can change
  the site index.

To fit a known moment tensor, inspect `c.moment_basis(i)` on a trial
orbit. Its `project` and `evaluate` methods work like the bond basis
below. Supply the fitted coefficients as `g` when building the final
orbit. With `g=None` a bare spin has unit response. For a doublet the
default is the projection of the identity onto the allowed space.

## From one bond to all its images

Use `c.unit_cell().neighbours(1)` to inspect the first shell. A shell
can split into several families of bonds under the group. On this
lattice the bond from site 0 to site 1 in the same cell generates
the entire first shell.

Choose a ferromagnetic coupling of −0.10 meV between the two local
z components. Inspect the independent coefficients on the reference
bond first. Only `zz` is nonzero for this Ising model.

```python
jzz = -.10
bond = c.bond(0, 1, spin_basis="local", form="spherical")
print(bond.basis.labels)  # ['zz', '+-', '++']
c.add_exchange(0, 1, spin_basis="local", form="spherical",
               coefficients={"zz": jzz})
print(len(bond.members))  # 12
```

`spin_basis` here tells Swim how to read the coefficients on this bond.
Each endpoint has its own axes. The two-site interaction is still a
Cartesian matrix in the solver, and `c.model()` still exports in solver
axes by default. Check every generated matrix against the outer product
of the two local z directions.

```python
for image, matrix in zip(bond.members, bond.evaluate({"zz": jzz})):
    i, j = image.link.i, image.link.j
    np.testing.assert_allclose(matrix, jzz * np.outer(z[i], z[j]), atol=1.e-12)
```

If you already have a Cartesian solver matrix, `project` fits the allowed
coefficients by least squares. Check the reconstruction to detect any
part removed by the projection.

```python
target = jzz * np.outer(z[0], z[1])
values = bond.basis.project(target)
np.testing.assert_allclose(values, [jzz, 0., 0.], atol=1.e-12)
np.testing.assert_allclose(bond.basis.evaluate(values), target, atol=1.e-12)
```

You can instead supply the full matrix when adding the bond. Both
`tensor=target` in solver axes and `spin_basis="local", tensor=np.diag([0, 0, jzz])`
give this interaction. Swim checks the matrix against the bond symmetry
before adding any images. Pick one input and add the orbit once.

Each image transports the reference matrix as `left @ J @ right.T`.
`bond.member_index[n]` identifies the member reached by `c.operations[n]`.
If `bond.reversed[n]` is true, transpose its matrix to read it in the
transformed direction. Add the orbit once. The solver model includes
the reverse bonds automatically.

For isotropic exchange `J * np.eye(3)`, the two endpoint actions matter.
If `left` and `right` are the same orthogonal matrix, Swim preserves the
scalar exchange exactly. It transforms the remaining terms separately,
so a small Dzyaloshinskii–Moriya coupling survives even alongside a much
larger isotropic exchange. There is no size cutoff in this operation.
With different actions the same scalar term becomes `J * left @ right.T`.
This explains why a Heisenberg coupling can have off-diagonal entries
in different local spin frames.

### Signed spherical coefficients

Write S± = Sˣ ± iSʸ. Each key names the **signed coefficient** of a
product in the Hamiltonian. The first operator belongs to site i and
the second to site j. For a Cartesian matrix J in the chosen axes,
the coefficients are

| Product | Real key and value | Imaginary key and value |
| --- | --- | --- |
| Sᵢᶻ Sⱼᶻ | `zz` = Jzz | zero |
| Sᵢ⁺ Sⱼ⁻ | `+-` = (Jxx + Jyy)/4 | `im_+-` = (Jxy − Jyx)/4 |
| Sᵢ⁺ Sⱼ⁺ | `++` = (Jxx − Jyy)/4 | `im_++` = −(Jxy + Jyx)/4 |
| Sᵢᶻ Sⱼ⁺ | `z+` = Jzx/2 | `im_z+` = −Jzy/2 |
| Sᵢ⁺ Sⱼᶻ | `+z` = Jxz/2 | `im_+z` = −Jyz/2 |

The conjugate products follow from Hermiticity. Supply only the real
entries in `basis.labels`. Symmetry determines the rest. If a paper
writes −J±(Sᵢ⁺Sⱼ⁻ + Sᵢ⁻Sⱼ⁺), enter `"+-": -jpm` for that term.
Signs and bond phases depend on the triads and on the directed bond.

For Er₂Ti₂O₇ use the following reference triad and the bond 0 → 1 in
the same cell. The entries are in meV. In these axes the two transverse
g factors coincide and the four independent exchange coefficients are
real. Swim determines the components from the chosen axes and bond.

```python
axes = np.array([[-2., 1., 1.], [0., -1., 1.], [1., 1., 1.]])
axes /= np.linalg.norm(axes, axis=1)[:, None]
er = sw.space_group(227)
er.add_orbit("d", doublet="G4g", local_axes=axes,
             spin_basis="local", g={"xx": 5.97, "zz": 2.45})

reference = er.bond(0, 1, spin_basis="local", form="spherical")
print(reference.basis.labels)  # ['zz', '+-', '++', 'z+']
couplings = {"zz": -.025, "+-": -.065, "++": .042, "z+": .0088}
er.add_exchange(0, 1, spin_basis="local", form="spherical",
                coefficients=couplings)
```

To check the convention, rotate the evaluated solver matrix into the
two local frames. Here the solver axes coincide with the lab axes.
`spherical` gives a full complex matrix with rows (+, −, z) and columns
(−, +, z). Thus `[0, 0]` is the coefficient of Sᵢ⁺Sⱼ⁻.

```python
matrix = reference.basis.evaluate(couplings)
local = er.sites[0].axes @ matrix @ er.sites[1].axes.T
ladder = sw.symmetry.spherical(local)
np.testing.assert_allclose(ladder[0, 0], -.065)
np.testing.assert_allclose(ladder[0, 1], .042)
np.testing.assert_allclose(sw.symmetry.cartesian(ladder), local, atol=1.e-14)
```

For a full matrix in this convention, use `tensor=ladder` together with
`spin_basis="local", form="spherical"` in place of the coefficient
dictionary. Include the conjugate entries. The matrix must convert
back to real Cartesian exchange.

### Square-lattice compass exchange

In notebook 08 the interaction on an x bond is −J Sᵢ·Sⱼ − K SᵢˣSⱼˣ.
In Cartesian components the diagonal entries are −J−K, −J, −J. A
quarter-turn generates the y bond. We can verify the spherical
coefficients of the same interaction without adding the bond twice.

```python
square = sw.layer_group(61, a=1.)
square.add_orbit("a")
j, k = 1., 5.
x_bond = (0, 0, [1, 0, 0])
cart = square.add_exchange(*x_bond, form="cartesian",
                           coefficients={"xx": -j-k, "yy": -j, "zz": -j})
basis = square.bond(*x_bond, form="spherical").basis
print(basis.labels)  # ['zz', '+-', '++']
matrix = basis.evaluate({"zz": -j, "+-": -j/2-k/4, "++": -k/4})
np.testing.assert_allclose(matrix, np.diag([-6., -1., -1.]))
print(len(cart.members))  # 2
```

With the default `spin_basis="solver", form=None` an axial-spin bond
uses the original isotropic, antisymmetric and symmetric traceless
coefficients. For example, `Dz = (Jxy - Jyx) / 2` on a directed bond.
Use `form="cartesian"` to specify the independent entries directly.

### Two different doublets

```python
mixed = sw.space_group(227)
i = mixed.add_orbit("d", doublet="Eg")[0]
j = mixed.add_orbit("c", doublet="G5g+G6g")[0]
basis = mixed.bond(i, j).basis
print(basis.labels)  # ['Jxx', 'Jxy']
for tensor in basis.tensors:
    local = mixed.sites[i].axes @ tensor @ mixed.sites[j].axes.T
    np.testing.assert_allclose(local[:2], 0., atol=1.e-12)
```

Both transverse components at site i are time-even. Every component
at site j is time-odd. Their products would change sign under time
reversal, so the first two local rows vanish in every allowed tensor.

## Export and calculate

```python
model = c.model(order=z)
print(len(model.exchanges))  # 24 directed exchanges
calc = sw.calculation(model, spin=.5, grid=4)
print(calc.quasiparticles([0, 0, 0]).energies)  # [0.3 0.3 0.3 0.3]
```

Each site has six neighbours. A single spin flip costs
6 × ½ × 0.10 meV = 0.30 meV. There is no transverse exchange to move
the excitation, so all four bands are flat. This calculation uses the
default nonlinear solver.

`c.unit_cell()` exports just the cell. `c.model(fields=..., order=...)`
exports a new explicit model with the cell, frames and exchanges.
Fields are Cartesian vectors in energy units. Orders are unit vectors
in solver coordinates. Both arrays have shape `(number of sites, 3)`.
Re-export after editing the crystal.

In the titanate notebooks, `c.model(spin_basis="local")` rotates the generated
exchanges and moment frames into the local triads. The order can then
be written directly in local coordinates. `c.model()` uses the conventional
reciprocal basis of the crystal. [Enlarging the cell](python.md#magnetic-supercells)
with `model.supercell` keeps that basis. For a model built directly in a
different setting, pass `hkl_basis` to `c.model` to specify the reciprocal
rows used for scattering labels.

## Little groups and spin patterns

Which symmetries can act on a fluctuation at a given wavevector?
The unitary little group keeps that wavevector fixed up to a reciprocal
lattice vector. Swim checks the Hamiltonian, including effective fields
and directed bonds, in the **supplied cell**. The order can break these
symmetries. Antiunitary operations are excluded.

In the Ising example the moment frames are singular. Pass the crystal's
declared operations to retain the action on both transverse components.
Here `model` uses the original solver axes and site order from `c`.

```python
gamma = calc.stability([0, 0, 0])
sectors = gamma.sectors(operations=c.operations)
print(len(sectors[0].operations))  # 48
print(sum(s.dimension * s.multiplicity for s in sectors))  # 12
np.testing.assert_allclose(sum(s.weights for s in sectors), 1., atol=1.e-12)
```

The basis spans all twelve spin components. The eight transverse
eigenvectors each have total weight one across the sectors. Degenerate
eigenvectors can mix, so sum their weights when comparing calculations.
See [the Yb₂Ti₂O₇ example](../spinwaves/README.md#which-mode-softens)
for a comparison with explicit spin patterns.

When the frames are invertible, `sectors()` can infer the spin actions
directly. Supplying `operations` restricts the search to that list.
If you rotated the solver axes, reordered sites or enlarged the cell,
the declared operations must also be expressed in the new basis and
cell. The original `c.operations` only applies when these agree.

The little group keeps distinct translations inside the cell. For
example, in a doubled cell the translation exchanging two equivalent
sites distinguishes uniform and staggered patterns at the folded Γ.
If an operation sends site i to site j in a cell shifted by t, the
amplitude transforms by `exp(−2πi k·t)` times `op.spin[i]`. Here k is in
primitive reciprocal coordinates and t is `op.sites[i].shift` in direct
lattice steps. The phase follows from the
[Fourier convention](python.md#read-the-modes) for a translated spin.

## Inspect spatial domains

```python
orbit = c.domain_orbit(order=z)
print(len(orbit.operations), len(orbit.representatives))  # 48 2
for n in orbit.representatives:
    op = orbit.operations[n]
    print(op.fixed, op.opposite)
```

Here 24 operations preserve the order and 24 take it to its
time-reversed partner. The two orientations arise from **spatial**
operations. The search never adds an independent time reversal or an
arbitrary spin rotation.

`c.operations` describes the declared group. `orbit.operations` contains
the distinct spatial rotations of the Hamiltonian, with a compatible
translation for each. The search checks fields, sites, moment frames
and directed exchange. It can recover chemical translations hidden
inside an enlarged magnetic cell. Supply the same `fields` and `order`
to `c.domain_orbit` as to `c.model` when comparing them.

- `orbit.chemical_vectors` gives the parent lattice rows and
  `orbit.translations` the chemical translations inside the supplied
  cell. `op.rotation` and `op.translation` act in Cartesian space.
- With an order, `op.fixed` means this rotation **with this translation**
  preserves it. `op.opposite` means the same mapping takes it to its
  time reverse. Swim prefers a preserving mapping, then a reversing one,
  then the first valid Hamiltonian mapping. Test
  `op.opposite_mapping is not None` to find out whether an allowed
  translation of this rotation reverses the order. For doublets,
  time reversal uses the site's declared action.
- `orbit.representatives` gives operation indices, reference first.
  Without an order, inspect `orbit.operations` for the Hamiltonian
  symmetries. No reversing mapping is returned in that case.
- The moment map in the Ising example is singular. A moment along z
  cannot tell you how the transverse pseudospin transforms. Keep the
  crystal and call `c.domain_orbit` to retain the declared site actions.
  Exporting to an explicit model loses those actions. For spectra of
  such domains, calculate each ordered model explicitly and combine
  the results with `sw.average`.

## Recover a group from an explicit model

For an axial-spin honeycomb ferromagnet, the moment frames are invertible.
Give the exchange a small easy-axis anisotropy so both orientations along
z are stable at zero field. We can recover the crystal from its explicit
model and then change the field.

```python
layer = sw.layer_group(80, acute=True)
layer.add_orbit("b")
exchange = np.diag([-1., -1., -1.1])
v = layer.bond(0, 1).basis.project(exchange)
layer.add_exchange(0, 1, coefficients=v)
up = [[0, 0, 1], [0, 0, 1]]
field = [[0, 0, .5], [0, 0, .5]]
fm = layer.model(fields=field, order=up)

found = sw.symmetry.recover(fm)
print(found.info.number)  # 80
restored = found.model(fields=field, order=up)
print(len(layer.domain_orbit(order=up).representatives))       # 2
print(len(sw.symmetry.domain_orbit(restored).representatives))  # 1
```

Recovery checks standard settings in the supplied primitive basis and a
limited set of origins. It preserves site numbering and checks the moment
frames and paired directed exchanges. It can return a subgroup or fail.
It does not infer doublets. The fields and order are independent of this
fit. Restoring the field removes the orientation along −z.

### Select domains for a measurement

Remove the field. The two orientations give the same unpolarized
intensity. Their imaginary xy components have opposite signs, so
equal populations cancel that part of the signal.

```python
zero_field = found.model(order=up)
fm_calc = sw.calculation(zero_field, spin=.5, grid=8,
                         energy=(0, 4), bins=128, delta=.03)
domains = fm_calc.domains()
print(len(domains))  # 2
q = sw.point([.25, 0, 0])
single = fm_calc.run(q)
equal = fm_calc.run(q, domains="average")
biased = fm_calc.run(q, domains=domains, domain_populations=[3, 1])

xy = single.tensor()[..., 0, 1].imag
np.testing.assert_allclose(equal.tensor()[..., 0, 1].imag, 0., atol=1.e-12)
np.testing.assert_allclose(biased.tensor()[..., 0, 1].imag, .5 * xy, atol=1.e-12)
```

The 3:1 mixture keeps half the single-domain signal because
3/4 − 1/4 = 1/2.

`calc.symmetries()` lists Hamiltonian point operations. Pass
`grid_compatible=True` for operations preserving the entire numerical
grid. `calc.domains()` returns distinct spatial orientations of the
prepared order, each with its rotation, translation, cell, order and
moments. The magnetic cell can rotate with the order. Use the returned
cell when examining its sites.

The default measurement uses the reference order. `domains="average"`
weights all orientations equally. To mix selected orientations, pass
a sequence from `calc.domains()` and matching `domain_populations`.
For the three-domain K₂IrCl₆ example and the rules for momentum windows
see [Domains](python.md#domains).

## Type-III order on the FCC lattice

For K₂IrCl₆ we can start with a single Ir site in the primitive FCC cell.
Its first translation lies in the yz plane. The exchange on that bond
has diagonal entries (J + K, J, J) in cubic axes. Space group 225
generates the other nearest neighbours.

```python
fcc = sw.space_group(225, a=1., angstrom_per_unit=9.663)
fcc.add_orbit("a")
j, k = .74, .15  # meV
fcc.add_exchange(0, 0, [1, 0, 0], form="cartesian",
                 coefficients={"xx": j+k, "yy": j})
chemical = fcc.model()
```

The [website export](python.md#python-scripts-from-the-website) writes this
same bond as `coefficients={"J": 0.79, "Γxx": 0.1, "Γyz": 0}`. Here `"J"`
is the trace divided by three, J + K/3. The traceless part adds
(0.10, −0.05, −0.05) meV to the diagonal. Both forms give
(0.89, 0.74, 0.74) meV on the reference bond.

The type-III wavevector (1, 0, ½) is in conventional cubic coordinates.
The phase on a parent translation is its dot product with the Cartesian
wavevector divided by 2π, in cycles. The four distinct phases give a
four-site cell.

```python
layout = chemical.supercell(q=[1, 0, .5], full_output=True)
print(layout.phases[:, 0])  # [0.   0.25 0.5  0.75]
type_iii = layout.model
print(len(type_iii.exchanges))  # 48 directed exchanges
```

The wavevector fixes the translations. We choose the collinear Z domain
by assigning +z, +z, −z, −z in the printed phase order. The chemical
cell had no order, so this step supplies all four spin directions.

```python
type_iii.order = [[0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, -1]]
ir = sw.calculation(
    type_iii, grid=12, spin=.5,
    self_consistent="quartic", solver=dict(initial_shift=.1),
)
print(len(ir.symmetries()), len(ir.domains()))  # 48 3
gap = ir.quasiparticles([0, 0, 1]).energies.min()
print(round(float(gap), 6))  # 0.655303 meV
```

This reproduces the [website preset](solver.md#compare-notebook-07)
at (001) with a 0.1 meV initial shift, the default mixing of 0.5 and
zero pinning. **Use linear settings** on the website switches to a
separate harmonic reference with 10⁻⁹ meV pinning.

The enlarged model keeps the cubic `hkl_basis`, so (0, 0, 1) still
labels the same physical momentum. The three spatial domains come
from the prepared order. They are distinct from the four translations
of its magnetic cell. See [magnetic supercells](python.md#magnetic-supercells)
for explicit transforms and multiple wavevectors.

### Two translations for one rotation

The identity rotation makes the distinction clear in K₂IrCl₆. Leaving
the spins in place preserves the order. A translation by half a cycle
of the type-III pattern exchanges up and down spins.

```python
ir_orbit = sw.symmetry.domain_orbit(type_iii)
ops = ir_orbit.operations
print(len(ops), len(ir_orbit.representatives))              # 48 3
print(sum(op.fixed for op in ops))                         # 16
print(sum(op.opposite_mapping is not None for op in ops))  # 16

identity = ops[0]
reverse = identity.opposite_mapping
print(identity.fixed, identity.opposite)  # True False
print(reverse.fixed, reverse.opposite)    # False True
print(identity.translation)  # [0. 0. 0.]
print(reverse.translation)   # [-0.5 -0.5  0. ]
```

All 16 rotations that preserve the order also admit a different
translation that reverses it. Each rotation still appears once and
the domain count stays at three. Use the site images and spin actions
from the mapping you chose. For these ordinary spins, time reversal
negates every component.

```python
for mapping, sign in [(identity, 1), (reverse, -1)]:
    for i, target in enumerate(mapping.sites):
        spin = mapping.spin[i] @ type_iii.order[i]
        np.testing.assert_allclose(spin, sign * type_iii.order[target.site],
                                   atol=1.e-12)
```

### Reuse with a domain average

One measured point can require many solves. Use the same K₂IrCl₆ order
on a smaller 8³ grid, average over a momentum box around (1, 1, 0) and
integrate two energy windows. The populations here illustrate unequal
domain weights in the order returned by `small.domains()`.

```python
small = sw.calculation(type_iii, grid=8, bins=32, supersample=1, delta=.025,
                       self_consistent="quartic", solver=dict(initial_shift=.1))
box = sw.box(axes=np.eye(3), half_width=[.72, .72, .72])
scan = small.plan(
    sw.point([1, 1, 0]), momentum_window=box,
    domains="average", domain_populations=[1, 2, 3],
    energy_windows=[(.1, .6), (.4, 1.2)], energy_sigma=.04,
    symmetry_reuse=True,
)
print(scan.summary()["samples"])  # 4173
averaged = scan.run()
print(averaged.reuse)
```

The 4,173 samples use 512 distinct solver momenta. In this example,
59 direct solves suffice after validating the order, grid and converged
quartic correction. All three populations still contribute. The
domain search finds orientations of the ordered state, while
[symmetry reuse](python.md#symmetry-reuse) uses only operations that
preserve the prepared order.

## Use the library from C++

`swim::symmetry` is a C++17 target with Eigen as its only library
dependency. From the repository root, build the library and run the
[C++ Ising example](../examples/symmetry.cpp) on a system with Eigen in
`/usr/include/eigen3`.

```sh
cmake -S symmetry -B build/symmetry-lib -DCMAKE_BUILD_TYPE=Release
cmake --build build/symmetry-lib
c++ -std=c++17 -Iinclude -I/usr/include/eigen3 examples/symmetry.cpp \
    build/symmetry-lib/libswim_symmetry.a -o build/ising
./build/ising
```

The program reports 4 sites, 24 directed bonds, 48 operations and
2 orientations. For a CMake consumer, add the `symmetry` subdirectory
and link your target to `swim::symmetry`.

| Task in `swim::symmetry` | C++ interface |
|---|---|
| Inspect the standard setting | `catalogue(3, 227)` or `c.info()` |
| Set the lattice | `crystal c(3, 227, params, frame, spin_axes)` |
| Preview or replace the sites | `c.expand(seed)` or `c.set_orbits(seeds)` |
| Identify the sites of a known group | `c.identify(positions)` with primitive fractional vectors |
| Select components | `c.moment(i, axes, form)` or `c.exchange(link, axes, form).basis` |
| Supply named entries | `basis.coefficients(named)` returns values in label order |
| Fit a Cartesian tensor | `basis.project(matrix)`, then `basis.evaluate(values)` to reconstruct it |
| Build all moment frames | `c.moments(coefficients, axes, form)` with one vector per orbit |
| Convert a full matrix | `spherical(matrix)` and `cartesian(ladder)` |
| Use unrestricted exchange | `exchange_basis(form, left, right)` |
| Build a magnetic cell | [`supercell`](solver.md#magnetic-supercells) with primitive reciprocal rows or an integer transform |
| Rotate spins for a single wave | [`spiral_rotations(layout.phases, axis)`](solver.md#magnetic-supercells) |
| Check one spatial rotation | `preserves(h, rotation)` |
| Find Hamiltonian operations | `domain_orbit(h)` |
| Find the [unitary little group](#little-groups-and-spin-patterns) | `little_group(h, q)` with q in primitive reciprocal coordinates |
| Search standard settings | `recover(h)` |

Include `<swim/symmetry.hpp>`. `setting` holds `orientation`, `origin`
and `acute`. Each `seed` carries a letter, `xyz`, optional doublet key
and optional local axes. Use `seed.doublet = "Eg"` for this example.
`set_orbits` takes the complete list of seeds. It replaces earlier sites.

For the defaults and a local exchange example, see
[component choices in C++](solver.md#tensor-components-in-c).

`hamiltonian` is the input to symmetry analysis. Store primitive
fractional positions, Cartesian lattice rows and the moment frames.
For doublets copy each site's `time` matrix and set `h.declared = c.operations`.
Keep the declared actions whenever the moment frames are singular.
Use `h.add_exchange` once per physical bond. If you fill `h.exchanges`
directly, include both directions of each intersite bond.

Each `domain_orbit(h).operations` entry is a `swim::symmetry::mapping`.
With `h.order` supplied, `fixed` and `opposite` describe that mapping.
Its `opposite_mapping` member has type `std::optional<site_mapping>`.
Use `if (op.opposite_mapping)` to check for a
[reversing operation](#two-translations-for-one-rotation), then read
`translation`, `sites` and `spin` from `*op.opposite_mapping`.

`domain_orbit`, `little_group` and `preserves` use tolerance `1.e-7` by default.
`recover` defaults to identity spin axes and tolerance `1.e-8`.
A `swim::symmetry::error` carries the offending `field` and `item`
when available. See the [C++ example with ordinary spins](solver.md#standalone-crystal-symmetry)
for an alternative starting point.

## Browser requests

The website uses the same C++ library through a synchronous WebAssembly
module. Build it with `make -C web -f symmetry.mk` from the repository
root. This requires Emscripten, Eigen and the nlohmann JSON headers.
Load `build/web/swim-symmetry.js` as a classic script. No network
connection or spectral worker is needed to make a symmetry request.

### Look up and expand a site

```javascript
function request(op, input = {}) {
  const reply = swim_symmetry.request({version: 1, op, ...input});
  if (!reply.ok) throw new Error(reply.error.message);
  return reply.result;
}

const group = {dimension: 3, group_number: 227};
const index = request("group_index");
const site = request("catalogue", {...group, letter: "d"});
console.log(site.doublets.map(d => d.key));  // G4g, G5g+G6g, Eg

const crystal = {...group, orbits: [{letter: "d"}]};
const cell = request("expand_orbits", crystal);
console.log(cell.sites.length);  // 4
```

`group_index` returns the 80 layer and 230 space groups. Each record
has a `number` and a `dimension`. Its `sites` entries give multiplicity,
letter, coordinates and site symmetry. Supply `group_number` and
`dimension` in a group request. Omitting `letter` from `catalogue`
returns an array of all positions in that group.

`geometry` gives the lattice and operations before adding sites.
`identify` takes primitive fractional `positions` for a known group.
`expand_orbits` adds the sites, moment frames and site actions.
An orbit accepts `xyz`, `axes`, `doublet` and an ordered array of `g`
coefficients. The example omits `doublet` to use axial spins. For
the non-Kramers example use `{letter: "d", doublet: "Eg", g: [2]}`.
Use plain keys in requests. When the website opens an older saved
model it converts its doublet names automatically.

### Request a magnetic supercell

Use the version 1 `request` helper above. For a square lattice, the two
ordering vectors below require a translation by an even number of steps
along the first axis and a multiple of three along the second.

```javascript
const parentCell = {
  dimension: 2,
  vectors: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  positions: [[0, 0, 0]],
  links: [{a: 0, b: 0, shift: [1, 0, 0]}],
  max_cells: 12
};
const common = request("supercell", {
  ...parentCell, q: [[0.5, 0, 0], [0, 1/3, 0]]
});
console.log(common.translations.length, common.links.length);  // 6 6

const checkerboard = request("supercell", {
  ...parentCell, transform: [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
});
console.log(checkerboard.translations.length);  // 2
```

Supply `dimension` (1–3), three Cartesian lattice rows in `vectors` and
a positive integer `max_cells` limiting the number of parent copies.
Exceeding this budget returns an error. Choose one way to set the cell.

- `q` is a list of three-component rows in **primitive reciprocal units**,
  even for a single wave. Set inactive components to zero. The result
  is a smallest common cell for all waves.
- `transform` gives three independent integer rows in the parent's
  direct basis. Keep inactive axes at identity.

Optional `positions` are fractional in the parent basis. Optional `links`
use zero-based site indices `a` and `b` and a parent-cell integer `shift`.
The result gives the integer `transform`, new `vectors` and parent
`translations`, starting at the origin. Each copy retains the parent
site and link order. The new fractional `positions` are wrapped into
the cell, `offsets` record the lattice steps removed in the new basis,
and `links` have the remapped endpoints and shifts. `phases[copy][wave]`
gives the translation phase in cycles. An explicit transform has no waves.

### Parent operations in a magnetic cell

Use `supercell_operations` to find the operations of a declared space or
layer group that preserve the enlarged translations. For the
[K₂IrCl₆ cell](#type-iii-order-on-the-fcc-lattice), the browser request
takes (¼, ¾, ½) in primitive coordinates. The equivalent Python call is
`chemical.supercell(q=[1, 0, .5])` in cubic coordinates.

```javascript
const fcc = {dimension: 3, group_number: 225, params: {a: 1},
             orbits: [{letter: "a"}]};
const ir = request("expand_orbits", fcc);
const magnetic = request("supercell", {
  dimension: 3, vectors: ir.vectors,
  positions: ir.sites.map(site => site.position),
  q: [[.25, .75, .5]], max_cells: 4
});
const lifted = request("supercell_operations", {
  ...fcc, vectors: magnetic.vectors, positions: magnetic.positions
});
console.log(magnetic.translations.length, lifted.length);  // 4 64
```

Pass the parent parameters and orbits unchanged. Keep the enlarged
fractional positions in copy order, with the parent sites in their
original order inside each copy. Each result gives a Cartesian rotation
`r`, its fractional matrix `w` and translation `t` in the magnetic cell,
the images `sites[i]` with their lattice shifts, and the spin actions
`spin[i]`. Pass the list as `operations` to
[`declared_operations`](#fit-a-cell-and-check-operations) to test the
final fields and bonds.

Here 16 point operations preserve the magnetic lattice. Each admits
four translations, giving 64 mappings. For the full zero-field model,
`domain_orbit` returns one primary mapping per Hamiltonian rotation.
Of its 48 rotations, 16 have `preserves_cell` set. The remaining 32
take the magnetic lattice to another orientation. Grouping translated
orders gives three domains.

### Rotate spins for a single wave

Use the version 1 `spiral_rotations` request with the `phases` from
a single-wave supercell. The result is an array of 3 × 3 matrices,
one per copy in the same order as `translations`.

```javascript
const three = request("supercell", {...parentCell, q: [[1/3, 0, 0]]});
const rotations = request("spiral_rotations", {
  phases: three.phases, axis: [0, 0, 1]
});
console.log(rotations.length);  // 3
```

Each phase row must contain one value in [0, 1) in cycles. The module
normalizes the finite, nonzero `axis` in solver spin coordinates.
Multiply each parent spin column by `rotations[copy]`. This preserves
its component along the axis for any period, as does
[`model.supercell(q=..., axis=...)`](python.md#magnetic-supercells).
With `axis=None` Python repeats the order unchanged.

The [website editor](solver.md#magnetic-supercells-on-the-website)
converts a laboratory axis to solver coordinates for periods longer
than two. At period two it uses a separate full spin reversal.

### Fit and transport a bond

```javascript
const ref = {a: 0, b: 1, shift: [0, 0, 0]};
const [bond] = request("bond_orbits", {...crystal, bonds: [ref]});
const basis = bond.basis.map(row => row.tensor);
const tensor = [[.18, 0, 0], [0, .18, 0], [0, 0, .18]];
const values = request("project", {basis, tensor});
const members = bond.members.map(({a, b, shift, left, right}) => ({
  link: {a, b, shift}, left, right
}));
const matrices = request("evaluate", {basis, members, values});
const {left, right} = members[0];
const image = request("image_basis", {basis, left, right});
console.log(matrices.length);  // 12
```

`tensor_basis` and `bond_orbits` accept the same requests. The returned
basis includes labels. Pass only its 3 × 3 matrices to `project`,
`evaluate` and `image_basis`. The last operation transports each basis
tensor as left × tensor × rightᵀ. Use it to inspect a single bond
before choosing the coefficients. If the coefficients are already
known, pass `{...ref, values}` in `bonds` to get each member's `tensor`
in one call.

### Fit a cell and check operations

```javascript
const h = {
  dimension: group.dimension,
  vectors: cell.vectors,
  sites: cell.sites,
  operations: cell.operations,
  bonds: members.map((m, i) => ({...m.link, tensor: matrices[i]}))
};
const fit = request("fit_metric", {...h, group_number: 227});
const found = request("recover", {...h, skip: 0});
const valid = request("declared_operations", h);
console.log(fit.params.a, found.group_number, valid.length);  // 1 227 48
```

Supply one copy of each physical bond. Each site carries a primitive
fractional `position` and a moment `frame`. Optional `field` and `order`
are three-component vectors. Keep the site `time` matrices and declared
`operations` for doublets.

- `fit_metric` checks the lattice against one `group_number` and
  returns the fitted `params`, `orientation` and `acute` setting.
  It does not test the sites or interactions.
- `recover` checks the expanded model. `skip` defaults to zero and counts
  compatible candidates to pass over. Different origins can give the
  same group number. The search reports an error when none remain.
- `declared_operations` returns indices into the supplied `operations`
  that preserve the periodic cell and Hamiltonian. To check a single
  Cartesian `rotation` use `preserves`.
- `domain_orbit` searches for the Hamiltonian operations and groups
  equivalent orientations of the order. Its `representatives` index
  the **returned** `operations`. Include an `order` on every site to
  distinguish magnetic domains. Each rotation has one primary mapping
  with `r`, `translation`, `sites`, `spin`, `fixed` and `opposite`. The
  primary mapping also reports `preserves_cell`. When false, rotating
  the basis sites alone cannot represent the rotated translations. With an
  order the flags refer to that specific mapping. Check
  `op.opposite_mapping !== null` for a reversing operation with the same
  rotation. It has all six fields, including its own translation and
  site images. Without an order the value is `null`.

The browser uses `tolerance=1.e-7` by default for these checks.
`skip` and `fit_metric` belong to the browser interface. The Python
and C++ `recover` calls return the first compatible fit.
