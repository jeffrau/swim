# Crystal symmetry in Swim

Start with a matrix for one directed bond. Swim can show which entries
are independent, check the matrix and generate the other bonds. We will
do this for a honeycomb layer, then build a pyrochlore from its Wyckoff
sites and calculate its four excitation energies.

Follow the Python blocks in order after [installation](../spinwaves/README.md#installation),
or run the [honeycomb](../examples/rucl3.py) and
[pyrochlore](../examples/pyrochlore_doublets.py) examples.
The [C++ example](../examples/symmetry.cpp) uses just the symmetry library
and Eigen. See [the Python reference](python.md#crystal-symmetry) for signatures.

## Check an exchange matrix from a paper

For the $\alpha$-RuCl₃ example use layer group 72, position `c`. The honeycomb
lies in the laboratory xy plane. The exchange is written in cubic spin
axes. The columns of `rotation` give those axes in the laboratory frame.
For example, cubic [111] points along the layer normal.

```python
import numpy as np
import swim as sw

rotation = np.array([[1, -1, 0], [1, 1, -2], [1, 1, 1]]) / np.sqrt([[2], [6], [3]])
ru = sw.layer_group(72, a=np.sqrt(3), spin_axes=rotation)
ru.add_orbit("c")
cell = ru.unit_cell()
print(rotation @ (np.ones(3) / np.sqrt(3)))  # [0, 0, 1] up to roundoff
for b in cell.neighbours(1):
    print(b.i, b.j, b.shift, cell.delta(b).round(4))
```

The neighbour list gives each pair once. When a matrix follows the
listed direction, pass `b.i, b.j, b.shift` to `ru.add_exchange` with
`tensor=matrix`. The [neighbour search](python.md#neighbour-shells)
can return either direction. Here we choose 0 → 1 with shift (0, 1, 0).
The reverse is 1 → 0 with shift (0, −1, 0). To reverse a directed bond,
swap the sites, negate the primitive shift and transpose the matrix.
This changes the sign of its antisymmetric part.

```python
shift = [0, 1, 0]
z_bond = ru.bond(0, 1, shift)
print(z_bond)
```

```text
Bond 0 -> 1, shift [0, 1, 0] (solver)
Allowed exchange
[A B C]
[B A C]
[C C D]
4 independent real parameters, 3 equivalent bonds
```

Read the rows as components of spin 0 and the columns as components of
spin 1 in $\mathbf S_0^{\mathsf T} M \mathbf S_1$. On this z bond $A=J,\ B=\Gamma,\ C=\Gamma',\ D=J+K$.
Enter the full matrix in meV. The third neighbours carry isotropic
exchange, so one named coefficient suffices.

```python
j, k, gamma, gp = -4.75, -7.567, 4.276, 2.362
matrix = np.array([[j, gamma, gp],
                   [gamma, j, gp],
                   [gp, gp, j+k]])
ru.add_exchange(0, 1, [-1, -1, 0], coefficients={"J": 3.4})
```

### What happens if two entries disagree?

Deliberately increase just xz and zx by 0.100 meV. The test below checks
that the third-neighbour exchanges survive unchanged and no first
neighbours are added.

```python
wrong = matrix.copy()
wrong[0, 2] = wrong[2, 0] = gp + .100
before = ru.model().exchanges
try:
    ru.add_exchange(0, 1, shift, tensor=wrong)
except ValueError as error:
    print(error)
else:
    raise AssertionError("Inconsistent exchange was accepted")

after = ru.model().exchanges
assert len(after) == len(before) == 6
for old, new in zip(before, after):
    for a, b in zip(old, new):
        np.testing.assert_array_equal(a, b)
```

The error identifies the bond, repeats the allowed matrix and reports
`Required Jxz = Jyz` and `Given Jxz = 2.462, Jyz = 2.362`. Check the
bond direction, axes and signs against the source. Here we know which
entries we changed, so we can supply the original matrix.

```python
ru.add_exchange(0, 1, shift, tensor=matrix)
print(len(ru.model().exchanges))  # 12 directed exchanges
```

Swim keeps an accepted reference matrix. If you want to fit a noisy
matrix to the nearest allowed one, do that explicitly. In these solver
axes the fit averages the four entries marked C, giving 2.412 meV.

```python
fit = z_bond.basis.project(wrong)
fitted = z_bond.basis.evaluate(fit)
print(fitted.round(3))
```

The fit changes the proposed parameters and leaves `ru` alone. Use
`basis.project` only with a Cartesian matrix in solver axes for exchange.

## Choose the lattice

```python
group = sw.symmetry.catalogue(227)
print(group.hm, group.hall, group.parameters)  # F d -3 m 526 ['a']
site = group.position("d")
print(site.multiplicity, site.coordinates)     # 16 1/2,1/2,1/2
c = sw.space_group(227, a=1, angstrom_per_unit=10.)
```

Swim includes the standard Moyo settings for the 230 space groups and
80 layer groups. Here group 227 is $Fd\bar{3}m$, printed as `F d -3 m`
by the catalogue. Supply the group number. The Hall number identifies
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
Cartesian matrix R acts on that spin as $\det(R)R$ in laboratory axes.
For a doublet, the action depends on the representation of the site
symmetry group. Read the choices from the site itself.

```python
for d in site.doublets:
    print(d.key, d.kramers, d.parity.astype(int))
```

| Key at 16d | Doublet | Time reversal in the natural local basis |
|---|---|---|
| `G4g` | Conventional Kramers | $-x,-y,-z$ |
| `G5g+G6g` | Dipolar–octupolar Kramers | $-x,-y,-z$ |
| `Eg` | Non-Kramers | $+x,+y,-z$ |

Keys are case-sensitive. `G5g+G6g` is one choice. The two Kramers
doublets have the same time-reversal parities but different spatial
actions. For `Eg` only the local z component is odd under time reversal,
so only that component can couple linearly to a magnetic field.

## Axes and moments

Take `Eg` with a longitudinal g factor of 6. In the default orientation
the first local axis $\hat{\mathbf z}$ lies along [111]. Give the longitudinal response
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
moment matrix is $6\hat{\mathbf z}\hat{\mathbf z}^{\mathsf T}$, so the equivalent default coefficient on the
first site is `gxx = 2`.

- `local_axes` on an orbit supplies the reference site's right-handed local
  triad as **rows**. It changes the reported axes. The doublet still
  uses the catalogue's natural representation.
- `spin_axes` on the crystal gives the solver basis as **columns** in
  laboratory coordinates. The default is the identity. With a different
  basis U, the rows of an order specified along the local z axes become
  `z @ U`. If $A_i$ and $A_j$ contain the local triads as rows, the exchange
  in those axes is $J_\mathrm{local}=A_i U J U^{\mathsf T} A_j^{\mathsf T}$.
  In NumPy, use `axes_i @ U @ J @ U.T @ axes_j.T`.
- `c.frames[i] @ order[i]` is the Cartesian moment per unit spin.
  `c.sites[i].time @ order[i]` is the time-reversed spin in solver
  coordinates. A spatial operation acts by `op.spin[i]` and can change
  the site index.

### Check a g tensor

Rows of g specify the moment components and columns specify the
pseudospin components. The two can transform differently. Here are the
allowed matrices at 16d in the default local axes.

| Doublet | Local g | Independent entries |
| --- | --- | --- |
| `G4g` | diag(A, A, B) | xx, zz |
| `Eg` | diag(0, 0, A) | zz |
| `G5g+G6g` | First two rows zero, last row (0, A, B) | zy, zz |

For instance, the last doublet allows a local y pseudospin to produce
a z moment. Putting the same entry at yz would violate the symmetry.
Inspect the site on a trial crystal, then pass the matrix to `add_orbit`.

```python
trial = sw.space_group(227)
trial.add_orbit("d", doublet="G5g+G6g")
moment = trial.moment_basis(0, spin_basis="local")
print(moment)  # or moment.allowed_g() for the text

ion = sw.space_group(227)
g_local = np.array([[0., 0., 0.],
                    [0., 0., 0.],
                    [0., 2., 4.]])
ion.add_orbit("d", doublet="G5g+G6g", spin_basis="local", g=g_local)
```

To check what an experiment would see, rotate the stored frame back
to local axes. For site axes A and solver axes U, the local matrix is
`A @ frame @ (A @ U).T`. Here U is the identity.

```python
for site, frame in zip(ion.sites, ion.frames):
    a = site.axes
    np.testing.assert_allclose(a @ frame @ a.T, g_local, atol=1.e-13)
```

A failed check leaves the crystal unchanged. The error names the site,
Wyckoff position and doublet, shows the allowed matrix in your input
axes and identifies the discrepancy. In rotated axes the relation may
involve a linear combination of several entries.

```python
check = sw.space_group(227)
try:
    check.add_orbit("d", doublet="G5g+G6g", spin_basis="local", g=g_local.T)
except ValueError as error:
    print(error)  # Required gyz = 0, given gyz = 2
assert len(check.sites) == len(check.orbits) == 0
```

With `g=None` a bare spin has unit response. For a doublet the default
is the projection of the identity onto the allowed space. To fit a
measured g tensor intentionally, use `moment.project` on a Cartesian
lab tensor, then supply the coefficients on a new orbit. A full
`g=` matrix in solver axes maps solver spins to lab moments directly.

## From one bond to all its images

Use `c.unit_cell().neighbours(1)` to inspect the first shell. In the
pyrochlore above the bond from site 0 to site 1 in the same cell
generates the entire shell. A shell can split into several orbits.
For example, the tetragonal magnetic cell of K₂IrCl₆ has four
nearest-neighbour orbits with 8, 8, 4 and 4 bonds. In
[notebook 07](../notebooks/07_k2ircl6.ipynb) we specify the exchange
once in the cubic parent and let `supercell` generate all 24 bonds.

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

For spin actions $L$ and $R$ at the two endpoints, the image has
exchange $LJR^{\mathsf T}$, written `left @ J @ right.T`.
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

### Two third-neighbour orbits

In ZnCr₂Se₄ the two kinds of third-neighbour Cr pairs have the same
length, but no crystal symmetry maps one kind onto the other.
[Tymoshenko et al., Eq. (4)](https://doi.org/10.1103/PhysRevX.7.041049)
use the same coupling for both. Enter each orbit once, with energies
in meV. The shifts below use the primitive translations of space
group 227, with Cr on 16d.

```python
import numpy as np
import swim as sw

zn = sw.space_group(227, a=1, angstrom_per_unit=10.497)
zn.add_orbit("d", g=1.996 * np.eye(3))
zn.add_exchange(0, 1, [0, 0, 0], coefficients={"J": -2.876})
zn.add_exchange(0, 1, [0, 0, 1], coefficients={"J": .034})
j3a = zn.add_exchange(0, 0, [-1, 0, 0], coefficients={"J": .490})
j3b = zn.add_exchange(0, 0, [-1, 0, 1], coefficients={"J": .490})
zn.add_exchange(0, 1, [0, -1, 1], coefficients={"J": -.041})
print(len(j3a.members), len(j3b.members))  # 12 12
assert len(zn.model().exchanges) == 168  # both directions, all four shells
```

Each Cr site has six neighbours of each kind. Only the $J_{3a}$ bonds
pass through another Cr ion at their midpoint.
In Studio, [compare the two networks](solver.md#compare-exchange-networks)
at the same Cr site.

For the [website helix](solver.md#a-helix-on-the-pyrochlore-lattice),
take the spin at height $z=1/2$ along +x. The two spins at $z=1/4$
lag by $4\pi/17$. Set those phases in the reference cell before
applying the [rotation between cells](python.md#rotating-frames).
Here `q` uses conventional cubic coordinates.

```python
qz = 8/17
height = zn.unit_cell().cartesian_positions[:, 2]
phase = 2*np.pi*qz*(height - height[0])
spins = np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)))
helix = zn.model(order=spins).rotating_frame(q=[0, 0, qz], axis=[0, 0, 1])
print(helix.energy(spin=1.5))  # -53.5710288343 meV per four Cr
```

The chosen pitch fits the finite grid. To vary it, recompute `phase`
and the reference spins as well as `q`. Minimizing the classical energy
of the generated bonds along [001] gives $q_z\simeq0.47136$.
For a check on this value, 16 of the 24 second-neighbour bonds per
cell span $a/4$ along z and eight span $a/2$. With $\gamma=\pi q_z/2$,
their energy is $S^2 J_2(16\cos\gamma+8\cos 2\gamma)$.
This count gives a constant term $J_1+2J_2+4J_4$ in the pitch
equation, where [Eq. (3) of the paper](https://journals.aps.org/prx/pdf/10.1103/PhysRevX.7.041049#page=7)
prints $J_1+J_2+4J_4$.

### Single-ion anisotropy

For spins with $S\ge 1$, a local easy axis can come from a term
$\mathbf S_i^{\mathsf T}K_i\mathbf S_i$. Start a separate crystal with ordinary spins on 16d.
The four easy axes follow the local $\langle 111\rangle$ directions. A single
coefficient fixes the strength on all four sites.

```python
ions = sw.space_group(227)
ions.add_orbit("d")
allowed = ions.bond(0, 0, spin_basis="local").basis
print(allowed.labels)  # ['xx', 'zz']
anisotropy = ions.add_single_ion(0, spin_basis="local", coefficients={"zz": -.12})
print(len(anisotropy.members))  # 4

local_model = ions.model(spin_basis="local")
for i, j, shift, matrix in local_model.exchanges:
    assert i == j and not np.any(shift)
    np.testing.assert_allclose(matrix, np.diag([0, 0, -.24]), atol=1.e-14)
```

The coefficients describe K, so `tensor=np.diag([0, 0, -.12])` in
the same local axes gives the same interaction. The exported model
stores one directed term 2K per site to account for the overall ½.
Use `spin=1.5` on the calculation for a spin-3/2 ion. For the spin-½
doublet used earlier, a symmetric K contributes only a constant.

To make the same edit in the [website editor](solver.md#set-single-ion-anisotropy),
select any site of this ordinary-spin orbit, choose **Single-ion
anisotropy → Add → Local** and set $K_{zz}$ to −0.12 meV. Leave Kxx at
zero. In **Spin** view the easy axes point along four different
$\langle 111\rangle$ directions. The [exported script](python.md#python-scripts-from-the-website)
uses one `crystal.add_single_ion` call for the orbit. With the default
axes, its solver coefficients are `J` = `Γxy` = −0.04 meV, equivalent
to the local $K_{zz}$ of −0.12 meV.

For `i == j` at zero translation the basis enforces symmetry under
interchange of the two spin components. Even in space group 1 it has
only six independent real entries. A nonzero translation can allow all nine.
For ladder operators use `form="spherical"` on both `bond` and
`add_single_ion`. The local labels here become `["zz", "+-"]`.
See [single-ion conventions](python.md#single-ion-anisotropy).

### Signed spherical coefficients

Write $S^\pm=S^x\pm i S^y$. Each key names the **signed coefficient** of a
product in the Hamiltonian. The first operator belongs to site i and
the second to site j. For a Cartesian matrix J in the chosen axes,
the coefficients are

| Product | Real key and value | Imaginary key and value |
| --- | --- | --- |
| $S_i^z S_j^z$ | `zz` = $J_{zz}$ | zero |
| $S_i^+ S_j^-$ | `+-` = $\dfrac{J_{xx}+J_{yy}}{4}$ | `im_+-` = $\dfrac{J_{xy}-J_{yx}}{4}$ |
| $S_i^+ S_j^+$ | `++` = $\dfrac{J_{xx}-J_{yy}}{4}$ | `im_++` = $-\dfrac{J_{xy}+J_{yx}}{4}$ |
| $S_i^z S_j^+$ | `z+` = $J_{zx}/2$ | `im_z+` = $-J_{zy}/2$ |
| $S_i^+ S_j^z$ | `+z` = $J_{xz}/2$ | `im_+z` = $-J_{yz}/2$ |

The conjugate products follow from Hermiticity. Supply only the real
entries in `basis.labels`. Symmetry determines the rest. If a paper
writes $-J_\pm(S_i^+ S_j^-+S_i^- S_j^+)$, enter `"+-": -jpm` for that term.
Signs and bond phases depend on the triads and on the directed bond.

For [Er₂Ti₂O₇](../notebooks/06_er2ti2o7.ipynb) use the following reference triad and the bond 0 → 1 in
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
(−, +, z). Thus `[0, 0]` is the coefficient of $S_i^+ S_j^-$.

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

In [notebook 08](../notebooks/08_classical_compass.ipynb) the interaction
on an x bond is $-J\mathbf S_i\cdot\mathbf S_j-K S_i^x S_j^x$.
In Cartesian components the diagonal entries are −J−K, −J, −J. A
quarter-turn generates the y bond. We can verify the spherical
coefficients of the same interaction without adding the bond twice.

```python
square = sw.layer_group(61, a=1.)
square.add_orbit("a")
j, k = 1., 5.
x_bond = (0, 0, [1, 0, 0])
cart = square.add_exchange(*x_bond, tensor=np.diag([-j-k, -j, -j]))
basis = square.bond(*x_bond, form="spherical").basis
print(basis.labels)  # ['zz', '+-', '++']
matrix = basis.evaluate({"zz": -j, "+-": -j/2-k/4, "++": -k/4})
np.testing.assert_allclose(matrix, np.diag([-6., -1., -1.]))
print(len(cart.members))  # 2
```

With the default `spin_basis="solver", form=None` an axial-spin bond
uses the original isotropic, antisymmetric and symmetric traceless
coefficients. For example, `Dz = (Jxy - Jyx) / 2` on a directed bond.

### Directed exchange on kagome

In the [kagome Hall example](../examples/kagome_hall.py), site 2 is at
the origin and site 1 lies one unit along +x. Positive D on 2 → 1 gives
the term $D(S_2^x S_1^y-S_2^y S_1^x)$. The reverse bond has the opposite sign.
Inspect both entries in the exported Hamiltonian.

```python
kagome = sw.layer_group(80, a=2., acute=True, origin=(.5, .5, 0))
kagome.add_orbit("d")
kagome.add_exchange(2, 1, coefficients={"J": -1., "Dz": .15})
for i, j, shift, matrix in kagome.model().exchanges:
    if {i, j} == {1, 2} and not np.any(shift):
        print(i, j, matrix[0, 1], matrix[1, 0])
```

The xy and yx entries are +0.15 and −0.15 for 2 → 1, and −0.15 and
0.15 for 1 → 2. Enter only one of the two directions.
Use `form="cartesian"` to specify the independent entries directly.

### Zigzag exchange in a copper layer

The [Cs₂CuCl₄ preset](solver.md#a-spiral-in-a-copper-layer) uses the
even-layer sign in [Veillette, James and Essler, Eq. (1)](https://arxiv.org/pdf/cond-mat/0506667#page=2).
In the effective layer group 35 ($cm2m$), position `2a` gives one Cu
per primitive cell. The primitive translations are $(b/2,-c/2)$ and
$(b/2,c/2)$ in the crystal $bc$ plane. Their sum is one step along
the chain. The layer dimensions and diagonal $g$ values below follow
[Povarov et al.](https://arxiv.org/pdf/1101.5275#page=1) in axis order
$(b,c,a)$.

```python
import numpy as np
import swim as sw

cu = sw.layer_group(35, a=1, b=12.394/7.607, angstrom_per_unit=7.607)
cu.add_orbit("a", xyz=[0, 0, 0], g=np.diag([2.08, 2.30, 2.20]))
cu.add_exchange(0, 0, [1, 1, 0], tensor=.374 * np.eye(3))
zigzag = np.array([[.128, -.020, 0],
                   [.020,  .128, 0],
                   [   0,     0, .128]])
cu.add_exchange(0, 0, [1, 0, 0], tensor=zigzag)

qb = .5532805259770576
layer = cu.model(order=[[1, 0, 0]])
spiral = layer.rotating_frame(q=[qb, 0], axis=[0, 0, 1])
print(spiral.energy(spin=.5))  # -0.1088323559 meV per Cu
```

The two zigzags pointing along positive $b$ have $J_{xy}=-0.020$
and $J_{yx}=+0.020$ meV. Symmetry generates the second zigzag.
If you inspect one in the reverse direction, transpose the matrix
before comparing signs. In the [exported script](python.md#python-scripts-from-the-website)
the same directed zigzag uses `J=0.128` and `Dz=-0.020` in `coefficients`.

To check the sign, the classical energy per Cu divided by $S^2$ is

$$
0.374\cos(2\pi q_b)+2\left[0.128\cos(\pi q_b)-0.020\sin(\pi q_b)\right]
$$

in meV. Here `q` is conventional. In the primitive basis use
`q=[qb/2, qb/2]` with `frame="primitive"`.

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
$`6\times\tfrac12\times0.10\,\mathrm{meV}=0.30\,\mathrm{meV}`$. There is no transverse exchange to move
the excitation, so all four bands are flat. This calculation uses the
default nonlinear solver.

`c.unit_cell()` exports just the cell. `c.model(fields=..., order=...)`
exports a new explicit model with the cell, frames and exchanges.
Fields are [laboratory vectors in energy units](python.md#magnetic-fields).
Orders are unit vectors in solver coordinates. Both arrays have shape
`(number of sites, 3)`. Re-export after editing the crystal.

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
sites distinguishes uniform and staggered patterns at the folded $\Gamma$.
If an operation sends site i to site j in a cell shifted by t, the
amplitude transforms by $\exp(-2\pi i\mathbf k\cdot\mathbf t)$ times `op.spin[i]`. Here k is in
primitive reciprocal coordinates and t is `op.sites[i].shift` in direct
lattice steps. The phase follows from the
[Fourier convention](python.md#read-the-modes) for a translated spin.

## Inspect spatial domains

```python
orbit = c.detect(order=z)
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
to `c.detect` as to `c.model` when comparing them.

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
- The Ising moment points along local z. The declared `Eg` action tells
  Swim how the other two pseudospin components transform. The model
  exported by `c.model()` keeps this information for `sw.symmetry.detect`,
  `calc.symmetries()` and `calc.domains()`.

### Which doublet fits?

In the Ising example we chose `Eg` when we built the crystal.
Suppose instead that we know only the moment and exchange matrices.
Can they distinguish the three possible doublets at 16d?

```python
print(sw.symmetry.recover(model).orbits[0].doublet)  # Eg
try:
    sw.symmetry.recover(model, doublets="auto")
except ValueError as error:
    print(error)
```

```text
Ambiguous doublets. Compatible choices by orbit
  input site 0 (16d, group 227)  G4g  G5g+G6g  Eg
Specify doublets by input site and retry. One compatible assignment is doublets={0: "G4g"}.
```

The moment and exchange contain only local z components. All three
doublets allow them. The suggested assignment is one way to reproduce
these tensors. To choose between them we need more information. For
example, if the ion has a non-Kramers doublet, only `Eg` remains.

```python
fit = sw.symmetry.recover(model, doublets="auto", kramers=False)
print(fit.orbits[0].doublet)  # Eg
known = sw.symmetry.detect(model, doublets={0: "Eg"})
print(len(known.operations), len(known.representatives))  # 48 2
print(len(calc.symmetries()), len(calc.domains()))         # 48 2
```

One input site fixes its whole orbit. A dictionary searches any
remaining orbits, even when they had declarations. Use `None` for an
ordinary spin, for example `doublets={0: None, 4: "Eg"}` in a model with
two distinct orbits. The error lists only choices that occur in a
complete solution. Picking one label from each row independently can
violate an inter-orbit exchange. For example, couple 16d to 16c with
a transverse xx term. A transverse component is odd under time reversal
for `G4g` and even for `Eg`. The product is allowed for two `G4g` or
two `Eg` sites, but forbidden for a mixed pair.

```python
two = sw.space_group(227)
two.add_orbit("d", doublet="Eg", spin_basis="local", g={"zz": 4.})
two.add_orbit("c", doublet="Eg", spin_basis="local", g={"zz": 3.})
two.add_exchange(0, 4, spin_basis="local", coefficients={"xx": .55, "zz": .71})
matched = sw.symmetry.recover(two.model(), doublets={4: "G4g"})
print([orbit.doublet for orbit in matched.orbits])  # ['G4g', 'G4g']
```

On a model exported with `spin_basis="local"` Swim retains the local
triads in memory. Use `fit.model(spin_basis="local")` to export
the fit in those same axes. A copy or supercell keeps the declaration.
For tensors read from a file, supply the [search options](python.md#doublet-search)
again. Swim uses bond strengths and the matrices `F_i @ J_ij @ F_j.T`
in moment coordinates to help find the parent setting. It tests the
doublets within one fitted or declared setting. An arbitrary rotation
of the pseudospin axes can prevent a fit.

## Recover a group from an explicit model

For an axial-spin honeycomb ferromagnet, the moment frames are invertible.
Give the exchange a small easy-axis anisotropy so both orientations along
z are stable at zero field. We can recover the crystal from its explicit
model and then change the field.

```python
layer = sw.layer_group(80, acute=True)
layer.add_orbit("b")
exchange = np.diag([-1., -1., -1.1])
layer.add_exchange(0, 1, tensor=exchange)
up = [[0, 0, 1], [0, 0, 1]]
field = [[0, 0, .5], [0, 0, .5]]
fm = layer.model(fields=field, order=up)

found = sw.symmetry.recover(fm)
print(found.info.number)  # 80
restored = found.model(fields=field, order=up)
print(len(layer.detect(order=up).representatives))        # 2
print(len(sw.symmetry.detect(restored).representatives))  # 1
```

The field removes the orientation along −z. `detect` checks the
Hamiltonian including fields, then uses the order to distinguish
domains. The earlier spelling `domain_orbit` still works.

`recover` uses the same symmetry checks on the sites, moment frames and
paired directed exchanges, leaving out the fields and order. It finds
chemical translations, tries primitive bases from Selling reduction
and fits the origin for standard space or layer group settings. A
change of basis or origin in the input is fine. The search can still
return a subgroup or fail. If the solver axes differ from the laboratory
axes, pass `spin_axes` as when [constructing the crystal](python.md#crystal-symmetry).
For a plain model, the default fit assumes axial spins. Use
[doublet search](#which-doublet-fits) to test pseudospin representations.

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
$3/4-1/4=1/2$.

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

### Singular moment frames

If only the z component carries a moment, the moment matrix alone leaves
the transformation of the x and y spin components undetermined.
On a plain model, `sw.symmetry.detect(model)` raises an error in this
case. For a doublet use the model exported with its declaration or
resolve the assignment with `doublets`.

For an ordinary axial spin, the recovered crystal supplies the missing
action even in a repeated cell. Here a field on just one of the two
copies removes the translation that exchanges them.

```python
square = sw.layer_group(61)
square.add_orbit("a", g={"gzz": 3.})
pair = square.model(order=[[0, 0, 1]]).supercell([2, 1])
axial = sw.symmetry.recover(pair)
zero = axial.detect(order=pair.order)
biased = axial.detect(fields=[[0, 0, 1], [0, 0, 0]], order=pair.order)
print(len(zero.translations), len(biased.translations))  # 2 1
```

## Type-III order on the FCC lattice

For K₂IrCl₆ we start with a single Ir site in the primitive FCC cell.
Its first translation lies in the yz plane. The exchange on that bond
has diagonal entries (J + K, J, J) in cubic axes. Space group 225
generates the other nearest neighbours.

```python
fcc = sw.space_group(225, a=1., angstrom_per_unit=9.663)
fcc.add_orbit("a", g={"gxx": 1.79})
j, k = .74, .15  # meV
fcc.add_exchange(0, 0, [1, 0, 0], form="cartesian",
                 coefficients={"xx": j+k, "yy": j})
chemical = fcc.model()
```

The cubic 4a site has one independent g component. Setting `gxx` to
the [ESR value](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.104.184404)
gives 1.79 on all three diagonal entries, as in the [website example](solver.md#compare-notebook-07).
[Notebook 07](../notebooks/07_k2ircl6.ipynb) uses unit moment frames
and supplies the same exchange as `tensor=np.diag([j+k, j, j])`.
The [website export](python.md#python-scripts-from-the-website) writes this
same bond as `coefficients={"J": 0.79, "Γxx": 0.1, "Γyz": 0}`. Here `"J"`
is the trace divided by three, J + K/3. The traceless part adds
(0.10, −0.05, −0.05) meV to the diagonal. Both forms give
(0.89, 0.74, 0.74) meV on the reference bond.

On the [website](solver.md#ordering-vectors-and-waypoints), select
**Conventional** and enter the type-III wavevector `[1 0 1/2]`. To check the
**Primitive** reading, take the phase advance in cycles along each
FCC translation. Python's `chemical.supercell` takes the original cubic
coordinates and performs this conversion internally.

```python
hkl = np.array([1., 0., .5])
q = hkl @ chemical.cell.hkl_basis
print(chemical.cell.vectors @ q / (2*np.pi))  # [0.25 0.75 0.5 ]

layout = chemical.supercell(q=hkl, full_output=True)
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
weight = ir.static_structure_factor([0, 0, 1], include_bragg=False).intensity()
print(f"{weight:.6f}")  # 5.536431 μB² per magnetic cell
```

The [website preset](solver.md#compare-notebook-07) uses the same
Anderson iteration, 0.1 meV initial shift and zero pinning. It also
applies the [Ir⁴⁺ form factor](#iridium-form-factor), giving
**5.019189 $\mu_{\mathrm B}^2$** at (001). Clear **Magnetic form factor** on the
website to compare the unweighted intensities here and in the plane below.
**Use linear settings** on the website switches to a
separate harmonic reference with $10^{-9}$ meV pinning.

The enlarged model keeps the cubic `hkl_basis`, so (0, 0, 1) still
labels the same physical momentum. The three spatial domains come
from the prepared order. They are distinct from the four translations
of its magnetic cell. See [magnetic supercells](python.md#magnetic-supercells)
for explicit transforms and multiple wavevectors.

To reproduce the [website's (H, K, 1) plane](solver.md#momentum-planes-on-the-website),
use `"hk0"` for the two cubic directions and set the origin at (001).
The 13 × 13 samples fall on the 12³ magnetic grid.

```python
hk = sw.plane("hk0", origin=(0, 0, 1), u_range=(-1, 1, 13), v_range=(-1, 1, 13))
plane = ir.static_structure_factor(hk, include_bragg=False).intensity()
print(f"{plane[6, 6]:.6f}")  # 5.536431 μB² per magnetic cell
```

Here `plane[i, j]` runs over H first and K second. The website's
[exported script](python.md#python-scripts-from-the-website) uses
`intensity[j, i]` for the same point.

To compare [quartic solvers](python.md#quartic-self-consistency), keep
the model, grid, initial shift and tolerance fixed. Check the gap along
with the number of grid solves.

```python
for method in ("anderson", "broyden", "mixing"):
    trial = sw.calculation(
        type_iii, grid=12, spin=.5, self_consistent="quartic",
        solver=dict(quartic_solver=method, initial_shift=.1, mixing=.5, quartic_tol=1e-8),
    )
    history = trial.convergence()
    gap = trial.quasiparticles([0, 0, 1]).energies.min()
    print(method, history.iterations, f"{gap:.6f}")
```

On the CPU this example took 14 solves with Anderson, 15 with Broyden
and 50 with linear mixing. All three gave **0.655303 meV** at (001).
The solve counts depend on the model and numerical settings.

### Iridium form factor

The Z domain gives the same connected equal-time intensity at (001)
and (003). The two momenta have different lengths, so the
[magnetic form factor](solver.md#magnetic-form-factor) gives them
different weights. Use the Ir⁴⁺ amplitude from
[notebook 07](../notebooks/07_k2ircl6.ipynb) and keep the preset $g=1.79$.

```python
iridium = sw.form_factor(
    (.3969, 22.050, .9310, 11.768, -.7090, 3.017, .3857, 1.778, -.0047),
    source="Kobayashi, Nagao and Ito, Ir4+ (Wang et al., Fig. S15)",
)
corr = ir.static_structure_factor([[0, 0, 1], [0, 0, 3]], include_bragg=False)
radius = np.linalg.norm(corr.q, axis=-1) / type_iii.cell.angstrom_per_unit
print(corr.intensity().round(6))                         # [5.536431 5.536431]
print((corr.intensity() * iridium(radius)**2).round(6))  # [5.019189 2.267524]
```

Both lines give $\mu_{\mathrm B}^2$ per magnetic cell. For an inelastic scan, pass
`form_factor=iridium` to `ir.run`. The returned intensities already
include the factor.

### Recover the cubic parent

Suppose you have only the four-site magnetic model. Use `recover`
to find the smallest repeating chemical cell and inspect its bonds.

```python
parent = sw.symmetry.recover(type_iii)
primitive = parent.model(primitive=True)
print(parent.info.number, len(parent.sites), len(primitive.exchanges))  # 225 1 12
print(parent.input_sites)  # [0 0 0 0]
np.testing.assert_allclose(parent.input_transform @ parent.vectors,
                           type_iii.cell.vectors, atol=1.e-12)
```

The four Ir sites are translates of site 0. Each row of
`parent.input_transform` gives one magnetic lattice vector in parent
translations. `parent.input_sites[i]` gives the parent site for magnetic
site `i`. The parent basis can differ from the one we started with.

Use **parent indices** for `parent.frames`, `parent.bond` and
`parent.add_exchange`. Pick a bond from
`parent.unit_cell(primitive=True).neighbours(1)`. An edit to that
bond applies to all its symmetry images and all translated copies.

```python
restored_ir = parent.model(fields=type_iii.fields, order=type_iii.order)
print(len(restored_ir.order), len(restored_ir.exchanges))  # 4 48
np.testing.assert_allclose(restored_ir.cell.cartesian_positions,
                           type_iii.cell.cartesian_positions, atol=1.e-12)
np.testing.assert_allclose(restored_ir.hkl_basis, type_iii.hkl_basis)
```

By default `parent.unit_cell()` and `parent.model()` return to the
input lattice, including site numbering, positions and reciprocal
labels. Swim restores the directed cell shifts on export. Supply
fields and order in that original site order. An explicit tetragonal
model with the same interactions gives the same cubic parent and
retains its own site order on export.

### Two translations for one rotation

The identity rotation makes the distinction clear in K₂IrCl₆. Leaving
the spins in place preserves the order. A translation by half a cycle
of the type-III pattern exchanges up and down spins.

```python
ir_orbit = sw.symmetry.detect(type_iii)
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

The C++ target, Python extension and browser module share the offline
snapshot in `vendor/crystal-symmetry`. Keep `#include <swim/symmetry.hpp>`
and `swim::symmetry` in your C++ code. Recompile and relink existing
clients when updating the library.

To try an upstream checkout locally, pass
`-DCRYSTAL_SYMMETRY_SOURCE_DIR=/absolute/path/to/crystal-symmetry`
to CMake. Linking `swim::symmetry` supplies the matching headers.
For a manual compile, put that checkout's `include` directory first
on the compiler's include path. For the browser build, pass
`CRYSTAL_SYMMETRY_SOURCE_DIR=/absolute/path/to/crystal-symmetry` to Make.
To return to the bundled version, omit the override and configure
in a fresh CMake build directory.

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
| Find Hamiltonian operations | `detect(h)` |
| Find the [unitary little group](#little-groups-and-spin-patterns) | `little_group(h, q)` with q in primitive reciprocal coordinates |
| [Share solves on a finite grid](#plan-equivalent-momenta) | `reuse_operations(h, grid)` and `map_reuse(grid, keys, operations)` |
| Recover the parent crystal | `recover(h)` |
| Keep the parent Hamiltonian and the map to the input cell | `recover_parent(h)` |
| Use the parent's spin actions in the input cell | `fit.detect(h)` with `fit = recover_parent(h)` |
| Search site doublets and keep the input map | `recover_doublets(h, options)` |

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

For single-ion anisotropy use `c.exchange({i, i, {0, 0, 0}})` to get
the symmetric tensor basis and its images. When assembling the symmetry
library's `hamiltonian`, use `h.add_exchange(link, 2*k)` once for each
site with tensor `k`. For a solver `heisenberg_model` the
[`swim::add_single_ion` helper](solver.md#single-ion-anisotropy) takes
`k` directly.

Each `detect(h).operations` entry is a `swim::symmetry::mapping`.
With `h.order` supplied, `fixed` and `opposite` describe that mapping.
Its `opposite_mapping` member has type `std::optional<site_mapping>`.
Use `if (op.opposite_mapping)` to check for a
[reversing operation](#two-translations-for-one-rotation), then read
`translation`, `sites` and `spin` from `*op.opposite_mapping`.

`detect`, `little_group` and `preserves` use tolerance `1.e-7` by default.
`domain_orbit(h)` remains available. Recovery calls default to
identity spin axes and tolerance `1.e-8`.

For an explicit model with ordinary spins, `auto fit = recover_parent(h);`
gives the crystal in `fit.parent` and its primitive Hamiltonian in
`fit.primitive`. `fit.transform.cast<double>() * fit.parent.vectors` gives the input
lattice rows. Input site `i` is the parent site `fit.sites[i].site`
translated by `fit.sites[i].shift` in primitive units. Use
`fit.expand(links)` to lift a `std::vector<bond>` of directed parent
bonds back to input indices and cell shifts.
`fit.detect(h)` uses the parent's spin and time-reversal actions in
the input cell. This also works for ordinary spins with
[singular moment frames](#singular-moment-frames).

For the [Ising example](../examples/symmetry.cpp), a single site
choice fixes all four members of 16d.

```cpp
sy::doublet_search options;
options.sites[0] = "Eg";
auto fit = sy::recover_doublets(h, options);
auto domains = fit.detect(h);
std::cout << domains.representatives.size() << '\n';  // 2
```

The keys of `options.sites` are original input indices. Use an empty
string for an axial spin. `options.kramers` defaults to no restriction.
The last three arguments of `recover_doublets(h, options, spin_axes,
tolerance, geometry)` default to the identity, `1.e-8` and `nullptr`.
Pass a pointer to a crystal to fix its setting and site axes. With a
geometry, `options.use_declared` defaults to true and fills unspecified
sites from its declarations. Set it to false to search those orbits.
An ambiguous assignment raises `swim::symmetry::error` with
`field == "doublets"`.

A `swim::symmetry::error` carries the offending `field` and `item`
when available. See the [C++ example with ordinary spins](solver.md#standalone-crystal-symmetry)
for an alternative starting point.

### Plan equivalent momenta

Use `swim::symmetry` to decide which momenta need separate solves.
The input is the magnetic cell with the **prepared** unit spin
directions, including any changes from minimization. Supply the fields,
moment frames and all interactions. This planner covers periodic,
finite-range models. Keep Ewald calculations direct.

For example, a square ferromagnet in a z field has a fourfold axis.
On an 8 × 8 grid the first two keys below share a solve. On an 8 × 12
grid a quarter turn fails the full-grid check.

```cpp
#include <swim/symmetry.hpp>
#include <iostream>

namespace sy = swim::symmetry;

int main() {
    sy::hamiltonian square{2, sy::matrix::Identity()};
    square.positions = {{0, 0, 0}};
    square.frames = {sy::matrix::Identity()};
    square.fields = {{0, 0, .5}};
    square.order = {{0, 0, 1}};
    square.add_exchange({0, 0, {1, 0, 0}}, -sy::matrix::Identity());
    square.add_exchange({0, 0, {0, 1, 0}}, -sy::matrix::Identity());

    const sy::index grid{8, 8, 1};
    const std::vector<sy::index> keys{{1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
    const auto ops = sy::reuse_operations(square, grid);
    const auto rows = sy::map_reuse(grid, keys, ops);
    for (int source : rows.source) std::cout << source << ' ';  // 0 0 2
}
```

Supply one row per distinct periodic solver key, in the order you
want to visit them. Each index starts at zero and must be below its
grid length. Inactive lengths are one. Keep the original physical
momenta separately for basis phases and neutron projections.

`reuse_operations` checks the Hamiltonian, order and entire grid at
`sy::reuse_tolerance` ($2\times10^{-12}$). Only unitary operations with a
nontrivial grid action qualify. Opposite momenta can share a solve
only when such an operation relates them.

Different site translations can give the same grid action. For
quartic iteration, check each candidate separately. Keep the indices
passing the [converged symmetry check](solver.md#checking-a-quartic-symmetry).
Pass that `std::vector<int>` as the fourth argument to `map_reuse`.
Omit it to allow all operations. An empty vector forces direct solves.

For request i, `rows.transform[i] == -1` means solve it directly.
Otherwise take the direct response at `keys[rows.source[i]]` and apply
`ops[rows.transform[i]]` once. Both arrays use zero-based indices.
The planner returns the mapping. The caller evaluates the responses.

| Operation field | Convention |
| --- | --- |
| `action` | Multiply the source grid row on the right and reduce each component modulo the target grid length. |
| `sites[j]`, `offsets[j]` | Target site and integer cell shift of **source** site j. |
| `spin[j]` | Rotation on spin components at source site j in solver axes. |
| `rotation` | Axial rotation $\det(R)R$ for laboratory moments under the spatial operation R. |

For a site tensor before basis phases, send block (i, j) to
(`sites[i]`, `sites[j]`). Rotate its two indices and multiply by
$\exp[-2\pi i\mathbf k'\cdot(\mathbf t_i-\mathbf t_j)]$.
Here $\mathbf t_i$ and $\mathbf t_j$ are `offsets[i]` and `offsets[j]`.
Divide the **target** grid row by the grid lengths componentwise to get
$\mathbf k'$. Use `rotation` on
both indices for moments, or `spin[i]` and `spin[j]` for bare spins.
For an exact point, apply the basis phases and projection at the
full requested Q. When [interpolating in Studio](solver.md#sampling-between-grid-points),
apply each corner's basis phases and project at the detector Q.
The [browser request](#plan-solver-points-in-the-browser) uses the
same convention.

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
[K₂IrCl₆ cell](#type-iii-order-on-the-fcc-lattice), the website converts
**Conventional** (1, 0, ½) to **Primitive** (¼, ¾, ½) before calling
`supercell`. Pass the primitive values directly in a version 1 request.
The equivalent Python call is `chemical.supercell(q=[1, 0, .5])`.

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
`detect` returns one primary mapping per Hamiltonian rotation.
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
tensor $J$ as $L J R^{\mathsf T}$, where $L$ is `left` and $R$ is `right`. Use it to inspect a single bond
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

const detected = request("detect", h);
const parent = request("recover_parent", h);
console.log(detected.operations.length, parent.group_number);  // 48 227
console.log(parent.frames.length, parent.directed_bonds.length);  // 4 24
```

Supply one copy of each physical bond. Each site carries a primitive
fractional `position` and a moment `frame`. Optional `field` and `order`
are three-component vectors. Keep the site `time` matrices and declared
`operations` for doublets.

- `fit_metric` checks the lattice against one `group_number` and
  returns the fitted `params`, `orientation` and `acute` setting.
  It does not test the sites or interactions.
- `recover_parent` finds the primitive parent, allowing changes of
  basis and origin as in Python's `sw.symmetry.recover`. The result
  includes the parent `vectors`, `frames` and `directed_bonds` with
  their tensors. Multiply `input_transform` by `vectors` to get the
  input lattice. Each `input_sites` entry gives the parent index `i`
  and a primitive `shift` for one input site.
- `recover` fits the expanded model in its supplied basis.
  `skip` defaults to zero and counts
  compatible candidates to pass over. Different origins can give the
  same group number. The search reports an error when none remain.
- `declared_operations` returns indices into the supplied `operations`
  that preserve the periodic cell and Hamiltonian. To check a single
  Cartesian `rotation` use `preserves`.
- `detect` searches for the Hamiltonian operations and groups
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
The earlier `domain_orbit` request gives the same result as `detect`.
Only the browser's fixed-basis `recover` accepts `skip`.

### Plan solver points in the browser

Use the version 1 `reuse_plan` request with the [explicit model](#fit-a-cell-and-check-operations)
and the unit spin directions actually used in the solve. List each bond
once. Put the periodic axes first and set unused grid lengths to one.
The keys are distinct integer rows with `0 <= keys[i][j] < grid[j]`.
Use the same [grid and operation conventions](#plan-equivalent-momenta)
as in C++, including the restriction to finite-range interactions.

On this square ferromagnet a quarter turn relates the first two
momenta. The diagonal point needs a separate solve.

```javascript
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const exchange = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
const square = {
  dimension: 2, vectors: identity,
  sites: [{position: [0, 0, 0], frame: identity,
           field: [0, 0, 0.5], order: [0, 0, 1]}],
  bonds: [{a: 0, b: 0, shift: [1, 0, 0], tensor: exchange},
          {a: 0, b: 0, shift: [0, 1, 0], tensor: exchange}],
  grid: [8, 8, 1],
  keys: [[1, 0, 0], [0, 1, 0], [1, 1, 0]]
};
const plan = request("reuse_plan", square);
console.log(plan.source);  // [0, 0, 2]
```

`source[i]` indexes a directly solved row of `keys`. A `transform[i]`
of −1 means solve row i directly. Otherwise use
`operations[transform[i]]` to map the source response to row i.
The indices are zero-based. No row depends on another transformed row.

For quartic iteration, check the operations against the
[converged correction](solver.md#checking-a-quartic-symmetry). Repeat
the request with `allowed` set to the indices that passed. This keeps
the original operation numbers. For example, `allowed: []` gives
`source` equal to `[0, 1, 2]` here. The planner does not run the solver.

### Restore the input site order

Use `recover_parent` with `layout: true` when you want to expand the
parent and recover the original site numbers and periodic images.
For example, take the [four fcc copies](#parent-operations-in-a-magnetic-cell)
above, reverse their order and translate one site by a magnetic cell.
Only the lattice and sites are needed for this example.

```javascript
const sites = magnetic.positions.map(p => ({
  position: [...p], frame: ir.sites[0].frame
})).reverse();
sites[1].position[0] += 1;
const recovered = request("recover_parent", {
  dimension: 3, vectors: magnetic.vectors, sites, bonds: [], layout: true
});
console.log(recovered.group_number, recovered.layout.length);  // 225 4
const copies = request("supercell", {
  dimension: 3, vectors: recovered.vectors, positions: [[0, 0, 0]],
  transform: recovered.input_transform, max_cells: 4
});
const restored = [];
recovered.layout.forEach(({index, shift}, i) => {
  restored[index] = copies.positions[i].map((x, k) => x - shift[k]);
});
console.log(restored[1], sites[1].position);  // both [1.5, 0.5, 0]
```

The two maps use different units for `shift`.

| Starting site | Destination site | Units of `shift` |
| --- | --- | --- |
| Input site `j` | Parent site `input_sites[j].i` | Primitive parent translations |
| Generated site `j` | Input site `layout[j].index` | Magnetic cell translations |

`layout` lists all parent sites in each copy before moving to the next
copy. For a generated bond from `a` to `b`, replace the endpoints with
`layout[a].index` and `layout[b].index`. Add `layout[b].shift` and
subtract `layout[a].shift` from the bond shift. Omitting `layout: true`
leaves the array out of the reply.

### Search for doublets in the browser

In the editor use [**Find doublets**](solver.md#find-doublets-on-the-website).
The v1 `recover_parent` and `detect` requests also accept
`doublets: "auto"` or a map from original site indices to keys.
Use `null` for an axial spin and an optional boolean `kramers` to
filter the doublets. The same options work with `domain_orbit`.

```javascript
const ising = request("expand_orbits", {
  ...group, orbits: [{letter: "d", doublet: "Eg"}]
});
const input = {dimension: 3, vectors: ising.vectors, sites: ising.sites, bonds: []};
const reply = swim_symmetry.request({
  version: 1, op: "recover_parent", ...input, doublets: "auto"
});
if (!reply.ok && reply.error.choices) {
  for (const {site, keys} of reply.error.choices)
    console.log(site, keys);  // 0 ["G4g", "G5g+G6g", "Eg"]
}
```

Here all three doublets fit. The raw reply has `ok: false` and
`error.field` equal to `"doublets"`. Use `error.choices` to present
one list per ambiguous orbit. Each `site` is a zero-based input index.
The helper above throws only the message, so use `swim_symmetry.request`
directly to read these lists. A choice in one orbit can restrict
another. Retry with the selected keys together.

For this example, knowing that the ion has a non-Kramers doublet
selects `Eg`. You can supply the key or restrict the search.

```javascript
const fitIsing = request("recover_parent", {...input, doublets: {0: "Eg"}});
console.log(fitIsing.orbits[0].doublet);  // Eg
console.log(request("detect", {...input, kramers: false}).operations.length);  // 48
```
