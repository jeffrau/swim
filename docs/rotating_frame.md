# Single-q rotating frames

[Python guide](python.md) · [Normalization](normalization.md) · [Dynamical susceptibility](dynamic_susceptibility.md)

A spiral is specified by one reference cell, a pitch and a common axis
in spin coordinates. To represent a quarter turn per cell on a chain,

```python
import numpy as np
import swim as sw

m = sw.spin_model([[1., 0., 0.]])
m.add_site([0., 0., 0.], order=[1., 0., 0.])
m.add_exchange(0, 0, [1, 0, 0], [[0., -1., 0.], [1., 0., 0.], [0., 0., -.8]])
s = m.rotating_frame(q=[.25], axis=[0, 0, 1])
c = sw.calculation(s, grid=12, pinning=.2, bins=40, delta=.05)
np.testing.assert_allclose(c.order_at([1]), [[0., 1., 0.]])
```

Here the spin-space rotation is active and right-handed. The pinning is
a numerical choice to gap the example's soft mode.

## Reference order

Use $a$ for a site in the input cell, $r_a$ for its Cartesian position
and $R$ for a lattice translation. Let $k$ denote the angular wavevector
corresponding to the specified pitch, including $2\pi$ when converting
reciprocal coefficients. With unit axis $n$ and reference directions
$\hat s_a$ given by `model.order`,

$$
U_R=\operatorname{Rot}(n,k\cdot R),\qquad
\langle S_{Ra}\rangle_{\rm cl}=S U_R\hat s_a,\qquad
S_{Ra}=U_R s_{Ra}.
$$

The last equality defines the rotating spin **operators**. Their reference
directions are periodic, with arbitrarily canted sublattices, including
different longitudinal components. If the azimuth in a proposed structure
is $k\cdot(R+r_a)+\phi_a$, enter $k\cdot r_a+\phi_a$ as the azimuth at the
origin. A basis representative moved from $r_a$ to $r_a+d$ needs the new
reference direction $U_d\hat s_a$. These rules also apply when seeds are
generated from a crystal.

## Which Hamiltonians work?

Write $J_{ab}(d)$ for the exchange from $(R,a)$ to $(R+d,b)$ and set
$h_a=g_a^T B_a$ for the effective field in spin coordinates. The directed
bond contributes

$$
s_{Ra}^T U_R^T J_{ab}(d) U_R U_d s_{R+d,b}.
$$

For each primitive translation $A_i$ check
$U_{A_i}^T J_{ab}(d)U_{A_i}=J_{ab}(d)$ and $U_{A_i}^T h_a=h_a$.
This suffices for every lattice translation by composition. The Hamiltonian
in the periodic variables therefore has

$$
J'_{ab}(d)=J_{ab}(d)U_d,\qquad h'_a=h_a.
$$

Opposite bonds remain transposes because $U_{-d}=U_d^T$ and $J$ commutes
with $U_d$. This fixes the sign of the induced antisymmetric coupling.
For example, a positive quarter turn about $z$ maps the example's forward
exchange to $\operatorname{diag}(-1,-1,-0.8)$. The bond energy for
parallel reference spins along $x$ is $-S^2$.

The checks sum contributions sharing a directed bond. They include
single-ion terms at $d=0$. A nonzero rotation other than a half turn
has three distinct complex eigenvalues. Its commuting matrices are exactly
those commuting with the generator $v\mapsto n\times v$. Testing the
generator also works for tiny turns. A half turn instead allows the full
transverse block. One can have a nonaxial or singular $g_a$ if the
**effective field** passes. The moment map is never inverted.

The transformation precedes the spin expansion. All vertices, including
cubic interactions, single-ion contractions and the quartic iteration,
use the same transformed bonds. A Loudon–Fleury insertion multiplies each
exchange by a scalar depending on the physical bond vector. It therefore
undergoes exactly the same transformation as that bond. Its momentum
transfer is zero in the rotating frame.

One spin-space action must apply at all sites in the supplied axes.
For a physical spiral in inequivalent local coordinates, first check
that the intended rotation actually has this representation. Swim does
not infer site-dependent actions from moment tensors. Ewald interactions,
nested frames, automatic domains and symmetry reuse are unsupported.
Use `s.parent` for an independent copy of the original Hamiltonian.
A bare exchange export, including direct conversion to GLC, would lose
the boundary and observable convention and is rejected.

For a joint classical search use `s.minimize_pitch()`. The
[quantum pitch expansion](quantum_pitch.md) adds the first or first
two spin-wave corrections at that minimum. Both require continuous
rotational symmetry about the supplied axis.

## Size and boundary conditions

Define $u_i=k\cdot A_i/(2\pi)$ in turns per primitive translation.
Periodicity of $s$ on $L_i$ cells means

$$
S_{R+L_i A_i,a}=\operatorname{Rot}(n,2\pi L_i u_i)S_{Ra}.
$$

This is an exact twisted boundary condition. For example, a bond crossing
a boundary twice acquires twice its twist. Thermodynamic quantities and
translated local observables can use any pitch. Local spin averages are
rotated by $U_R$ before multiplying by $g_a$. Local boson data retain the
axes of the periodic calculation.

* `spiral_q="exact"` is the default. The specified spiral survives changes
  of grid size. Ordinary periodic laboratory spins are recovered whenever
  each $L_i u_i$ is integral.
* `spiral_q="nearest"` changes the pitch for the **entire calculation**.
  Split $u_i=j_i+v_i$ with $j_i$ integral and $-1/2<v_i\le 1/2$. Round
  $L_i v_i$ to its nearest integer $m_i$, ties to even, and use
  $u_i^{\rm eff}=j_i+m_i/L_i$. This is componentwise in the primitive
  reciprocal basis. On an oblique lattice it need not minimize Cartesian
  distance. The split ensures reciprocal equivalence on odd sizes.
  On three cells, $1/2$ and $3/2$ give $2/3$ and $5/3$ respectively.

The effective pitch is chosen once before the solver is constructed.
The reference directions stay fixed unless the caller requests
`order="minimize"`, which relaxes them at the effective pitch.
A change in pitch can produce a torque. Swim warns about nonstationary
reference directions at solver setup. Check stability independently.
Using the model's own energy, minimization or stability methods always
uses its requested pitch. Solver diagnostics such as stiffness, self-energy,
quasiparticles and transport refer to the periodic, rotating modes.

For size convergence at a fixed spiral, keep the pitch exact. To study
full finite-grid laboratory spectra, one can also hold an approximant
fixed and change the number of repeats. For example, use $19/60$ on
60, 120 and 180 cells. Compare other approximants separately. Rounding
$.317$ at each size changes the exchange used by the solver, potentially
introducing oscillations with size. Inspect `requested_q` and `effective_q`
in the original input coordinates. The measurement recipe records both,
the axis, the reciprocal frame and the selection policy.

## Reconstructing the laboratory tensor

Take the first member of the correlator with phase
$\exp[-iQ\cdot(R+r_a)]$. Let $C v=n\times v$ and define

$$
P_0=nn^T,\qquad
P_{\pm1}=\tfrac12(I-P_0\mp iC),\qquad
U_R=\sum_{m=0,\pm1}e^{im k\cdot R}P_m .
$$

Substitution into the Fourier sum for the physical moment gives

$$
M_{-Q}=\sum_{a,m}e^{-iQ\cdot r_a}g_a P_m\,s_{-(Q-mk),a}.
$$

The spin Fourier amplitudes on the right use cell translations alone.
Both sides have the same normalization by the square root of the number
of cells. This is why a transverse circular component can use one
shifted grid, while a general laboratory tensor needs several.

Group all $m$ yielding the same rotating momentum $p=Q-mk$ modulo a
primitive reciprocal vector. Denote this set by $G_p$. Form the three
by three site blocks

$$
V_{pa}(Q)= e^{-iQ\cdot r_a}g_a\sum_{m\in G_p}P_m .
$$

With $V_p$ the row of blocks, the response is

$$
I(Q)=\sum_p V_p(Q)\, I_{\rm rot}^{\rm sites}(p)\,V_p(Q)^\dagger.
$$

Translation invariance eliminates cross terms between distinct $p$.
Coincident harmonics add as amplitudes **before** the contraction. For zero
pitch their sum is the identity. For a half turn the two circular projectors
sum to $I-P_0$. Treating them as independent intensities would discard the
interference of the two transverse directions. This applies to complex
off-diagonal elements, including the handedness of an ESR drive.

For site data use a block-diagonal vertex and omit the basis phases.
For spin data replace each $g_a$ by the identity. Apply the same
transformation separately to TT, LL, TL and the equal-time Bragg dyad.
A peak at rotating momentum zero can appear at a finite laboratory
wavevector. The neutron projector, form factors and basis phases always
use the full physical $Q$. The spiral policy never moves that $Q$.

### One-dimensional example

At pitch $1/4$ the reference calculation for $Q=0$ needs the modes at
$0,-1/4,+1/4$ in cycles per cell. At $L=12$ these are integer grid
indices $0,-3,+3$. At $L=10$ the transverse terms would require
half-integer indices. A transverse ESR request therefore fails in exact
mode, even though the free energy is well defined. With identity moment
maps the axial ESR drive still works. In nearest mode the ten-cell pitch
becomes $1/5$, giving shifts of two steps. Resizing to twelve cells starts
again from $1/4$.

This rule applies to the discrete response of the interacting solver
and to its linear setting. An off-grid plane wave on a finite twisted box
would have overlaps with many allowed momenta. Swim does not approximate
that finite-box measurement by dropping components or snapping them
separately. The existing continuous bare `harmonic_modes` and `harmonic_structure_factor`
routines instead evaluate the periodic dispersion at each continuous
$Q-mk$. They require no grid lookup.

### Output and checks

Each connected response is normalized per input cell. To compare with an
explicit periodic cell containing $p$ copies, use the same physical box
and divide the summed supercell response by $p$. Compare the sum of pole
weights at a degeneracy, since the individual eigenvectors can differ.

A full calculation can take up to three periodic solves per physical grid
point. The bare mode arrays and saved band diagnostics concatenate the
rotating momenta in the order $Q,Q-k,Q+k$, merging coincident momenta.
Eigenvector columns still refer to the sites of the reference cell.
In a full path or point result, `rotation_shifts` lists the integer
shifts to **subtract** from each physical grid index. `sector_dos`
retains a separate two-magnon density for each shift since these densities
have no laboratory spin vertex. The two-magnon bounds are the envelope
over the contributing momenta.

The following check compares a one-site calculation with a four-site
calculation on the same twelve-site ring. Both use the reference cell
and pinning defined above.

```python
expanded = m.supercell(q=[.25], axis=[0, 0, 1])
other = sw.calculation(expanded, grid=3, pinning=.2, bins=40, delta=.05)
path = sw.path([[0., 0., 0.], [.5, 0., 0.]])
small = c.run(path)
large = other.run(path)
for part in ("tt", "ll", "tl"):
    np.testing.assert_allclose(small.tensor(part), large.tensor(part)/4,
                               atol=2e-11, rtol=2e-10)
```
