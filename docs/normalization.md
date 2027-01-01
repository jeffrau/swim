# Structure factor normalization

**Swim reports scattering per magnetic unit cell.** Use the cell passed
to the calculation, including any supercell expansion. Divide the
assembled intensity by the number of spins in that cell for a per-spin
result, or by its number of chemical formula units for a per-formula-unit
result. There is no volume factor.

## Units and energy bins

The table assumes energies in meV and site frames that map spins to
moments in units of $\mu_B$. Identity frames give spin correlations.
The solver uses these frames directly, with no extra factor of $g=2$
or $S(S+1)$.

At fixed spin Hamiltonian, an isotropic moment frame multiplies
spin intensity by $g^2$. The [website presets](solver.md#set-a-magnetic-field)
give $1.79^2=3.2041$ for K₂IrCl₆ and $2^2=4$ for Lu₂V₂O₇ and the
spin-only examples. Older K₂IrCl₆ projects can retain $g=2$.
With dipoles enabled, changing g also changes the Hamiltonian.
The $g^2$ factor is
independent of the number of spins in the cell. For an applied field
compare at the same $h=g\mu_B B$, with $\mu_B=0.05788382$ meV/T.
Er₂Ti₂O₇ and Yb₂Ti₂O₇ have anisotropic moment tensors, so a single
scale factor does not describe their intensities.

| Output | Units per magnetic cell | How to use it |
| --- | --- | --- |
| Spectra from `cut.intensity().values`, `cut.tensor()` or `energy_bin_at` | μB²/meV | Multiply each density by its bin width to sum spectral weight. |
| `energy_window`, `energy_windows` or `cut.integrate` | μB² | Already integrated. Divide by the window width for the mean density. |
| Harmonic `weights` and `gain_weights` | μB² | Each tensor is the area of a pole. Sum over bands and both signs for the harmonic connected equal-time tensor. |
| `static_structure_factor(q).connected` | μB² | Equal-time fluctuations, including connected weight at zero energy transfer. |
| `static_structure_factor(q).bragg` | μB² | Disconnected product of the means at a magnetic reciprocal vector. |
| `static_structure_factor(q).total` | μB² | Connected plus Bragg. This is the default for equal-time `intensity()`. |
| `susceptibility(q).total` and `.loss` | μB²/meV | Complex retarded response and its dissipative tensor at each requested energy. |
| `esr(polarization=b).absorption` | μB² | Energy times the projected loss for a unit drive. Field amplitude and power factors are omitted. |
| `static_susceptibility(q).total` | μB²/meV | Isothermal response to the conjugate field, with no Bragg term. |
| `first_moment(q).total` | meV μB² | Full signed energy integral before broadening. Zero transfer has zero weight. |

For an unmasked Python spectrum, `cut.intensity().values @ np.diff(cut.edges)`
integrates the last axis over the saved energy range. `cut.integrate(lo, hi)`
uses each bin's overlap with the requested interval. It skips masked bins
and leaves a row NaN when no bins contribute. A powder shell or momentum window
averages accepted momenta at each energy. Domain populations are
normalized to sum to one. Neither average introduces a factor of the
number of samples.

## Harmonic Raman scattering

The [exchange Raman operator](raman.md) has units of energy. The
connected response is per magnetic cell. With exchanges in meV,
`signal.total` is a density in meV and
`signal.total @ np.diff(signal.edges)` gives the area in the displayed
window in $\mathrm{meV}^2$ for one polarization. It excludes the exact
zero-transfer area `signal.zero_energy_weight`. The full unbroadened
`signal.zeroth_moment` includes that area and both signs of energy.
`signal.first_moment` weights each line by its signed energy and has
units of $\mathrm{meV}^3$ per cell.

The mean is the operator expectation in meV per cell. Its disconnected
weight is excluded. No neutron projector, magnetic form factor or
additional moment tensor enters. The [crossed-polarization example](../spinwaves/README.md#harmonic-raman-scattering)
shows how normalizing the light polarizations changes the area.

## Perturbative Raman scattering

The [perturbative spectrum](python.md#perturbative-raman-scattering)
has the same units, per-cell normalization and separate zero-transfer
area. `order_s3` and `order_s2` label the powers of $S$ in the
**areas** at fixed $h/S$ and $k_B T/S$. For example, double $S$, the
field energy, $k_B T$, the energy bounds and `delta` at fixed exchanges
and bin count. The bin widths double. The two areas grow by factors of
eight and four, so the corresponding densities grow by four and two.

The powers of $S$ are already included. Integrate the signed `total`
over the chosen bins as above. Keep negative contributions from
interference and line shifts. Read the full moments directly from the
result, including for a narrow plot window. See the
[expansion](raman.md#strict-expansion-through-order-s-squared).

## Fourier convention

Let $N=L_1 L_2 L_3$ be the number of magnetic cells on the periodic grid
and $n$ the number of sites in each cell. Unused lengths are one.
Write $R$ for a cell translation, $r_a$ for a basis position and $g_a$
for the site's spin-to-moment map. Swim uses

$$
M_{-Q}=\frac{1}{\sqrt N}\sum_{R,a}
e^{-iQ\cdot(R+r_a)}g_a S_{Ra},\qquad M_{+Q}=M_{-Q}^\dagger .
$$

The two factors of $1/\sqrt N$ give $1/N$ in the correlation. All site
pairs contribute coherently with phase $e^{-iQ\cdot(r_a-r_b)}$ at the
full scattering vector $Q$. There is no additional $1/n$.

With $\hbar=1$, positive energy transfer for neutron energy loss,
and $\delta M=M-\langle M\rangle$, the connected spectral density is

$$
S_c^{\mu\nu}(Q,\omega)=\frac{1}{2\pi}
\int_{-\infty}^{\infty}dt\, e^{i\omega t}
\langle\delta M_{-Q}^{\mu}(t)\,\delta M_{+Q}^{\nu}(0)\rangle .
$$

Thus $\int_{-\infty}^{\infty}d\omega\,S_c(Q,\omega)=C_c(Q)$ with
**no extra factor of $2\pi$**. This identity uses the full spectrum,
including zero transfer. The [equal-time calculation](equal_time.md)
evaluates the correlation directly at fixed perturbative order.
The nonlinear `calc.run` spectrum resums the propagator and excludes
the ordered Bragg peak. A finite range, finite sampling and the
[broadening convention](observation_window.md) can also change the
numerical integral.

The [first moment](first_moment.md) uses the same Fourier convention
with one extra factor of energy,
$M_1(Q)=\int_{-\infty}^{\infty}d\omega\,\omega S_c(Q,\omega)$.
Gain poles enter with negative energy. Both the disconnected Bragg term
and any connected zero-transfer variance drop out. For the quantum
f-sum, `symmetrized=True` returns $[M_1(Q)+M_1(-Q)^T]/2$.

The Bragg condition is $e^{iG\cdot R}=1$ for every cell translation
$R$. For a layer this selects rods normal to the plane. For a chain
it selects planes perpendicular to the chain. The open components of
$G$ are continuous and still enter the basis phases. At such a
scattering vector the Bragg tensor has the normalization

$$
C_{\mathrm{Bragg}}^{\mu\nu}(G)=N\,m_G^\mu (m_G^\nu)^*,\qquad
m_G=\sum_a e^{-iG\cdot r_a}g_a\langle S_a\rangle ,
$$

with the product expanded to the retained order. Its value on the grid
grows with $N$. Its contribution to a grid **average** remains finite.
At other grid points it vanishes. Use `intensity("connected")` for the
diffuse equal-time map or set `include_bragg=False`.

The [static susceptibility](static_susceptibility.md) uses the same
spatial normalization. At positive temperature it integrates the connected
imaginary-time correlation from $0$ to $1/(k_BT)$. In the classical
calculation $k_BT\,\chi=C_c$. Quantum fluctuations generally give different
weights in the two observables. A spectral density at zero energy transfer
is a third quantity.

The [dynamic susceptibility](dynamic_susceptibility.md) uses the same
moment maps and cell sum. Its energy samples give the response to an
oscillating field. A zero-energy sample excludes the equilibrium variance
of a conserved component. For the [ESR projection](python.md#electron-spin-resonance)
the drive vector is normalized, so rescaling it leaves the result unchanged.

## Rotating frames

A [rotating frame](python.md#rotating-frames) reports **per reference
cell**. Write $S_{Ra}=U_R s_{Ra}$ and expand the rotation about the spin
axis as $U_R=\sum_{m=0,\pm1}e^{im k\cdot R}P_m$. Substitution in the
Fourier convention above gives

$$
M_{-Q}=\frac{1}{\sqrt N}\sum_{m,R,a}
 e^{-i(Q-mk)\cdot R} e^{-iQ\cdot r_a} g_a P_m s_{Ra}.
$$

Only the translation phase changes momentum. The basis phase, magnetic
form factor and neutron projector still use the physical $Q$. The site
map acts **after** the spin rotation. For site-resolved tensors, omit the
basis phase and keep the rotation on both site indices.

When two shifts coincide modulo the reciprocal lattice, add their
operator amplitudes before forming the tensor. At a half turn the two
circular terms combine into the transverse projector. At zero pitch all
three give the identity. Sum distinct momentum contributions with no
division by their number. In the equal-time result, the ordered moment
produces separate Bragg weight where a shifted momentum is reciprocal.

For the [ZnCr₂Se₄ helix](solver.md#a-helix-on-the-pyrochlore-lattice),
the reference cell contains four Cr ions, or two formula units.
Divide the spectrum by four for intensity per Cr or by two per
formula unit. The three momentum contributions and the pitch
denominator 17 introduce no extra factors.

To compare with an explicit supercell, match the number of spins and
the physical $Q$. In the [quarter-turn chain](../spinwaves/README.md#calculate-a-spiral-in-one-cell),
twelve one-site cells and three four-site cells cover the same ring.
Divide the four-site tensor by four, including any Bragg weight, to
obtain the result per original cell. See the [derivation](rotating_frame.md).

## Neutron projection and channels

For the Cartesian moment tensor $A$, the unpolarized neutron projection is

$$
I_\perp=\operatorname{Tr}(P A P)
=\operatorname{Tr}(P A),\qquad P=1-\hat Q\hat Q^{\mathsf T}.
$$

This **sums** the two perpendicular polarizations. There is no factor of
½, ⅓ or ⅔. At $Q=0$ specify the direction of approach in Python.
`cut.tensor()` gives the full tensor and `cut.projected_tensor()` gives
the projected tensor for an individual momentum. Applying the same trace
to $\chi$ sums the responses to two transverse fields. A unit field along
$b$ instead measures $b^{\mathsf T}\chi b$.

The labels `tt`, `ll` and `tl` refer to the ordered spins. Add each once.
`tl` contains both mixed terms. These labels are independent of the
neutron projection. A requested magnetic form factor enters once as
$|F(Q)|^2$. Instrument acceptance and the optional $k_f/k_i$ factor act
at each physical momentum before averaging. Swim omits the absolute
neutron cross-section prefactor.

## Example with four Yb ions

The [Thompson model](../examples/yb_cut.py) of Yb₂Ti₂O₇ has four Yb
ions and two formula units in its primitive magnetic cell. At $(2,2,0)$
on the $(H,H,L)$ plane, take the transverse trace in each of the six
equally populated domains. These values use the nonlinear calculation
on a $24^3$ grid at zero field and temperature, with spin ½, the site
$g$ tensors, zero pinning and no form factor.

| Observable | Per magnetic cell | Per formula unit | Per Yb |
| --- | ---: | ---: | ---: |
| Connected equal-time intensity (μB²) | 48.83488 | 24.41744 | 12.20872 |
| Transverse susceptibility (μB²/meV) | 430.45540 | 215.22770 | 107.61385 |

## Check with a doubled cell

Keep the same eight independent, fully polarized spins and double the
unit cell. Halving the number of cells keeps the physical system fixed.
At Γ the transverse connected weight per spin is $S=1/2$. The longitudinal
Bragg weight per spin is $8S^2=2$.

```python
import numpy as np
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
model = sw.spin_model(cell, fields=[[0, 0, 1]], order=[[0, 0, 1]])
q = sw.point([0, 0, 0], approach=[0, 0, 1])
for m, length, n in [(model, 8, 1), (model.supercell([2]), 4, 2)]:
    calc = sw.calculation(m, grid=length, spin=.5)
    corr = calc.static_structure_factor(q)
    np.testing.assert_allclose(corr.intensity("connected") / n, .5)
    np.testing.assert_allclose(corr.bragg[2, 2].real / n, 2.)
```

More generally, divide by the number of parent cells in a supercell
to quote a result per parent cell. Compare at the same physical $Q$.
Changing the order or the finite system can also change the physics.

## Local sum rule

Use `calc.static_structure_factor(q, sites=True, moments=False)` on
the complete unshifted grid. For each diagonal site block of `total`,
including Bragg, the [spin sum rule](../spinwaves/README.md#equal-time-spin-sum-rule)
through the retained order is

$$
\frac{1}{N}\sum_k\operatorname{Tr} C_{aa}(k)=
\begin{cases}
S(S+1)&\text{quantum},\\
S^2&\text{classical}.
\end{cases}
$$

For the four Yb spins this gives 0.75 each and 3 summed over the four
diagonal blocks. The coherently summed neutron intensity also contains
interference, moment maps and polarization factors, so this single-zone
trace check applies only to the local spin blocks.

The [vertex product](python.md#product-of-corrected-spin-vertices)
changes the nonlinear spectrum but leaves this equal-time check
unchanged. Integrating the extra dynamical terms need not reproduce
the fixed-order sum.

## Low-level conventions

- For a spectrum, Python converts each raw bin sum to a density by
  multiplying by the raw energy spacing divided by the bin width.
  `scale="native"` retrieves the bin sums. This option applies only
  to spectra. The [C++ `point` and `sample` methods](solver.md#frequency-samples-and-energy-bands)
  give individual frequency samples. `bands` includes the raw energy
  spacing in its integrals.
- The raw **scattering** site matrices use the solver convention $iS$
  before basis phases. Multiply by $-i$ to obtain the physical site
  tensor. Python `tensor()` and `intensity()` already perform this
  conversion. Equal-time and first-moment matrices and both static and
  dynamic susceptibilities are physical tensors from the outset. For
  all four, `sites=True` keeps site blocks without basis phases and
  `moments=False` omits the site moment maps.
