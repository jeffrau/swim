# Classical spin waves at finite temperature

Set `statistics="classical"` and pass a positive `kbt` in exchange energy units.
The temperature is $\tau=k_B T$. Set `spin` to the length of the classical spin.
The default remains `statistics="quantum"`. Statistics and the choice of approximation
are independent on both CPU and CUDA.

Increasing `kbt` alone keeps the quantum terms in a quantum
calculation. Classical statistics evaluate the limiting expressions
directly, even at small k_B T. The ordered-state expansion requires a
spin reduction small compared with the spin length.

- Use `linear=True` for the bare harmonic response.
- The default nonlinear calculation includes the quartic correction and cubic
  bubbles, with the same diagram selection as the quantum calculation.
- Use `self_consistent="quartic"` alone for a centred Gaussian
  calculation. Add [`corrections="one_loop"`](python.md#one-loop-response-on-a-quartic-reference)
  to include the cubic interaction in the response. The tadpole can
  enter after convergence or during the static iteration.

In C++, set `swim::settings` fields `statistics` and `temperature` to
`"classical"` and the desired energy. The standard linear and nonlinear
command-line runs accept `-statistics classical -temperature 0.016`.
Use Python or C++ for the finite-temperature quartic iteration.

## Rotating frames

A [rotating frame](python.md#rotating-frames) works with classical
statistics. The spins at the origin set the reference order. The twist
rotates these directions between cells without changing their lengths.
The temperature and pinning use the same energy units as the exchange.

For the [quarter-turn chain](../spinwaves/README.md#calculate-a-spiral-in-one-cell),
check the classical relation between the connected equal-time tensor
and the isothermal susceptibility at an ordering wavevector. Exclude
the disconnected Bragg peak in this comparison.

```python
# Continue with spiral from the one-cell example.
hot = sw.calculation(spiral, statistics="classical", spin=.5, kbt=.02,
                     grid=12, pinning=.2, threads=1)
q = [.25, 0, 0]
chi = hot.static_susceptibility(q).total
corr = hot.static_structure_factor(q, include_bragg=False).connected
np.testing.assert_allclose(.02 * chi, corr, atol=1.e-12)
```

## Reading a spectrum

Choose a negative lower energy bound to see energy gain. The loss and
gain poles each carry k_B T divided by the corresponding positive
excitation energy. For nonreciprocal bands these energies can differ at
the same Q. The returned intensity already includes this weight.

```python
import swim as sw

cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0]])
model = sw.spin_model(cell, fields=[[0, 0, .7]], order=[[0, 0, 1]])
calc = sw.calculation(
    model, spin=.5, grid=4, statistics="classical", kbt=.07,
    energy=(-1., 1.), bins=200, delta=.01,
)
cut = calc.run(sw.point([.25, 0, 0]))
print(calc.site_averages().density[0])       # 0.1
print(cut.source["settings"]["statistics"])  # classical
```

This single spin precesses at energy 0.7. Its transverse response has
peaks at ±0.7. In the nonlinear calculation fluctuations of the mode
occupation give a connected longitudinal peak at zero energy with
variance (0.07 / 0.7)². The spectrum excludes the disconnected Bragg
contribution. At Γ the [static structure factor](python.md#static-structure-factor)
separates the two even though both occur at zero energy.

```python
static = calc.static_structure_factor([0, 0, 0])
print(round(static.ll[2, 2].real, 2))     # 0.01
print(round(static.bragg[2, 2].real, 2))  # 0.64
```

The second value is 4 × (0.5 − 0.1)² for four cells. Setting
`include_bragg=False` retains the longitudinal variance.

Saved classical measurements record `statistics="classical"` in the
settings and model header. An absent statistics key means quantum.
`sw.average` requires matching statistics across results.

## Static susceptibility

For classical spins the connected equal-time tensor is $k_B T$ times
the isothermal susceptibility. Use the [single spin above](#reading-a-spectrum)
to check the full 3 × 3 matrix at Γ.

```python
import numpy as np

chi = calc.static_susceptibility([0, 0, 0])
np.testing.assert_allclose(calc.kbt * chi.total, static.connected, atol=1.e-14)
```

The longitudinal response is $0.01/0.07$ even though $S^z$ is conserved.
The Bragg weight of 0.64 does not enter. This example uses positive
bare modes. A quartic reference requires `corrections="one_loop"`
for static susceptibility. See the [Python API](python.md#static-susceptibility)
and the [derivation](static_susceptibility.md).

## Dynamic susceptibility and ESR

The [same classical spin](#reading-a-spectrum) precesses in a transverse
field. Its conserved longitudinal component has no retarded response,
even at zero frequency.

```python
ac = calc.susceptibility(frequencies=[0., .7])
print(abs(ac.total[:, 2, 2]))  # [0. 0.]
signal = calc.esr(polarization=[1, -1j, 0], frequencies=[.7])
print(signal.loss.round(6))  # [40.]
```

Here the transverse pole has weight $S-k_B T/h=0.4$, so its loss at
resonance is $0.4/0.01=40$. The equilibrium longitudinal susceptibility
above remains finite. Use [`susceptibility`](python.md#dynamic-susceptibility)
directly for the driven response. No external equipartition factor is needed.

With the experimental [`vertex_product=True`](python.md#product-of-corrected-spin-vertices)
on the same nonlinear calculation, the pole weight becomes
$S(1-n/(2S))^2=0.405$ for $n=k_B T/h=0.1$. The peak loss rises to
40.5. The equal-time tensor and static susceptibility above stay the same.

## First energy moment

For classical spins the symmetrized first moment is zero. The ordered
moment retains the spin Poisson bracket. In Cartesian spin coordinates
the on-site $xy$ component is $i k_B T\langle S^z\rangle$, with cyclic
permutations for $yz$ and $zx$. For the [single spin](#reading-a-spectrum)
above, $\langle S^z\rangle=0.5-0.1=0.4$.

```python
first = calc.first_moment([0, 0, 0], moments=False)
fsum = calc.first_moment([0, 0, 0], moments=False, symmetrized=True)
np.testing.assert_allclose(first.total[0, 1], .028j)
np.testing.assert_allclose(fsum.total, 0., atol=1e-14)
```

The ordered tensor is antisymmetric, so its unpolarized transverse
trace also vanishes. See the [Python API](python.md#first-energy-moment)
and [derivation](first_moment.md).

## Harmonic Raman scattering

Use `calc.harmonic_raman()` with `statistics="classical"`, positive
`kbt` and self-consistency off. Each oscillator contraction contributes
$k_B T/\varepsilon$ at either sign of the energy. For real polarizations
the loss and gain lines have equal weight. For complex polarizations
compare with the conjugate polarizations at the opposite energy.

Only exchange bonds with a nonzero displacement enter the optical
operator. The isolated spin above therefore gives no Raman signal.
To try a model with bonds, use the [square-lattice example](../spinwaves/README.md#harmonic-raman-scattering)
with `statistics="classical", kbt=.2`. The crossed signal has a
separate connected `zero_energy_weight` from thermal fluctuations.
See the [Raman API](python.md#harmonic-raman-scattering) and
[derivation](raman.md).

## Perturbative Raman scattering

With `statistics="classical"` and positive `kbt`, use
[`calc.perturbative_raman()`](python.md#perturbative-raman-scattering)
on a stable bare grid with `linear=False` and `self_consistent=None`.
Use the same `project` or `contract` call as for harmonic light scattering.
The expansion holds $k_B T/S$ and the field energy divided by $S$ fixed.
The signed `order_s2` term is the first correction when a one-magnon
signal is present. If the signal starts at $S^2$, only its leading
weight is included. See the [worked example](../spinwaves/README.md#perturbative-raman-scattering)
and [derivation](raman.md#strict-expansion-through-order-s-squared).

## Interacting free energy

Add an easy axis to the [single spin above](#reading-a-spectrum) and
use unit spin length. The field is 0.7 and the anisotropy is
$K(S^z)^2$ with $K=-0.1$. The bare mode has energy 0.9.

```python
import numpy as np

ion = model.copy()
ion.add_single_ion(0, np.diag([0, 0, -.1]))
easy = sw.calculation(ion, spin=1., grid=4, statistics="classical", kbt=.09)
f = easy.thermodynamics(interacting=True)
np.testing.assert_allclose(f.correction, -.002)
np.testing.assert_allclose(f.total, easy.free_energy() + f.correction)
```

The mean occupation is $\bar n=0.09/0.9=0.1$. The classical harmonic
average gives $\langle n^2\rangle=2\bar n^2$, so the quartic term
contributes $2K\bar n^2=-0.002$ per cell. There is no cubic interaction
in this example. See the [free-energy terms](python.md#free-energy)
and [derivation](free_energy.md).

## Entropy and heat capacity

At fixed fields and spin directions, each classical harmonic mode
contributes $\tau=k_{\mathrm B}T$ to the internal energy and $k_{\mathrm B}$
to the heat capacity. For the [easy-axis spin](#interacting-free-energy)
the quartic free-energy correction $2K(\tau/0.9)^2$ gives a heat-capacity
correction of $-4K\tau/0.9^2$ in units of $k_{\mathrm B}$.

```python
t = easy.thermodynamics(derivatives=True, interacting=True)
np.testing.assert_allclose(t.harmonic.heat_capacity, 1.)
np.testing.assert_allclose(t.correction.heat_capacity, 4 * .1 * .09 / .9**2)
np.testing.assert_allclose(t.internal_energy, t.free_energy + easy.kbt * t.entropy)
print(t.heat_capacity)  # about 1.044444 per cell in units of k_B
```

Swim's [phase-space normalization](#classical-contractions-and-spectra)
gives a harmonic entropy of $1+\log(\tau/\epsilon)$ in units of
$k_{\mathrm B}$ for one mode of energy $\epsilon$. This can be negative
at low temperature. Changing the normalization adds a constant to the
entropy and leaves the heat capacity unchanged.

These [perturbative derivatives](python.md#internal-energy-entropy-and-heat-capacity)
require positive `kbt` and positive bare modes. See the
[classical limit](free_energy.md#classical-limit) for the temperature
dependence of each correction. For an iterated quartic calculation use
the [self-consistent heat capacity](#self-consistent-heat-capacity).

### Two solutions for one spin

Reduce the field on the [easy-axis spin](#interacting-free-energy)
to $h=0.4$ and set $\tau=0.15$. The self-consistent equation
$\epsilon=0.6-0.06/\epsilon$ has two positive roots. The default
iteration reaches the higher root. To inspect the lower one, start
exactly there by shifting the bare energy of $0.6$.

```python
single = ion.copy()
single.fields = [[0, 0, .4]]
lower = .3 - np.sqrt(.03)
for shift in (0., lower - .6):
    branch = sw.calculation(
        single, grid=1, spin=1., kbt=.15,
        statistics="classical",
        self_consistent="quartic",
        solver=dict(initial_shift=shift, quartic_tol=1.e-13),
    )
    t = branch.quartic_thermodynamics(
        derivatives=True,
    )
    print(t.heat_capacity, t.response_gain)
```

The heat capacities are $1.366025$ and $-0.366025$ in units of
$k_{\mathrm B}$ per cell. The lower root is unstable to changes in
occupation. The negative value describes that branch. Both solves
have small residuals, and the unstable branch has the smaller gain.

The roots merge at $\tau=0.225$. With `initial_shift=-.3` at that
temperature the quartic iteration converges, but the temperature
response is singular. `quartic_heat_capacity()` raises an error.
See the [free-energy curvature](free_energy.md#limits-and-checks).

## Thermal gap of the square-lattice compass ferromagnet

Open [notebook 08](../notebooks/08_classical_compass.ipynb) for the
free-energy curvature, self-consistent spectra, finite-size gap and
magnetization derivative from the 2023 paper.

Run `PYTHONPATH=. python3 examples/classical_compass.py` from the source tree
with the CPU extension built. The [example](../examples/classical_compass.py)
uses unit spins ordered along $x$, $J=1$, and $K=5$ as in
[Phys. Rev. Lett. 130, 266702 (2023)](https://doi.org/10.1103/PhysRevLett.130.266702).
The two exchange tensors are $-J I - K \hat{x}\hat{x}^t$ and
$-J I - K \hat{y}\hat{y}^t$ on the positive $x$ and $y$ bonds.

```python
import swim as sw
from examples.classical_compass import compass_model

calc = sw.calculation(
    compass_model(), spin=1., grid=40, kbt=.016, statistics="classical",
    self_consistent="quartic", solver=dict(initial_shift=.1, quartic_tol=1.e-12),
)
gap = calc.quasiparticles([0, 0, 0]).energies[0]  # 0.30758332
moment = calc.site_averages().longitudinal[0]     # 0.99689920
```

The default [Anderson iteration](python.md#quartic-self-consistency)
takes 11 grid solves here. To reproduce the earlier 45 solves, add
`quartic_solver="mixing"` to the same `solver` dictionary. Both give the
gap and moment shown above.

The bare zone-center mode has zero energy. The initial diagonal shift `initial_shift`
makes the first covariance finite. The target self-energy contains no such
shift. The calculation keeps all $40^2$ periodic momenta, including the zone
center, with `pinning=0`. The gap comes from the thermal quartic terms.
The cubic vertex vanishes for this order.

You can [inspect the unpinned harmonic grid](python.md#zero-modes-and-pinning)
without changing the converged solution.

```python
report = calc.zero_modes()
print(report.points[0].index)       # (0, 0, 0)
print(f"{report.suggested:.8f}")    # 0.00123117
print(calc.pinning)                # 0.0
```

Every classical calculation has positive temperature, so a zero mode
in the spectrum used for the thermal population requires a gap.
Here the dressed spectrum already has one. Choosing `pinning="auto"`
would keep a field based on the **bare** zero throughout the iteration
and change the thermal gap being measured.

The thermal gap makes the [self-consistent free energy](python.md#self-consistent-quartic-free-energy)
finite. The converged modes contribute only the thermal term in the
classical calculation.

```python
fq = calc.quartic_thermodynamics()
print(fq.classical, fq.thermal, fq.counterterm)  # about -7, 0.105622, -0.00000731
print(f"{fq.total:.6f}")  # -6.894385 per cell
```

Use `calc.quartic_free_energy()` for the total alone and
`calc.quasiparticles()` for the converged energies. Both `harmonic_modes()` and
`thermodynamics()` use the bare harmonic Hamiltonian. An exact zero mode
makes the bare thermal covariance divergent. The strict expansion in
`thermodynamics(interacting=True)` uses positive bare modes with
`self_consistent=None`. On a centred [one-loop reference](python.md#free-energy),
that call instead uses the converged modes and the Gaussian counterterm.
Swim leaves the choice of physical pinning to the caller.

## Self-consistent heat capacity

Reuse `calc` from the [compass model](#thermal-gap-of-the-square-lattice-compass-ferromagnet).
The bare zero mode makes the harmonic calculation singular. The converged
spectrum has a gap, and the gap itself varies with temperature.

```python
tq = calc.quartic_thermodynamics(
    derivatives=True,
)
print(tq.fixed_heat_capacity)
print(tq.response_heat_capacity)
print(tq.heat_capacity)
```

At $k_{\mathrm B}T/J=0.016$ the one classical mode per cell gives
$1\,k_{\mathrm B}$ if its energy is held fixed. The response of the
converged spectrum subtracts about $0.000525\,k_{\mathrm B}$, giving
$0.999475\,k_{\mathrm B}$ per cell. The response can have either sign.
The spin directions stay fixed throughout.

Use `calc.quartic_heat_capacity()` for the total alone.
`calc.quartic_entropy()` and `calc.quartic_internal_energy()` need
only the converged state. See the [response diagnostics](python.md#self-consistent-heat-capacity)
and [derivation](free_energy.md#self-consistent-temperature-derivatives).

## Classical contractions and spectra

The classical limit takes $S\to\lambda S$, $h\to\lambda h$ for a Zeeman
energy coefficient, and $\tau\to\lambda^2\tau$, holding exchange fixed.
Harmonic energies grow as $\lambda$. Keeping the leading power in each
term gives expressions evaluated directly at the input spin and temperature.

Both orderings of a normal mode have weight $n_i=\tau/\epsilon_i$. This removes
the vacuum contractions. For one reciprocal band with real pairing, the
normal and anomalous covariances reduce to $\tau A/\Omega^2$ and
$-\tau B/\Omega^2$ with $\Omega^2=A^2-B^2$. The quartic iteration uses the
updated coefficients in both averages.

The pair-creation factor becomes $n_1+n_2$. For a scattering transition
$E=\epsilon_1-\epsilon_2$, use
$n_1-n_2=-E n_1 n_2/\tau$. At exact degeneracy the retarded residue vanishes.
The static bubble retains the limit $-n_1 n_2/\tau$ in the solver's
$1/(E-z)$ convention. For each spin-response tensor the classical
fluctuation-dissipation relation gives the weighted resolvent

$$
\frac{\tau}{z}\left[R(z)-R_{\rm static}\right],
\qquad z=\omega+i\delta.
$$

Here $R_{\rm static}$ is the connected zero-Matsubara response. Replacing it
with the retarded zero-frequency limit would lose the fluctuation from
degenerate transitions. The formula applies the thermal weight before
broadening and needs no auxiliary quantum frequency sums.

The harmonic free energy per magnetic cell uses
$F=E_{\rm cl}+(\tau/N)\sum_{q,b}\log(\epsilon_{qb}/\tau)$ for $N$ cells.
This fixes the phase-space normalization. Both the normal-ordering and
zero-point terms vanish. Thermal Hall conductivity currently requires
quantum statistics.

## Checks

The regression tests use all 30 finite-grid
gap markers in [Fig. S2 of the supplement](https://arxiv.org/pdf/2301.11948v2#page=9).
The references are vector marker centers rounded to six decimal places.
An independent real-coordinate Hessian calculation checks the entire
$12\times12$ dispersion and the site density. The direct, bond and FFT
sums must agree with it.

For cubic terms, the tests use a displaced oscillator and a model with
complex pairing and nonreciprocal modes. Only the latter test extrapolates
quantum results to the classical limit. It checks the full TT, LL and TL
tensors, self-energies and perturbative contractions. The local-moment
test checks that the ordered moment squared plus the connected variance
is $S^2$ through the retained order.
