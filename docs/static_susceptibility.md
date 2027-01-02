# Static isothermal susceptibility

For a field entering the Hamiltonian with a minus sign, the susceptibility
is the change in the equilibrium moment at fixed temperature. Consider
operators $A=M_{-Q}^\mu$ and $B=M_{+Q}^\nu$ with the same normalization as
the [equal-time tensor](equal_time.md). The first factor carries the
negative Fourier phase. Put $\theta=k_BT$, $\beta=1/\theta$ and
$\delta A=A-\langle A\rangle$. Differentiating the thermal exponential
for a perturbation $-h B$ gives

```math
\left.\partial_h e^{-\beta(H-hB)}\right|_0
=\int_0^\beta d\lambda\,e^{-(\beta-\lambda)H}B e^{-\lambda H}.
```

The derivative of the partition function subtracts the disconnected
product. Cyclicity of the trace then gives

```math
\chi_{AB}=\partial_h\langle A\rangle
=\int_0^\beta d\lambda\,
\langle\delta A(\lambda)\delta B(0)\rangle
=C_{AB}(i\nu_0).
```

The two Fourier components of a real field are conjugates. Equivalently
one can differentiate with respect to real fields on the sites and Fourier
transform the result. With the $1/\sqrt N$ convention for each operator
the answer is per magnetic cell. `moments=True` includes a moment map on
each side and gives squared moments per energy. The response describes
one ordered domain with fixed Hamiltonian parameters. Domain populations
and any externally imposed pinning fields are held fixed.

## Why equal time is different

For energy eigenstates $m,n$ let $\Delta=E_n-E_m$ and $p_m$ be their
normalized Boltzmann weights. The matrix element product
$`(\delta A)_{mn}(\delta B)_{nm}`$ occurs in both quantities, with weights

$$
w_{\mathrm{equal}}=p_m,\qquad
w_{\mathrm{static}}=
\begin{cases}
(p_m-p_n)/\Delta & \Delta\ne0,\\
\beta p_m & \Delta=0.
\end{cases}
$$

The second line follows by integrating a constant in imaginary time.
It includes diagonal fluctuations and transitions between distinct
degenerate states. A retarded commutator has zero numerator in that
sector. Even an arbitrarily small positive linewidth misses the
isothermal weight if one starts from those commutator residues alone.
For a conserved uniform moment at positive temperature the entire
susceptibility is $\beta$ times the variance. The ordered mean product
that gives a Bragg peak is absent.

Equivalently, normalize the connected structure factor so that
$`\int d\omega\,S_{AB,c}(\omega)=C_{AB}(0^+)`$. Then the weight in the
susceptibility integral is $(1-e^{-\beta\omega})/\omega$, with value
$\beta$ at zero. This relation uses the full unbroadened spectrum on
both sides of zero. A finite grid of sampled energies does not enter
Swim's calculation.

For a unique gapped ground state the zero-temperature limit is

$$
\chi_{AB}(0)=\sum_{n>0}
\frac{A_{0n}B_{n0}+B_{0n}A_{n0}}{E_n-E_0}.
$$

One term comes from each end of the imaginary-time interval. Taking
$\beta\to\infty$ in the integrand at fixed $\lambda$ would lose the
second term. For Hermitian $A=B$ this is twice the inverse-energy
moment of the ground-state connected spectrum. Equal time instead
gives $\sum_{n>0} A_{0n}B_{n0}$, with its operator ordering intact.
At general $Q$, $\chi(Q)$ is Hermitian and
$\chi(-Q)=\chi(Q)^T$. An imaginary off-diagonal element can survive
at finite $Q$. The ordered equal-time counterpart obeys a commutator
identity in place of the latter symmetry.

For $H=-h S^z$ with $h>0$ at zero temperature, $S^x$ connects the ground
state to one state of gap $h$ with squared matrix element $S/2$. Hence

$$
C_{xx}=S/2,\qquad C_{xy}=iS/2,\qquad
\chi_{xx}=S/h,\qquad \chi_{xy}=0.
$$

Softening this mode at fixed spin increases $\chi_{xx}$ without changing
$C_{xx}$. In the classical ensemble the variables commute and the
imaginary-time correlator is constant. Thus
$`\theta\,\chi(Q)=C_{\mathrm{connected}}(Q)`$ for the entire tensor,
including the mixed terms. The same identity holds in quantum mechanics
for the conserved sector at positive temperature.

## Spin-wave expansion

For the strict expansion use a stationary classical order with a positive
bare quadratic Hamiltonian $M_k$ throughout the exact periodic grid. As in the
[equal-time expansion](equal_time.md), use circular coordinates
$\Psi_k=(a_k,a^\dagger_{-k})^T$. Define
$R=-G_0(0)=M_k^{-1}$, since $G_0(z)=(z\eta-M_k)^{-1}$.
The zero-frequency insertion $\Sigma_0$ is the same one that enters
the dressed static stiffness $M_k+\Sigma_0$. It includes the quartic
contraction, displacement of the one-point function, two cubic vertices
and any single-ion normal-ordering terms.

Write $n_a=\langle a_a^\dagger a_a\rangle_0$,
$p_a=\langle a_a a_a\rangle_0$ and $\alpha_a=\langle a_a\rangle$
to leading order. The local external vertices are

```math
D_a=-\tfrac14\begin{pmatrix}2n_a&p_a\\p_a^*&2n_a\end{pmatrix},
\qquad F_a=-\sqrt S\begin{pmatrix}\alpha_a\\\alpha_a^*\end{pmatrix}.
```

Here $D$ follows from contracting two operators on a cubic transverse
spin leg. $F$ comes from shifting the longitudinal operator
$S-a^\dagger a$ by $\alpha$. Let $L$ be the density bubble in the
solver's signed Green-function convention and $B$ the stacked mixed
vertices (`pp` above `pm`), both evaluated at Matsubara index zero.
Through relative order $1/S$ the blocks before rotation are

$$
\begin{aligned}
\chi_{TT} &= S R-S R\Sigma_0 R+D R+R D^\dagger,\\
\chi_{LL} &= -L,\\
\chi_{TL} &= R(B+F), \qquad \chi_{LT}=\chi_{TL}^\dagger .
\end{aligned}
$$

The sign of the insertion follows from expanding
$S(M_k+\Sigma_0)^{-1}$ once. Inverting the full stiffness would mix in
orders beyond this expansion and still leave out the external
vertices. The returned `tl` contains both mixed blocks after rotation.
`linear=True` retains only $S R$. On a quartic reference
select [one-loop corrections](python.md#one-loop-response-on-a-quartic-reference).
Use the converged modes and subtract the accepted static shift from
the insertion. This perturbative response holds the self-consistent
fields fixed. It excludes their variation under the probe.

For instance, the scattering part of a number-conserving density
bubble has the positive weight

$$
\frac{n_B(v)-n_B(u)}{u-v}
\ \longrightarrow\ \frac{n_B(u)[1+n_B(u)]}{\theta}
\quad (v\to u).
$$

The CPU and CUDA sums share this limit and use `expm1` for close
energies. The classical limit is $\theta/(uv)$. No smearing or removal
of grid points is needed. An exactly degenerate *transition* between
positive-energy modes is allowed. A zero eigenvalue of $M_k$ makes
the bare transverse inverse singular. Near such a point a fixed-order
correction may cease to be small or positive.

## Thermodynamic consistency

At fixed $\theta/S$ and $h/S$, the classical energy is order $S^2$,
the harmonic contribution is order $S$ and the leading
[interaction correction](free_energy.md) is order one. Each field
derivative lowers the power of $S$ by one. Consequently the terms tested
here are the negative second derivatives of the classical plus harmonic
free energy evaluated on the field-dependent classical stationary
branch. The second derivative of the order-one interaction free energy
would first contribute at order $1/S^2$ to $\chi$. Holding the order
fixed in a transverse field would already miss the classical response.

Three independent checks probe different parts of the derivation.

* A one-ion and a two-spin calculation diagonalize spin matrices and
  form the complete thermal trace with the weights above. For actual
  spin $S'=S/y$, scale the field and temperature by $1/y$. With
  energies rescaled by $y$, the Kubo integral acquires a factor $y$.
  The transverse matrix elements each scale as $1/\sqrt y$.
  Consequently the transverse susceptibility needs its constant
  and linear coefficients in $y$. The longitudinal and mixed blocks
  start at order $y$. The spin-ladder extraction tests those coefficients
  at zero and positive temperature, including complex pairing, cubic
  terms and single-ion anisotropy.
* A five-cell chain with two sites per cell is folded into a ten-site
  ring. A field on each of six spin components of one cell reorients
  all ten classical spins. Differentiating the corrected site moments
  and Fourier transforming gives the entire $6\times6$ tensor at all
  five momenta. The test includes nonreciprocal bands, so the sign of
  the Fourier transform matters.
* On the same ring apply a real field $`h\,\mathrm{Re}(v e^{iqR})`$ at
  $q=2\pi/5$. The two Fourier coefficients carry a factor $1/2$ each.
  The negative second derivative of the free energy per original cell
  is $v^\dagger\chi(q)v/2$. The test uses two field steps and a
  nine-point derivative. For $S=3/2$ and $\theta=0.73$ the quantum
  prediction is $0.214505321821$. Both derivatives agree within
  $4\times10^{-12}$ in the tested builds.

The spin-matrix discrepancies were below $1.2\times10^{-11}$ and the
full field-derivative discrepancies below $8\times10^{-12}$ in these
gapped examples. These errors measure agreement through the retained
order. They do not estimate the size of higher orders in a new model.
