# First energy moment

Write $A=M_{-Q}^\mu$, $B=M_{+Q}^\nu$ with the negative Fourier phase
first, as in the [equal-time correlation](equal_time.md). Each operator
includes $1/\sqrt N$ for $N$ magnetic cells. With $\theta=k_BT$ and
$p_m$ the equilibrium probability of state $m$, Swim uses

```math
 S_{AB}(E)=\sum_{mn}p_m A_{mn}B_{nm}\,
 \delta(E-E_n+E_m).
```

The ordered first moment in `calc.first_moment(q)` is

```math
 M_{1,AB}=\int_{-\infty}^\infty dE\,E S_{AB}(E)
 =\langle A[H,B]\rangle=\langle[A,H]B\rangle .
```

The last equality uses stationarity. Energy gain has negative weight.
A transition at exactly zero energy contributes zero, regardless of its
weight in the equal-time tensor or the static susceptibility. This also
removes the Bragg term. The units for magnetic moments are energy times
squared moment per magnetic cell. See [normalization](normalization.md).

## Which tensor does the double commutator give?

Interchanging $m$ and $n$ in the reverse correlation gives

$$
 F^{\mu\nu}(Q)
 =\frac{M_1^{\mu\nu}(Q)+M_1^{\nu\mu}(-Q)}{2}
 =\frac12\sum_{mn}(p_m-p_n)(E_n-E_m) A_{mn}B_{nm}
 =\frac12\langle[A,[H,B]]\rangle .
$$

Use `symmetrized=True` for $F$. This operation reverses the momentum
**and** transposes the channel indices. Both $M_1$ and $F$ are Hermitian
at fixed $Q$. Taking the Hermitian part at that same $Q$ would therefore
leave $M_1$ unchanged. With 3D dipoles the opposite momentum uses the
opposite approach at a zone centre. Chains and layers have a unique
dipolar limit there.

For example, at zero temperature let a polarized spin have a circular
one-magnon line with weight $S/2$ in $xx$ and energy $\epsilon_Q$. Then

$$
 M_1^{xx}(Q)=\tfrac S2\epsilon_Q,\qquad
 F^{xx}(Q)=\tfrac S4(\epsilon_Q+\epsilon_{-Q}).
$$

A parallel Dzyaloshinskii–Moriya coupling can separate the two energies.
Even in a reciprocal field-polarized ion with $H=-h S^z$, the ordered
$xy$ element is imaginary. At the retained order it is
$i h(S-n)(1+2n)/2$ with $n=1/(\exp(h/\theta)-1)$, while $F^{xy}=0$.
The diagonal elements $M_1^{xx}=F^{xx}=h(S-n)/2$ provide a sign and
normalization check.

## Evaluation through relative order 1/S

For the strict expansion take stationary order and positive bare
harmonic energies on the unshifted grid. At fixed field divided by $S$ and $\theta/S$, the
harmonic moment is of order $S^2$. The nonlinear calculation includes
all terms of order $S$. It uses the [equal-time vertices](equal_time.md)
and a different energy kernel. The derivation applies to a single
self-energy insertion. On a quartic reference this requires
[one-loop corrections](python.md#one-loop-response-on-a-quartic-reference).
Evaluate the contractions on the converged modes and subtract the
accepted static shift from the insertion.

Write the commutator response as $`R(z)=\int dx\,\rho(x)/(z-x)`$ where
$\rho(x)=(1-e^{-x/\theta})S_{AB}(x)$ for nonzero $x$. A pole $P/(z-x)$
contributes $P g(x)$ to the ordered moment and $P x/2$ to $F$, with

$$
 g(x)=\frac{x}{1-e^{-x/\theta}},\qquad
 g(0)=\theta,\qquad
 g(x)\big|_{T=0}=\max(x,0).
$$

The continuation at zero is for divided differences. An exactly
degenerate transition has zero commutator residue. Its separate elastic
covariance is annihilated by energy weighting. Multiplying by the
kernel before combining poles avoids assigning any artificial width
to that transition.

For $G_0=(z\eta-M_k)^{-1}$, $\eta=\mathrm{diag}(1,-1)$ in particle
and hole blocks, write $G_0=\sum_i P_i/(z-x_i)$, where $P_i$ includes
the boson sign. The ordered bare line is $C_1=\sum_i P_i g(x_i)$.
The two signs give weights $\epsilon_k(1+n_k)$ and
$-\epsilon_{-k}n_{-k}$ before the mode vectors. In particular,
$C_1=\eta M_k C_0$ for the ordered harmonic covariance $C_0$.

Partial fractions of a product of two or three propagators give
divided differences. For a static insertion $\Sigma_0$ and pair
residues $W_\lambda$ at transfers $u_\lambda$ the correction is

```math
 \delta C_1=
 \sum_{ij} P_i\Sigma_0 P_j\,g[x_i,x_j]
 +\sum_{ij\lambda}P_i W_\lambda P_j\,g[x_i,x_j,u_\lambda].
```

The transverse channel is $S(C_1+\delta C_1)+D C_1+C_1D^\dagger$,
where $D$ is the contracted external Holstein–Primakoff vertex.
$\Sigma_0$ includes the quartic contraction, cubic tadpole and
single-ion normal-ordering terms. For instance $K(S^z)^2-hS^z$
has bare gap $h-2KS$ and a contact shift $+K$. The first moment
recovers the exact one-flip energy $h-K(2S-1)$.

The mixed term uses $C_1$ on the displaced density vertex, plus
$g[x_i,u_\lambda]$ for a transverse line joined to a pair. The
longitudinal term weights the density pair by its signed transfer.
Each pair includes the appropriate occupation and exchange of identical
legs. These sums cover creation, annihilation and thermal scattering.
For repeated nodes $g[x,x]=g'(x)$ and $g[x,x,x]=g''(x)/2$. Near zero the
regular expansion starts with $\theta+x/2+x^2/(12\theta)$. No shifted
momenta or omitted grid sites are needed.

For $F$ replace $g(x)$ by $x/2$. Equivalently take half the coefficient
of $1/z^2$ in $R(z)$. The bare line becomes $\eta M_k\eta/2$ and
the insertion becomes $\eta\Sigma_0\eta/2$. A dynamic two-cubic-vertex
insertion starts at $1/z^3$ and drops out. The mixed pair and longitudinal
terms still contribute. This simplification holds for the symmetrized
sum alone.

## Classical limit

Classical fluctuation–dissipation gives $g_{\rm cl}(x)=\theta$.
All divided differences of positive order vanish. The sum of the
signed external residues gives $\eta$. The two density legs commute at
equal time. In spin axes before applying the moment maps the result is

```math
 M_{1,ab}^{\mu\nu}(Q)
 =i\theta\,\delta_{ab}\sum_\gamma\epsilon_{\mu\nu\gamma}
 \langle S_a^\gamma\rangle .
```

Linear mode uses $S z_a$ here. The nonlinear result retains the density
reduction and transverse displacement. The classical symmetrized first
moment and the unpolarized projection vanish. A classical energy
curvature instead probes the second moment divided by $\theta$.

## Checks against the Hamiltonian and spectra

For Cartesian spin generators, introduce site rotations
$U_i=\exp(\sum_\alpha\phi_{i\alpha}R_\alpha)$ with
$R_\alpha v=\hat e_\alpha\times v$. Rotate the **operators** in $H$
and keep the averaging state fixed. The mixed second derivative of
$`\langle H(\{U_i S_i\})\rangle`$ gives the symmetrized double commutator.
Stationarity makes the two commutator orders equal. Fourier transforming
the derivative and dividing by two gives $F$. To the required order a
bond uses the classical dyad, one correction to either mean spin and
the harmonic connected covariance. A single-ion term uses the symmetric
product. This provides an independent real-space check without a
frequency integration or a self-energy calculation.

The validation also diagonalizes finite spin ladders, inserts the
Hamiltonian between the two operators and extracts the large-spin
coefficients. A separate imaginary-frequency check uses
$A_0=\lim_{|z|\to\infty}zR(z)$ and

$$
 M_1-F=\theta\sum_{\nu_m}\left[A_0-i\nu_m R(i\nu_m)\right]
$$

with opposite frequencies paired. At zero temperature replace the
sum by the imaginary-axis integral. Subtracting the constant before
summation is essential.

A direct [window-broadened](observation_window.md) spectrum has
Lorentzian tails. Its absolute first moment generally diverges.
For a line at $x$, the **symmetric principal value** of
$`\int dE\,E L_\delta(E-x)`$ is $x$. The real-frequency check pairs
$E$ with $-E$ and integrates the tails out to infinity. To separate
the strict orders from the Dyson resummation, scale $S\to S/y$ and
all exchange and single-ion tensors by $y$ at fixed field and
temperature. This keeps the bare dispersion fixed. If $P(y)$ is
$y$ times the integrated tensor, $P(0)+P'(0)$ selects the harmonic
term and the first correction. The numerical check fits a polynomial on
a Chebyshev grid in $y$, using more spectra than coefficients to control
roundoff. It checks every complex site component of all three channels. A finite energy window, the legacy
zero-temperature cutoff or a Dyson calculation at a single $S$ need
not give the strict moment.
