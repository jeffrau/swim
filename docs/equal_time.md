# Equal-time spin correlations

The static structure factor is the energy integral over **both** signs of energy transfer, including weight at exactly zero. For example, a spin polarized along $+z$ in its ground state has $\langle S^x S^y\rangle=iS/2$. Setting the frequency to zero in a retarded susceptibility or taking a symmetric time limit would miss this result.

## Which limit?

Use $N$ magnetic cells, site position $r_a$ and site moment map $g_a$. Write

$$
 X_{ka}=N^{-1/2}\sum_R e^{-ik\cdot R}S_{Ra},\qquad
 M_{-Q}=\sum_a e^{-iQ\cdot r_a}g_a X_{ka},
 \qquad k=Q\bmod G.
$$

Swim returns $\langle M_{-Q}^\mu M_{+Q}^\nu\rangle$ per magnetic cell in this normalization. The order of the two operators matters. For $C(\tau)=\langle T_\tau A(\tau)B(0)\rangle$ with inverse transform $e^{-i\nu_m\tau}$, the required limit is $\tau\to0^+$. A symmetric Matsubara sum gives the mean of the two one-sided limits. Thus, with $\theta=k_{\rm B}T$,

$$
 \langle AB\rangle =
 \theta\lim_{m_{\max}\to\infty}\sum_{m=-m_{\max}}^{m_{\max}} C(i\nu_m)
 +\tfrac12\langle[A,B]\rangle .
$$

At zero temperature the symmetric sum becomes a symmetric imaginary-axis integral. For the boson propagator defined with a minus sign, use $C=-G$. In particular a Nambu covariance has the unit commutator on the particle block. Using the opposite limit would put it on the hole block. The result is Hermitian at each $Q$, and can have imaginary, antisymmetric components.

The Lehmann representation gives a second distinction. A pair of states of equal energy has a vanishing commutator weight $p_m-p_n$ but a finite ordered weight $p_m$. Its imaginary-time correlator is constant and contributes only at Matsubara index zero. The disconnected mean product is one source of this weight. **Connected** fluctuations of a conserved quantity are another. The field `bragg` contains only the mean product. Degenerate connected terms stay in `tt`, `ll` and `tl`.

## Expansion of the connected tensor

Take a stationary classical order and positive harmonic energies on the entire unshifted grid. Count orders at fixed $\theta/S$ and field divided by $S$. In local axes put $n=a^\dagger a$, $e_\pm=(x\pm i y)/\sqrt{2}$, and expand

$$
 {\bf S} = z(S-n) + \sqrt S
 \left[e_-\left(a-\frac{na}{4S}\right)
 +e_+\left(a^\dagger-\frac{a^\dagger n}{4S}\right)\right]
 +O(S^{-3/2}).
$$

Here $z$ is the unit vector along the trial spin. Let $\alpha=\langle a\rangle$ to leading order, $n_0=\langle n\rangle_0$, $p_0=\langle aa\rangle_0$, with $0$ denoting the harmonic average. For the Nambu field $\Psi_k=(a_k,a^\dagger_{-k})^T$ define $C_0=\langle\Psi_k\Psi_k^\dagger\rangle_0$. Its signed mode weights are $1+n_B(E_k)$ on particles and $n_B(E_{-k})$ on holes. The two positive energies need not agree.

### Transverse

In circular coordinates, the terms of order $S$ and order one are

```math
 C_{TT} = S(C_0+\delta C) + D C_0+C_0D^\dagger,\qquad
 D_a=-\frac14\begin{pmatrix}2n_{0a}&p_{0a}\\p_{0a}^*&2n_{0a}\end{pmatrix}.
```

The two $D$ terms follow from Wick contracting the three-boson operator on either external leg. The factor two counts the two choices for the contraction with the creation operator. The connected propagator correction is $-\theta\sum_m G_0\Sigma G_0$ with **one** self-energy insertion. It includes the quartic contraction, cubic tadpole and two-cubic-vertex bubble. It excludes $\alpha\alpha^\dagger$. It falls at least as $1/\nu_m^2$ and has no equal-time jump. The same ordered covariance is used on both external legs, including their commutator.

### Longitudinal

Write $N_{ij}(p)=\langle a^\dagger_{p i}a_{p j}\rangle_0$ and $P_{ij}(p)=\langle a_{p i} a_{-p j}\rangle_0$. Wick contraction of $n_{ki}=N^{-1/2}\sum_p a^\dagger_{p i}a_{p+k,i}$ after subtracting its mean gives

$$
 C_{LL,ij}(k)=\frac{1}{N}\sum_p\left[
 N_{ij}(p)\big(\delta_{ij}+N_{ji}(p+k)\big)
 +P_{ij}(p)^* P_{ij}(p+k)\right].
$$

This contains the entire connected density variance. For a flat number-conserving band of occupation $n_B$, every $k$ gives $n_B(1+n_B)$ even though no density commutator pole survives. This is a useful failure case for integration based only on retarded residues.

### Mixed

Displacing the density by $\alpha$ gives $`-\alpha a^\dagger-\alpha^*a`$. The corresponding ordered mixed block is $C_0 F$ with $`F_{a a}=-\sqrt S\,\alpha_a`$ and $`F_{a+n_s,a}=-\sqrt S\,\alpha_a^*`$ for $n_s$ sites. It carries the transverse-longitudinal commutator. A second contribution joins one cubic vertex to the two legs of the density operator. In circular coordinates it is the equal-time sum of one bare propagator times the mixed bubble. The opposite block is its adjoint. `tl` contains both blocks after rotation to Cartesian axes.

### Frequency sums

For $f(x)=1/(\exp(x/\theta)-1)$ on signed energies, $f(-x)=-1-f(x)$. Partial fractions at nonzero energies give

$$
 -\theta\sum_m \prod_{j=0}^{r}(i\nu_m-x_j)^{-1}
 = f[x_0,\ldots,x_r], \qquad r=1,2 ,
$$

where brackets denote divided differences. External lines also carry their signed boson residues. A static insertion uses $f[x,y]$. A pair pole $w/(z-E)$ uses $w f[x,E]$ in the mixed block and $w f[x,y,E]$ in the transverse correction. Coincident nonzero energies use derivatives, including $f[x,x,x]=f''(x)/2$. At zero temperature $f(x)=-\Theta(-x)$.

For thermal scattering $E=u-v$, $w=f(v)-f(u)$ with $u,v>0$. Using $f(E)\sim\theta/E$ and $-f'(u)=f(u)(1+f(u))/\theta$, put $d=f(u)(1+f(u))$. The limits are

$$
 \lim_{v\to u} w f[x,E] = -d/x,\qquad
 \lim_{v\to u} w f[x,y,E] = d/(xy).
$$

This prescription retains the zero-index Matsubara contribution. Near degeneracy the implementation evaluates $|w| f(|E|)=f(\max(u,v))(1+f(\min(u,v)))$ directly. No linewidth, frequency mesh, principal-value cutoff or shifted grid enters.

### Single-ion anisotropy

The original code treated exchange between distinct spins. On one ion the two spin operators act on the same Hilbert space. For `add_single_ion(i, K)` the energy is $\mathbf S_i^T K\mathbf S_i$. The directed sum contains one entry $J=2K$ with zero translation.

For a single-ion term $\tfrac12{\bf S}^T J{\bf S}$ at zero translation, normal ordering generates lower-degree terms. In particular $n^2=a^{\dagger 2}a^2+n$, $`\{a^\dagger,n\}=2a^{\dagger 2}a+a^\dagger`$ and $(S^-)^2/2=S a^{\dagger 2}-(2a^{\dagger 3}a+a^{\dagger 2})/4+\cdots$. In the circular basis write $J_{pq}=e_p^T J e_q$ and $e_z=z$. Besides the ordinary normal-ordered vertices, these identities contribute

$$
 -\frac{\sqrt S}{2}\left(J_{+z}a^\dagger+J_{-z}a\right)
 +\frac{J_{zz}-J_{+-}}{2}n
 -\frac18\left(J_{++}a^{\dagger 2}+J_{--}a^2\right)
$$

to the Hamiltonian. The linear source shifts $\alpha$ and its tadpole. The remaining terms enter the static normal and anomalous insertions. A scalar $J$ gives zero, as required for a constant proportional to $\mathbf S^2$. A nonzero translation that happens to wrap to the same grid index is still an exchange bond, following the Hamiltonian's normal-ordering convention.

One direct check uses $H=-hS^z+D(S^z)^2/2$. Up to a constant the exact levels are $(h-SD)n+Dn^2/2$. At fixed $\theta/S$ the geometric law with mean $\bar n=f(h-SD)$ gives

$$
 \delta\langle n\rangle=-\frac{D}{2\theta}\mathrm{cov}(n,n^2)
 =-\frac D\theta\bar n(1+\bar n)(\tfrac12+2\bar n).
$$

Treating both ends as different spins would lose the $1/2$. The quantum spectra and equal-time tensors share the same source and quadratic insertions. The default Gaussian treatment includes both quadratic terms once and omits the entire cubic interaction, including its linear source. The commutators vanish for classical spins.

## Bragg tensor and the spin direction

For a bilinear Hamiltonian $H=\tfrac12\sum_{ij} S_i^T J_{ij} S_j-\sum_i h_i^T S_i$ with both bond directions included, write the mean as $m_i=S z_i+u_i+v_i$ through order $1/S$. With $d_i=\delta\langle a_i^\dagger a_i\rangle_c$ the connected density correction,

```math
 u_i=-n_{0i}z_i+2\sqrt S\,{\rm Re}(e_{-i}\alpha_i),\qquad
 z_i\cdot v_i=-d_i-|\alpha_i|^2 .
```

Let $b_i=S z_i$. Before site frames and basis phases the Bragg tensor is

$$
 N\delta_{k,0}\left[bb^T+bu^T+ub^T+uu^T+bv^T+vb^T\right].
$$

The last two terms require the direction correction as well as the length correction. A direct expansion of the one-boson mean to that order would need the quintic Hamiltonian. For the physical spin we can instead use the exact equilibrium identity

$$
 \left\langle S_i\times\left(\sum_j J_{ij} S_j-h_i\right)\right\rangle=0.
$$

It follows from $\langle[H,S_i]\rangle=0$, with symmetrized products on a coincident site. Let $h_i-\sum_j J_{ij}b_j=S\lambda_i z_i$. Denote by $C^{(1)}$ the **order-one** part of the connected spin tensor in real space. Define $T_i$ by contracting $u_i u_j^T+C^{(1)}_{ij}$ with the exchange,

$$
 T_i^\mu=\sum_{j,\nu,\rho,\sigma}
 \epsilon_{\mu\nu\rho} J_{ij}^{\rho\sigma}
 \left(u_i^\nu u_j^\sigma+C_{ij}^{(1),\nu\sigma}\right).
$$

The order-one torque equation is $S z_i\times[(Jv)_i+\lambda_i v_i]+T_i=0$. Crossing once more with $z_i$ gives, with $P_i=I-z_i z_i^T$,

```math
 S P(J+\lambda)P\,v_\perp=z\times T-S P J v_\parallel .
```

This is a single solve with the uniform harmonic Hessian after summing the source over momenta. The calculation uses the same pinning and uniform-mode prescription as the prepared grid. It requires a stationary expansion and can be sensitive near a singular Hessian. It determines the physical spin correction needed in the Bragg product, without separately determining the higher-order boson mean.

For a nonzero cubic vertex the first Bragg calculation on a prepared grid can require a double momentum sum. The tensor is cached until the grid is rebuilt. Use `include_bragg=False` for just the connected tensor. The analytic contractions run on the host in both native builds, with the selected backend used for grid preparation where applicable.

## Checks and limits

- Before applying any site $g$ tensor, the average over all momenta of each diagonal site block has trace $S(S+1)$ through the retained order. The Bragg contribution per site is $(S-n_0)^2-2S d$. The transverse and longitudinal traces are $(S-n_0)(1+2n_0)-|p_0|^2+2S d$ and $n_0(1+n_0)+|p_0|^2$. Dropping the connected zero-transfer term violates this check at positive temperature.
- The stronger ordered check is $C_{ab}^{\mu\nu}(k)-C_{ba}^{\nu\mu}(-k)=i\delta_{ab}\epsilon_{\mu\nu\rho}(b_a+u_a)^\rho$ through order one. A symmetrized answer can pass the trace test and fail this one.
- Linear mode retains the connected term of order $S$ and expands the mean product through $S$ using harmonic depletion. Quartic self-consistency alone uses the converged Gaussian contractions and omits cubic terms.
- With [one-loop corrections](python.md#one-loop-response-on-a-quartic-reference), evaluate the connected and Bragg terms on the converged modes. Subtract the static shift already included in the reference. An iterated tadpole contributes its accepted displacement once.
- In the classical prescription both orderings have weight $\theta/E$, the commutator vanishes, and the local sum is $S^2$.
- A fixed-order expansion need not be positive term by term. Close to an instability check the convergence of the expansion. Integrating a finite energy window of a broadened, Dyson-resummed spectrum is a different approximation.

## Independent numerical checks

A spin-basis calculation tests the expansion without using a propagator or a frequency sum. It uses the exact ladder matrix element $\sqrt{n(2S'-n+1)}$, retaining the top magnetic levels of each spin. Put $y=S/S'$ and scale the field and temperature by $1/y$. The transverse connected tensor has the form $A/y+B+O(y)$. Extract $A,B$ from the value and derivative of $y C_{TT}$ at zero. Extract the mixed and longitudinal tensors from their limits and the two mean-spin corrections from the value and derivative of $m-S'z$. This compares coefficients at the same perturbative order. The calculation varies the spin lengths and the ladder cutoff.

For a two-site exchange with complex pairing and nonzero cubic coupling, the connected and Bragg tensors agreed with that extraction within $2\times10^{-12}$ in maximum absolute component error at zero and positive temperature. A separate calculation for single-ion matrices agreed within $5\times10^{-12}$. These are small, gapped examples. They do not bound the error near an instability.

A second check evaluates the frequency-dependent diagrams on the imaginary axis before summing. It restores the one-sided commutator explicitly. For the Thompson Yb₂Ti₂O₇ model on $2\times3\times2$ cells, the largest matrix norm difference among the three connected channels was below $2\times10^{-14}$ at both $\theta=0$ and $0.05$ meV. This comparison includes the complex mixed components.

See the [Python reference](python.md#static-structure-factor) and [C++ solver guide](solver.md) for the interfaces.
