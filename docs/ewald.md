# Dipolar Ewald sums for chains and layers

[Python usage](python.md#dipoles-in-chains-layers-and-bulk) · [C++ usage](solver.md#preparing-the-ewald-grid) · [Studio](solver.md#dipolar-interactions-on-the-website) · [Numerical check](../examples/check_reduced_ewald.py)

Keep the three-dimensional dipole tensor. Repeat each site along exactly one or two primitive translations, leaving the other directions open. This describes an isolated wire of arbitrary cross section, a buckled monolayer, or a finite stack inside one layer cell. The construction below applies to all three. The C++ and Python solvers select the geometry from the number of primitive translations. The standalone numerical check below uses NumPy and SciPy.

### The quantity the solver needs

Let $p=1$ or $2$ be the rank of the Bravais lattice $\Lambda$ in $\mathbb R^3$. Write $d=r_a-r_b$ and take $q$ in the periodic span, in radians per model length. In the cell Fourier convention of `ewald.cpp`, the geometric tensor is

```math
D_{ab}(q)=\sum_{R\in\Lambda}' e^{-i q\cdot R}\,T(R+d),
\qquad
T(r)=-\nabla\nabla^T\frac{1}{|r|}
=\frac{I-3\hat r\hat r^T}{|r|^3}.
```

The prime removes only the self interaction. A different site directly above the first one contributes even if their in-plane coordinates agree. All three spin components and all three coordinates of the displacement enter $T$. The solver uses $D_0 g_a^T D_{ab}g_b/\ell^3$, where $D_0=0.05368151$ meV Å³ and $\ell$ is Å per model length. The two moment maps can be anisotropic or singular.

**There is one value at $\Gamma$.** The eigenvalues of $T$ are $(-2,1,1)/|r|^3$. The norm of the omitted tail beyond radius $B$ is bounded by a constant times

```math
\int_B^\infty r^{p-1}r^{-3}\,dr=\frac{B^{p-3}}{3-p}.
```

This bound is independent of $q$. Absolute and uniform convergence justify taking $q\to0$ inside the sum. The static field and the limiting fluctuation tensor therefore use the same value. Derivatives need not be continuous. A chain has a $q^2\log|q|$ term and a sheet has a $|q|$ cusp.

### Why the padded bulk answers differed

Swim completes the coordinate basis with long auxiliary axes in `model.cpp`. Earlier versions of Swim used them as physical translations in the 3D Ewald sum. A grid length of one along a dummy axis still repeats the cell. Two effects can be separated by converging the **same padded bulk array** before comparing with the isolated system.

For unit spacing, one site, $g=I$, $S=1$ and no other terms, the static uniform value $2E/D_0$ is

| Geometry and order | Bulk, $H=1000$, cutoff 8 | Same bulk, converged | Isolated |
|:--|--:|--:|--:|
| Chain along $x$, spin along $x$ | $-4.772828531$ | $-4.808227613$ | $-4.808227613$ |
| Square layer, spin along $z$ | $8.373331391$ | $9.021055312$ | $9.033621683$ |

**Truncation.** With a repeat distance $H$ on the open axes, the bulk default $\lambda=\sqrt{\pi/V_3}$ in these coordinates becomes $\sqrt{\pi}/H$ for the chain and $\sqrt{\pi/H}$ for the layer. Its real-space range grows while cutoff 8 still includes at most seven translations in either direction along a coordinate axis. The same index cutoff also samples very few reciprocal harmonics along the long axes. The missing layer contribution at fixed $H$ is $0.647723922$, about 98% of the error. Doubling $H$ at cutoff 8 gives $8.308539143$, even farther from the target. For the axial chain the leading error is the omitted real-space tail $-4\sum_{j\ge8} j^{-3}$.

**Periodic boundary.** For a sheet of normal dipoles the nonzero in-plane reciprocal harmonics connecting two distant sheets are exponentially small. The plane average of the free-space scalar Green function satisfies $-g''=4\pi\delta(z)/A$. A periodic inverse with its constant mode omitted satisfies $-g_H''=4\pi[\sum_m\delta(z-mH)-1/H]/A$ instead. The difference in the normal component of the dipole tensor at the sheet is $-4\pi/(AH)$ up to the exponentially small harmonics. With $A=1$ and $H=1000$ this explains the entire remaining $-0.012566371$. For the axial chain the axial derivative kills the zero axial harmonic and coupling to distant copies is exponentially small. These statements concern the specific components and the static bulk convention used here. There is no universal constant to add to all tensors.

## Derivation in the cell Fourier convention

Let $P$ be the orthogonal projector onto the periodic span, $N=I-P$, $s=Pd$, $w=Nd$, and $V_p$ the primitive length or area. The dual lattice is **in that span** with $a_i\cdot b_j=2\pi\delta_{ij}$. Put $k=q-G$ for $G\in\Lambda^*$.

Split $`1/r=(2/\sqrt{\pi})\int_0^\infty e^{-t^2r^2}\,dt`$ at $\lambda>0$. The integral over $t>\lambda$ gives the screened tensor

$$
S_\lambda(r)=-\nabla\nabla^T[\mathrm{erfc}(\lambda |r|)/|r|].
$$

For $0<t<\lambda$, apply Poisson summation only along the periodic coordinates.

$$
\sum_R e^{-i q\cdot R}e^{-t^2 |R+d|^2}
=\frac{\pi^{p/2}}{V_p t^p}
\sum_G e^{i k\cdot s} e^{-t^2|w|^2-|k|^2/(4t^2)}.
$$

To see the phase, write the comb as $V_p^{-1}\sum_G e^{iG\cdot x}$ in the periodic span. Shifting the Gaussian integration variable from $x$ to $x+s$ turns $e^{-i(q-G)\cdot x}$ into $e^{ik\cdot s}e^{-ik\cdot(x+s)}$. The open coordinate $w$ never enters this phase. Replacing the basis displacement by $d+R_0$ therefore multiplies $D$ by $e^{iq\cdot R_0}$, just as reindexing the original sum does.

The gradient of each term with respect to $d$ multiplies it by $ik-2t^2w$. A second derivative also acts on $w$, giving $-2t^2N$. Taking the negative Hessian leaves

$$
B(t)= kk^T + 2it^2(kw^T+wk^T)+2t^2N-4t^4ww^T .
$$

Define a reciprocal contribution including its normalization,

```math
M_p(k,w)=\frac{2\pi^{(p-1)/2}}{V_p}
\int_0^\lambda \frac{dt}{t^p}\,
e^{-t^2|w|^2-|k|^2/(4t^2)} B(t).
```

Then for distinct basis representatives modulo translations,

$$
\boxed{
D_{ab}(q)=\sum_R' e^{-iq\cdot R} S_\lambda(R+d)
+\sum_G e^{ik\cdot s} M_p(k,w)
-\delta_{ab}\frac{4\lambda^3}{3\sqrt{\pi}} I .}
$$

* **Self term.** The sum for $0<t<\lambda$ included the origin. Its negative Hessian is $`(2/\sqrt{\pi})\int_0^\lambda 2t^2\,dt\,I`$. Subtract it once. If the self image is represented at $R_0\ne0$, attach $e^{-iq\cdot R_0}$ to that subtraction.
* **Zero mode.** Differentiate the Gaussian at fixed $t$ before integrating. At $k=0$, $B$ starts at $t^2$, so $t^{2-p}$ is integrable. The scalar potential alone diverges there. Dropping the whole reciprocal zero mode would lose a finite tensor.
* **Cross-check.** With $p=3$, $N=w=0$ and $k\ne0$, this integral gives $(4\pi/V_3)\hat k\hat k^T e^{-|k|^2/(4\lambda^2)}$, the existing bulk kernel. Its directional limit is special to three periodic directions.

## Layer with arbitrary site heights

Write $V_2=A$, choose either oriented unit normal $n$, and put $w=zn$. For $b=|k|>0$ define

```math
F_\pm=e^{\pm bz}\mathrm{erfc}\!\left(\frac b{2\lambda}\pm\lambda z\right),
\qquad
\Phi=\frac{\pi}{A b}(F_++F_-).
```

This $\Phi$ equals $`(2\sqrt{\pi}/A)\int_0^\lambda t^{-2}e^{-z^2 t^2-b^2/(4t^2)}\,dt`$. One can verify the identity by differentiating with respect to $\lambda$ and using the zero lower limit. Derivatives with respect to $z$ give

$$
\begin{aligned}
\Phi' &= \frac{\pi}{A}(F_+-F_-),\\
-\Phi'' &= \frac{4\sqrt{\pi}\lambda}{A}
 e^{-b^2/(4\lambda^2)-\lambda^2z^2}-b^2\Phi,\\
M_2 &= \Phi kk^T-i\Phi'(kn^T+nk^T)-\Phi''nn^T.
\end{aligned}
$$

The mixed term is imaginary and odd in $z$. Reversing the normal reverses $z$ too, keeping the tensor invariant. In a single flat sheet these mixed terms vanish. A layer with several heights must retain them.

### The reciprocal zero term

At $k=0$, the normal integrand is $`2(1-2t^2z^2)e^{-t^2z^2}=2\,\partial_t(t e^{-t^2z^2})`$. Therefore

$$
\boxed{M_2(0,zn)=\frac{4\sqrt{\pi}\lambda}{A}e^{-\lambda^2z^2}nn^T.}
$$

For a check, take $b\to0$ in the expression above. The in-plane block scales as $b^2\Phi=O(b)$ and the mixed block as $b\Phi'=O(b)$. The Gaussian in the normal block alone survives, with the same positive sign.

The full tensor at $\Gamma$ also includes the other reciprocal images, real space and self subtraction. This term alone depends on $\lambda$.

### A test of the slope

For a monolayer with one site and $z=0$, $\Phi=2\pi\mathrm{erfc}(b/2\lambda)/(A b)$. Only the $G=0$ term produces a cusp. The remaining terms are smooth and inversion cancels the linear Taylor coefficient, giving

```math
D(q)-D(0)=\frac{2\pi}{A}|q|\,(\hat q\hat q^T-nn^T)+O(|q|^2).
```

For $q$ along $x$ the longitudinal component rises, the normal component falls, and the in-plane transverse component has no cusp. The trace stays zero.

**Evaluation.** For $x_\pm=b/(2\lambda)\pm\lambda z\ge0$ evaluate $F_\pm$ as $e^{-b^2/(4\lambda^2)-\lambda^2z^2}\mathrm{erfcx}(x_\pm)$. For a negative argument the original exponential is bounded by one. This avoids overflow at large interlayer separation.

## Chain with arbitrary transverse offsets

Let $e$ be the translation direction, $V_1=a$, $N=I-ee^T$ and $\rho=|w|$. For $k\ne0$ define three scalar integrals

```math
A_j=\int_0^\lambda t^{2j-1} e^{-\rho^2t^2-|k|^2/(4t^2)}\,dt,
\qquad j=0,1,2.
```

The tensor is

```math
M_1=\frac{2}{a}\left[
A_0 kk^T+2A_1\{N+i(kw^T+wk^T)\}-4A_2ww^T\right].
```

Only the scalars need quadrature. The substitution $t=\lambda e^{-v}$ converts the integrand to $`t^{2j}\exp[-\rho^2t^2-|k|^2/(4t^2)]\,dv`$ for $0\le v<\infty$. Integrate in short panels until the Gaussian tail is negligible, retaining the three moments on each panel.

For a second evaluation put $u=|k|^2/(4\lambda^2)$ and $x=\lambda^2\rho^2$. Substituting $y=(\lambda/t)^2$ and expanding $e^{-x/y}$ gives

```math
A_j=\frac{\lambda^{2j}}2\sum_{m=0}^\infty
 \frac{(-x)^m}{m!} E_{j+m+1}(u),
\qquad E_\nu(u)=\int_1^\infty y^{-\nu}e^{-uy}\,dy .
```

Use this check at small $x$. On axis only $m=0$ survives. At large $x$ alternating terms can lose precision.

### The reciprocal zero term

Set $k=0$ in the differentiated integrand first. The divergent $A_0$ disappears. Elementary integration gives

$$
\boxed{M_1(0,w)=\frac{2}{a}
\left[\lambda^2\frac{1-e^{-x}}{x}N
-2\lambda^4\frac{1-(1+x)e^{-x}}{x^2}ww^T\right].}
$$

The ratios tend to $1$ and $1/2$. Use series near zero. On axis this is $2\lambda^2 N/a$. Neither open direction is preferred on axis. For $\rho\lambda\gg 1$ the zero term tends to $2(N-2\hat w\hat w^T)/(a\rho^2)$. Integrating the bare dipole tensor along an infinite straight line at distance $\rho$ gives that same expression.

### An exact chain check

For one site on axis and $`y=a\,q\cdot e`$ the original sum is $2(I-3ee^T) C(y)/a^3$, with $C(y)=\sum_{m\ge1}\cos(my)/m^3$. Thus $C(0)=\zeta(3)$ and $C(\pi)=-3\zeta(3)/4$. For small nonzero $y$, $C''(y)=\log|2\sin(y/2)|$. Integrating twice gives

$$
C(y)=\zeta(3)+\tfrac12 y^2\log|y|-\tfrac34 y^2+O(y^4).
$$

This checks the sign, the factor of two and the logarithmic curvature independently of the Ewald split.

## Checking the formulas

From the repository root, run `python3 examples/check_reduced_ewald.py` with NumPy and SciPy. The companion has no Swim dependency. It returns the geometric tensor before the moment maps and physical prefactor. All numbers below are maximum absolute component differences in model units.

### Analytic tests

The unit chain along $x$ gives the diagonal $(-4.808227613,2.404113806,2.404113806)$ at $\Gamma$. At half a reciprocal period, multiply the entire tensor by $-3/4$.

For the square monolayer, symmetry forces $D_{xx}=D_{yy}=-D_{zz}/2$ at $\Gamma$. The remaining element is a scalar lattice sum,

```math
D_{zz}(0)=\sum_{(m,n)\ne(0,0)}(m^2+n^2)^{-3/2}
=4\zeta(3/2)\,\beta(3/2)=9.033621683\ldots
```

Here $\beta$ is the Dirichlet beta function. Grouping by $m^2+n^2$ and using the sum-of-two-squares divisor formula gives the product. The chain and square checks gave errors below $4\times10^{-15}$. Reducing $|q|$ from $10^{-2}$ to $10^{-4}$ reduced the layer slope error from $0.0108$ to $0.000108$ along $(0.6,0.8,0)$.

### Oblique basis and complex phases

Use $(1.1,-0.1,0.3)$ for the chain and add $(0.26,0.97,-0.14)$ for the layer. Use $d=0$ and $d=(0.29,0.21,-0.37)$, both at $\Gamma$ and at fractional momentum $1/3$ or $(1/3,-1/4)$. The displaced cases at finite momentum have imaginary entries larger than $0.1$.

| Maximum discrepancy | Chain | Layer |
|:--|--:|--:|
| Direct bare sum, largest box | $3.2\times 10^{-5}$ | $1.8\times 10^{-2}$ |
| Direct bare sum, extrapolated | $1.5\times 10^{-13}$ | $6.9\times 10^{-12}$ |
| Change $\lambda$ from 1.6 to 1.0 or 2.4 | $2.7\times 10^{-15}$ | $1.3\times 10^{-14}$ |
| Integral versus second evaluation | $2.0\times 10^{-15}$ | $2.7\times 10^{-15}$ |

The direct check sums bare tensors over $L=17,33,65,129$ complete phase blocks per direction. Each block has three translations along the first axis and four along the second, where present. For symmetric boxes of blocks, inversion cancels odd multipoles and midpoint boundary corrections add even powers. Fit a constant plus $L^{p-3},L^{p-5},L^{p-7}$. These are empirical extrapolation errors relative to the Ewald result. No tail fit enters the Ewald calculation.

The script also checks zero trace, conjugation under $q\to-q$ or $d\to-d$, reciprocal periodicity, the phase under changing a basis representative, and 24 additional signed or small-to-large open separations.

## Implementation and checks

`ewald.cpp` uses the physical periods for ranks one and two. The split is $\sqrt{\pi}/V_p^{1/p}$ by default. With `ewald_cutoff` $C$ (default 8), the two retained spheres have radii $C\sqrt{\pi}/\lambda$ for $R+d$ and $2C\sqrt{\pi}\lambda$ for $q-G$. A reduced basis and its dual give conservative integer bounds. Check convergence by varying the split and increasing $C$. A model with three supplied translations keeps the original 3D summation and cutoff convention.

The chain integrates the nonzero harmonics in $\log(\lambda/t)$ with 16-point Gaussian quadrature. The layer uses the closed form above, with a scaled complementary error function expansion for large positive arguments. The uniform and fluctuation tensors coincide at the origin in both geometries. Physical detector $Q$ controls site interference and neutron projection. Only the periodic projection selects the Hamiltonian momentum. At physical $Q=0$ the neutron projector still needs a direction.

The solver regression tests use a second model. A direct sum groups translations by their residues on a finite grid, extrapolates the omitted tail, and enters these tensors as ordinary exchange bonds. This checks both signs of the cell phases, the static energy and torque, stiffness, spin and moment response, and thermal corrections on a zigzag chain and a buckled layer. The two models share the diagram evaluator. The native `ewald` test checks rigid rotation, auxiliary-axis invariance, the cache and three-dimensional controls.

### Exact dynamical test for a polarized chain

Polarize the unit chain along $+x$ with a Zeeman energy $h>0$ and isotropic
$g$. The dipole bond is proportional to
$-2S_i^xS_j^x+S_i^yS_j^y+S_i^zS_j^z$ and conserves total $S^x$.
The fully polarized vacuum and the one-spin-flip subspace give an
independent test of the excitation spectrum.

For spacing $a$ in Å, set $J_d=D_0g^2/a^3$ and let $k$ be the phase
per site. The longitudinal bonds contribute $4SJ_d\zeta(3)$ to the
cost of a flip. Hopping $r$ sites has amplitude $SJ_d/r^3$ in either
direction. The pole is

$$
\epsilon(k)=h+SJ_d\left[4\zeta(3)+2\sum_{r=1}^\infty\frac{\cos(kr)}{r^3}\right].
$$

On a grid with $k=2\pi j/L$, the cosine sum equals
$`L^{-3}\sum_{r=1}^L\cos(kr)\,\zeta(3,r/L)`$ in terms of the Hurwitz
zeta function. The two normalized circular drives give ESR responses
$Sg^2/[\epsilon(0)\mp(\omega+i\delta)]$. Reversing the spin and field
interchanges the helicities.

### Background

A.-K. Tornberg, [The Ewald sums for singly, doubly and triply periodic electrostatic systems](https://arxiv.org/abs/1404.3534), develops the partial Fourier treatment of the scalar potential. C. Alvarez, M. Mazars and J.-J. Weis, [Structure and thermodynamics of a ferrofluid bilayer](https://doi.org/10.1103/PhysRevE.77.051501), Appendix A, give a dipolar layer example. The tensor formulas above follow from the differentiated Gaussian in Swim’s cell convention.
