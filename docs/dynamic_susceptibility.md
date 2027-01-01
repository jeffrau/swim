# Dynamical susceptibility and ESR

[Python](python.md#dynamic-susceptibility) · [C++](solver.md) ·
[Normalization](normalization.md) · [Static susceptibility](static_susceptibility.md)

A field couples through $-\mathbf b\cdot\mathbf M$. A positive static field
along $x$ tilts a stable polarized spin towards $+x$. This fixes the overall
sign. Write $E=\hbar\omega$ and set $\hbar=1$ in time evolutions below.
Use the same magnetic cell, moment maps and Fourier convention as the
[structure factor](normalization.md#fourier-convention). The first operator
has the negative spatial phase.

## Retarded response

Let $A=M_{-Q}^\mu$, $B=M_{+Q}^\nu$, each normalized by the square root of
the number of magnetic cells. To first order in the perturbation $-b(t)B$,
the change of $\langle A(t)\rangle$ is the convolution of $b$ with
$i\Theta(t)\langle[A(t),B(0)]\rangle$. For $z=E+i\delta$ and $\delta>0$,

$$
\chi_{AB}(z)=i\int_0^\infty dt\,e^{izt}\langle[A(t),B(0)]\rangle
=\sum_{mn}\frac{(p_m-p_n)A_{mn}B_{nm}}{E_n-E_m-z}.
$$

Here $p_m$ is the normalized equilibrium population. Both signs of the
transition energy enter even at zero temperature. For a nonreciprocal
dispersion the opposite poles have energies $-\varepsilon_b(-Q)$.
Swim evaluates the complex function at the requested samples directly.
The real and imaginary parts therefore include contributions of poles
outside the requested interval. Changing the interval alone cannot affect
a retained sample.

The magnetic tensor gives squared moments per energy per magnetic cell.
The operator at site $a$ is $F_a\mathbf S_a$ with the supplied moment
matrix $F_a$. For each channel and each frequency the summed response is

$$
\chi_M(Q,z)=\sum_{ab}e^{-iQ\cdot(r_a-r_b)}
 F_a\chi^{ab}_S(q,z)F_b^{\mathsf T}.
$$

Use the full physical $Q$ in the phase and the wrapped grid momentum $q$
in the solver. With `sites=True` the phases and the sum are omitted.
With `moments=False` the two external moment maps are omitted. This
works even for singular maps. It leaves the Hamiltonian, including the
coupling to the static bias field, unchanged. A uniform drive in local
spin coordinates need not describe a uniform laboratory field.

## Dissipation and the structure factor

For a tensor the dissipative part is Hermitian,

$$
\chi''(Q,E)=\frac{\chi(Q,E+i\delta)-\chi(Q,E+i\delta)^\dagger}{2i}.
$$

The adjoint includes a transpose. For a complex drive $b$ this makes
$b^\dagger\chi'' b=\operatorname{Im}(b^\dagger\chi b)$, including
the handedness of the field. Taking the imaginary part of each matrix
entry separately loses this property.

For the unbroadened quantum spectral measures, in equilibrium,

$$
\chi''(Q,E)=\pi\left[S_c(Q,E)-S_c(-Q,-E)^{\mathsf T}\right]
=\pi(1-e^{-E/(k_BT)})S_c(Q,E).
$$

The factor $\pi$ follows from Swim's $1/(2\pi)$ temporal Fourier
normalization for $S_c$. In the classical limit the relation is
$\chi''=\pi E S_c/(k_BT)$. The two-sided quantum difference remains valid
after common symmetric Lorentzian convolution of both spectral measures.
The energy-dependent factors act **before** convolution or bin averaging.
Applying a Bose factor to the centres of broadened neutron bins can give
an incorrect line shape. No magnetic form factor, neutron polarization
projector or external occupation factor enters the retarded function.

Equal-energy matrix elements have $p_m=p_n$ and cancel in the commutator.
In the isothermal susceptibility they contribute $\beta p_m$ times the
connected matrix element product. A conserved moment can have a finite
thermal variance and zero retarded response at all frequencies. In addition,
sampling at $E=0$ evaluates $\chi(i\delta)$. Use
[`static_susceptibility`](static_susceptibility.md) for the thermal derivative.

## Approximation in Swim

The harmonic calculation sums both sets of poles with their commutator
signs. Equivalently its transverse response is the projection of
$S(H_2-z\eta)^{-1}$, with $\eta$ the bosonic metric. The harmonic
commutator at fixed order and couplings is independent of temperature.

In the nonlinear solver the internal retarded propagator uses
$(z\eta-H_2-\Sigma)^{-1}$. The response to a perturbation with the minus
sign above is the **negative** of the assembled retarded correlation
function in that convention. Retain the full TT, LL and both mixed
orderings in TL before taking the spectral discontinuity. Their sum is the
same Dyson approximation as the dynamical structure factor. The strict
static calculation expands the propagator through the first correction.
Higher powers from the dynamical inverse can therefore differ even in
channels without a zero-transfer term.

With the retarded sign above, write the two corrections to the external
spin vertices as $\delta L$ and $\delta R$, and the internal propagator
as $G$. The default keeps each correction separately. The experimental
[`vertex_product=True`](python.md#product-of-corrected-spin-vertices)
also includes $-\delta L(z)G(z)\delta R(z)$ before taking the
dissipative part or projecting the drive. The left vertex uses the
adjoint at the conjugate frequency. This prescription can change TT,
LL and TL weights while retaining the same propagator. It supplies
only part of the next order.

Quartic self-consistency uses the converged quadratic Hamiltonian and
the same source corrections as its spectrum. Its Gaussian default
omits cubic interactions. [One-loop corrections](python.md#one-loop-response-on-a-quartic-reference)
restore the cubic diagrams and subtract the static shift already
included in the reference. In either case Swim evaluates the response
on the converged state. It does not solve
for time-dependent changes of the mean fields. In both statistics
temperature affects the prepared state and internal sums. The external
probe uses the retarded response directly.

## Microwave drive

Choose the laboratory field $\operatorname{Re}[b_0 b e^{-i\omega t}]$,
with $b^\dagger b=1$. The cycle average of $-\dot{\mathbf b}\cdot\mathbf M$
at positive frequency is

$$
\overline P=\frac{|b_0|^2}{2\hbar}\,E\, b^\dagger\chi''(0,E)b .
$$

`calc.esr` returns the normalized projection. Its `absorption` is
$E\,b^\dagger\chi'' b$. Converting to power requires the omitted amplitude
and unit factors. The polarization is the microwave magnetic field.
In 3D the dipolar `approach` specifies the limit in momentum space
independently of this polarization. A dipolar chain or layer has a
unique limit at $\Gamma$ and needs no `approach` for ESR.

For a spin polarized along $+z$ with Hamiltonian $-h S^z$,
$[S^+,S^-]=2S^z$ and $S^+(t)=e^{-iht}S^+$. The normalized drives
$b_\mp=(1,\mp i,0)/\sqrt{2}$ give

$$
\chi_{-}(z)=\frac{m}{h-z},\qquad
\chi_{+}(z)=\frac{m}{h+z},\qquad
\chi_{xx}(z)=\frac{mh}{h^2-z^2}.
$$

Here $m=\langle S^z\rangle$ at the retained order with unit moment maps.
Only the first drive excites the positive-frequency resonance. Finite
$\delta$ leaves a small negative tail from the opposite pole in the other
drive. Swim keeps the sign. For uniform isotropic exchange the total spin
commutes with the exchange Hamiltonian. The pole stays at $h$ with zero
intrinsic linewidth in this limit. The displayed width still includes
the prescribed $\delta$.
