"""Independent Cs2CuCl4 pitch calculation for docs/quantum_pitch.md.

NumPy and SciPy only. Use Eqs. (17)-(20), (A2), (A4), (A6) and (A11)
of Dalidovich et al., https://arxiv.org/pdf/cond-mat/0601486, with S=1/2.
Here q is in turns along b. The double sum costs O(length**4).
"""
import argparse

import numpy as np
from numpy import pi, cos, sin
from scipy.optimize import brentq


def vacuum_shifts(length, dm, pinning):
    j, jp, spin = .374, .128, .5
    q = brentq(lambda x: j*sin(2*pi*x)+jp*sin(pi*x)+dm*cos(pi*x), .5, .75)
    theta = pi*q
    stiffness = -pi**2*(4*j*cos(2*theta)+2*jp*cos(theta)-2*dm*sin(theta))
    third = pi**3*(8*j*sin(2*theta)+2*jp*sin(theta)+2*dm*cos(theta))
    n = length**2
    mesh = np.indices((length, length)).reshape(2, n)
    x, y = 2*pi*mesh/length

    # Differentiate analytic scalar sums with a complex step, keeping
    # momentum and regulator fixed. The transverse factors are A+B and A-B.
    eps = 1.e-18
    t = theta+1j*pi*eps
    def exchange(a, b, d):
        return j*cos(a+b)+jp*(cos(a)+cos(b))-d*(sin(a)+sin(b))
    energy = exchange(t,t,dm)
    plus = exchange(t+x,t+y,dm)
    minus = exchange(t-x,t-y,dm)
    a = exchange(x,y,0.)-energy+pinning/2
    b = (plus+minus)/2-energy+pinning/2
    A, B, C = (a+b)/2, (a-b)/2, plus-minus
    w = np.sqrt(a*b)
    gradient = spin*(w-A).mean().imag/eps

    # At the stationary pitch a'=0. Differentiate sqrt(a*b) twice.
    b2 = -pi**2*(4*j*cos(2*theta)*cos(x+y)
                  + (jp*cos(theta)-dm*sin(theta))*(cos(x)+cos(y)))-stiffness
    w2 = (a.real*b2-stiffness*b.real-2*(w.imag/eps)**2)/(2*w.real)
    curvature = spin*np.mean(w2-(b2-stiffness)/2)

    # Eq. (A4), signed real u,v continued analytically through v=0.
    u = (np.sqrt(a/w)+np.sqrt(b/w))/2
    v = (np.sqrt(a/w)-np.sqrt(b/w))/2
    def vertex(i, k, r):
        # The third leg has momentum -(i+k). Only C is odd.
        return ((C[i]+C[k])*(u[i]*u[k]*v[r]+v[i]*v[k]*u[r])
                + (C[i]-C[r])*(u[i]*u[r]*v[k]+v[i]*v[r]*u[k])
                + (C[k]-C[r])*(u[k]*u[r]*v[i]+v[k]*v[r]*u[i]))

    cubic = quartic = 0j
    k = np.arange(n)
    block = max(1, 65536//n)
    for start in range(0, n, block):
        i = k[start:start+block, None]
        p = (mesh[:,i]+mesh[:,None,:]) % length
        r = p[0]*length+p[1]
        cubic -= np.sum(vertex(i,k,r)**2/(w[i]+w[k]+w[r]))/24
        quartic += np.sum(b[r]*(A[i]*A[k]+B[i]*B[k])/(w[i]*w[k]))/4
    density = ((A/w).mean()-1)/2
    # The extra pinning in A belongs to H2. Remove the induced change
    # to the quartic vertex when writing A2 with this shifted A.
    h4 = quartic/n**2 - w.mean()*density-A.mean()/4 + pinning*density**2/2
    h3 = cubic/n**2
    K = stiffness*spin**2
    first = -gradient/K
    pieces = -np.array([.5*third*spin**2*first**2, curvature*first,
                        h4.imag/eps, h3.imag/eps])/K
    return q, first, pieces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=12)
    parser.add_argument("--dm", type=float, default=.020)
    parser.add_argument("--pinning", type=float, default=5.e-6)
    args = parser.parse_args()
    if args.length < 3 or args.pinning <= 0 or not 0 <= args.dm <= .1:
        parser.error("Use length >= 3, positive pinning and DM in [0, 0.1] meV")
    q, first, terms = vacuum_shifts(args.length, args.dm, args.pinning)
    print(f"Classical {q:.10f}, first shift {first:.10f}")
    for name, term in zip(("Classical", "Harmonic", "Quartic", "Cubic"), terms):
        print(f"  {name:<10} {term:+.10f}")
    print(f"Second shift {sum(terms):+.10f}, total {q+first+sum(terms):.10f}")
