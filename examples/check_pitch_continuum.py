"""Zero-DM continuum benchmark for the second-order spiral pitch shift.

NumPy and SciPy only. Integrate the unpinned coefficients in Appendix A of
https://arxiv.org/pdf/cond-mat/0601486 . Use J as unit, Q in radians along
a chain, and S=1/2. Report shifts in turns. Cost scales as order**4.
"""
import argparse

import numpy as np
from numpy import cos, pi, sin, sqrt
from scipy.special import roots_legendre
from scipy.stats import qmc


R = .128/.374
Q = 2*np.arccos(-R/2)
J0 = -1-R**2/2
K = -cos(Q)-R*cos(Q/2)/2
T = sin(Q)+R*sin(Q/2)/4


def nodes(order):
    """Even integrals in t = (x+y)/2, z = (x-y)/2. Return one quadrant."""
    x, w = roots_legendre(order)
    r, s = (x[:, None]+1)/2, (x[None, :]+1)/2
    out = []
    # Triangles from the soft point (t0, 0) to each opposite edge.
    for t0, lo, hi in [(0., 0., Q/4), (Q/2, Q/4, pi)]:
        a, b = lo-t0, hi-t0
        corners = [(a, 0.), (b, 0.), (b, pi/2), (a, pi/2)]
        for (u, v), (p, q) in zip(corners, corners[1:]+corners[:1]):
            area = abs(u*q-v*p)/2
            if area:
                t = t0+r*(u+(p-u)*s)
                z = r*(v+(q-v)*s)
                weight = area*r*w[:, None]*w[None, :]/pi**2
                out.append(np.stack((t, z, weight)).reshape(3, -1))
    return np.hstack(out)


def single_integrals(order):
    """Harmonic energy and curvature, then Eq. (A2) via Fourier moments."""
    t, z, wt = nodes(order)
    assert abs(wt.sum()-1) < 1.e-12
    a = 2*(cos(t)+R*cos(z)/2)**2 + R**2/2*sin(z)**2
    h, j = -2*sin(t)**2, 2*R*(cos(t)*cos(z)-1)
    b = cos(Q)*h+cos(Q/2)*j
    bp = -sin(Q)*h-sin(Q/2)*j/2
    bpp = -cos(Q)*h-cos(Q/2)*j/4
    e, alpha, beta = sqrt(a*b), sqrt(a/b), sqrt(b/a)
    ep = alpha*bp/2
    epp = (alpha*bpp-K*beta)/2-e*(bp/b)**2/4
    mean, gradient, curvature = wt@e, wt@ep, K+wt@epp
    # Two equivalent zigzags, each with moment <cos(t)cos(z) X>.
    basis = wt*np.array([np.ones_like(t), cos(2*t), cos(t)*cos(z)])
    x, y = basis@alpha, basis@beta
    xp, yp = basis@(-alpha*bp/(2*b)), basis@(beta*bp/(2*b))
    v = np.array([-J0, cos(Q), 2*R*cos(Q/2)])
    vp = np.array([0., -sin(Q), -R*sin(Q/2)])
    n = (x[0]+y[0]-2)/4
    e4 = -mean*n+J0/4+v@(x*x+y*y)/8
    g4 = (-gradient*n-mean*(xp[0]+yp[0])/4
          + vp@(x*x+y*y)/8+v@(x*xp+y*yp)/4)
    return (mean+J0)/2, gradient, curvature, e4, g4


def vacuum(nodes_2d, pitch):
    """Eq. (A4) and the first form of (A6). Hold a fixed for the slope."""
    def mode(ct, st, cz):
        # Addition formulas can overshoot the cosine range by one ulp.
        ct, cz = np.clip(ct, -1., 1.), np.clip(cz, -1., 1.)
        a = 2*(ct+R*cz/2)**2 + R**2/2*(1-cz*cz)
        b = -2*cos(pitch)*st**2+2*R*cos(pitch/2)*(ct*cz-1)
        c = -4*st*(sin(pitch)*ct+R*sin(pitch/2)*cz)
        # In the partition below a zero third leg has zero weight.
        # Set u,v to harmless placeholders there, keeping its energy zero.
        e = sqrt(a*b)
        f = sqrt(np.divide(a, e, out=np.ones_like(e), where=e > 0))
        return e, c, (f+1/f)/2, (f-1/f)/2

    t, z, weight = nodes_2d
    ct, st, cz, sz = cos(t), sin(t), cos(z), sin(z)
    e, c, u, v = mode(ct, st, cz)
    # Symmetry under exchange and simultaneous reflection of the legs.
    # Tile the lower triangle to bound memory as the order grows.
    total = 0.
    for begin in range(0, len(t), 128):
        i = slice(begin, begin+128)
        j = slice(0, begin+128)
        wt = np.tril(weight[i, None]*weight[j], k=begin)
        wt[np.arange(len(wt)), begin+np.arange(len(wt))] *= .5
        for sign in (-1, 1):
            tc = ct[i, None]*ct[j]-sign*st[i, None]*st[j]
            ts = -st[i, None]*ct[j]-sign*ct[i, None]*st[j]
            for side in (-1, 1):
                zc = cz[i, None]*cz[j]-side*sz[i, None]*sz[j]
                if sign == side == -1:
                    # p and -p. Enforce the algebraic zero despite roundoff.
                    zc[np.arange(len(wt)), begin+np.arange(len(wt))] = 1.
                ek, ck, uk, vk = mode(tc, ts, zc)
                amp = ((c[i, None]+sign*c[j])*(u[i, None]*u[j]*vk+v[i, None]*v[j]*uk)
                       + (c[i, None]+ck)*(u[i, None]*uk*v[j]+v[i, None]*vk*u[j])
                       + (sign*c[j]+ck)*(u[j]*uk*v[i, None]+v[j]*vk*u[i, None]))
                # The three partitions add to one before integration. All
                # three have equal integrals by permutation of p, q, -p-q.
                part = ek**4/(e[i, None]**4+e[j]**4+ek**4)
                total += np.sum(wt*part*amp**2/(e[i, None]+e[j]+ek))
    return -total*2*3/(4*24)


def deterministic(order, step):
    points = nodes(order)

    def central(h):
        return (vacuum(points, Q+h)-vacuum(points, Q-h))/(2*h)

    coarse, fine = central(step), central(step/2)
    return vacuum(points, Q), (4*fine-coarse)/3


def draw(a, b):
    # Uniform radius and uniform square perimeter about either soft point.
    t = np.where(a < .5, Q/(4*pi), -Q/(4*pi))
    r, s = a % .5, 4*b
    x = np.clip(abs(s-2)*2-2, -1, 1)
    y = np.clip(abs((s+1) % 4-2)*2-2, -1, 1)
    return t+r*x, t+r*y


def leg(u, v):
    def radius(t):
        return np.maximum(abs((u-t+.5) % 1-.5), abs((v-t+.5) % 1-.5))

    rho = (1/radius(Q/(4*pi))+1/radius(-Q/(4*pi)))/8
    x, y = 2*pi*u, 2*pi*v
    t, z = (x+y)/2, (x-y)/2
    a = 2*(cos(t)+R*cos(z)/2)**2 + R**2/2*sin(z)**2
    h, j = -2*sin(t)**2, -2*R*(sin(x/2)**2+sin(y/2)**2)
    b = cos(Q)*h+cos(Q/2)*j
    bp = -sin(Q)*h-sin(Q/2)*j/2
    c = -2*(sin(Q)*sin(x+y)+R*sin(Q/2)*(sin(x)+sin(y)))
    cp = -2*cos(Q)*sin(x+y)-R*cos(Q/2)*(sin(x)+sin(y))
    return rho, sqrt(a*b), sqrt(a/b), -bp/(4*b), c, cp


def sample(points):
    """Differentiate the oscillator amplitude directly in primitive coordinates."""
    x, y = draw(*points[:2])
    u, v = draw(*points[2:])
    a, b, c = leg(x, y), leg(u, v), leg(-x-u, -y-v)
    density = (a[0]*b[0]+b[0]*c[0]+c[0]*a[0])/3
    p = sqrt(a[2]*b[2]*c[2])
    lp = a[3]+b[3]+c[3]
    w = wp = vertex = derivative = 0.
    for _, e, alpha, h, coeff, cp in (a, b, c):
        w += e
        wp -= 2*h*e
        vertex += coeff*(p-alpha/p)/2
        derivative += (cp*(p-alpha/p)+coeff*(lp*(p+alpha/p)-2*h*alpha/p))/2
    pref = -vertex/(24*w*density)
    return np.array([np.mean(pref*vertex), np.mean(pref*(2*derivative-vertex*wp/w))])


def sobol(power, seed):
    gen = qmc.Sobol(4, scramble=True, seed=seed)
    batch = min(power, 15)
    n = 2**(power-batch)
    return sum(sample(gen.random(2**batch).T) for _ in range(n))/n


def benchmark(order=24, step=.001, power=None, repeats=8):
    e1, grad, curv, e4, g4 = single_integrals(128)
    first = -2*grad/K
    if power is None:
        e3, g3 = deterministic(order, step)
    else:
        data = np.array([sobol(power, 2417+i) for i in range(repeats)])
        e3, g3 = data.mean(axis=0)
        print('Second shift standard error across scrambles',
              2*data[:, 1].std(ddof=1)/(pi*K*sqrt(repeats)))
    pieces = -np.array([T*first**2/2, 2*curv*first, 4*g4, 4*g3])/(2*pi*K)
    return dict(classical_q=Q/(2*pi), first=first/(2*pi),
                E0=J0/4, E1=e1, E4=e4, E3=e3, minimum=J0/4+e1+e4+e3-K*first**2/8,
                harmonic_gradient=grad, harmonic_curvature=curv,
                quartic_gradient=g4, cubic_gradient=g3, net_gradient=g4+g3,
                classical=pieces[0], harmonic=pieces[1], quartic=pieces[2], cubic=pieces[3],
                second=pieces.sum(), pitch=(Q+first)/(2*pi)+pieces.sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--order', type=int, default=24, help='Gauss order for each cubic coordinate')
    parser.add_argument('--step', type=float, default=.001, help='outer step in radians')
    parser.add_argument('--power', type=int, help='use 2**power Sobol samples per scramble instead')
    parser.add_argument('--repeats', type=int, default=8, help='independent Sobol scrambles')
    args = parser.parse_args()
    if args.order < 2 or not 0 < args.step < .1:
        parser.error('Use order >= 2 and step in (0, 0.1) radians')
    if args.power is not None and (not 1 <= args.power <= 30 or args.repeats < 2):
        parser.error('Use power 1 to 30 and at least two scrambles')
    for name, value in benchmark(**vars(args)).items():
        print(f'{name:22s} {value:+.12f}')
