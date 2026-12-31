"""Numerical companion to docs/ewald.md. NumPy/SciPy only, no Swim imports."""
from itertools import product

import numpy as np
from numpy import pi, exp, outer
from numpy.polynomial.legendre import leggauss
from scipy.special import erfc, erfcx, expn, zeta

I = np.eye(3)
X, Y, Z = I
nodes, weights = leggauss(24)


def images(p, cutoff):
    return np.array(list(product(range(-cutoff, cutoff + 1), repeat=p)))


def mixed_integral(k, w, normal, p, lam):
    """Partial Poisson formula for a nonzero k, before the common prefactor."""
    # t = lambda exp(-s). Stop where exp(-k²/4t²) is below exp(-49).
    end = np.log(14 * lam / np.linalg.norm(k))
    if end <= 0:
        return np.zeros((3, 3))
    panels = int(np.ceil(2 * end))
    h = end / (2 * panels)
    s = h * (2 * np.arange(panels)[:, None] + 1 + nodes)
    t = lam * exp(-s)
    f = h * weights * t**(1-p) * exp(-(w @ w)*t**2 - (k @ k)/(4*t**2))
    a, b, c = (np.sum(f * t**j) for j in (0, 2, 4))
    return (a * outer(k, k) + 2*b * (normal + 1j*(outer(k, w) + outer(w, k)))
            - 4*c * outer(w, w))


def zero_mode(w, normal, p, lam):
    x = lam**2 * (w @ w)
    if p == 2:
        return 2 * lam * exp(-x) * normal
    if x < 1.e-4:
        f = 1 - x/2 + x*x/6 - x**3/24
        g = .5 - x/3 + x*x/8 - x**3/30
    else:
        f = -np.expm1(-x) / x
        g = (f - exp(-x)) / x
    return lam**2 * f * normal - 2 * lam**4 * g * outer(w, w)


def chain(k, w, normal, lam):
    """Independent small-offset expansion in generalized exponential integrals."""
    a = (k @ k) / (4 * lam**2)
    b = lam**2 * (w @ w)
    assert b < 1.  # Limit this comparison to the well-conditioned regime.
    orders = np.arange(1, 4)
    moments = np.zeros(3)
    coefficient = 1.
    for m in range(20):
        moments += coefficient * expn(orders + m, a)
        coefficient *= -b / (m + 1)
    a0, a2, a4 = .5 * moments * lam**np.arange(0, 6, 2)
    return 2 * (a0 * outer(k, k) + 2*a2 * (normal + 1j*(outer(k, w) + outer(w, k)))
                - 4*a4 * outer(w, w))


def layer(k, n, z, lam):
    """Closed form including the 2 sqrt(pi) prefactor, before division by area."""
    b = np.linalg.norm(k)
    h = b / (2 * lam)
    gaussian = exp(-h*h - (lam*z)**2)

    def term(sign):
        x = h + sign * lam * z
        return gaussian * erfcx(x) if x >= 0 else exp(sign*b*z) * erfc(x)

    plus, minus = term(1), term(-1)
    f, df = pi * (plus + minus) / b, pi * (plus - minus)
    return (f * outer(k, k) - 1j * df * (outer(k, n) + outer(n, k))
            + (4*np.sqrt(pi)*lam*gaussian - b*b*f) * outer(n, n))


def ewald(axes, d, hkl, lam, cutoff=9, alternative=False):
    """Return the unprojected Cartesian tensor in the cell Fourier convention."""
    p = len(axes)
    reciprocal = 2*pi * np.linalg.solve(axes @ axes.T, axes)
    volume = np.sqrt(np.linalg.det(axes @ axes.T))
    normal = I - axes.T @ reciprocal / (2*pi)
    w = normal @ d
    indices = images(p, cutoff)
    r = indices @ axes + d
    length = np.linalg.norm(r, axis=1)
    keep = length > 0
    l = length[keep]
    u = r[keep] / l[:, None]
    g = 2*lam / np.sqrt(pi) * exp(-(lam*l)**2)
    a = (g + erfc(lam*l)/l) / l**2
    b = 3*a + 2*lam**2*g
    phase = exp(-2j*pi*(indices[keep] @ hkl))
    result = (phase @ a) * I - u.T @ ((phase*b)[:, None]*u)
    # The self image can also be a translated representative in the gauge check.
    if np.any(~keep):
        phase0 = exp(-2j*pi*(indices[~keep][0] @ hkl))
        result -= phase0 * 4 * lam**3 / (3*np.sqrt(pi)) * I
    prefactor = 2 * pi**((p-1)/2)
    for shift in indices:
        k = (hkl - shift) @ reciprocal
        if np.array_equal(hkl, shift):
            m = prefactor * zero_mode(w, normal, p, lam)
        elif alternative and p == 2:
            n = np.cross(*axes) / volume
            m = layer(k, n, n @ d, lam)
        elif alternative:
            m = chain(k, w, normal, lam)
        else:
            m = prefactor * mixed_integral(k, w, normal, p, lam)
        result += exp(1j*(k @ (d-w))) * m / volume
    return result


def direct(axes, d, periods, steps, count):
    """Bare 1/r³ tensor over (2 count + 1) full phase periods on each axis."""
    # Complete Fourier periods allow extrapolation without alternating endpoints.
    base = -count * periods
    ranges = [np.arange(a, a + (2*count + 1)*b) for a, b in zip(base, periods)]
    total = np.zeros((3, 3), complex)
    for rows in np.array_split(ranges[0], 1 + len(ranges[0]) // 64):
        idx = np.stack(np.meshgrid(rows, *ranges[1:], indexing='ij'), axis=-1)
        idx = idx.reshape(-1, len(axes))
        r = idx @ axes + d
        keep = np.any(r != 0, axis=1)
        r = r[keep]
        u = r / np.linalg.norm(r, axis=1)[:, None]
        turns = (idx[keep] % periods) @ (steps / periods)
        weight = exp(-2j*pi*turns) / np.linalg.norm(r, axis=1)**3
        total += np.sum(weight) * I - 3 * u.T @ (weight[:, None]*u)
    return total


def error(a, b):
    return np.max(abs(a - b))


def compare(p, offset, steps):
    axes = np.array([[1.1, -.1, .3], [.26, .97, -.14]])[:p]
    d = np.array([.29, .21, -.37]) if offset else np.zeros(3)
    periods = np.array([3, 4])[:p]
    hkl = steps / periods
    tensor = ewald(axes, d, hkl, 1.6)
    split = max(error(tensor, ewald(axes, d, hkl, lam)) for lam in (1., 2.4))
    other = ewald(axes, d, hkl, 1.6, alternative=True)
    assert error(tensor, other) < 1.e-11 and split < 1.e-11
    assert abs(np.trace(tensor)) < 1.e-11
    assert error(tensor, ewald(axes, -d, hkl, 1.6).conj()) < 1.e-11
    assert error(tensor, ewald(axes, d, -hkl, 1.6).conj()) < 1.e-11
    assert error(tensor, ewald(axes, d, hkl+1, 1.6)) < 1.e-11
    assert error(tensor, ewald(axes, d+axes[0], hkl, 1.6)
                 * exp(-2j*pi*hkl[0])) < 1.e-11
    # Midpoint boundaries in block coordinates. Inversion cancels odd multipoles.
    # The leading powers of the omitted tail are L^(p-3), L^(p-5), ...
    counts = np.array([8, 16, 32, 64])
    values = np.array([direct(axes, d, periods, steps, n) for n in counts])
    t = (2*counts[0]+1.) / (2*counts+1.)
    fit = np.column_stack([np.ones(4), t**(3-p), t**(5-p), t**(7-p)])
    estimate = np.linalg.solve(fit, values.reshape(4, 9))[0].reshape(3, 3)
    residual = error(estimate, tensor)
    print(f"{p}D offset={offset} h={steps.tolist()}/{periods.tolist()} "
          f"raw={error(values[-1], tensor):.3g} extrapolated={residual:.3g} "
          f"split={split:.3g} alternative={error(tensor, other):.3g}")
    assert error(values[-1], tensor) < error(values[0], tensor)
    assert residual < 2.e-10
    if offset and np.any(steps):
        assert np.max(abs(tensor.imag)) > .1


def separation_checks():
    # Offsets in the open directions can be small or arbitrarily large.
    # Test both signs of z, and the 1D and 2D on-axis limiting cases.
    for dim in [1, 2]:
        axes = I[:dim]
        for h in [np.zeros(dim), np.array([.17, -.36])[:dim]]:
            for z in (1.e-8, .05, .27, -.27, 9., -40.):
                d = .31*X + z*Z
                direct_integral = ewald(axes, d, h, 1.7)
                check = ewald(axes, d, h, 1.7, alternative=(dim == 2 or abs(z) < .5))
                assert error(direct_integral, check) < 1.e-11
                assert error(direct_integral, ewald(axes, d, h, 2.1)) < 1.e-11
    print("24 small, signed and large separations passed")


def benchmarks():
    a = np.array([X])
    b = np.array([X, Y])
    # The square Epstein sum at 3/2 factors as 4 zeta(3/2) beta(3/2).
    square = 4*zeta(1.5)*(zeta(1.5, .25) - zeta(1.5, .75)) / 8
    chain = 2*zeta(3.) * np.diag([-2., 1., 1.])
    sheet = square * np.diag([-.5, -.5, 1.])
    for axes, q, exact in [(a, [0], chain), (a, [.5], -.75*chain), (b, [0, 0], sheet)]:
        value = ewald(axes, np.zeros(3), np.array(q), 1.6)
        print(f"{len(axes)}D {q}, diagonal {value.diagonal().real}, "
              f"analytic error {error(value, exact):.3g}")
        assert error(value, exact) < 1.e-12
    # Small Cartesian wave number, including a non-axis-aligned approach in 2D.
    for x in (1.e-2, 1.e-3, 1.e-4):
        u = .6*X + .8*Y
        line = ewald(a, 0*X, np.array([x/(2*pi)]), 1.6)
        plane = ewald(b, 0*X, x*u[:2]/(2*pi), 1.6)
        line_error = error((line-chain)/x**2, (np.log(x)-1.5)*np.diag([-2., 1., 1.]))
        plane_error = error((plane-sheet)/x, 2*pi*(outer(u, u)-outer(Z, Z)))
        print(f"k={x:g} chain scaled remainder {line_error:.3g}, "
              f"layer slope error {plane_error:.3g}")
        assert line_error < 1.e-5 and plane_error < 2*x


def padded(p, height, cutoff):
    """Previous static bulk convention, unit periods, remaining axes of length H."""
    axes = np.array([1.]*p + [float(height)]*(3-p))
    i = 0 if p == 1 else 2
    lam = np.sqrt(pi/np.prod(axes))
    result = -4*lam**3/(3*np.sqrt(pi))
    for real in (True, False):
        step = axes if real else 2*pi/axes
        # The Gaussian beyond this box is smaller than exp(-81).
        extent = np.minimum(cutoff-1, np.ceil((9/lam if real else 18*lam)/step)).astype(int)
        ranges = [np.arange(-n, n+1) for n in extent]
        idx = np.stack(np.meshgrid(*ranges, indexing='ij'), axis=-1).reshape(-1, 3)
        norm2 = np.sum(idx**2, axis=1)
        r = idx[(norm2 > 0) & (norm2 < cutoff**2)] * step
        l = np.linalg.norm(r, axis=1)
        u2 = (r[:, i]/l)**2
        if real:
            g = 2*lam/np.sqrt(pi)*exp(-(lam*l)**2)
            result += np.sum((1-3*u2)*(g+erfc(lam*l)/l)/l**2 - u2*2*lam**2*g)
        else:
            result += 4*pi/np.prod(axes)*np.sum(u2*exp(-(l/(2*lam))**2))
    return result


def padding_check():
    square = zeta(1.5)*(zeta(1.5, .25)-zeta(1.5, .75))/2
    for p, target in [(1, -4*zeta(3)), (2, square)]:
        for height in (1000, 2000):
            old, bulk = (padded(p, height, c) for c in (8, 10000))
            print(f"{p}D H={height}, cutoff 8 {old:.10f}, bulk {bulk:.10f}, isolated {target:.10f}")
            assert abs(bulk-target+(4*pi/height if p == 2 else 0.)) < 1.e-12


if __name__ == '__main__':
    padding_check()
    benchmarks()
    separation_checks()
    for p, offset, finite in product((1, 2), (False, True), (False, True)):
        steps = np.array([1, -1])[:p] if finite else np.zeros(p, dtype=int)
        compare(p, offset, steps)
