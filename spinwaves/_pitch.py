"""Zero-temperature expansion of the stationary pitch of a single-q spiral."""
from typing import NamedTuple
import warnings

import numpy as np


class pitch_data(NamedTuple):
    classical_q: np.ndarray
    shift_1: np.ndarray
    shift_2: np.ndarray | None
    q: np.ndarray
    frame: str
    pinning: float
    stiffness: np.ndarray
    harmonic_gradient: np.ndarray
    harmonic_curvature: np.ndarray | None
    interaction_gradient: np.ndarray | None


def _transpose(a):
    return a.swapaxes(-1, -2)


def _act(a, v):
    return (a @ v[..., None])[..., 0]


def _generator(tangent):
    a = np.zeros((len(tangent), 3, 3))
    a[:, :2, 2] = tangent
    a[:, 2, :2] = -tangent
    return a


def _positive(matrix, scale, name):
    smallest = np.linalg.eigvalsh(matrix)[0]
    if smallest <= 256*np.finfo(float).eps*max(scale, np.max(abs(matrix))):
        raise ValueError(f"Expected positive {name} after removing the common spiral phase "
                         f"(minimum eigenvalue {smallest:.6g})")


def _bonds(rotation):
    # Test the generator even at zero and half turns, for which discrete
    # translation symmetry alone would suffice at the specified pitch.
    h = _act(_transpose(rotation.frames), rotation.parent.fields)
    tensors = {}
    for i, j, d, t in rotation.periodic.exchanges:
        tensors.setdefault((i, j, tuple(d)), []).append(t)
    if not tensors:
        raise ValueError("A spiral pitch requires exchange bonds")
    bonds = {key: np.sum(rows, axis=0, dtype=np.longdouble).astype(float)
             for key, rows in tensors.items()}
    i, j, shifts = map(np.asarray, zip(*bonds))
    t = np.array(list(bonds.values()))
    axis = rotation.cross
    for (a, b, d), bond in bonds.items():
        reverse = bonds.get((b, a, tuple(-np.array(d))))
        if reverse is None or not np.allclose(bond, reverse.T, rtol=0.,
                                                atol=1.e-12*np.max(abs(bond))):
            raise ValueError("Pitch derivatives require reciprocal directed exchanges")
    if (np.any(np.max(abs(t @ axis-axis @ t), axis=(1,2)) > 1.e-12*np.max(abs(t), axis=(1,2)))
            or np.any(np.max(abs(h @ axis), axis=1) > 1.e-12*np.max(abs(h), axis=1))):
        raise ValueError("Pitch optimization requires continuous rotation symmetry about the axis")
    return i, j, shifts, t, h


class _Branch:
    """Classical stationary reference cell and its derivatives in primitive turns."""

    def __init__(self, rotation, z, spin):
        self.dim = rotation.dim
        self.S = spin
        self.grid = rotation.grid
        self.size = int(np.prod(self.grid))
        z = np.asarray(z)
        self.n = n = len(z)
        # At one site fix the common azimuth. All other angles, including
        # canting and relative phases within the reference cell, may relax.
        x = z @ rotation.cross.T
        lengths = np.linalg.norm(x, axis=1)
        anchor = lengths.argmax()
        if lengths[anchor] < 1.e-10:
            raise ValueError("An axial order does not select a spiral pitch")
        axial = lengths < 1.e-8
        x[axial] = np.cross(z[axial], np.eye(3)[np.argmin(abs(z[axial]), axis=1)])
        x /= np.linalg.norm(x, axis=1)[:, None]
        self.frame = r = np.stack([x, np.cross(z, x), z], axis=2)
        self.free = np.arange(2*n) != 2*anchor

        self.i, self.j, shifts, t, h = _bonds(rotation)
        self.steps = 2*np.pi*shifts[:, :self.dim]
        half = np.array(self.grid)//2
        self.offset = (shifts+half) % self.grid - half
        axis = rotation.cross
        self.h = _act(_transpose(r), h)
        self.J = _transpose(r[self.i]) @ t @ r[self.j]
        self.J1 = _transpose(r[self.i]) @ (t @ axis) @ r[self.j]
        self.J2 = _transpose(r[self.i]) @ (t @ axis @ axis) @ r[self.j]
        self._classical()

    def sum_sites(self, values):
        out = np.zeros((self.n,) + values.shape[1:])
        np.add.at(out, self.i, values)
        return out

    def longitudinal(self, j, h):
        return h[:, 2] - self.S*self.sum_sites(j[:, 2, 2])

    def torque(self, j, h):
        return self.S*(self.S*self.sum_sites(j[:, :2, 2])-h[:, :2])

    def relax(self, source):
        rhs = source.reshape((2*self.n, -1))
        x = np.zeros_like(rhs)
        x[self.free] = np.linalg.solve(self.internal, -rhs[self.free])
        return x.reshape(source.shape)

    def _classical(self):
        n, s, d = self.n, self.S, self.steps
        self.scale = s**2*np.max(self.sum_sites(np.max(abs(self.J), axis=(1,2)))) + s*np.max(abs(self.h))
        self.reference_gradient = self.torque(self.J, self.h)
        self.pitch_gradient = .5*s**2*self.J1[:, 2, 2] @ d
        # H = classical Hessian in the reference spin tangents, B its
        # mixed derivative. The artificial pinning never enters this step.
        h = np.zeros((n, n, 2, 2))
        np.add.at(h, (self.i,self.j), s**2*self.J[:, :2, :2])
        h = h.transpose(0,2,1,3).reshape(2*n, 2*n)
        h.flat[::2*n+1] += s*np.repeat(self.longitudinal(self.J, self.h), 2)
        self.internal = h[np.ix_(self.free, self.free)]
        self.mixed = s**2*self.sum_sites(self.J1[:, :2, 2, None]*d[:, None, :])
        self.bare = .5*s**2*(d.T*self.J2[:, 2, 2]) @ d

    def prepare(self):
        if np.max(abs(self.reference_gradient)) > 1.e-8*self.scale:
            raise ValueError("Nonstationary order. Relax the reference spins at the classical pitch")
        norm = self.S**2*(np.max(abs(self.J), axis=(1,2)) @ abs(self.steps))
        if np.any(abs(self.pitch_gradient) > 1.e-8*norm):
            raise ValueError(f"Nonstationary classical pitch (primitive gradient {self.pitch_gradient})")
        _positive(self.internal, self.scale, "reference-cell stiffness")
        self.tangent = self.relax(self.mixed)
        k = self.bare + self.mixed.reshape(2*self.n, -1).T @ self.tangent.reshape(2*self.n, -1)
        self.stiffness = .5*(k+k.T)
        norm = .5*self.S**2*(self.steps.T*np.max(abs(self.J2), axis=(1,2))) @ self.steps
        _positive(self.stiffness, np.max(abs(norm)), "relaxed pitch stiffness")

    def first(self, w):
        a = _generator(self.tangent @ w)
        b = (self.steps @ w)[:, None, None]
        return b*self.J1 - a[self.i] @ self.J + self.J @ a[self.j], -_act(a, self.h)

    def second(self, w, *, pitch_gradient=False):
        # Differentiate exp(-A_i t) J U(t) exp(A_j t) twice, then solve
        # for the reference-cell acceleration from the differentiated torque.
        a = _generator(self.tangent @ w)
        ai, aj = a[self.i], a[self.j]
        b = (self.steps @ w)[:, None, None]

        def derivative(j, j1, j2):
            return (ai @ ai @ j - 2*ai @ j @ aj + j @ aj @ aj
                    + 2*b*(j1 @ aj - ai @ j1) + b*b*j2)

        j = derivative(self.J, self.J1, self.J2)
        h = _act(a @ a, self.h)
        accel = _generator(self.relax(self.torque(j,h)))
        if pitch_gradient:
            # The partial pitch gradient is already the relaxed gradient
            # along this branch. L^3 = -L for a unit rotation axis.
            third = derivative(self.J1, self.J2, -self.J1)
            third += self.J1 @ accel[self.j] - accel[self.i] @ self.J1
            return .5*self.S**2*third[:, 2, 2] @ self.steps
        j += self.J @ accel[self.j] - accel[self.i] @ self.J
        return j, h - _act(accel, self.h)

    def phases(self, points):
        return np.exp(2j*np.pi*((points / self.grid) @ self.offset.T))

    def fourier(self, phase, tensors):
        m = tensors.shape[1]
        out = np.zeros((len(phase), self.n, m, self.n, m), complex)
        for i,j,p,t in zip(self.i, self.j, phase.T, tensors):
            out[:,i,:,j,:] += p[:,None,None]*t
        return out.reshape(len(phase), m*self.n, m*self.n)

    def kernel(self, phase, j, h, eta=0.):
        m = self.S*self.fourier(phase, j[:, :2, :2])
        diagonal = np.arange(2*self.n)
        m[:, diagonal, diagonal] += np.repeat(self.longitudinal(j,h)+self.S*eta, 2)
        return m


def _harmonic(branch, first, eta, second):
    """Vacuum derivatives in canonical transverse spin coordinates."""
    n, dim = branch.n, branch.dim
    eye = np.eye(dim)
    derivatives = list(first)
    if second:
        diagonal = [branch.second(w) for w in eye]
        for i in range(dim):
            for j in range(i+1):
                if i == j:
                    derivatives.append(diagonal[i])
                else:
                    both = branch.second(eye[i]+eye[j])
                    derivatives.append(tuple(.5*(a-b-c) for a,b,c in
                                             zip(both, diagonal[i], diagonal[j])))
    metric = np.kron(np.eye(n), [[0,1j],[-1j,0]])
    total = np.zeros(len(derivatives))
    mixing = np.zeros((dim, dim))
    block = min(4096, max(1, 2**17 // (n*n+len(branch.i))))
    for start in range(0, branch.size, block):
        indices = np.arange(start, min(branch.size, start+block))
        phase = branch.phases(np.array(np.unravel_index(indices, branch.grid)).T)
        m = branch.kernel(phase, branch.J, branch.h, eta)
        try:
            c = np.linalg.cholesky(m)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular harmonic modes. Check order and pinning") from exc
        # M = C C†. U† M U = |E|, U† metric U = sign(E).
        e, w = np.linalg.eigh(_transpose(c.conj()) @ metric @ c)
        if np.any(e[:, n] <= 0) or np.any(e[:, n-1] >= 0):
            raise ValueError("Unresolved harmonic zero. Check pinning")
        u = metric @ c @ w / np.sqrt(abs(e))[:, None, :]
        plus = u[:, :, n:]
        if second:
            minus = _transpose(u[:, :, :n].conj())
            denom = e[:, None, n:]-e[:, :n, None]
            pairs = []
        for i, derivative in enumerate(derivatives):
            v = branch.kernel(phase, *derivative) @ plus
            total[i] += np.sum(plus.conj()*v).real
            if second and i < dim:
                pairs.append(minus @ v)
                for j in range(i+1):
                    mixing[i,j] += np.sum(pairs[j].conj()*pairs[i]/denom).real
    # Normal ordering subtracts half the sum of the longitudinal fields.
    total = .5*(total/branch.size - [branch.longitudinal(*d).sum() for d in derivatives])
    curvature = None
    if second:
        lower = np.tril_indices(dim)
        curvature = np.empty_like(mixing)
        curvature[lower] = total[dim:] - mixing[lower]/branch.size
        curvature[lower[::-1]] = curvature[lower]
    return total[:dim], curvature


def _interaction(calc, branch, first, harmonic):
    """Hellmann-Feynman derivative through S^0 on the classical branch."""
    state = calc._get_state()
    z, r = np.asarray(calc.order), branch.frame
    u = _act(_transpose(r), calc.site_averages().spin-branch.S*z)
    total = np.zeros(branch.dim)
    # Site-resolved spin blocks in the periodic frame have neither basis
    # phases nor moment tensors. Do not shift to the laboratory sectors.
    axes = [r[branch.i] @ dj @ _transpose(r[branch.j]) for dj, _ in first]
    for index in np.ndindex(branch.grid):
        origin = not any(index)
        tt, ll, tl, bragg = state.static_structure_factor(index, (0.,0.,0.), origin, True, False)
        connected = (tt+ll+tl).reshape(branch.n, 3, branch.n, 3)
        pairs = connected[branch.i, :, branch.j, :]
        phase = branch.phases(np.array(index))
        for a, dj in enumerate(axes):
            total[a] += np.einsum("b,bij,bij->", phase.conj(), dj, pairs).real
        if origin:
            # Extract u_z+v_z from the longitudinal elastic weight. Unknown
            # transverse one-point terms cancel by differentiated stationarity.
            elastic = bragg.real.reshape(branch.n, 3, branch.n, 3)/branch.size
            zz = np.einsum("ia,iaib,ib->i", z, elastic, z)
            longitudinal = (zz-branch.S**2-u[:,2]**2)/(2*branch.S)
    total *= .5/branch.size
    for a, (dj,dh) in enumerate(first):
        total[a] += .5*np.einsum("bi,bij,bj->", u[branch.i], dj, u[branch.j])
        total[a] -= branch.longitudinal(dj,dh) @ longitudinal
    return total-harmonic


def quantum_pitch(calc, order):
    if type(order) is not int or order not in (1, 2):
        raise ValueError("Use order=1 or order=2 for the quantum pitch")
    if calc._spiral is None or calc._spiral.policy != "exact":
        raise ValueError("Specify a rotating_frame model and spiral_q='exact'")
    settings = calc.settings
    if calc.kbt or settings.get("statistics", "quantum") != "quantum":
        raise ValueError("Quantum pitch requires quantum statistics at zero temperature")
    if "self_consistent" in settings:
        raise ValueError("Quantum pitch requires a strict expansion without self-consistency")
    if order == 2 and (settings.get("linear") or settings["diagrams"] == "number_conserving"):
        raise ValueError("Order 2 requires nonlinear spin waves with the full interactions")
    branch = _Branch(calc._spiral, calc.order, settings["spin"])
    branch.prepare()
    scan = calc.zero_modes()
    if scan.unstable:
        raise ValueError(f"Negative bare stiffness at grid index {scan.minimum_index}")
    if scan.points:
        pin = calc.pinning*branch.S**2
        if pin <= 256*np.finfo(float).eps*branch.scale:
            raise ValueError("Zero modes need a resolved positive pinning. Specify pinning or pinning='auto'")
        if order == 2 and pin < np.sqrt(np.finfo(float).eps)*branch.scale:
            warnings.warn("Very weak pinning can cause severe cancellation in the second pitch "
                          "shift. Check convergence with larger fields and grids.",
                          RuntimeWarning, stacklevel=3)
    first = [branch.first(w) for w in np.eye(branch.dim)]
    gradient, curvature = _harmonic(branch, first, calc.pinning, order == 2)
    k = branch.stiffness
    s1 = np.linalg.solve(k, -gradient)
    frame = calc._spiral.spec.frame
    convert = (calc.basis @ np.linalg.inv(calc.frame(frame)))[:branch.dim]
    q0 = calc.requested_q
    shift_1 = s1 @ convert
    q = q0+shift_1
    shift_2 = interaction = None
    if order == 2:
        interaction = _interaction(calc, branch, first, gradient)
        third = branch.second(s1, pitch_gradient=True)
        s2 = np.linalg.solve(k, -interaction-curvature @ s1-.5*third)
        shift_2 = s2 @ convert
        if s2 @ k @ s2 >= s1 @ k @ s1 and np.max(abs(s2)) > np.sqrt(np.finfo(float).eps):
            warnings.warn("Second pitch shift is at least as large as the first in the stiffness "
                          "metric. Check the expansion, grid and pinning.", RuntimeWarning, stacklevel=3)
        q += shift_2
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite pitch expansion. Check the stability, stiffness and pinning")
    return pitch_data(q0, shift_1, shift_2, q, frame, calc.pinning, k,
                      gradient, curvature, interaction)


def minimize_pitch(model, spin, tol, max_iter):
    """Joint local minimization by damped Newton steps in spin tangent planes."""
    from ._rotation import _basis, transform

    if spin is None:
        spin = .5 if model.spin is None else model.spin
    if not np.isfinite(spin) or spin <= 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Supply finite positive spin and tol")
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not len(model.order):
        raise ValueError("Supply the reference order for a local pitch search")
    parent = model.parent
    parent.spin = spin
    spec = model.rotation
    dim = parent.cell.dim
    # Measure pitch steps in radians so they have the same scale as spin steps.
    convert = (parent.cell.reciprocal @ np.linalg.inv(_basis(parent, spec.frame)))[:dim]/(2*np.pi)
    trial = parent.rotating_frame(q=spec.q, axis=spec.axis, frame=spec.frame)
    for step in range(max_iter+1):
        z = np.asarray(trial.order)
        b = _Branch(transform(trial), z, spin)
        g = np.r_[b.pitch_gradient/(2*np.pi), b.reference_gradient.ravel()[b.free]]
        if np.max(abs(g)) <= tol*b.scale:
            b.prepare()
            return trial
        if step == max_iter:
            break
        mixed = b.mixed.reshape(2*b.n, dim)[b.free]/(2*np.pi)
        h = np.block([[b.bare/(2*np.pi)**2, mixed.T], [mixed, b.internal]])
        eigenvalues, vectors = np.linalg.eigh(h)
        # Shift indefinite Hessians to obtain a descent direction. Limit
        # the step to keep the search local and retract onto each sphere.
        shift = max(0., 1.e-8*b.scale-eigenvalues[0])
        dx = -vectors @ ((vectors.T @ g)/(eigenvalues+shift))
        dx *= min(1., .5/np.max(abs(dx)))
        ds = np.zeros((b.n, 2))
        ds.ravel()[b.free] = dx[dim:]
        dz = _act(b.frame[:, :, :2], ds)
        q = np.array(trial.rotation.q)
        energy = trial.energy(spin=spin)
        alpha = 1.
        for _ in range(40):
            candidate = parent.rotating_frame(q=q+alpha*(dx[:dim] @ convert),
                                              axis=spec.axis, frame=spec.frame)
            new = z + alpha*dz
            candidate.order = new/np.linalg.norm(new, axis=1)[:,None]
            change = candidate.energy(spin=spin)-energy
            if change <= 1.e-4*alpha*(dx @ g) + 16*np.finfo(float).eps*b.n*b.scale:
                trial = candidate
                break
            alpha *= .5
        else:
            raise ValueError("Classical pitch line search failed. Check the starting pitch and order")
    raise ValueError("Classical pitch did not converge. Check the seed, tol or max_iter")
