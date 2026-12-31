"""Fourier modes of a periodic order, with cell phases exp(i q.R)."""
from dataclasses import dataclass
import numpy as np

from .native import grid_size, models, _array


@dataclass
class order_spectrum:
    level: str
    q: np.ndarray
    hkl: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray | None
    axes: np.ndarray | None
    torque: np.ndarray | None
    _model: object
    nambu: np.ndarray | None = None
    _rotating: bool = False

    @property
    def minimum(self):
        return self.eigenvalues.min()

    @property
    def minima(self):
        """hkl of every sampled minimum, including symmetry partners."""
        scale = np.max(abs(self.eigenvalues))
        return self.hkl[self.eigenvalues[..., 0] <= self.minimum + 1.e-10*scale]

    @property
    def max_torque(self):
        return None if self.torque is None else np.max(np.linalg.norm(self.torque, axis=-1))

    def _vectors(self):
        if self.eigenvectors is None:
            raise ValueError("Run with vectors=True to retain eigenvectors")
        return self.eigenvectors

    @property
    def matrix(self):
        """Hermitian matrix in the coordinates of the row eigenvectors."""
        v = self._vectors()
        return (v.swapaxes(-1,-2)*self.eigenvalues[...,None,:]) @ v.conj()

    @property
    def distortions(self):
        """Spin amplitudes in solver axes, ending in (mode, site, xyz)."""
        v = self._vectors()
        if self.axes is None:
            return v.reshape(*v.shape[:-1], -1, 3)
        n = len(self.axes)//2
        return v[..., :n, None]*self.axes[:n] + v[..., n:, None]*self.axes[n:]

    @property
    def moments(self):
        """Corresponding Cartesian moment amplitudes, including each site's g tensor."""
        return np.einsum("nij,...nj->...ni", self._model.cell.frames, self.distortions)

    def sectors(self, index=(), *, operations=()):
        """Decompose spin amplitudes by the Hamiltonian's unitary little group.

        Supply a grid index tuple for a scan. Each sector contains all copies
        of one representation. The order may break these parent symmetries.
        """
        from .symmetry import _explicit
        from .native import describe
        q = self.q[index]
        if q.shape != (3,):
            raise ValueError("Choose one momentum with index=(...)")
        m = self._model
        if self._rotating or hasattr(m, "_rotation"):
            raise ValueError("Little-group sectors are unsupported for a rotating frame")
        d = m.cell.dim
        k = np.zeros(3)
        k[:d] = m.cell.vectors @ q / (2*np.pi)
        k -= np.rint(k)
        group = _explicit(describe(m, False), operations=operations).little_group(k, 1.e-7)
        return _sectors(k, group, self.distortions[index])

    def project(self, patterns):
        """Squared overlap with a span of spin patterns in solver axes, one weight per mode."""
        x = self.distortions
        p = np.asarray(patterns, dtype=complex)
        if p.ndim not in (2,3) or p.shape[-2:] != x.shape[-2:] or not p.size or not np.isfinite(p).all():
            raise ValueError("Supply one or more finite (sites, 3) spin patterns")
        p = p.reshape(-1, x.shape[-2]*3)
        _, s, basis = np.linalg.svd(p, full_matrices=False)
        if not s[0]:
            raise ValueError("Zero spin pattern")
        basis = basis[s > s[0]*1.e-12]
        return np.sum(abs(x.reshape(*x.shape[:-2], -1) @ basis.conj().T)**2, axis=-1)


def _spectrum(model, level, grid, spin, threads, vectors, dipolar, ewald_lambda, ewald_cutoff,
              approach, q, frame):
    source = model
    if hasattr(model, "_rotation"):
        if level != "classical":
            raise ValueError("Use the parent model for a Luttinger–Tisza search")
        model = model._fixed(dict(dipolar=dipolar))
    dim = model.cell.dim
    hkl = model.hkl_basis if model.hkl_basis is not None else 2*np.pi*np.eye(3)
    if q is None:
        if frame != "hkl":
            raise ValueError("Specify q when choosing a momentum frame")
        size = grid_size(32 if grid is None else grid, dim)
        shape = size[:dim]
        points = None
    else:
        if grid is not None:
            raise ValueError("Supply either q or grid")
        basis = {"hkl": hkl, "primitive": model.cell.reciprocal, "cartesian": np.eye(3)}
        if frame not in basis:
            raise ValueError("Use hkl, primitive or cartesian")
        q = np.asarray(q)
        if not q.size or q.shape[-1:] not in ((dim,), (3,)) or q.dtype.kind not in "iuf" or not np.isfinite(q).all():
            raise ValueError("Supply finite momentum vectors")
        shape = q.shape[:-1]
        points = q.reshape(-1,q.shape[-1]) @ basis[frame][:q.shape[-1]]
        size = (1,1,1)
    if type(vectors) is not bool or type(dipolar) is not bool:
        raise ValueError("Use booleans for vectors and dipolar")
    direction = np.zeros(3) if approach is None else _array(approach, (3,))
    lt = level == "luttinger_tisza"
    q, e, v, axes, torque = models().order_spectrum(
        model, lt, size, spin, threads, dipolar, 0. if ewald_lambda is None else ewald_lambda,
        ewald_cutoff, vectors, direction, points)
    q = q.reshape(shape+(3,))
    bands = e.shape[-1]
    return order_spectrum(level, q, q @ np.linalg.inv(hkl), e.reshape(shape+(bands,)),
                          v.reshape(shape+(bands,bands)) if vectors else None,
                          None if lt else axes, None if lt else torque, source)


def luttinger_tisza(model, q=None, *, grid=None, frame="hkl", threads=1, vectors=True, dipolar=False,
                    ewald_lambda=None, ewald_cutoff=8, approach=None):
    """Zero-field exchange eigenvalues. Minima are candidates subject to site-length constraints."""
    return _spectrum(model.copy(), "luttinger_tisza", grid, 1., threads, vectors, dipolar,
                     ewald_lambda, ewald_cutoff, approach, q, frame)


def luttinger_tisza_minimum(model, *, grid=16, starts=8, threads=1):
    """Refine up to starts sampled minima on the finite-range reciprocal torus.

    Returns one candidate, with all bands and spins at that momentum.
    A finite starting grid cannot guarantee a global minimum.
    """
    from scipy.optimize import minimize, root
    if hasattr(model, "_rotation"):
        raise ValueError("Use the parent model for a Luttinger–Tisza search")
    if type(starts) is not int or starts < 1:
        raise ValueError("Use a positive number of starts")
    m = model.copy()
    scan = luttinger_tisza(m, grid=grid, vectors=False, threads=threads)
    values = scan.eigenvalues[...,0]
    mask = np.ones(values.shape, dtype=bool)
    for i in range(values.ndim):
        mask &= (values <= np.roll(values, 1, i)) & (values <= np.roll(values, -1, i))
    seeds = np.argwhere(mask)[np.argsort(values[mask], kind="stable")[:starts]]
    size = np.array(values.shape)
    basis = m.cell.reciprocal[:len(size)]
    energy = scan.minimum
    best = seeds[0] / size
    scale = np.max(np.abs(scan.eigenvalues)) or 1.

    def evaluate(k, vectors=False):
        return models().order_spectrum(m, True, (1,1,1), 1., 1, False, 0., 8, vectors,
                                       np.zeros(3), (k @ basis)[None,:])

    def objective(k):
        return evaluate(k)[1][0,0]/scale

    # Cross zone faces freely. A grid-centred simplex also explores both
    # sides of stationary high-symmetry points where a gradient can vanish.
    for seed in seeds:
        k = seed / size
        simplex = k + np.vstack((np.zeros(len(k)), np.diag(.5/size)))
        res = minimize(objective, k, method="Nelder-Mead",
                       options=dict(initial_simplex=simplex, xatol=1.e-11, fatol=1.e-14,
                                    maxiter=1000))
        if not res.success:
            raise RuntimeError("Continuous minimization failed: " + res.message)
        if res.fun*scale < energy - 16*np.finfo(float).eps*scale:
            best, energy = res.x, res.fun*scale
    # Energy loses momentum resolution quadratically near a minimum. Polish
    # the stationary point using the Hellmann-Feynman derivative in primitive
    # coordinates. Accept only a nearby improvement, including at degeneracy.
    bonds = m.exchanges
    if bonds:
        i, j, delta, tensor = map(np.asarray, zip(*bonds))
        shifts = delta[:,:len(size)]

        def gradient(k):
            u = evaluate(k, True)[2][0].reshape(-1,3)
            amplitude = np.einsum("bi,bij,bj->b", u[i].conj(), tensor, u[j])
            phase = np.exp(2j*np.pi*(shifts @ k))
            return (-2*np.pi/scale)*((amplitude*phase).imag @ shifts)

        refined = root(gradient, best, tol=1.e-12).x
        if (np.all(np.abs(refined-best)*size < .5) and
                np.linalg.norm(gradient(refined)) < np.linalg.norm(gradient(best)) and
                objective(refined) <= energy/scale + 32*np.finfo(float).eps):
            best = refined
    return luttinger_tisza(m, best % 1., frame="primitive")


def stability(model, order=None, *, q=None, grid=None, frame="hkl", spin=None, threads=1, vectors=True,
              dipolar=False, ewald_lambda=None, ewald_cutoff=8, approach=None):
    """Classical angular Hessian of the energy per cell. Test stationarity via max_torque."""
    if spin is None:
        spin = model.spin if model.spin is not None else .5
    m = model.copy()
    if order is not None:
        m.order = order
    if not len(m.order):
        raise ValueError("Supply an order or set model.order")
    return _spectrum(m, "classical", grid, spin, threads, vectors, dipolar,
                     ewald_lambda, ewald_cutoff, approach, q, frame)


@dataclass
class symmetry_sector:
    dimension: int
    multiplicity: int
    basis: np.ndarray
    weights: np.ndarray
    characters: np.ndarray
    operations: tuple


def _sectors(k, operations, modes):
    # Work in the full spin space. Restricting the representation to
    # transverse spins would discard operations broken by the chosen order.
    n = modes.shape[-2]
    group = tuple(operations)
    actions = np.zeros((len(group), 3*n, 3*n), complex)
    for a, op in zip(actions, group):
        for i, (site, u) in enumerate(zip(op.sites, op.spin)):
            j = site.site
            phase = np.exp(-2j*np.pi*(k @ site.shift))
            a[3*j:3*j+3, 3*i:3*i+3] = phase*u
    adjoint = actions.conj().transpose(0,2,1)
    if not np.allclose(adjoint @ actions, np.eye(3*n), atol=2.e-7):
        raise ValueError("Site actions must be unitary in the supplied cell")
    # Average each group element over conjugation. The resulting operators
    # span the centre of the represented algebra, including for nonsymmorphic
    # phases. Their joint eigenspaces are the isotypic components.
    blocks = [np.eye(3*n, dtype=complex)]
    for a in actions:
        center = np.mean(actions @ a @ adjoint, axis=0)
        for hermitian in ((center+center.conj().T)/2, (center-center.conj().T)/(2j)):
            parts = []
            for b in blocks:
                e, u = np.linalg.eigh(b.conj().T @ hermitian @ b)
                cuts = np.flatnonzero(np.diff(e)>1.e-6)+1
                parts.extend(np.split(b @ u, cuts, axis=1) if len(cuts) else [b])
            blocks = parts
    result = []
    for b in blocks:
        character = np.trace(b.conj().T @ actions @ b, axis1=1, axis2=2)
        copies = np.sqrt(np.mean(abs(character)**2))
        count = round(copies)
        if (not count or abs(copies-count)>1.e-6 or b.shape[1]%count or
                not np.allclose(actions @ b, b @ (b.conj().T @ actions @ b), atol=1.e-6)):
            raise ValueError("Cannot resolve symmetry sectors. Check the group and site actions.")
        weights = np.sum(abs(modes.reshape(len(modes),-1) @ b.conj())**2,axis=1)
        result.append(symmetry_sector(b.shape[1]//count, count, b.T.reshape(-1,n,3),
                                      weights, character/count, group))
    return tuple(result)
