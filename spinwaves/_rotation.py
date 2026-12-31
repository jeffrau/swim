"""Single-axis rotating frames. The native solver sees an ordinary periodic model."""
from dataclasses import dataclass
from fractions import Fraction
import math
import warnings

import numpy as np

from .native import models


_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class rotation:
    q: tuple
    axis: tuple
    frame: str


def _vector(x, name, dim=3):
    x = np.asarray(x)
    if x.shape not in ((dim,), (3,)) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite real {name} vector")
    return np.pad(x.astype(float), (0, 3-len(x)))


def _basis(model, name):
    if name == "hkl":
        return 2*np.pi*np.eye(3) if model.hkl is None else model.hkl
    if name == "primitive":
        return model.cell.reciprocal
    if name == "cartesian":
        return np.eye(3)
    if name == "inverse_angstrom":
        if model.angstrom is None:
            raise ValueError("Specify angstrom_per_unit for inverse_angstrom")
        return model.angstrom*np.eye(3)
    raise ValueError("Use hkl, primitive, cartesian or inverse_angstrom for the spiral pitch")


def rotate(model, q, axis, frame):
    if isinstance(model, spiral_model):
        raise ValueError("Nested rotating frames are unsupported")
    _basis(model, frame)
    n = _vector(axis, "axis")
    if not np.any(n):
        raise ValueError("Supply a nonzero rotation axis")
    n /= max(abs(n))
    n /= np.linalg.norm(n)
    spec = rotation(tuple(_vector(q, "q", model.cell.dim)), tuple(n), frame)
    return spiral_model(model, spec)


class spiral_model(models().spin_model):
    """Parent data and a translation law. Transform a fresh copy after each edit."""

    def __init__(self, source, spec):
        super().__init__(source.cell, fields=source.fields,
                         order=source.order if len(source.order) else None)
        self.spin = source.spin
        for i, j, d, tensor in source.exchanges:
            self.add_exchange(i, j, d, tensor, reverse=False)
        if hasattr(source, "_symmetry"):
            self._symmetry = source._symmetry
        self._rotation = spec

    @property
    def rotation(self):
        return self._rotation

    @property
    def parent(self):
        """Independent copy of the input model without the translation law."""
        return super().copy()

    @property
    def exchanges(self):
        # Older GLC converters copy these attributes by duck typing. A bare
        # list of bonds cannot carry the boundary and measurement convention.
        raise ValueError("Cannot export a rotating frame as ordinary exchanges. "
                         "Use spiral.parent.exchanges for the original Hamiltonian.")

    def copy(self):
        return spiral_model(self.parent, self.rotation)

    def supercell(self, *args, **kwargs):
        raise ValueError("Apply supercell to the parent before defining a rotating frame")

    def _fixed(self, options):
        if options.get("dipolar"):
            raise ValueError("Ewald dipoles are unsupported in a rotating frame")
        return transform(self).periodic

    def energy(self, order=None, **options):
        """Classical energy per reference cell at the requested pitch."""
        return self._fixed(options).energy(order, **options)

    def minimize(self, order=None, **options):
        """Relax the reference cell at the requested pitch."""
        return self._fixed(options).minimize(order, **options)

    def minimize_pitch(self, *, spin=None, tol=1.e-10, max_iter=1000):
        """Return a new spiral at a local classical pitch and order minimum.

        Start from the supplied pitch and reference order. Keep the axis
        fixed. This tests the uniform reference cell and pitch curvature.
        Check the other momenta separately with calculation.zero_modes().
        """
        from ._pitch import minimize_pitch
        return minimize_pitch(self, spin, tol, max_iter)

    def order_at(self, cell):
        """Unit directions in a translated cell at the requested pitch."""
        if not len(self.order):
            raise ValueError("Supply a reference order")
        return self.order @ transform(self).at(cell).T


def _turn(v):
    """Reduce a rational turn before the trigonometric calls, even for long links."""
    t = v % 1
    if t > Fraction(1, 2):
        t -= 1
    if t == 0:
        return 1., 0.
    if t == Fraction(1, 2):
        return -1., 0.
    if abs(t) == Fraction(1, 4):
        return 0., float(4*t)
    angle = 2*math.pi*float(t)
    return math.cos(angle), math.sin(angle)


def _resolve(u, length, nearest):
    # Use the same lift for equivalent inputs before resolving an exact tie.
    lift = math.ceil(u-.5)
    v = u-lift
    x = v*length
    # Account for a few ulps in the change of reciprocal coordinates.
    half = round(2*x)/2
    if abs(x-half) <= 16*_EPS*max(1., abs(x)):
        x = half
    if nearest or x == round(x):
        t = Fraction(round(x), length)
    elif abs(x) == length/2:
        t = Fraction(1 if x > 0 else -1, 2)
    else:
        t = Fraction(float(v))
    return t, lift+float(t)


def _check(original, error, label, axis):
    scale = np.max(abs(original))
    worst = np.unravel_index(np.argmax(abs(error)), error.shape)
    if abs(error[worst]) > 128*_EPS*scale:
        entry = tuple(map(int, worst))
        raise ValueError(f"Rotation along primitive axis {axis+1} breaks {label} "
                         f"at entry {entry} (difference {error[worst]:.6g})")


class transform:
    def __init__(self, model, grid=(1,1,1), policy="exact"):
        self.parent = parent = model.parent
        self.spec = spec = model.rotation
        cell = parent.cell
        self.grid = grid
        self.policy = policy
        self.frames = np.asarray(cell.frames)
        self.sites = np.asarray(cell.sites)
        self.dim = cell.dim
        a = _basis(parent, spec.frame)
        q = np.asarray(spec.q)
        # Only translations in periodic directions generate rotations.
        u = q.copy() if spec.frame == "primitive" else (q @ a) @ cell.vectors.T / (2*np.pi)
        primitive = np.zeros(3)
        primitive[:self.dim] = u[:self.dim]
        if not np.isfinite(primitive).all():
            raise ValueError("Invalid spiral propagation vector")
        turns, rounded = zip(*(_resolve(ui, n, policy == "nearest")
                               for ui, n in zip(primitive, grid)))
        self.turns = turns
        self.active = any(turns)
        self.effective = q.copy()
        if policy == "nearest" and np.any(rounded != primitive):
            self.effective += ((rounded - primitive) @ cell.reciprocal) @ np.linalg.inv(a)
        self.wave = np.asarray(turns, float) @ cell.reciprocal
        x, y, z = spec.axis
        self.cross = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        parallel = np.outer(spec.axis, spec.axis)
        transverse = np.eye(3)-parallel
        self.projectors = [(0, parallel)]
        if all((2*t).denominator == 1 for t in turns):
            # +k and -k coincide. Coherent sum, including their interference.
            self.projectors.append((1, transverse))
        else:
            self.projectors.extend((m, (transverse-1j*m*self.cross)/2) for m in (1,-1))
        self.periodic = self._prepare() if self.active else parent

    def metadata(self):
        return dict(requested_q=self.spec.q, effective_q=self.effective.tolist(),
                    axis=self.spec.axis, frame=self.spec.frame, spiral_q=self.policy)

    def check_order(self, model, spin):
        # Changing pitch can introduce a torque. Only Gamma is needed for
        # the gradient. The usual grid solver checks the mode energies.
        test = model.stability(q=[0,0,0], spin=spin, vectors=False)
        scale = np.max(abs(model.fields))*spin
        scale += sum(np.max(abs(t)) for _,_,_,t in model.exchanges)*spin**2
        if test.max_torque > 1.e-9*scale:
            warnings.warn(f"Nonstationary reference order at spiral pitch {self.effective}. "
                          f"Maximum torque {test.max_torque:.6g}. Check the order or "
                          "use order='minimize' at this pitch.", RuntimeWarning, stacklevel=3)

    def at(self, cell):
        d = _vector(cell, "cell", self.dim)
        if np.any(d != np.rint(d)) or np.any(d[self.dim:] != 0):
            raise ValueError("Use integer cell translations along periodic directions")
        c, s = _turn(sum(int(i)*t for i, t in zip(d, self.turns)))
        return np.eye(3) + s*self.cross + (1.-c)*(self.cross @ self.cross)

    def _prepare(self):
        parent = self.parent
        fields = np.einsum("nji,nj->ni", self.frames, parent.fields)
        bonds = {}
        for i, j, shift, tensor in parent.exchanges:
            key = (i, j, tuple(map(int, shift)))
            bonds.setdefault(key, []).append(tensor)
        sums = {key: np.asarray(values, np.longdouble).sum(axis=0).astype(float)
                for key, values in bonds.items()}
        for a, t in enumerate(self.turns):
            if not t:
                continue
            # In 3D, commuting with a turn other than 0 or pi is equivalent
            # to commuting with the generator, even for a very small pitch.
            generator = self.at(np.eye(3)[a]) if (2*t).denominator == 1 else self.cross
            for (i,j,d), tensor in sums.items():
                _check(tensor, tensor @ generator - generator @ tensor,
                       f"exchange {i} -> {j} at shift {d}", a)
            for i, h in enumerate(fields):
                _check(h, self.cross @ h, f"effective field on site {i}", a)
        # The native spectrum normally applies the frames before returning
        # site blocks. Keep spins here so even singular g can act AFTER U_R.
        cell = parent.cell
        bare = models().unit_cell(cell.vectors, sites=self.sites, hkl_basis=parent.hkl,
                                 angstrom_per_unit=parent.angstrom)
        periodic = models().spin_model(bare, fields=fields,
                                       order=parent.order if len(parent.order) else None)
        periodic.spin = parent.spin
        for (i,j,d), tensor in sums.items():
            periodic.add_exchange(i,j,d,tensor @ self.at(d), reverse=False)
        return periodic

    def sectors(self, moments=True, drive=None, q=None, continuous=False):
        """Return shift, site vertices. For a drive retain only its active harmonics."""
        for m, projector in self.projectors:
            blocks = (self.frames @ projector if moments else
                      np.broadcast_to(projector, self.frames.shape))
            if m and moments and not continuous and np.all(
                    abs(blocks) <= 16*_EPS*(abs(self.frames) @ abs(projector))):
                continue
            if drive is not None:
                contracted = drive.conj() @ blocks
                bounds = abs(drive) @ abs(self.frames) @ abs(projector)
                if np.all(abs(contracted) <= 16*_EPS*bounds):
                    continue
            if continuous:
                yield m*self.wave, blocks
                continue
            turns = [m*t*n for t, n in zip(self.turns, self.grid)]
            for axis, t in enumerate(turns):
                if t.denominator != 1:
                    where = "" if q is None else f" at Q={np.asarray(q)}"
                    raise ValueError(f"Missing rotating momentum Q - ({m})k{where} on grid "
                                     f"{self.grid}: axis {axis+1} requires a shift of {float(t):g} "
                                     "steps. Choose a compatible grid or spiral_q='nearest'.")
            yield np.asarray(turns, np.int64), blocks

    def vertex(self, blocks, q):
        """Sum sites with phases at the full physical Q."""
        phases = np.exp(-1j*(self.sites @ q))
        return (phases[:,None,None]*blocks).transpose(1,0,2).reshape(3,-1)

    @staticmethod
    def project_sites(raw, blocks):
        # Two 3x3 matrices per site pair avoid a dense block-diagonal
        # multiplication cubic in the number of sites.
        n = len(blocks)
        pairs = raw.reshape(*raw.shape[:-2],n,3,n,3).swapaxes(-3,-2)
        data = blocks[:,None] @ pairs @ blocks.conj().swapaxes(-1,-2)
        return data.swapaxes(-3,-2).reshape(raw.shape)

    def correlation(self, solve, iq, q, direction, options, sites, moments, drive=None):
        parts = None
        for shift, blocks in list(self.sectors(moments, drive, q)):
            vertex = None if sites else self.vertex(blocks, q)
            raw = solve((iq-shift) % self.grid, direction, *options)
            if parts is None:
                parts = [np.zeros_like(x) if sites or not x.size else np.zeros(x.shape[:-2]+(3,3), complex)
                         for x in raw]
            for y, x in zip(parts, raw):
                if x.size:
                    y += self.project_sites(x, blocks) if sites else vertex @ x @ vertex.conj().T
        if parts is None:  # magnetically silent drive
            parts = [np.zeros((len(options[0]),3,3), complex) for _ in range(3)]
        return parts

    def modes(self, solve, q, direction):
        rows = []
        for shift, blocks in self.sectors(continuous=True):
            rows.append(solve(q-shift, direction, self.vertex(blocks, q)))
        *bands, equal = zip(*rows)
        return tuple(np.concatenate(v) for v in bands) + (sum(equal),)

    def spectrum(self, k, sectors, solve, diagnostics):
        # Work on reduced indices. The ordinary reducer applies the full Q
        # phase, neutron and form factors once after summing the site blocks.
        total = None
        rows = []
        for shift, blocks in sectors:
            raw, dos, modes = solve(tuple((k-shift) % self.grid))
            projected = self.project_sites(raw, blocks)
            if total is None:
                total = projected
            else:
                total += projected
            if diagnostics:
                rows.append((dos, modes))
        if not diagnostics:
            return total, np.empty(0), {}
        dos, modes = zip(*rows)
        joined = {key: np.concatenate([row[key] for row in modes])
                  for key in ("en0","sigma_re","sigma_im")}
        joined["en2_min"] = min(row["en2_min"] for row in modes)
        joined["en2_max"] = max(row["en2_max"] for row in modes)
        return total, np.stack(dos), joined
