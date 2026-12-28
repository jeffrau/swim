"""Crystallographic model construction. The native extension loads on first use."""
from functools import wraps
from types import SimpleNamespace

import numpy as np

from ._keywords import aliases, rename
from .native import _array, _extension, describe, models
from ._spectra import indices


def _lib():
    return _extension("_swim_symmetry")


def _supercell(model, transform, q, axis, full_output):
    """Called by spin_model.supercell. q follows the model's hkl convention."""
    if (transform is None) == (q is None):
        raise ValueError("Supply either integer repeats, a transform matrix or q")
    cell = model.cell
    d = cell.dim
    vectors = 2*np.pi*np.linalg.inv(cell.reciprocal).T
    vectors[:d] = cell.vectors
    if not len(cell.sites):
        raise ValueError("A supercell requires at least one site")
    t = np.eye(3, dtype=np.int32)
    waves = []
    if q is not None:
        if np.iscomplexobj(q):
            raise ValueError("Expected real q")
        k = np.atleast_2d(np.asarray(q, dtype=float))
        if k.ndim != 2 or k.shape[1] not in (d, 3) or not len(k) or not np.isfinite(k).all():
            raise ValueError("Supply one hkl wavevector or an array of wavevectors")
        k = np.pad(k, ((0, 0), (0, 3-k.shape[1])))
        cartesian = k if cell.hkl_basis is None else k @ cell.hkl_basis / (2*np.pi)
        waves = cartesian @ vectors.T
    else:
        a = np.asarray(transform)
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all() or np.any(a != np.rint(a)) or (
                np.any(a < -2147483647) or np.any(a > 2147483647)):
            raise ValueError("Use an integer supercell transform")
        if a.ndim == 1:
            if np.any(a < 1):
                raise ValueError("Use positive repeats")
            a = np.diag(a)
        if a.shape not in ((d, d), (3, 3)):
            raise ValueError("Use one repeat or one matrix row per lattice axis")
        t[:len(a), :len(a)] = a

    order = model.order
    if axis is not None:
        if len(waves) != 1 or not len(order):
            raise ValueError("A spiral axis requires one q and an existing order")
        if np.iscomplexobj(axis):
            raise ValueError("Use a real rotation axis")
        axis = _array(axis, (3,))
    lib = _lib()
    exchanges = model.exchanges
    links = [lib.bond(i, j, shift) for i, j, shift, _ in exchanges]
    layout = lib.supercell(d, vectors, cell.sites @ np.linalg.inv(vectors), links,
                           waves, t, 2147483647)
    copies = len(layout.translations)
    parent = np.tile(np.arange(len(cell.sites)), copies)
    new_cell = models().unit_cell(layout.vectors[:d], sites=layout.positions @ layout.vectors,
                                  frames=cell.frames[parent], angstrom_per_unit=cell.angstrom_per_unit,
                                  hkl_basis=cell.hkl_basis)
    if axis is not None:
        rotations = np.asarray(lib.spiral_rotations(layout.phases, axis))
        order = (order @ rotations.transpose(0,2,1)).reshape(-1,3)
    else:
        order = order[parent] if len(order) else None
    result = models().spin_model(new_cell, fields=model.fields[parent], order=order)
    for i, link in enumerate(layout.links):
        result.add_exchange(link.i, link.j, link.shift, exchanges[i % len(exchanges)][3], reverse=False)
    if not full_output:
        return result
    return SimpleNamespace(model=result, transform=layout.transform, parent=parent,
                           translations=np.asarray(layout.translations), offsets=np.asarray(layout.offsets),
                           phases=np.asarray(layout.phases))


def catalogue(number, *, dimension=3):
    """Standard setting, independent lattice parameters and Wyckoff positions."""
    return _lib().catalogue(dimension, number)


def space_group(number, **kwargs):
    """Create a three-dimensional crystal in the standard setting."""
    return crystal(3, number, **kwargs)


def layer_group(number, **kwargs):
    """Create a two-dimensional crystal. Layer heights are never wrapped."""
    return crystal(2, number, **kwargs)


def spherical(tensor):
    """Signed ladder-operator coefficients. Rows (+,-,z), columns (-,+,z)."""
    if np.iscomplexobj(tensor):
        raise ValueError("Expected a real Cartesian tensor")
    return _lib().spherical(_array(tensor, (3, 3)))


def cartesian(tensor):
    """Convert a physical spherical coefficient matrix to a real Cartesian tensor."""
    a = np.asarray(tensor, dtype=complex)
    if a.shape != (3, 3) or not np.isfinite(a).all():
        raise ValueError("Expected a finite 3 by 3 spherical matrix")
    return _lib().cartesian(a)


def exchange_basis(*, form="cartesian", left=None, right=None):
    """Unconstrained exchange in independent row triads, with tensors in the input axes."""
    def triad(x):
        return np.eye(3) if x is None else _array(x, (3, 3))
    return _lib().exchange_basis(form, triad(left), triad(right))


def _values(basis, values):
    if isinstance(values, dict):
        extra = set(values).difference(basis.labels)
        if extra:
            raise ValueError(f"Unexpected coefficients {sorted(extra)}. Choose from {basis.labels}")
        values = [values.get(k, 0.) for k in basis.labels]
    if np.iscomplexobj(values):
        raise ValueError("Use independent real coefficients, including im_ entries where allowed")
    return _array(values, (len(basis.labels),)).tolist()


def _key(link):
    a, b, d = link.a, link.b, tuple(link.shift)
    return min((a, b, d), (b, a, tuple(-link.shift)))


def _export_keywords(function):
    @wraps(function)
    def export(*args, **kwargs):
        if "local" in kwargs:
            kwargs["local"] = "local" if kwargs["local"] else "solver"
        return function(*args, **rename(kwargs, {"local": "spin_basis", "hkl": "hkl_basis"}))
    return export


class crystal:
    """Primitive model with conventional Wyckoff coordinates and zero-based sites."""
    @aliases(angstrom="angstrom_per_unit")
    def __init__(self, dimension, number, *, origin=(0, 0, 0), orientation=None,
                 acute=False, spin_axes=None, angstrom_per_unit=None, **params):
        self._data = _lib().crystal(dimension, number, params,
                                    np.eye(3) if orientation is None else orientation,
                                    origin, acute, np.eye(3) if spin_axes is None else spin_axes)
        self.angstrom_per_unit = angstrom_per_unit
        self._g = []
        self._exchange = {}
        self._hkl = 2*np.pi*np.linalg.inv(self.conventional).T

    @property
    def angstrom(self):
        return self.angstrom_per_unit

    @angstrom.setter
    def angstrom(self, value):
        self.angstrom_per_unit = value

    @property
    def info(self):
        return self._data.info

    @property
    def vectors(self):
        return self._data.vectors

    @property
    def conventional(self):
        return self._data.conventional

    @property
    def from_conventional(self):
        return self._data.from_conventional

    @property
    def operations(self):
        return self._data.operations

    @property
    def sites(self):
        return self._data.sites

    @property
    def orbits(self):
        return self._data.orbits

    @property
    def frames(self):
        return np.asarray(self._data.moments(self._g)).reshape(-1, 3, 3)

    @property
    def fractional_positions(self):
        return np.asarray([s.position for s in self.sites]).reshape(-1, 3)

    positions = fractional_positions

    def expand(self, letter, xyz=(0., 0., 0.)):
        """Return the primitive positions and integer offsets for one Wyckoff seed."""
        return self._data.expand(_lib().seed(letter, xyz))

    @aliases(axes="local_axes")
    def add_orbit(self, letter, xyz=(0., 0., 0.), *, doublet=None, local_axes=None, g=None,
                  spin_basis="solver", form=None):
        """Append an orbit. spin_basis and form specify the input g coefficients."""
        old = self.orbits
        first = len(self.sites)
        self._data.set_orbits(old + [_lib().seed(letter, xyz, doublet or "", local_axes)])
        try:
            basis = self.moment_basis(first, spin_basis=spin_basis, form=form)
            values = [] if g is None else _values(basis, g)
            if values and (spin_basis != "solver" or form is not None):
                values = self.moment_basis(first).project(basis.evaluate(values))
        except Exception:
            self._data.set_orbits(old)
            raise
        self._g.append(values)
        return tuple(range(first, len(self.sites)))

    def moment_basis(self, site, *, spin_basis="solver", form=None):
        """Independent moment coefficients. Evaluated matrices retain lab coordinates."""
        return self._data.moment(site, spin_basis, form)

    @aliases(a="i", b="j")
    def bond(self, i, j, shift=(0, 0, 0), *, spin_basis="solver", form=None):
        """Choose independent components. Evaluated tensors retain solver coordinates."""
        return self._data.exchange(_lib().bond(i, j, shift), spin_basis, form)

    @aliases(a="i", b="j", values="coefficients")
    def add_exchange(self, i, j, shift=(0, 0, 0), *, coefficients=None, tensor=None,
                     spin_basis="solver", form=None):
        """Expand one allowed bond from independent coefficients or a full 3 by 3 tensor."""
        if (coefficients is None) == (tensor is None):
            raise ValueError("Supply either coefficients or tensor")
        orbit = self.bond(i, j, shift, spin_basis=spin_basis, form=form)
        if tensor is None:
            matrices = orbit.evaluate(_values(orbit.basis, coefficients))
        else:
            if form == "spherical":
                tensor = cartesian(tensor)
            else:
                if np.iscomplexobj(tensor):
                    raise ValueError("Expected a real Cartesian tensor")
                tensor = _array(tensor, (3, 3))
            if spin_basis == "local":
                axes = self._export_axes("local")
                tensor = _lib()._transform(axes[i].T, tensor, axes[j].T)
            # Check in the original basis, even for nearly aligned local frames.
            basis = orbit.basis if form is None and spin_basis == "solver" else self.bond(i, j, shift).basis
            allowed = basis.evaluate(basis.project(tensor))
            scale = np.max(np.abs(tensor))
            if scale and np.linalg.norm((tensor - allowed)/scale) > 1.e-10 * np.linalg.norm(tensor/scale):
                raise ValueError("Exchange tensor violates the symmetry of this bond")
            # Preserve exact entries, including structural zeros, on the reference bond.
            matrices = [member.transform(tensor) for member in orbit.members]
        if any(_key(item.link) in self._exchange for item in orbit.members):
            raise ValueError("An equivalent exchange is already present")
        for member, matrix in zip(orbit.members, matrices):
            self._exchange[_key(member.link)] = member.link, matrix
        return orbit

    def _export_axes(self, spin_basis):
        if spin_basis == "solver":
            return None
        if spin_basis != "local":
            raise ValueError('Use spin_basis="solver" or "local"')
        return np.array([s.axes for s in self.sites]).reshape(-1, 3, 3) @ self._data.spin_axes

    def _cell(self, hkl, axes):
        frames = self.frames if axes is None else self.frames @ axes.transpose(0, 2, 1)
        return models().unit_cell(self.vectors[:self.info.dimension],
                                  sites=self.positions @ self.vectors, frames=frames,
                                  angstrom=self.angstrom, hkl=self._hkl if hkl is None else hkl)

    @_export_keywords
    def unit_cell(self, *, hkl_basis=None, spin_basis="solver"):
        """Export the cell, optionally with custom reciprocal rows and local spin axes."""
        return self._cell(hkl_basis, self._export_axes(spin_basis))

    @_export_keywords
    def model(self, *, fields=None, order=None, hkl_basis=None, spin_basis="solver"):
        """Export in solver or local spin axes. Supply order in the chosen axes."""
        axes = self._export_axes(spin_basis)
        m = models().spin_model(self._cell(hkl_basis, axes), fields=fields, order=order)
        transform = _lib()._transform if axes is not None else None
        for link, j in self._exchange.values():
            if transform is not None:
                j = transform(axes[link.a], j, axes[link.b])
            m.add_exchange(link.a, link.b, link.shift, j)
        return m

    def domain_orbit(self, *, fields=None, order=None, tolerance=1.e-7):
        """Search the expanded Hamiltonian with its declared site actions."""
        n = len(self.sites)
        bonds = []
        for link, j in self._exchange.values():
            bonds.append((link.a, link.b, link.shift, j))
            if link.a != link.b or np.any(link.shift):
                bonds.append((link.b, link.a, -link.shift, j.T))
        h = _lib().hamiltonian(self.info.dimension, self.vectors, self.positions, self.frames,
                               [] if fields is None else _array(fields, (n, 3)),
                               [] if order is None else _array(order, (n, 3)), bonds,
                               [v.time for v in self.sites], self.operations)
        return h.domain_orbit(tolerance)


def _explicit(info, order=None, operations=()):
    a = np.array(indices(info, "a"), dtype=float)
    # The solver pads unused directions for Ewald. Layer heights are Cartesian.
    a[info["dim"]:] = np.eye(3)[info["dim"]:]
    return _lib().hamiltonian(info["dim"], a, np.asarray(info["sites"]) @ np.linalg.inv(a),
                               info["frames"], info["fields"], [] if order is None else order,
                               info["exchanges"], [], operations)


def domain_orbit(model, *, order=None, tolerance=1.e-7):
    """Hamiltonian operations, translations and indices of domain representatives."""
    if order is None and len(model.order):
        order = model.order
    return _explicit(describe(model, False), order).domain_orbit(tolerance)


def recover(model, *, spin_axes=None, tolerance=1.e-8):
    """Find a compatible standard setting in the given basis, preserving site labels.

    Fields and order are independent of the crystallographic constraints.
    Supply them when exporting the new model. Doublets require explicit seeds.
    """
    u = np.eye(3) if spin_axes is None else _array(spin_axes, (3, 3))
    c = crystal.__new__(crystal)
    c._data = _explicit(describe(model, False)).recover(u, tolerance)
    c._hkl, c.angstrom = model.hkl, model.angstrom
    c._g, c._exchange = [], {}
    for i, orbit in enumerate(c.orbits):
        first = min(v.site for v in orbit.members)
        c._g.append(c.moment_basis(first).project(model.cell.frames[first] @ u.T))
    edges = {}
    for i, j, d, matrix in model.exchanges:
        key = (i, j, tuple(d))
        edges[key] = edges.get(key, 0.) + matrix
    for (i, j, d), matrix in edges.items():
        if not np.any(matrix):
            continue
        reverse = edges.get((j, i, tuple(-np.asarray(d))))
        if reverse is None or np.linalg.norm(reverse-matrix.T) > tolerance*np.linalg.norm(matrix):
            raise ValueError("Recovery requires paired directed exchanges")
        bond = _lib().bond(i, j, d)
        if _key(bond) not in c._exchange:
            basis = c._data.exchange(bond).basis
            c.add_exchange(i, j, d, coefficients=basis.project(matrix))
    return c
