"""Crystallographic model construction. The native extension loads on first use."""
from copy import copy
from functools import wraps
from types import SimpleNamespace

import numpy as np

from ._constraints import bond as _bond, moment as _moment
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
    result.spin = model.spin
    for i, link in enumerate(layout.links):
        result.add_exchange(link.i, link.j, link.shift, exchanges[i % len(exchanges)][3], reverse=False)
    if hasattr(model,"_symmetry"):
        geometry, axes = model._symmetry
        result._symmetry = (geometry, None if axes is None else axes[parent])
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


def _matrix_input(tensor, form):
    if form == "spherical":
        return cartesian(tensor)
    if np.iscomplexobj(tensor):
        raise ValueError("Expected a real Cartesian tensor")
    return _array(tensor, (3,3))


def _validate(basis, matrix, inspection, supplied, form):
    allowed = basis.evaluate(basis.project(matrix))
    scale = np.max(np.abs(matrix))
    if scale and np.linalg.norm((matrix - allowed)/scale) > 1.e-10 * np.linalg.norm(matrix/scale):
        raise inspection.violation(np.asarray(supplied, dtype=complex if form == "spherical" else float))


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
    _layout = None

    @aliases(angstrom="angstrom_per_unit")
    def __init__(self, dimension, number, *, origin=(0, 0, 0), orientation=None,
                 acute=False, spin_axes=None, angstrom_per_unit=None, **params):
        self._data = _lib().crystal(dimension, number, params,
                                    np.eye(3) if orientation is None else orientation,
                                    origin, acute, np.eye(3) if spin_axes is None else spin_axes)
        self.angstrom_per_unit = angstrom_per_unit
        self._g = []
        self._full_g = {}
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
        if self._full_g and len(self._full_g)==len(self.sites):
            return np.stack([self._full_g[i] for i in range(len(self._full_g))])
        frames = np.asarray(self._data.moments(self._g)).reshape(-1, 3, 3)
        for site, frame in self._full_g.items():
            frames[site] = frame
        return frames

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
        """Append an orbit. Supply g coefficients or a symmetry-checked 3 by 3 moment tensor."""
        first = len(self.sites)
        trial = copy(self)
        trial._data = self._data._with_orbit(_lib().seed(letter, xyz, doublet or "", local_axes))
        basis = trial.moment_basis(first, spin_basis=spin_basis, form=form)
        frames = {}
        if g is not None and not isinstance(g, dict) and np.ndim(g) == 2:
            matrix = _matrix_input(g, form)
            u = trial._data.spin_axes
            if spin_basis == "local":
                axes = trial.sites[first].axes
                lab = _lib()._transform(axes.T, matrix, axes.T)
                matrix = lab @ u
            else:
                lab = matrix @ u.T
            _validate(trial._data.moment(first), lab, basis, g, form)
            # Transport the actual permitted reference, including structural
            # zeros. Projection is used only for the membership test.
            frames[first] = matrix.copy()
            for op in trial.operations:
                k = op.sites[first].site
                if k not in frames:
                    axial = op.r if np.linalg.det(op.r) > 0 else -op.r
                    frames[k] = _lib()._transform(axial, matrix, op.spin[first])
            values = []
        else:
            values = [] if g is None else _values(basis, g)
            if values and (spin_basis != "solver" or form is not None):
                values = trial._data.moment(first).project(basis.evaluate(values))
        if self._layout is not None:
            self._layout = self._layout.appended(trial._data)
        self._data = trial._data
        self._g.append(values)
        self._full_g.update(frames)
        return tuple(range(first, len(self.sites)))

    def moment_basis(self, site, *, spin_basis="solver", form=None):
        """Independent moment coefficients. Evaluated matrices retain lab coordinates."""
        native = self._data.moment(site, spin_basis, form)
        ref = self.sites[site]
        seed = self.orbits[ref.orbit]
        wyckoff = self.info.position(seed.letter)
        title = f"Site {site}, Wyckoff {wyckoff.multiplicity}{seed.letter}"
        if seed.doublet:
            title += f", doublet {seed.doublet}"
        local = spin_basis == "local"
        axes = (ref.axes, ref.axes) if local else (np.eye(3), self._data.spin_axes.T)
        return _moment(native, axes, spherical if form == "spherical" else None, local, title)

    @aliases(a="i", b="j")
    def bond(self, i, j, shift=(0, 0, 0), *, spin_basis="solver", form=None):
        """Choose independent components. Evaluated tensors retain solver coordinates."""
        orbit = self._data.exchange(_lib().bond(i, j, shift), spin_basis, form)
        axes = None
        if spin_basis == "local":
            axes = self._export_axes("local")[[i, j]]
        return _bond(orbit, axes, spherical if form == "spherical" else None, spin_basis == "local")

    @aliases(a="i", b="j", values="coefficients")
    def add_exchange(self, i, j, shift=(0, 0, 0), *, coefficients=None, tensor=None,
                     spin_basis="solver", form=None):
        """Expand one allowed bond from independent coefficients or a full 3 by 3 tensor."""
        return self._add_tensor(i, j, shift, coefficients, tensor, spin_basis, form)

    def add_single_ion(self, i, tensor=None, *, coefficients=None, spin_basis="solver", form=None):
        """Add S_i^T K S_i on a symmetry orbit. Use bond(i, i).basis for coefficients of K."""
        return self._add_tensor(i, i, (0, 0, 0), coefficients, tensor, spin_basis, form, single_ion=True)

    def _add_tensor(self, i, j, shift, coefficients, tensor, spin_basis, form, single_ion=False):
        if (coefficients is None) == (tensor is None):
            raise ValueError("Supply either coefficients or tensor")
        orbit = self.bond(i, j, shift, spin_basis=spin_basis, form=form)
        if tensor is None:
            matrices = orbit.evaluate(_values(orbit.basis, coefficients))
        else:
            supplied = tensor
            tensor = _matrix_input(tensor, form)
            if spin_basis == "local":
                axes = self._export_axes("local")
                tensor = _lib()._transform(axes[i].T, tensor, axes[j].T)
            # Check in the original basis, even for nearly aligned local frames.
            basis = orbit.basis if form is None and spin_basis == "solver" else self.bond(i, j, shift).basis
            _validate(basis, tensor, orbit, supplied, form)
            # Preserve exact entries, including structural zeros, on the reference bond.
            matrices = [member.transform(tensor) for member in orbit.members]
        if any(_key(item.link) in self._exchange for item in orbit.members):
            raise ValueError("An equivalent exchange is already present")
        for member, matrix in zip(orbit.members, matrices):
            if single_ion:
                matrix = matrix + matrix.T
            self._exchange[_key(member.link)] = member.link, matrix
        return orbit

    def _export_axes(self, spin_basis):
        if spin_basis == "solver":
            return None
        if spin_basis != "local":
            raise ValueError('Use spin_basis="solver" or "local"')
        return np.array([s.axes for s in self.sites]).reshape(-1, 3, 3) @ self._data.spin_axes

    @property
    def input_transform(self):
        """Integer rows taking the parent translations to the original input cell."""
        return np.eye(3,dtype=int) if self._layout is None else self._layout.transform

    @property
    def input_sites(self):
        """Parent site corresponding to each site in the exported input cell."""
        if self._layout is None:
            return np.arange(len(self.sites))
        return np.array([s.site for s in self._layout.sites])

    def _cell(self, hkl, axes, primitive=False):
        frames = self.frames if axes is None else self.frames @ axes.transpose(0, 2, 1)
        vectors = self.vectors
        positions = self.positions
        if self._layout is not None and not primitive:
            images = self.input_sites
            offsets = np.array([s.shift for s in self._layout.sites])
            frames = frames[images]
            positions = positions[images] + offsets
            vectors = self.input_transform @ vectors
        return models().unit_cell(vectors[:self.info.dimension],
                                  sites=positions @ self.vectors, frames=frames,
                                  angstrom=self.angstrom, hkl=self._hkl if hkl is None else hkl)

    @_export_keywords
    def unit_cell(self, *, hkl_basis=None, spin_basis="solver", primitive=False):
        """Export the cell, optionally with custom reciprocal rows and local spin axes."""
        return self._cell(hkl_basis, self._export_axes(spin_basis), primitive)

    @_export_keywords
    def model(self, *, fields=None, order=None, hkl_basis=None, spin_basis="solver", primitive=False):
        """Export in the original cell, or use primitive=True for a recovered parent."""
        axes = self._export_axes(spin_basis)
        m = models().spin_model(self._cell(hkl_basis, axes, primitive), fields=fields, order=order)
        links, tensors = [], []
        for link, j in self._exchange.values():
            if axes is not None:
                j = _lib()._transform(axes[link.a], j, axes[link.b])
            links.append(link)
            tensors.append(j)
        if self._layout is not None and not primitive:
            links = self._layout.expand(links)
        for i, link in enumerate(links):
            m.add_exchange(link.a, link.b, link.shift, tensors[i % len(tensors)])
        # Store the declaration, never the fit or a copy of the Hamiltonian.
        # A subsequent edit must still pass all tensor and translation checks.
        if any(seed.doublet for seed in self.orbits):
            local = axes if primitive or axes is None else axes[self.input_sites]
            m._symmetry = (self._data, local)
        return m

    def detect(self, *, fields=None, order=None, tolerance=1.e-7):
        """Find Hamiltonian symmetries and ordered domains in the exported cell."""
        if self._layout is not None:
            model = self.model(fields=fields,order=order)
            return self._layout.detect(_explicit(describe(model,False),order),tolerance)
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
        return h.detect(tolerance)

    domain_orbit = detect


def _explicit(info, order=None, operations=()):
    a = np.array(indices(info, "a"), dtype=float)
    # The solver pads unused directions for Ewald. Layer heights are Cartesian.
    a[info["dim"]:] = np.eye(3)[info["dim"]:]
    return _lib().hamiltonian(info["dim"], a, np.asarray(info["sites"]) @ np.linalg.inv(a),
                               info["frames"], info["fields"], [] if order is None else order,
                               info["exchanges"], [], operations)


def _doublet_fit(model, order, doublets, kramers, spin_axes, tolerance):
    geometry, axes = getattr(model, "_symmetry", (None, None))
    if spin_axes is None:
        spin_axes = np.eye(3) if geometry is None else geometry.spin_axes
    u = _array(spin_axes, (3,3))
    if kramers is not None and not isinstance(kramers, (bool,np.bool_)):
        raise ValueError("Use kramers=True or False")
    hints = {}
    if isinstance(doublets, dict):
        for site,key in doublets.items():
            if isinstance(site,(bool,np.bool_)) or not isinstance(site,(int,np.integer)):
                raise ValueError("Use integer input sites for doublets")
            if key is not None and (not isinstance(key,str) or not key):
                raise ValueError("Specify a doublet name or None for an ordinary spin")
            hints[int(site)] = key or ""
    elif doublets is not None and not (isinstance(doublets,str) and doublets == "auto"):
        raise ValueError('Use doublets="auto" or a site mapping such as doublets={0: "Eg"}')
    info = describe(model, False)
    if axes is not None:
        if len(axes) != len(info["sites"]):
            raise ValueError("The number of sites has changed since the local basis was declared")
        # Convert a local export back to the declared solver gauge, including
        # both ends of every directed link. The field is already in the lab.
        info["frames"] = info["frames"] @ axes
        for edge in info["exchanges"]:
            a,b,d,t = edge
            edge[3] = _lib()._transform(axes[a].T,t,axes[b].T)
        if order is not None and len(order):
            order = np.einsum("nji,nj->ni",axes,_array(order,(len(axes),3)))
    h = _explicit(info, order if order is not None and len(order) else None)
    fit = h.recover_doublets(u,tolerance,hints,kramers,doublets is None,geometry)
    return fit,h,axes


def detect(model, *, order=None, tolerance=1.e-7, doublets=None, kramers=None, spin_axes=None):
    """Find Hamiltonian operations, translations and ordered domain representatives.

    Use doublets="auto" to search the catalogue, or doublets={0: "Eg"}
    to select the representation of the orbit containing input site 0.
    """
    if isinstance(model,crystal):
        if doublets is None and kramers is None and spin_axes is None:
            return model.detect(order=order,tolerance=tolerance)
        model = model.model()
    if order is None and len(model.order):
        order = model.order
    if doublets is not None or kramers is not None or hasattr(model,"_symmetry"):
        fit,h,axes = _doublet_fit(model,order,doublets,kramers,spin_axes,tolerance)
        if axes is not None:
            return fit._detect_local(h,tolerance,axes)
        return fit.detect(h,tolerance)
    if spin_axes is not None:
        raise ValueError('For a doublet search with spin_axes, specify doublets="auto"')
    try:
        return _explicit(describe(model, False), order).detect(tolerance)
    except ValueError as exc:
        if "Singular moment" in str(exc):
            raise ValueError(f'{exc}. For doublets try doublets="auto".') from None
        raise


domain_orbit = detect


def recover(model, *, spin_axes=None, tolerance=1.e-8, doublets=None, kramers=None):
    """Recover an editable parent crystal from explicit positions, frames and bonds.

    The fit ignores fields and order. Reapply them to model() in the original
    site indexing. Use model(primitive=True) for the chemical cell. A plain
    model assumes ordinary spins. doublets="auto" searches the catalogue,
    doublets={0: "Eg"} selects one orbit, and kramers filters the choices.
    Ambiguous assignments raise ValueError. No arbitrary spin gauges are fitted.
    """
    c = crystal.__new__(crystal)
    declared = doublets is not None or kramers is not None or hasattr(model,"_symmetry")
    if declared:
        fit,_,_ = _doublet_fit(model,None,doublets,kramers,spin_axes,tolerance)
        u = fit.parent.spin_axes
    else:
        u = np.eye(3) if spin_axes is None else _array(spin_axes,(3,3))
        fit = _explicit(describe(model, False)).recover_parent(u, tolerance)
    c._data = fit.parent
    if not np.array_equal(fit.transform,np.eye(3)):
        c._layout = fit
    c._hkl, c.angstrom = model.hkl, model.angstrom
    c._g, c._exchange, c._full_g = [], {}, {}
    frames = fit.frames
    if declared:
        c._full_g = dict(enumerate(frames))
        c._g = [[] for orbit in c.orbits]
    else:
        for orbit in c.orbits:
            first = min(v.site for v in orbit.members)
            c._g.append(c._data.moment(first).project(frames[first] @ u.T))
    edges = {}
    for i, j, d, matrix in fit.exchanges:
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
            if declared:
                # The full directed table already passed the spatial and
                # time-reversal tests. Retain even small input components.
                c._exchange[_key(bond)] = bond, matrix
            else:
                basis = c._data.exchange(bond).basis
                c.add_exchange(i, j, d, coefficients=basis.project(matrix))
    return c
