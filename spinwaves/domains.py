"""Candidate spatial symmetries of the Hamiltonian, before choosing its ordered domain."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ._spectra import indices


@dataclass(frozen=True, eq=False)
class domain:
    """A spatial domain with unit spins in the local frames of its magnetic cell."""
    rotation: np.ndarray
    translation: np.ndarray
    cell: object
    order: np.ndarray

    @property
    def moments(self):
        """Cartesian moment vectors per unit spin, in the order of cell.sites."""
        return np.einsum("nij,nj->ni", self.cell.frames, self.order)


def rotations(info, *, order=None, cell=None, model=None, tolerance=1e-7):
    """Find point operations, or the distinct ordered domains if a cell is requested."""
    from .symmetry import _explicit, detect
    try:
        if hasattr(model, "_symmetry"):
            # The ordered state may have changed during preparation. Use the
            # declared spin actions with that order, in the input basis.
            result = detect(model, order=[] if order is None else order, tolerance=tolerance)
        else:
            result = _explicit(info, order).detect(tolerance)
    except ImportError:
        return _reference_rotations(info, order=order, cell=cell, tolerance=tolerance)
    operations = result.operations
    if order is None:
        return np.asarray([m.rotation for m in operations])
    reps = result.representatives
    if cell is None:
        return np.asarray([operations[i].rotation for i in reps])
    a = np.asarray(indices(info, "a"))
    inv = np.linalg.inv(a)
    frames = np.asarray(info["frames"])

    def close(x, y):
        return np.allclose(x, y, rtol=0., atol=tolerance)

    def orientation(i):
        op = operations[i]
        r, shift = op.rotation.copy(), op.translation.copy()
        target = np.asarray([s.site for s in op.sites])
        spin = np.asarray(op.spin)
        directions = np.einsum("nij,nj->ni", spin, order)
        # Keep the input site indexing when the magnetic lattice maps to itself.
        # Otherwise several images can coincide modulo the *old* translations.
        vectors = cell.vectors @ r.T
        transform = vectors @ inv
        if close(r, np.eye(3)):
            oriented, directions = cell, order.copy()
        elif close(transform, transform.round()) and len(np.unique(target)) == len(frames):
            oriented = cell
            directions = directions[np.argsort(target)]
        else:
            oriented = type(cell)(vectors, sites=cell.sites @ r.T + shift,
                                  frames=frames[target], angstrom=cell.angstrom, hkl=cell.hkl)
        for x in (r, shift, directions):
            x.setflags(write=False)
        return domain(r, shift, oriented, directions)

    return tuple(orientation(i) for i in reps)


def _reference_rotations(info, *, order=None, cell=None, tolerance=1e-7):
    import spglib

    a = np.asarray(indices(info, "a"))
    inv = np.linalg.inv(a)
    dim = info["dim"]
    pos = np.asarray(info["sites"]) @ inv
    frames = np.asarray(info["frames"])
    if np.linalg.matrix_rank(frames).min() < 3:
        raise ValueError("Singular moment frames require explicit domain calculations")
    field = np.einsum("nij,ni->nj", frames, info["fields"])

    # Only the point set is reduced. A magnetic supercell can hide rotations,
    # while the smaller geometric cell can have spurious symmetries. Validate
    # the actual Hamiltonian in the original basis, in the original lab axes.
    primitive = spglib.standardize_cell((a, pos, np.ones(len(pos), dtype=int)),
                                       to_primitive=True, no_idealize=True, symprec=tolerance)
    ops = None if primitive is None else spglib.get_symmetry(primitive, symprec=tolerance)
    if ops is None:
        raise ValueError("No crystal symmetries found")

    bonds = defaultdict(lambda: np.zeros((3, 3)))
    for i, j, d, matrix in info["exchanges"]:
        bonds[i, j, tuple(d)] += matrix
    bonds = {key: m for key, m in bonds.items() if np.any(m)}
    # A translated endpoint can map to a different basis site and spin
    # frame than its representative in the zero cell.
    points = {(i, (0, 0, 0)): i for i in range(len(pos))}
    edges = []
    for (i, j, d), matrix in bonds.items():
        endpoint = points.setdefault((j, d), len(points))
        edges.append((i, endpoint, matrix))
    source = np.array([i for i, d in points])
    coords = pos[source] + np.array([d for i, d in points])

    def close(x, y):
        return np.allclose(x, y, rtol=0., atol=tolerance)

    def matches(images, axial, ordered):
        delta = images[:, None] - pos[None]
        shift = np.zeros_like(delta)
        shift[..., :dim] = np.rint(delta[..., :dim])
        distances = np.linalg.norm((delta - shift) @ a, axis=-1)
        target = distances.argmin(axis=1)
        rows = np.arange(len(images))
        if np.any(distances[rows, target] > tolerance):
            return None
        offset = shift[rows, target].astype(np.int64)
        spin = np.linalg.solve(frames[target], axial @ frames[source])
        if (not close(spin @ spin.transpose(0, 2, 1), np.eye(3))
                or not close(np.linalg.det(spin), 1)
                or not close((spin @ field[source, :, None])[..., 0], field[target])):
            return None
        if ordered and not close((spin @ order[source, :, None])[..., 0], order[target]):
            return None
        for i, j, matrix in edges:
            image = target[i], target[j], tuple(offset[j] - offset[i])
            if image not in bonds or not close(spin[i] @ matrix @ spin[j].T, bonds[image]):
                return None
        return target[:len(pos)].copy(), spin[:len(pos)].copy()

    def translation(t, ordered):
        t = t.copy()
        t[:dim] -= np.rint(t[:dim])
        return (np.linalg.norm(t @ a) <= tolerance
                or matches(coords + t, np.eye(3), ordered) is not None)

    def mapping(r, ordered):
        transform = a @ r.T @ inv
        # Every image of a translated source cell follows from the reference
        # cell if each rotated translation generator preserves all decorations.
        if not all(translation(t, ordered) for t in transform[:dim]):
            return None
        images = (coords - pos[0]) @ transform
        axial = np.linalg.det(r) * r
        for anchor in pos:
            match = matches(images + anchor, axial, ordered)
            if match is not None:
                return (*match, (anchor - pos[0] @ transform) @ a)

    valid, mappings = [], []
    basis = primitive[0].T
    for r in basis @ ops["rotations"] @ np.linalg.inv(basis):
        if any(close(r, s) for s in valid):
            continue
        match = mapping(r, False)
        if match is not None:
            valid.append(r)
            if cell is not None:
                mappings.append(match)
    if order is None:
        return np.asarray(valid)

    # Searching all allowed origins in mapping() identifies orders related
    # by a chemical translation. Two operations give the same orientation
    # exactly when their relative operation lies in this stabilizer.
    stabilizer = np.asarray([r for r in valid if mapping(r, True) is not None])

    def equivalent(a, b):
        return np.any(np.all(np.abs(stabilizer - a.T @ b) <= tolerance, axis=(1, 2)))

    # Start at the reference domain and prefer proper rotations and simple
    # permutations of the lab axes when there are several representatives.
    def preference(r):
        return (not close(r, np.eye(3)), np.linalg.det(r) < 0,
                np.count_nonzero(r < -tolerance), -round(np.trace(r), 8),
                tuple(r.round(8).flat))

    reps = []
    for i in sorted(range(len(valid)), key=lambda i: preference(valid[i])):
        if not any(equivalent(valid[j], valid[i]) for j in reps):
            reps.append(i)
    if cell is None:
        return np.asarray([valid[i] for i in reps])

    def orientation(i):
        r = valid[i]
        target, spin, shift = mappings[i]
        directions = np.einsum("nij,nj->ni", spin, order)
        # Keep the input site indexing when the magnetic lattice maps to itself.
        # Otherwise several images can coincide modulo the *old* translations.
        vectors = cell.vectors @ r.T
        transform = vectors @ inv
        if close(r, np.eye(3)):
            oriented, directions = cell, order.copy()
        elif close(transform, transform.round()) and len(np.unique(target)) == len(pos):
            oriented = cell
            directions = directions[np.argsort(target)]
        else:
            oriented = type(cell)(vectors, sites=cell.sites @ r.T + shift,
                                  frames=frames[target], angstrom=cell.angstrom, hkl=cell.hkl)
        for x in (r, shift, directions):
            x.setflags(write=False)
        return domain(r, shift, oriented, directions)

    return tuple(orientation(i) for i in reps)


def preserves_grid(r, step, dim):
    mapping = step @ r @ np.linalg.inv(step)
    # The continuous subspace must remain continuous. Within it any
    # rotation is allowed, regardless of the two artificial vacuum lengths.
    periodic = mapping[:dim, :dim]
    return (np.allclose(mapping[dim:, :dim], 0., atol=1.e-8) and
            np.allclose(periodic, periodic.round(), rtol=0., atol=1.e-8))


def _validated_rotations(calc, matrices):
    ops = calc.symmetries()
    rotations = []
    for r in matrices:
        if np.shape(r) != (3, 3):
            raise ValueError("Use Cartesian 3 by 3 domain matrices")
        match = next((op for op in ops if np.allclose(op, r, atol=1e-8, rtol=0)), None)
        if match is None:
            raise ValueError("Domain operation does not preserve the sites, moment frames, fields and exchanges")
        rotations.append(match)
    return np.asarray(rotations)


def _selected_rotations(calc, selection):
    if isinstance(selection, str):
        if selection == "average":
            return calc.domain_rotations()
        raise ValueError('Use domains="average" or select members of calc.domains()')
    try:
        items = [selection] if isinstance(selection, domain) else list(selection)
    except TypeError:
        raise ValueError('Use domains="average" or select members of calc.domains()') from None
    if not any(isinstance(item, domain) for item in items):
        return _validated_rotations(calc, items)

    # A selection can be shared between calculations of the same order, e.g.
    # linear and interacting spectra. Always use this calculation's operations.
    available = calc.domains()
    selected = []
    for item in items:
        if not isinstance(item, domain):
            raise ValueError("Use either domain objects or rotation matrices")
        for candidate in available:
            if (np.allclose(item.rotation, candidate.rotation, rtol=0, atol=1e-8)
                    and item.order.shape == candidate.order.shape
                    and np.allclose(item.order, candidate.order, rtol=0, atol=1e-7)):
                selected.append(candidate.rotation)
                break
        else:
            raise ValueError("Select domains of the current magnetic order from calc.domains()")
    return np.asarray(selected)


def select_domains(calc, domains, domain_populations, rotations, weights):
    """Resolve the active spatial operations before intersecting the grids."""
    legacy = rotations is not None or weights is not None
    if legacy:
        if domains is not None or domain_populations is not None:
            raise ValueError("Use domains and domain_populations together, without rotations or weights")
        if rotations is None:
            raise ValueError("Supply domain rotations with the weights")
        ops = _validated_rotations(calc, rotations)
        domain_populations = weights
    elif domains is None:
        if domain_populations is not None:
            raise ValueError("Specify domains with domain_populations")
        return np.eye(3)[None], np.ones(1)
    else:
        ops = _selected_rotations(calc, domains)

    populations = (np.ones(len(ops)) if domain_populations is None
                   else np.asarray(domain_populations, dtype=float))
    if (populations.shape != (len(ops),) or not np.isfinite(populations).all()
            or (populations < 0).any() or not np.any(populations > 0)):
        raise ValueError("Supply one nonnegative domain population per domain with a positive total")
    # Previously zero-weight rotations still constrained the common path grid.
    if not legacy:
        active = populations > 0
        ops, populations = ops[active], populations[active]
    populations = populations / populations.max()
    return ops, populations / populations.sum()
