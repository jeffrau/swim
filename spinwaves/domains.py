"""Candidate spatial symmetries of the Hamiltonian, before choosing its ordered domain."""
from collections import defaultdict

import numpy as np

from ._spectra import indices


def rotations(info, *, order=None, tolerance=1e-7):
    """Hamiltonian point operations or representatives modulo the order stabilizer."""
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
            return False
        offset = shift[rows, target].astype(np.int64)
        spin = np.linalg.solve(frames[target], axial @ frames[source])
        if (not close(spin @ spin.transpose(0, 2, 1), np.eye(3))
                or not close(np.linalg.det(spin), 1)
                or not close((spin @ field[source, :, None])[..., 0], field[target])):
            return False
        if ordered and not close((spin @ order[source, :, None])[..., 0], order[target]):
            return False
        for i, j, matrix in edges:
            image = target[i], target[j], tuple(offset[j] - offset[i])
            if image not in bonds or not close(spin[i] @ matrix @ spin[j].T, bonds[image]):
                return False
        return True

    def translation(t, ordered):
        t = t.copy()
        t[:dim] -= np.rint(t[:dim])
        return np.linalg.norm(t @ a) <= tolerance or matches(coords + t, np.eye(3), ordered)

    def preserves(r, ordered):
        transform = a @ r.T @ inv
        # Every image of a translated source cell follows from the reference
        # cell if each rotated translation generator preserves all decorations.
        if not all(translation(t, ordered) for t in transform[:dim]):
            return False
        images = (coords - pos[0]) @ transform
        axial = np.linalg.det(r) * r
        return any(matches(images + anchor, axial, ordered) for anchor in pos)

    valid = []
    basis = primitive[0].T
    for r in basis @ ops["rotations"] @ np.linalg.inv(basis):
        if not any(close(r, s) for s in valid) and preserves(r, False):
            valid.append(r)
    if order is None:
        return np.asarray(valid)

    # Searching all allowed origins in preserves() identifies orders related
    # by a chemical translation. Two operations give the same orientation
    # exactly when their relative operation lies in this stabilizer.
    stabilizer = np.asarray([r for r in valid if preserves(r, True)])

    def equivalent(a, b):
        return np.any(np.all(np.abs(stabilizer - a.T @ b) <= tolerance, axis=(1, 2)))

    # Start at the reference domain and prefer proper rotations and simple
    # permutations of the lab axes when there are several representatives.
    def preference(r):
        return (not close(r, np.eye(3)), np.linalg.det(r) < 0,
                np.count_nonzero(r < -tolerance), -round(np.trace(r), 8),
                tuple(r.round(8).flat))

    reps = []
    for r in sorted(valid, key=preference):
        if not any(equivalent(s, r) for s in reps):
            reps.append(r)
    return np.asarray(reps)


def preserves_grid(r, step):
    mapping = step @ r @ np.linalg.inv(step)
    return np.allclose(mapping, mapping.round(), rtol=0., atol=1.e-8)


def domains(calc, matrices, weights):
    if matrices is None:
        if weights is not None:
            raise ValueError("Supply domain rotations with the weights")
        return np.eye(3)[None], np.ones(1)
    ops = calc.symmetries()
    rotations = []
    for r in matrices:
        if np.shape(r) != (3, 3):
            raise ValueError("Use Cartesian 3 by 3 domain matrices")
        match = next((op for op in ops if np.allclose(op, r, atol=1e-8, rtol=0)), None)
        if match is None:
            raise ValueError("Domain operation does not preserve the sites, moment frames, fields and exchanges")
        rotations.append(match)
    weights = np.ones(len(rotations)) if weights is None else np.asarray(weights, dtype=float)
    if (weights.shape != (len(rotations),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not weights.sum() > 0):
        raise ValueError("Supply nonnegative domain weights with a positive total")
    return np.array(rotations), weights / weights.sum()
