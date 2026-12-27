"""Candidate spatial symmetries of the Hamiltonian, before choosing its ordered domain."""
from collections import defaultdict

import numpy as np

from ._spectra import indices


def rotations(info, step, tolerance=1e-7):
    """Find grid-compatible operations, checking fields and directed exchange tensors."""
    import spglib

    a = np.asarray(indices(info, "a"))
    pos = np.asarray(info["sites"]) @ np.linalg.inv(a)
    frames = np.asarray(info["frames"])
    if np.linalg.matrix_rank(frames).min() < 3:
        raise ValueError("Singular moment frames require explicit domain calculations")
    field = np.einsum("nij,ni->nj", frames, info["fields"])
    ops = spglib.get_symmetry((a, pos, np.ones(len(pos), dtype=int)), symprec=tolerance)
    if ops is None:
        raise ValueError("No crystal symmetries found")
    bonds = defaultdict(lambda: np.zeros((3, 3)))
    for i, j, d, matrix in info["exchanges"]:
        bonds[i, j, tuple(d)] += matrix
    valid = []

    def close(x, y):
        return np.allclose(x, y, rtol=0., atol=tolerance)

    for w, t in zip(ops["rotations"], ops["translations"]):
        r = a.T @ w @ np.linalg.inv(a.T)
        mapping = step @ r.T @ np.linalg.inv(step)
        if not close(mapping, mapping.round()) or any(close(r, s) for s in valid):
            continue
        # perm[i] and shift[i] locate the image of each basis site.
        delta = (pos @ w.T + t)[:, None] - pos[None]
        distance = np.linalg.norm((delta - delta.round()) @ a, axis=-1)
        perm = distance.argmin(axis=1)
        if len(set(perm)) != len(pos) or distance.min(axis=1).max() > tolerance:
            continue
        shift = delta[np.arange(len(pos)), perm].round().astype(int)
        spin = np.linalg.solve(frames[perm], np.linalg.det(r) * r @ frames)
        if (not close(spin @ spin.transpose(0, 2, 1), np.eye(3))
                or not close(np.linalg.det(spin), 1)
                or not close((spin @ field[..., None])[..., 0], field[perm])):
            continue
        for (i, j, d), matrix in bonds.items():
            image = perm[i], perm[j], tuple(w @ d + shift[j] - shift[i])
            if image not in bonds or not close(spin[i] @ matrix @ spin[j].T, bonds[image]):
                break
        else:
            valid.append(r)
    return np.asarray(valid)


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
            raise ValueError("Domain operation does not preserve the grid, fields and exchanges")
        rotations.append(match)
    weights = np.ones(len(rotations)) if weights is None else np.asarray(weights, dtype=float)
    if (weights.shape != (len(rotations),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not weights.sum() > 0):
        raise ValueError("Supply nonnegative domain weights with a positive total")
    return np.array(rotations), weights / weights.sum()
