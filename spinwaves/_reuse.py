"""Reuse direct site responses under unitary symmetries of the prepared state."""
from dataclasses import dataclass

import numpy as np

from ._spectra import indices
from .symmetry import _explicit


# Discovery for the domain editor deliberately has a looser tolerance. Here
# a match actually substitutes for a solve, including near sharp resonances.
_tolerance = 2.e-12
_cache_bytes = 128 * 2**20


@dataclass
class _operation:
    action: np.ndarray
    rotation: np.ndarray
    inverse: np.ndarray
    offsets: np.ndarray

    def transform(self, raw, target, grid):
        # The solver already returns magnetic moments in lab coordinates.
        # The common translation drops out of V C V†, the image offsets do not.
        turns = ((self.offsets * target % grid) / grid).sum(axis=1)
        phase = np.exp(-2j*np.pi*turns)
        n = len(phase)
        blocks = raw.reshape(3,-1,n,3,n,3).swapaxes(-3,-2)
        p = self.inverse
        blocks = blocks[:,:,p[:,None],p,:,:]
        rotated = self.rotation @ blocks @ self.rotation.T
        rotated *= (phase[:,None]*phase.conj())[...,None,None]
        return rotated.swapaxes(-3,-2).reshape(raw.shape)


def _grid_action(a, inv, r, grid, dim):
    # Direct lattice rows transform by T. For integer grid rows the action
    # is L^-1 T^-T L. Require exact divisibility on *every* generator.
    t = a @ r.T @ inv
    if np.max(np.abs(t[:dim] - np.rint(t[:dim]))) > _tolerance:
        return None
    if dim < 3 and np.max(np.abs(t[:dim,dim:])) > _tolerance:
        return None
    t[dim:] = np.eye(3)[dim:]
    if np.max(np.abs(t)) > 2**30:
        return None
    t = np.rint(t).astype(np.int64)
    if abs(round(np.linalg.det(t))) != 1:
        return None
    b = np.rint(np.linalg.inv(t)).astype(np.int64)
    if np.max(np.abs(b)) > 2**30 or not np.array_equal(t @ b, np.eye(3)):
        return None
    numerator = b.T * grid
    if (numerator % grid[:,None]).any():
        return None
    # Only the action modulo each destination period enters k'.
    return (numerator // grid[:,None]) % grid


def _operations(c, state, grid):
    order = state.order
    # Use the supplied magnetic cell. Unlike domain discovery no operation
    # changing the translation lattice can act on the same finite solver.
    model = _explicit(c.info, order)
    if not hasattr(model, "little_group") or (
            "self_consistent" in c.settings and not hasattr(state, "preserves_quartic")):
        raise ImportError("Rebuild the native modules to validate symmetry reuse")
    ops = model.little_group(np.zeros(3), _tolerance)
    dim = c.info["dim"]
    a = np.array(indices(c.info, "a"), dtype=float)
    a[dim:] = np.eye(3)[dim:]
    inv = np.linalg.inv(a)
    seen = {tuple((np.eye(3, dtype=int) % grid).flat)}
    for op in ops:
        if not op.fixed:
            continue
        r = op.rotation
        action = _grid_action(a, inv, r, grid, dim)
        if action is None or tuple(action.flat) in seen:
            continue
        sites = np.array([s.site for s in op.sites])
        if not np.array_equal(np.sort(sites), np.arange(len(order))):
            continue
        offsets = np.array([s.shift for s in op.sites], dtype=np.int64)
        # The native matcher already checked every bond, field, frame and
        # prepared spin. An iterative correction can break a bare symmetry.
        if "self_consistent" in c.settings and not state.preserves_quartic(
                action, sites, offsets, op.spin, _tolerance):
            continue
        seen.add(tuple(action.flat))
        p = np.argsort(sites)
        yield _operation(action, r if np.linalg.det(r) > 0 else -r, p, offsets[p])


def _mapping(keys, grid, ops):
    # Each target takes the earliest directly related request. Search the
    # requested keys only, without a dense array the size of the full grid.
    numbers = np.ravel_multi_index(keys.T, grid)
    source = np.arange(len(keys))
    transform = np.full(len(keys), -1, dtype=int)
    ix = np.argsort(numbers)
    sorted_keys = numbers[ix]
    for j,op in enumerate(ops):
        dest = np.ravel_multi_index(((keys @ op.action) % grid).T, grid)
        rows = ix[np.searchsorted(sorted_keys, dest).clip(max=len(keys)-1)]
        use = np.flatnonzero((numbers[rows] == dest) & (source[rows] > np.arange(len(keys))))
        source[rows[use]] = use
        transform[rows[use]] = j
    # The accepted subset can be incomplete, e.g. after a tolerance test.
    # Never transform a transformed row, even if two operations compose.
    chained = np.flatnonzero(source[source] != source)
    source[chained] = chained
    return source, transform


class reuse:
    def __init__(self, job, state):
        self.count = job.count
        self.cache = {}
        self.reason = self._plan(job, state)

    def _plan(self, job, state):
        c = job.calc
        if c.dipolar:
            return "dipolar interactions"
        if job.native_selection is None:
            return "full frequency spectrum"
        if job.count < 2:
            return "fewer than two momenta"
        self.grid = np.array(c.grid, dtype=np.int64)
        group = next(iter(job.groups.values()))
        keys = np.asarray(list(group) if isinstance(group, dict) else group, dtype=np.int64)
        try:
            self.ops = list(_operations(c, state, self.grid))
        except ImportError:
            return "native symmetry support unavailable"
        except (ValueError, np.linalg.LinAlgError):
            return "no validated native symmetry mapping"
        if not self.ops:
            return "no nontrivial symmetry of the prepared grid"
        self.source, self.transform = _mapping(keys, self.grid, self.ops)
        self.last = np.arange(job.count)
        np.maximum.at(self.last, self.source, np.arange(job.count))
        if np.array_equal(self.source, np.arange(job.count)):
            return "no equivalent requests"
        # Preserve the original reduction order. If all slots are occupied,
        # solve the next orbit directly instead of retaining more tensors.
        nw = job.nw if job.instrument is None else len(job.centers)
        slots = _cache_bytes // (3 * nw * (3*len(c.info["sites"]))**2 * 16)
        free = slots
        for i,rep in enumerate(self.source):
            if rep == i:
                if self.last[i] > i:
                    if free:
                        free -= 1
                    else:
                        self.last[i] = i
            elif self.last[rep] == rep:
                self.source[i] = i
            else:
                self.count -= 1
                if i == self.last[rep]:
                    free += 1
        if self.count == job.count:
            return "site response exceeds reuse cache"
        return ""

    def row(self, i, k, solve):
        rep = self.source[i]
        if i == rep:
            raw, dos, modes = solve(k)
            if self.last[i] > i:
                # The reducer may scale its input in place.
                self.cache[i] = raw.copy()
            return raw, dos, modes
        raw = self.cache[rep]
        if self.last[rep] == i:
            del self.cache[rep]
        return self.ops[self.transform[i]].transform(raw, k, self.grid), (), {}
