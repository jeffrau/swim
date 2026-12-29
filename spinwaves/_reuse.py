"""Reuse direct site responses under unitary symmetries of the prepared state."""
from dataclasses import dataclass

import numpy as np

from .symmetry import _explicit, _lib


_cache_bytes = 128 * 2**20


@dataclass
class _operation:
    native: object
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


def _operations(c, state, grid):
    model = _explicit(c.info, state.order)
    quartic = "self_consistent" in c.settings
    if not hasattr(model, "_reuse_operations") or (
            quartic and not hasattr(state, "preserves_quartic")):
        raise ImportError("Rebuild the native modules to validate symmetry reuse")
    # Another translation with this action may preserve the converged
    # correction even when the first one fails. Only skip after success.
    tolerance = _lib()._reuse_tolerance
    seen = set()
    for op in model._reuse_operations(grid):
        key = tuple(op.action.flat)
        if key in seen:
            continue
        sites, offsets = np.asarray(op.sites), np.asarray(op.offsets, dtype=np.int64)
        if quartic and not state.preserves_quartic(
                op.action, sites, offsets, op.spin, tolerance):
            continue
        seen.add(key)
        p = np.argsort(sites)
        yield _operation(op, op.rotation, p, offsets[p])


def _mapping(keys, grid, ops):
    source, transform = _lib()._map_reuse(grid, keys, [op.native for op in ops])
    return np.asarray(source, dtype=int), np.asarray(transform, dtype=int)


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
