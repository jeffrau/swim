"""Enumerate powder shells with storage bounded by the reduced grid or draw budget."""
from itertools import product
import numpy as np


class shells:
    def __init__(self, calc, edges, method):
        self.edges = edges
        self.grid = np.array(calc.grid)
        self.b = calc.basis
        self.length = calc.length()
        radius = edges[-1] * self.length * np.linalg.norm(np.linalg.inv(self.b), axis=0)
        limits = np.ceil(radius).astype(int)
        self.shifts = np.array(list(product(*(range(-h, h+1) for h in limits)))) * self.grid
        self.counts = np.zeros(len(edges)-1, dtype=int)
        exact = method == "exact"
        if exact:
            active = np.zeros(calc.grid, dtype=bool)
        else:
            rng = np.random.default_rng(method["seed"])
            budget = method["n"]
            chosen = [np.empty((0,3), dtype=int) for _ in self.counts]
            priority = [np.empty(0) for _ in self.counts]
        size = int(self.grid.prod())
        block = max(1, 131072 // len(self.shifts))
        for start in range(0, size, block):
            ids = np.arange(start, min(start + block, size))
            k = np.stack(np.unravel_index(ids, calc.grid), axis=1)
            iq, _, _, bins = self.select(k)
            self.counts += np.bincount(bins, minlength=len(self.counts))
            if exact:
                active[tuple((iq % self.grid).T)] = True
            else:
                # Independent random priorities give a uniform subset without
                # replacement. Only the n smallest per shell survive each block.
                keys = rng.random(len(iq))
                for j in np.unique(bins):
                    take = bins == j
                    scores = np.concatenate((priority[j], keys[take]))
                    nodes = np.concatenate((chosen[j], iq[take]))
                    keep = (np.argpartition(scores, budget)[:budget] if len(scores) > budget
                            else slice(None))
                    priority[j], chosen[j] = scores[keep], nodes[keep]
        self.active = np.argwhere(active) if exact else None
        self.iq = np.empty((0,3), dtype=int) if exact else np.concatenate(chosen)
        self.drawn = self.counts if exact else np.minimum(self.counts, budget)

    def select(self, k):
        iq = (k[:, None, :] + self.shifts).reshape(-1, 3)
        q = (iq / self.grid) @ self.b
        size = np.linalg.norm(q, axis=1) / self.length
        keep = (self.edges[0] <= size) & (size < self.edges[-1])
        bins = np.searchsorted(self.edges, size[keep], side="right") - 1
        return iq[keep], q[keep], size[keep], bins


def add_shells(reducer, k, raw, sites):
    job = reducer.job
    _, q, size, bins = job.g.shells.select(np.asarray(k)[None, :])
    unit = q / np.linalg.norm(q, axis=1)[:, None]
    pol = np.eye(3) - unit[:, :, None] * unit[:, None, :]
    if job.factor:
        pol *= job.factor(size)[:, None, None]**2
    v = np.exp(-1j * (q @ np.asarray(sites).T))
    phase = v[:, :, None] * v[:, None, :].conj()
    kernel = np.einsum("qij,qab->qiajb", phase, pol).reshape(len(q), *raw.shape[-2:])
    if job.instrument:
        valid, flux = job.instrument.weights(size, reducer.en)
        spectra = np.einsum("qij,cwij->qcw", kernel, raw).imag
        np.add.at(reducer.buffers["intensity"], bins, spectra * (valid * flux)[:, None])
        np.add.at(reducer.accepted, bins, valid)
    else:
        # Add linear projectors for k+G in the same shell before contracting
        # with the energy axis.
        rows, inverse, count = np.unique(bins, return_inverse=True, return_counts=True)
        weights = np.zeros((len(rows), *raw.shape[-2:]), dtype=complex)
        np.add.at(weights, inverse, kernel)
        reducer.buffers["intensity"][rows] += np.einsum("bij,cwij->bcw", weights, raw).imag
        reducer.accepted[rows] += count[:, None]
