"""FP64 reductions of the binary TT, LL and TL files from standard_run."""
from itertools import product

import numpy as np


CHANNELS = ("trs_trs", "lng_lng", "trs_lng")


def indices(m, prefix):
    return tuple(m[f"{prefix}{i}"] for i in (1, 2, 3))


def read_arrays(m, read):
    """read(name) returns bytes, from either scratch or an open ZIP."""
    n, nw = 3 * len(m["sites"]), m["nw"]
    raw = np.empty((3, nw, n, n), dtype=np.complex128)
    for i, channel in enumerate(CHANNELS):
        name = m["file_sf_" + channel]
        raw[i] = np.frombuffer(read(name), dtype=np.complex128).reshape(nw, n, n)
    dos = np.frombuffer(read(m["file_dos_en2"]), dtype=np.float64).reshape(nw)
    if not np.isfinite(raw).all() or not np.isfinite(dos).all():
        raise ValueError(f"Nonfinite spectrum at {indices(m, 'iq')}")
    return raw, dos


def project(raw, sites, q, approach, tensor=False):
    """Return the unpolarized neutron spectrum and optionally the complex spin tensor."""
    q = np.asarray(q)
    direction = q if np.linalg.norm(q) >= 1e-8 else np.asarray(approach)
    if not np.linalg.norm(direction):
        raise ValueError("At Q = 0 supply the approach direction for neutron projection")
    unit = direction / np.linalg.norm(direction)
    projector = np.eye(3) - np.outer(unit, unit)
    v = np.exp(-1j * (np.asarray(sites) @ q))
    phase = np.outer(v, v.conj())
    if tensor:
        blocks = raw.reshape(3, raw.shape[1], len(v), 3, len(v), 3)
        spin = -1j * np.einsum("ij,cwiajb->cwab", phase, blocks)
        return np.einsum("ab,cwab->cw", projector, spin.real), spin
    return np.einsum("ij,cwij->cw", np.kron(phase, projector), raw).imag, None


def yb_form_factor(q):
    """Yb3+ dipole approximation from rounded Brown coefficients, q in inverse Å."""
    s2 = (q / (4 * np.pi)) ** 2
    j0 = (0.0416 * np.exp(-16.095 * s2) + 0.2849 * np.exp(-7.834 * s2)
          + 0.6961 * np.exp(-2.672 * s2) - 0.0229)
    j2 = s2 * (0.1570 * np.exp(-18.555 * s2) + 0.8484 * np.exp(-6.54 * s2)
               + 0.8880 * np.exp(-2.037 * s2) + 0.0318)
    return j0 + 0.75 * j2


class powder_reduction:
    """Accumulate a complete reduced grid one k at a time, including all zones."""

    def __init__(self, m, *, qmin, qmax, bins, angstrom, form_factor):
        if not 0 < qmin < qmax or bins < 1 or angstrom <= 0:
            raise ValueError("Require positive Q bounds, bin count and length unit")
        if form_factor not in ("none", "Yb3+"):
            raise ValueError("Expected none or Yb3+ as the form factor")
        if m["ew_dipolar"]:
            raise ValueError("This powder reduction requires a nondipolar model")
        self.form_factor = form_factor
        self.angstrom = angstrom
        self.edges = np.linspace(qmin, qmax, bins + 1)
        self.counts = np.zeros(bins, dtype=np.int64)
        self.sums = np.zeros((bins, 3, m["nw"]))
        self.seen = np.zeros(indices(m, "l"), dtype=bool)
        self.b = np.asarray(indices(m, "b"))
        self.sites = np.asarray(m["sites"])
        # For Q = (k/L + G) B, bound each component using the dual basis.
        # Rounding up covers the extra negative shift for k/L in [0,1).
        limits = np.ceil(qmax * angstrom * np.linalg.norm(np.linalg.inv(self.b), axis=0)).astype(int)
        self.zones = np.array(list(product(*(range(-h, h + 1) for h in limits))))

    def add(self, iq, raw):
        if any(i < 0 or i >= n for i, n in zip(iq, self.seen.shape)) or self.seen[iq]:
            raise ValueError(f"Repeated or noncanonical powder grid index {iq}")
        self.seen[iq] = True
        q = (self.zones + np.divide(iq, self.seen.shape)) @ self.b
        size = np.linalg.norm(q, axis=1) / self.angstrom
        keep = (self.edges[0] <= size) & (size < self.edges[-1])
        q, size = q[keep], size[keep]
        if not len(q):
            return
        bins = np.searchsorted(self.edges, size, side="right") - 1
        unit = q / np.linalg.norm(q, axis=1)[:, None]
        pol = np.eye(3) - unit[:, :, None] * unit[:, None, :]
        if self.form_factor == "Yb3+":
            pol *= yb_form_factor(size)[:, None, None] ** 2
        v = np.exp(-1j * (q @ self.sites.T))
        phase = v[:, :, None] * v[:, None, :].conj()
        # Sum the Q-specific linear projectors within a shell before touching
        # the frequency axis. Keep the number of physical Q samples separately.
        active, inverse, counts = np.unique(bins, return_inverse=True, return_counts=True)
        weights = np.zeros((len(active), *raw.shape[-2:]), dtype=np.complex128)
        np.add.at(weights, inverse, np.einsum("qij,qab->qiajb", phase, pol).reshape(len(q), *raw.shape[-2:]))
        self.sums[active] += np.einsum("bij,cwij->bcw", weights, raw).imag
        self.counts[active] += counts

    def finish(self):
        if not self.seen.all():
            raise ValueError("Incomplete reduced grid for powder average")
        if not self.counts.any():
            raise ValueError("No Q samples in requested powder range")
        # Empty shells have no measured intensity.
        out = np.full_like(self.sums, np.nan)
        weights = self.counts[:, None, None]
        return np.divide(self.sums, weights, out=out, where=weights > 0)
