"""Reduce each completed solver row before releasing its site matrices."""

import numpy as np

from ._archive import MODES
from ._spectra import project
from .neutrons import projected, polarized
from .shells import add_shells


class reduction:
    def __init__(self, job, f, work):
        self.job, self.f = job, f
        self.rows, self.count = 0, job.count
        c, g = job.calc, job.g
        edges = job.energy_edges
        self.en = (edges[:-1] + edges[1:]) / 2
        self.step = (c.edges[-1] - c.edges[0]) / c.nraw
        self.n = len(g.drawn)
        self.nc = len(self.en)
        self.nw = 1 if job.band else self.nc
        self.ns = len(c.info["sites"])
        self.multi = job.average or len(job.weights) > 1
        self.measure_error = (job.method != "exact" and len(job.weights) == 1
                              and not (job.band and job.instrument))
        if job.band:
            lo, hi = job.band
            self.width = np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)
        self.preintegrate = job.band is not None and job.instrument is None
        self.work_nw = 1 if self.preintegrate else self.nc
        self.kind = "magnetic" if job.average else "tensor"
        f.attrs.update(shape=g.shape, averaged=job.average, scale="integral" if job.band else "density")
        f["omega_edges"] = job.band if job.band else edges
        f["solver_edges"] = c.edges
        f.attrs.update(parts="tt ll tl", q_units="radians / model length", energy_units="model",
                       components="Cartesian", normalization="per output energy unit" if not job.band
                       else "energy integral", sampling="exact" if job.method == "exact"
                       else "uniform without replacement",
                       projector="at each physical Q", internal_spacing=self.step)
        if g.kind != "powder":
            f["q"] = g.centers
            f["approach"] = g.directions
        f["eligible"], f["drawn"] = g.eligible, g.drawn
        if job.exact_powder:
            f["solver_iq"] = g.shells.active
        else:
            f["iq"], f["target"] = g.iq, g.target
            if g.domain is not None:
                f["sample_domain"] = g.domain
                f["domain_eligible"], f["domain_drawn"] = g.domain_eligible, g.domain_drawn
            elif job.rotated_grid and g.kind != "powder":
                f["domain_iq"] = np.stack(job.queries)
            f["solver_iq"] = np.array([k for group in job.groups.values() for k in group],
                                      dtype=int).reshape(-1, 3)
        f.create_dataset("point_ms", (job.count,), dtype="f8")
        axes = f.create_group("axes", track_order=True)
        for k, v in g.axes.items():
            axes[k] = v
        if not job.average and len(job.weights) == 1 and job.band is None and job.at is None:
            f["dos_edges"] = np.linspace(edges[0], edges[-2], self.nc+1)
            for key in MODES:
                f.create_dataset(key, (self.n,) if key.startswith("en2") else (self.n, self.ns),
                                 "f8", fillvalue=np.nan)
            f.create_dataset("dos", (self.n, self.nc), "f8", fillvalue=np.nan)
        shapes = {"intensity": (3,)}
        if job.keep == "tensor":
            shapes[self.kind] = (3, 3, 3)
            if job.average:
                shapes["chiral_q"] = (3,)
        if job.keep == "sites":
            shapes["sites"] = (3, 3*self.ns, 3*self.ns)
        self.buffers = {}
        for key, dims in shapes.items():
            tail = dims[1:]
            dtype = "c16" if tail else "f8"
            f.create_dataset(key, (self.n, 3, self.nw, *tail), dtype=dtype,
                             fillvalue=complex(np.nan) if tail else np.nan,
                             chunks=(1, 3, min(self.nw, max(1, 16384 // (tail[0]**2 if tail else 1))), *tail))
            if self.multi:
                # Accumulation is disk-backed for large cuts. The final file
                # contains the mean and counts, never all the raw site arrays.
                shape = (self.n, 3, self.work_nw, *tail)
                self.buffers[key] = (np.zeros(shape, dtype=dtype) if work is None else
                                     np.memmap(work / key, dtype=dtype, mode="w+", shape=shape))
        self.accepted = np.zeros((self.n, self.work_nw), dtype=np.int64)
        self.domain_counts = None
        if self.measure_error:
            self.squares = np.zeros_like(self.accepted, dtype=float)
            f.create_dataset("stderr", (self.n, self.nw), "f8")
        if job.exact_powder:
            return
        if job.factor or job.instrument:
            self.radius = np.linalg.norm(job.q, axis=1) / c.length()
        if job.factor:
            self.ff = job.factor(self.radius)**2
            if not np.isfinite(self.ff).all():
                raise ValueError("Nonfinite form factor")
        if g.domain is not None and len(job.weights) > 1:
            # Divide by each domain's own number of accepted samples before
            # applying populations. A domain can have a different set at every energy.
            counts = g.domain_drawn[..., None]
            if job.instrument:
                counts = np.zeros((*g.domain_drawn.shape, self.work_nw), dtype=np.int64)
                for start in range(0, len(g.iq), 1024):
                    block = slice(start, start + 1024)
                    valid, _ = job.instrument.weights(self.radius[block], self.en)
                    np.add.at(counts, (g.domain[block], g.target[block]), valid)
            self.domain_counts = counts
            self.accepted[:] = counts.sum(axis=0)
            present = counts[job.weights > 0] > 0
            if job.band:
                # Integrate each domain over its own kinematically allowed bins.
                present = present.any(axis=-1, keepdims=True)
            self.complete = np.all(present, axis=0)
            f["domain_accepted"] = counts

    def add(self, k, raw, dos, modes, point_ms):
        job, f = self.job, self.f
        c = job.calc
        if not np.isfinite(raw).all() or not np.isfinite(dos).all():
            raise ValueError(f"Nonfinite spectrum at {k}")
        raw = raw[:, job.selection] * (self.step / np.diff(job.energy_edges))[None, :, None, None]
        if self.preintegrate:
            raw = np.einsum("cwab,w->cab", raw, self.width)[:, None]
        f["point_ms"][self.rows] = point_ms
        if job.exact_powder:
            add_shells(self, k, raw, c.info["sites"])
            self.rows += 1
            return
        for domain, sample in self.group[k]:
            row = job.g.target[sample]
            r = job.rotations[domain]
            q = job.queries[domain][sample] @ c.step
            intensity, tensor = project(raw, c.info["sites"], q, job.directions[sample] @ r,
                                        job.keep == "tensor")
            if job.instrument:
                valid, flux = job.instrument.weights(self.radius[sample], self.en)
            else:
                valid, flux = np.ones(self.work_nw, dtype=bool), 1.
            if domain == 0 and self.domain_counts is None:
                self.accepted[row] += valid
            scale = valid * (job.weights[domain] * (self.ff[sample] if job.factor else 1.)) * flux
            if self.domain_counts is not None:
                scale /= np.maximum(1, self.domain_counts[domain, row])
            values = dict(intensity=intensity * scale)
            if tensor is not None:
                tensor = r @ tensor @ r.T
                if job.average:
                    tensor = projected(tensor, job.unit[sample])
                    values["chiral_q"] = polarized(tensor, job.unit[sample], "chiral") * scale
                values[self.kind] = tensor * scale[:, None, None]
            if job.keep == "sites":
                values["sites"] = raw * scale[:, None, None]
            if self.measure_error:
                self.squares[row] += values["intensity"].sum(axis=0)**2
            if self.multi:
                for key, data in values.items():
                    self.buffers[key][row] += data
            else:
                self.write(row, values)
            if "dos" in f:
                f["dos"][row] = dos
                for key in MODES:
                    f[key][row] = modes[key]
        self.rows += 1

    def write(self, row, values):
        count = self.accepted[row] if self.domain_counts is None else self.complete[row]
        for key, data in values.items():
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite {key} at row {row}")
            denom = count.reshape((1, -1) + (1,) * (data.ndim-2))
            mean = np.divide(data, denom, out=np.full_like(data, np.nan), where=denom > 0)
            if self.job.band and not self.preintegrate:
                # Average over the allowed Q separately at every energy, then integrate.
                if count.any():
                    mean = np.einsum("cw...,w->c...", np.nan_to_num(mean), self.width)[:, None]
                else:
                    mean = mean[:, :1]
            self.f[key][row] = mean
            if key == "intensity" and self.measure_error:
                n = self.job.g.drawn[row]
                population = self.job.g.eligible[row]
                error = np.full(self.nw, np.nan)
                if n == population:
                    error[count > 0] = 0.
                elif n:
                    good = count > 1
                    residual = self.squares[row] - count*mean.sum(axis=0)**2
                    error[good] = np.sqrt(np.maximum(0., residual[good]) *
                                          (1 - n/population) / (count[good]*(count[good]-1)))
                self.f["stderr"][row] = error

    def finish(self):
        if self.rows != self.count:
            raise ValueError("Incomplete solver path")
        if self.multi:
            for row in range(self.n):
                self.write(row, {k: buf[row] for k, buf in self.buffers.items()})
            self.buffers.clear()
        self.f["accepted"] = self.accepted
