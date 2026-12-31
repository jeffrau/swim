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
        self.en = job.centers
        self.scale = ((c.edges[-1] - c.edges[0]) / c.nraw) / job.bin_width
        self.n = len(g.drawn)
        self.nc, self.nw = len(self.en), job.nw
        self.ns = len(c.info["sites"])
        self.multi = job.average or len(job.weights) > 1
        self.measure_error = (job.method != "exact" and len(job.weights) == 1
                              and not (job.integrated and job.instrument))
        self.preintegrate = job.integrated and job.instrument is None
        self.work_nw = self.nw if self.preintegrate else self.nc
        self.kind = "magnetic" if job.average else "tensor"
        f.attrs.update(shape=g.shape, averaged=job.average, scale="integral" if job.integrated else "density")
        f["omega_edges"] = job.energy_edges
        if job.integrated and job.instrument:
            f["accepted_bins"] = job.bin_indices
        f["solver_edges"] = c.edges
        f.attrs.update(parts="tt ll tl", q_units="radians / model length", energy_units="model",
                       components="Cartesian", normalization="per output energy unit" if not job.integrated
                       else "energy integral", sampling="exact" if job.method == "exact"
                       else "uniform without replacement",
                       projector="at each physical Q", internal_spacing=(c.edges[-1]-c.edges[0])/c.nraw)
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
        sectors = len(job.sectors) if job.sectors else 1
        if job.sectors:
            f["rotation_shifts"] = np.stack([shift for shift, _ in job.sectors])
        axes = f.create_group("axes", track_order=True)
        for k, v in g.axes.items():
            axes[k] = v
        if not job.average and len(job.weights) == 1 and not job.integrated and job.at is None:
            f["dos_edges"] = np.linspace(c.edges[0], c.edges[-2], self.nc+1)
            for key in MODES:
                f.create_dataset(key, (self.n,) if key.startswith("en2") else (self.n, sectors*self.ns),
                                 "f8", fillvalue=np.nan)
            if job.sectors:
                f.create_dataset("sector_dos", (self.n, sectors, self.nc), "f8", fillvalue=np.nan)
            else:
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
            self.complete = np.all(present, axis=0)
            f["domain_accepted"] = counts

    def add(self, k, raw, dos, modes, point_ms):
        job, f = self.job, self.f
        c = job.calc
        if not np.isfinite(raw).all() or not np.isfinite(dos).all():
            raise ValueError(f"Nonfinite spectrum at {k}")
        if not self.preintegrate:
            raw *= self.scale[None, :, None, None]
        f["point_ms"][self.rows] = point_ms
        if job.exact_powder:
            add_shells(self, k, raw, c.info["sites"])
            self.rows += 1
            return
        if (self.multi and job.keep == "channels" and not job.instrument
                and job.native_selection is not None and len(self.group[k]) > 1):
            self._project_group(self.group[k], raw)
            self.rows += 1
            return
        for domain, sample in self.group[k]:
            row = job.g.target[sample]
            r = job.rotations[domain]
            q = job.q[sample] @ r if c.info["dim"] < 3 else job.queries[domain][sample] @ c.step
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
            if "en0" in f:
                f["sector_dos" if job.sectors else "dos"][row] = dos
                for key in MODES:
                    f[key][row] = modes[key]
        self.rows += 1

    def _project_group(self, views, raw):
        """Project one reduced solve into all its lifted zones and domains."""
        job = self.job
        sites = np.asarray(job.calc.info["sites"])
        # Bound the number of simultaneous phase and projector matrices.
        step = max(1, (1 << 16) // raw.shape[-1]**2)
        for start in range(0, len(views), step):
            block = views[start:start+step]
            domain, sample = np.asarray(block).T
            row = job.g.target[sample]
            if job.calc.info["dim"] < 3:
                q = np.einsum("qa,qab->qb", job.q[sample], job.rotations[domain])
            else:
                q = np.array([job.queries[d][s] for d, s in block]) @ job.calc.step
            phase = np.exp(-1j * (q @ sites.T))
            direction = np.einsum("qa,qab->qb", job.unit[sample], job.rotations[domain])
            pol = np.eye(3) - direction[:,:,None] * direction[:,None,:]
            proj = np.einsum("qi,qj,qab->qiajb", phase, phase.conj(), pol)
            spectra = np.einsum("qij,cwij->qcw", proj.reshape(len(block), *raw.shape[-2:]), raw).imag
            scale = job.weights[domain]
            if job.factor:
                scale *= self.ff[sample]
            if self.domain_counts is not None:
                scale /= self.domain_counts[domain, row, 0]
            else:
                np.add.at(self.accepted, row[domain == 0], 1)
            spectra *= scale[:,None,None]
            np.add.at(self.buffers["intensity"], row, spectra)
            if self.measure_error:
                np.add.at(self.squares, row, spectra.sum(axis=1)**2)

    def write(self, row, values):
        count = self.accepted[row] if self.domain_counts is None else self.complete[row]
        job = self.job
        integrate = job.integrated and not self.preintegrate
        if integrate:
            valid = count > 0
            kernel = job._weights(valid)
            usable = (job.overlap > 0) @ valid
            if self.domain_counts is not None and not job.sigma:
                # Preserve band= semantics. Each domain must contribute
                # somewhere in this band, possibly at different energies.
                present = self.domain_counts[job.weights > 0, row] > 0
                usable = np.all(present @ (job.overlap > 0).T, axis=0)
                count = np.ones_like(count)
        for key, data in values.items():
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite {key} at row {row}")
            denom = count.reshape((1, -1) + (1,) * (data.ndim-2))
            mean = np.divide(data, denom, out=np.full_like(data, np.nan), where=denom > 0)
            if integrate:
                mean = np.einsum("cw...,tw->ct...", np.nan_to_num(mean), kernel)
                mean[:, ~usable] = np.nan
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
