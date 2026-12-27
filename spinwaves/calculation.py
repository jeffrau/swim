"""Plan measurements and reduce native solver rows in memory."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from io import BytesIO
import math
import os
from pathlib import Path
from threading import Lock
from tempfile import TemporaryDirectory
from typing import NamedTuple
import time

import h5py
import numpy as np

from ._spectra import indices
from .domains import domains, rotations
from .geometry import point, resolve, _exact
from .native import backend, models, describe, grid_size, _array
from .neutrons import factor, unit_q
from .reduction import reduction
from .result import result, load, publish, encode


class energy_terms(NamedTuple):
    classical: float
    normal_ordering: float
    zero_point: float
    thermal: float
    total: float


class mode_shifts(NamedTuple):
    bare: np.ndarray
    energies: np.ndarray
    linewidths: np.ndarray
    shifts: np.ndarray


class self_energies(NamedTuple):
    normal: np.ndarray
    anomalous: np.ndarray


class calculation:
    def __init__(self, model, *, grid=32, spin=0.5, order="ansatz", energy=(0., 2.),
                 bins=1024, delta=0.001, supersample=2, threads=8, use_gpu=None,
                 build=None, dipolar=False, pinning=0., solver=None, temperature=0.,
                 diagrams="auto"):
        if not isinstance(model, models().spin_model):
            raise TypeError("Expected a spin_model")
        if diagrams not in ("auto", "full", "number_conserving"):
            raise ValueError("Use auto, full or number_conserving diagrams")
        if isinstance(temperature, (bool, np.bool_)) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        self._model = model.copy()
        if not isinstance(order, str):
            self._model.order = order
            order = "ansatz"
        if not len(self._model.order) and order != "minimize":
            raise ValueError("Supply an order array with one unit vector per site")
        self._backend, self.use_gpu = backend(build, use_gpu)
        self.info = describe(self._model, self.use_gpu)
        self.grid = grid_size(grid, self.info["dim"])
        self.angstrom = model.angstrom
        self.basis = np.asarray(indices(self.info, "b"))
        self.step = self.basis / np.array(self.grid)[:, None]
        self.hkl = 2*np.pi * np.eye(3) if model.hkl is None else _array(model.hkl, (3, 3))
        if np.linalg.matrix_rank(self.hkl) < 3:
            raise ValueError("Supply three independent conventional reciprocal vectors")
        lo, hi = energy
        if (not np.isfinite([lo, hi, delta, spin, pinning]).all() or lo >= hi or delta <= 0
                or spin <= 0 or order not in ("ansatz", "minimize")
                or any(type(v) is not int or not 1 <= v < 2**31 for v in (bins, threads, supersample))
                or bins < 2 or (hi-lo)/delta*supersample >= 2**31):
            raise ValueError("Invalid order, energy, spin or numerical settings")
        self.edges = np.linspace(lo, hi, bins+1)
        self.nraw = max(bins, math.floor((hi-lo)/delta*supersample + 0.5))
        if type(dipolar) is not bool:
            raise ValueError("dipolar must be boolean")
        self.dipolar = dipolar
        self.threads = threads
        volume = abs(self._model.cell.volume)
        opts = dict(order_iter=1000000, order_tol=1e-14, ew_cutoff=8,
                    ew_lambda=math.sqrt(np.pi / volume))
        for key, value in (solver or {}).items():
            if key not in opts:
                raise ValueError(f"Unsupported native solver option {key}")
            if type(opts[key]) is int:
                if type(value) is not int or not 0 < value < 2**31:
                    raise ValueError(f"Invalid {key}")
            elif not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key}")
            opts[key] = value
        self.settings = dict(spin=spin, order=order, energy=(lo, hi), bins=bins, delta=delta,
                             supersample=supersample, threads=threads, pinning=pinning,
                             dipolar=dipolar, solver=opts, diagrams=diagrams)
        self.header = dict(self.info, S=spin, pinning=pinning, wmin=lo, wmax=hi, nw=bins,
                           l1=self.grid[0], l2=self.grid[1], l3=self.grid[2], ew_dipolar=dipolar,
                           ew_lambda=opts["ew_lambda"], ew_cutoff=opts["ew_cutoff"])
        self.header["del"] = delta
        if temperature:
            self.settings["temperature"] = self.header["temperature"] = float(temperature)
        self._state = None
        self._lock = Lock()

    def _get_state(self):
        with self._lock:
            if self._state is None:
                s = self.settings
                opts = s["solver"]
                model = self._model
                if s["order"] == "minimize":
                    model = model.copy()
                    model.order = model.minimize(
                        spin=s["spin"], tol=opts["order_tol"], max_iter=opts["order_iter"],
                        dipolar=self.dipolar, ew_lambda=opts["ew_lambda"], ew_cutoff=opts["ew_cutoff"])
                self._state = self._backend.state(
                    model, s["spin"], self.grid, self.threads, s["pinning"],
                    self.dipolar, opts["ew_lambda"], opts["ew_cutoff"],
                    s.get("temperature", 0.), s["diagrams"])
            return self._state

    def prepare(self):
        """Prepare the order and exchange tables once. The first run does this automatically."""
        self._get_state()
        return self

    @property
    def diagram_path(self):
        """Active reduction after checking all prepared harmonic modes."""
        return self._get_state().diagram_path

    def thermodynamics(self, *, approach=(0., 0., 0.)):
        """Harmonic energy terms per magnetic cell. The approach is Cartesian."""
        return energy_terms(*self._get_state().thermodynamics(_array(approach, (3,))))

    def zero_point_energy(self, **options):
        """Half the sum of the positive energies, averaged over the grid."""
        return self.thermodynamics(**options).zero_point

    def thermal_free_energy(self, **options):
        """Thermal contribution only, in exchange units per magnetic cell."""
        return self.thermodynamics(**options).thermal

    def free_energy(self, **options):
        """Total harmonic free energy per magnetic cell, including the classical energy."""
        return self.thermodynamics(**options).total

    def _diagnostics(self, q, frame, approach, method, *args):
        if isinstance(q, dict):
            if q.get("kind") not in ("point", "path", "plane", "volume"):
                raise ValueError("Use individual points, a path, plane or volume")
            if frame != "hkl" or approach is not None:
                raise ValueError("Specify frame and approach on the geometry")
        else:
            q = point(q, frame=frame, approach=approach)
        g = resolve(self, q, None, "exact")
        evaluate = getattr(self._get_state(), method)
        rows = []
        for k, direction in zip(g.iq % self.grid, g.directions):
            if self.dipolar and not k.any() and not direction.any():
                raise ValueError("A dipolar zone center needs an approach direction")
            rows.append(evaluate(k, direction, *args, self.settings["delta"]))
        return tuple(np.asarray(v).reshape(g.shape + np.shape(v[0])) for v in zip(*rows))

    def quasiparticles(self, q, *, frame="hkl", approach=None):
        """Bare and on-shell energies, half widths and complex shifts, band last."""
        return mode_shifts(*self._diagnostics(q, frame, approach, "quasiparticles"))

    def self_energy(self, q, frequencies, *, frame="hkl", approach=None):
        """Retarded site matrices with trailing axes (frequency, site, site)."""
        w = np.asarray(frequencies, dtype=float)
        if w.ndim != 1 or not len(w) or not np.isfinite(w).all():
            raise ValueError("Supply a nonempty vector of finite real frequencies")
        return self_energies(*self._diagnostics(q, frame, approach, "self_energy", w))

    def _bands(self, bands):
        shape = self.grid[:self.info["dim"]]
        n = len(self.info["sites"])
        if bands is None:
            return [], shape + (n, 3)
        a = np.atleast_1d(bands)
        if (a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or
                np.any(a < 0) or np.any(a >= n) or len(set(a)) != len(a)):
            raise ValueError("Select distinct, zero-based band indices")
        return a.tolist(), shape + (3,)

    def _berry_direction(self, approach):
        if approach is None:
            if self.dipolar:
                raise ValueError("Dipoles require a nonzero Cartesian approach direction")
            return np.zeros(3)
        v = _array(approach, (3,))
        if not np.linalg.norm(v):
            raise ValueError("Supply a nonzero Cartesian approach direction")
        return v / np.linalg.norm(v)

    def _transport(self, method, approach):
        if method not in ("velocity", "plaquette"):
            raise ValueError("Choose velocity or plaquette curvature")
        return method == "plaquette", self._berry_direction(approach)

    def berry_curvature(self, bands=None, *, method="velocity", approach=None):
        """Cartesian (yz, zx, xy) curvature on the grid. Selected bands are traced."""
        selected, shape = self._bands(bands)
        return self._get_state().berry_curvature(
            selected, *self._transport(method, approach)).reshape(shape)

    def chern_number(self, bands, *, axes=(0, 1), slice=0, approach=None):
        """Oriented Chern number of one band or an isolated group on a grid slice."""
        selected, _ = self._bands(bands)
        direction = self._berry_direction(approach)
        return self._get_state().chern_number(selected, axes, slice, direction)

    def _hall_units(self, si):
        if not si:
            return 1.
        # k_B * meV / hbar, per layer in 2D, per metre in 3D.
        factor = 1.380649e-23 * 1.602176634e-22 * (2*np.pi / 6.62607015e-34)
        return factor if self.info["dim"] == 2 else factor / (1.e-10*self.length())

    def thermal_hall_spectrum(self, bands=None, *, si=False, method="velocity", approach=None):
        """Grid contributions to (yz, zx, xy), including quadrature weights."""
        selected, shape = self._bands(bands)
        units = self._hall_units(si)
        return self._get_state().thermal_hall_spectrum(
            selected, *self._transport(method, approach)).reshape(shape) * units

    def thermal_hall(self, *, si=False, method="velocity", approach=None):
        """Intrinsic (yz, zx, xy) conductivity. SI assumes exchange energies in meV."""
        units = self._hall_units(si)
        return self._get_state().thermal_hall(*self._transport(method, approach)) * units

    @property
    def order(self):
        return self._get_state().order

    def close(self):
        """Release native tables. A later run will prepare them again."""
        with self._lock:
            self._state = None

    def frame(self, name):
        if name == "inverse_angstrom":
            return np.eye(3) * self.length()
        frames = dict(hkl=self.hkl, cartesian=np.eye(3), primitive=self.basis, grid=self.step)
        if name not in frames:
            raise ValueError(f"Use one of {list(frames)} or inverse_angstrom")
        return frames[name]

    def length(self):
        if self.angstrom is None:
            raise ValueError("Specify angstrom, the physical length of one Cartesian model unit")
        return self.angstrom

    def symmetries(self):
        return rotations(self.info, self.step)

    def plan(self, geometry, **options):
        return plan(self, geometry, **options)

    def run(self, geometry, *, save=None, scratch=None, **options):
        return self.plan(geometry, **options).run(save=save, scratch=scratch)


class plan:
    def __init__(self, calc, geometry, *, window=None, method="exact", keep=None,
                 at=None, band=None, form_factor=None, instrument=None,
                 rotations=None, weights=None):
        self.calc = calc
        self.request = deepcopy(geometry)
        self.window, self.method = deepcopy(window), deepcopy(method)
        self.g = g = resolve(calc, geometry, window, method)
        self.average = window is not None or g.kind == "powder"
        self.keep = keep or ("channels" if g.kind == "powder" else "tensor")
        if self.keep not in ("channels", "tensor", "sites") or (g.kind == "powder" and self.keep != "channels"):
            raise ValueError("Use channels for powder, channels/tensor/sites for individual Q")
        if self.keep == "sites" and (self.average or rotations is not None):
            raise ValueError("Site diagnostics require individual Q and a single unrotated state")
        self.factor, self.instrument = factor(form_factor), instrument
        if self.factor or instrument:
            calc.length()
        self.at, self.band = at, tuple(band) if band is not None else None
        edges = calc.edges
        if at is not None:
            if band is not None or not edges[0] <= at < edges[-1]:
                raise ValueError("Choose one energy inside [min, max) or a band")
            i = np.searchsorted(edges, at, side="right") - 1
            self.selection = slice(i, i+1)
        elif band is not None:
            lo, hi = band
            if not edges[0] <= lo < hi <= edges[-1]:
                raise ValueError("Band must lie within the energy range")
            self.selection = slice(np.searchsorted(edges, lo, side="right") - 1,
                                   np.searchsorted(edges, hi, side="left"))
        else:
            self.selection = slice(None)
        self.energy_edges = edges[self.selection.start or 0:
                                  self.selection.stop+1 if self.selection.stop else None]
        self.rotations, self.weights = domains(calc, rotations, weights)
        self.exact_powder = g.kind == "powder" and method == "exact"
        if self.exact_powder:
            # A complete isotropic shell is invariant under every validated rotation.
            self.groups = {(0,0,0): g.shells.active}
            self.count = len(g.shells.active)
            return
        self.q = g.iq @ calc.step
        self.directions = g.directions[g.target]
        self.active = np.ones(len(self.q), dtype=bool)
        if instrument:
            energy = (self.energy_edges[1:] + self.energy_edges[:-1]) / 2
            for first in range(0, len(self.q), 1024):
                block = slice(first, first + 1024)
                radius = np.linalg.norm(self.q[block], axis=1) / calc.length()
                valid, _ = instrument.weights(radius, energy)
                self.active[block] = valid.any(axis=1)
        self.unit = np.zeros_like(self.q)
        self.unit[self.active] = unit_q(self.q[self.active], self.directions[self.active])
        # Solve R^-1 Q in the reference domain. Each operation has its own
        # basis phase and axial rotation back into the common measurement frame.
        inv = np.linalg.inv(calc.step)
        self.queries = []
        groups = {}
        for domain, r in enumerate(self.rotations):
            iq = _exact(self.q @ r @ inv, calc.step)
            self.queries.append(iq)
            reduced = iq % calc.grid
            if calc.dipolar:
                limits = map(tuple, self.directions @ r)
            else:
                limits = [(0, 0, 0)] * len(iq)
            for sample, (k, direction) in enumerate(zip(reduced, limits)):
                if not self.active[sample]:
                    continue
                if calc.dipolar and not any(k) and not any(direction):
                    raise ValueError("A dipolar zone center needs an approach direction")
                group = groups.setdefault(direction, {})
                group.setdefault(tuple(k), []).append((domain, sample))
        self.groups = groups
        self.count = sum(map(len, groups.values()))

    def summary(self):
        ns = len(self.calc.info["sites"])
        dim = {"channels": 0, "tensor": 3, "sites": 3*ns}[self.keep]
        nw = 1 if self.band else len(self.energy_edges)-1
        q_chiral = self.window is not None and self.keep == "tensor"
        size = len(self.g.drawn) * 3 * nw * (8 + 16*dim**2 + 8*q_chiral)
        return dict(eligible=int(self.g.eligible.sum()), samples=int(self.g.drawn.sum()), solver_points=self.count,
                    batches=len(self.groups), grid=self.calc.grid, use_gpu=self.calc.use_gpu,
                    keep=self.keep, response_bytes=size)

    def source(self):
        c = self.calc
        return dict(interface="0.2.0", geometry=self.request, window=self.window, method=self.method, keep=self.keep,
                    at=self.at, band=self.band, rotations=self.rotations, weights=self.weights,
                    form_factor=asdict(self.factor) if self.factor else None,
                    instrument=asdict(self.instrument) if self.instrument else None,
                    hkl=c.hkl, angstrom=c.angstrom, grid=c.grid, cuda=c.use_gpu,
                    settings=c.settings, backend=c._backend.__name__,
                    sha256=c._backend.sha256, model_sha256=models().sha256,
                    environment={k:v for k,v in os.environ.items() if k.startswith("SW_")},
                    numpy=np.__version__, model=c.info)

    def run(self, *, save=None, scratch=None):
        c = self.calc
        start = time.perf_counter()
        if save is not None:
            save = Path(save)
            if save.suffix.lower() == ".zip":
                raise ValueError("Use an HDF5 output name, e.g. cut.h5")
            if save.exists():
                raise FileExistsError(save)
            save.parent.mkdir(parents=True, exist_ok=True)
        # Bound memory for multi-Q reductions, including energy-resolved masks
        # that must be applied before integrating a band.
        size = self.summary()["response_bytes"]
        if self.average or len(self.weights) > 1:
            size *= 1 + (len(self.energy_edges)-1 if self.band and self.instrument else 1)
        large = size > 128 * 2**20
        tmp = None
        if save is not None or large:
            tmp = TemporaryDirectory(dir=save.parent if save is not None else scratch)
        path = Path(tmp.name) / "measurement.h5" if tmp else BytesIO()
        try:
            with h5py.File(path, "w") as f, (TemporaryDirectory(dir=scratch) if large
                                            else nullcontext()) as work:
                f.attrs.update(schema="spin-waves/2", kind=self.g.kind, nw_raw=c.nraw)
                f["source"] = encode(self.source())
                f["model"] = encode(c.header)
                if self.count:
                    state = c._get_state()
                    z, ep = state.order, state.ep
                    f["prepared_order"], f["ep"] = z, ep
                    # Preserve the original order record for older readers.
                    record = (np.int32(len(z)).tobytes() + z.tobytes()
                              + np.hstack((ep.real, ep.imag)).tobytes())
                    f["order_bytes"] = np.frombuffer(record, dtype="u1")
                reducer = reduction(self, f, Path(work) if work else None)
                diagnostics = "dos" in f
                for direction, group in self.groups.items():
                    reducer.group = group
                    for k in group:
                        t0 = time.perf_counter()
                        raw, dos, modes = state.solve(k, direction, c.edges[0], c.edges[-1],
                                                      len(c.edges)-1, c.nraw, c.settings["delta"],
                                                      diagnostics)
                        reducer.add(tuple(k), raw, dos, modes, 1000*(time.perf_counter()-t0))
                        del raw
                reducer.finish()
                f.attrs.update(elapsed_s=time.perf_counter()-start, complete=True)
            if save is not None:
                publish(path, save)
                tmp.cleanup()
                return load(save)
            return result(path, tmp)
        except BaseException:
            if tmp:
                tmp.cleanup()
            raise


def queue(jobs, *, out, scratch=None):
    """Run named plans sequentially. Resume at the first missing measurement."""
    results = {}
    owned = None
    try:
        for name, job in jobs.items():
            if Path(name).name != name or name in ("", ".."):
                raise ValueError("Use simple names for queue entries")
            path = Path(out) / (name + ".h5")
            if path.exists():
                prior = load(path)
                if encode(prior.source) != encode(job.source()):
                    raise FileExistsError(f"{path} has a different recipe or native build")
                results[name] = prior
                continue
            # Share one state across adjacent cuts. Field scans can contain
            # many different models whose tables would not fit together.
            if owned is not None and owned is not job.calc:
                owned.close()
                owned = None
            if job.calc._state is None:
                owned = job.calc
            results[name] = job.run(save=path, scratch=scratch)
    finally:
        if owned is not None:
            owned.close()
    return results
