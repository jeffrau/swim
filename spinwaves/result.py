"""In-memory and file-backed measurements."""
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import NamedTuple

import h5py
import numpy as np

from ._archive import convert
from ._keywords import aliases
from .neutrons import factor, polarized, projected, unit_q
from .plot import view


class order_solution(NamedTuple):
    order: np.ndarray
    gradient: np.ndarray
    energies: np.ndarray
    residuals: np.ndarray
    rejected: int
    angular_minimum: float
    covariance_probe: float

    @property
    def energy(self):
        return float(self.energies[-1])


def _tadpole(settings):
    mode = settings.get("tadpole", "auto")
    if mode != "auto":
        return mode
    centred = settings.get("self_consistent") == "quartic" and settings.get("corrections") != "one_loop"
    return "off" if centred or settings.get("linear") else "perturbative"


def _reference_summary(settings):
    mode = "vertex_product" if settings.get("vertex_product") else settings.get("resummation")
    info = dict(resummation=mode) if mode else {}
    if settings.get("self_consistent") != "quartic":
        return info
    loop = settings.get("corrections") == "one_loop"
    return dict(**info, self_consistent="quartic", corrections="one_loop" if loop else "none",
                tadpole=_tadpole(settings))


def encode(obj):
    def default(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(f"Cannot serialize {type(x)}")
    return json.dumps(obj, default=default, allow_nan=False, sort_keys=True)


def publish(path, destination, *, copy=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".zip":
        raise ValueError("Use an HDF5 output name, e.g. cut.h5")
    if not copy and path.stat().st_dev == destination.parent.stat().st_dev:
        os.link(path, destination)
    else:
        with TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "result.h5"
            if isinstance(path, BytesIO):
                staged.write_bytes(path.getbuffer())
            else:
                shutil.copyfile(path, staged)
            os.link(staged, destination)


def load(path, *, supersample=None, powder=None):
    path = Path(path).resolve()
    if path.suffix.lower() == ".zip":
        tmp = TemporaryDirectory()
        out = Path(tmp.name) / "measurement.h5"
        convert(path, out, keep="tensor" if powder is None else "channels",
                powder=powder, supersample=supersample)
        return result(out, tmp)
    return result(path)


def info(path):
    return load(path).summary()


class result:
    def __init__(self, path, tmp=None):
        self.path, self._tmp = path, tmp
        with h5py.File(path, "r") as f:
            schema = f.attrs.get("schema")
            if not f.attrs.get("complete") or schema not in ("spin-waves/1", "spin-waves/2"):
                raise ValueError("Incomplete or unsupported measurement")
            self.kind = f.attrs["kind"]
            self.edges = f["omega_edges"][:]
            self.available = tuple(f.keys())
            self.relaxation = None
            if "order_relaxation" in f:
                record = json.loads(f["order_relaxation"][()])
                for key in ("order", "gradient", "energies", "residuals"):
                    record[key] = np.asarray(record[key])
                self.relaxation = order_solution(**record)
            self.reuse = None
            if "direct_solves" in f.attrs:
                self.reuse = dict(solver_points=len(f["solver_iq"]), direct_solves=int(f.attrs["direct_solves"]),
                                  reuse_reason=f.attrs["reuse_reason"])
            self.model = json.loads(f["model"][()]) if "model" in f else None
            self.source = json.loads(f["source"][()] if "source" in f else f.attrs["source"])
            # Files predating the observation window always used legacy broadening.
            if self.model is not None:
                self.model.setdefault("broadening", "legacy")
                if "settings" in self.source:
                    self.source["settings"].setdefault("broadening", self.model["broadening"])
            # A stored quartic run without a method predates acceleration.
            # Preserve its iteration on replay without changing the file.
            settings = self.source.get("settings", {})
            if settings.get("self_consistent") == "quartic":
                settings.setdefault("solver", {}).setdefault("quartic_solver", "mixing")
            self.bands = self.edges if self.source.get("bands") is not None else None
            self.nraw = f.attrs.get("nw_raw")
            self.legacy = schema == "spin-waves/1"
            self.averaged = bool(f.attrs.get("averaged", self.kind == "powder"))
            self.labels, self.aspect = None, "auto"
            self.elapsed = float(f.attrs["elapsed_s"]) if "elapsed_s" in f.attrs else None
            if self.legacy:
                self.shape = (len(f["intensity"]),)
                if self.kind == "powder":
                    self.axes = dict(q_edges=f["q_edges"][:])
                else:
                    x = np.r_[0., np.cumsum(np.linalg.norm(np.diff(f["q"][:], axis=0), axis=1))]
                    self.axes = dict(x=x, ticks=x[np.r_[0, np.flatnonzero(np.diff(x)==0), len(x)-1]])
                self.single = False
                self.native = len(self.edges[:-1])/self.nraw if self.nraw else None
            else:
                self.shape = tuple(map(int, f.attrs["shape"]))
                self.axes = {k:f["axes"][k][:] for k in f["axes"]}
                self.single = self.source["at"] is not None or self.source["band"] is not None
                self.native = (len(f["solver_edges"])-1)/self.nraw
                g = self.source["geometry"]
                if self.kind == "path":
                    self.labels = g["labels"] or ["(" + ", ".join(f"{x:g}" for x in p) + ")"
                                                  for p in g["points"]]
                if self.kind == "plane":
                    frame = g["frame"]
                    b = np.array([self.source["model"][f"b{i}"] for i in range(1, 4)])
                    matrix = dict(hkl=self.source["hkl"], primitive=b, grid=b/np.array(self.source["grid"]))
                    u, v = np.array([g["u"], g["v"]]) @ matrix.get(frame, np.eye(3))
                    if abs(u @ v) < 1e-10:
                        self.aspect = np.linalg.norm(v) / np.linalg.norm(u)

    def spin_model(self):
        """Rebuild the input model and its initial directions from a single measurement."""
        from .native import models

        if "model" not in self.source or "inputs" in self.source:
            raise ValueError("Use an individual measurement with a recorded input model")
        data = self.source["model"]
        axes = {f"a{i}": data[f"a{i}"] for i in range(1, data["dim"]+1)}
        cell = models().unit_cell(**axes, sites=data["sites"], frames=data["frames"],
                                  angstrom=self.source["angstrom"], hkl=self.source["hkl"])
        model = models().spin_model(cell, fields=data["fields"], order=data["order"] or None)
        if "default_spin" in data:
            model.spin = data["default_spin"]
        for i, j, shift, exchange in data["exchanges"]:
            model.add_exchange(i, j, shift, exchange, reverse=False)
        if "rotation" in self.source:
            spec = self.source["rotation"]
            model = model.rotating_frame(q=spec["requested_q"], axis=spec["axis"], frame=spec["frame"])
        return model

    def summary(self):
        size = self.path.getbuffer().nbytes if isinstance(self.path, BytesIO) else self.path.stat().st_size
        return dict(kind=self.kind, shape=self.shape, energy=(float(self.edges.min()), float(self.edges.max())),
                    bins=len(self.bands) if self.bands is not None else len(self.edges)-1,
                    keep=self.source["keep"], elapsed_s=self.elapsed,
                    size_mib=size / 2**20, **(self.reuse or {}),
                    **_reference_summary(self.source.get("settings", {})),
                    **({"rotation":self.source["rotation"]} if "rotation" in self.source else {}))

    def save(self, path):
        if Path(path).exists():
            raise FileExistsError(path)
        publish(self.path, path, copy=True)

    @property
    def energy_windows(self):
        """Bounds of stacked integrated maps, in the requested order."""
        return self.bands

    @property
    def energy(self):
        """Bin centers. For a band integral use edges for the two bounds."""
        if self.source.get("band") or self.bands is not None:
            raise ValueError("A band integral has no energy axis. Use edges for its bounds.")
        return (self.edges[1:] + self.edges[:-1]) / 2

    @property
    def q(self):
        """Cartesian measurement centers, or shell centers in inverse angstroms."""
        if self.kind == "powder":
            edges = self.axes["q_edges"]
            return (edges[:-1] + edges[1:]) / 2
        return self.array("q").reshape(*self.shape, 3)

    def array(self, key, row=None):
        """Copy a named dataset or selected rows, without keeping an HDF5 handle open."""
        if key not in self.available:
            raise ValueError(f"{key} was not retained. Available: {self.available}")
        with h5py.File(self.path, "r") as f:
            return f[key][()] if row is None else f[key][row]

    def _part(self, key, part, row, scale):
        if key not in self.available:
            raise ValueError(f"{key} was not retained. This operation needs keep='tensor'.")
        if part not in (None, "tt", "ll", "tl"):
            raise ValueError("Use tt, ll, tl or omit part for the sum")
        if row is not None and not isinstance(row, (int, np.integer)):
            raise ValueError("Specify a single row number")
        rows = slice(None) if row is None else row
        with h5py.File(self.path, "r") as f:
            channels = range(3) if part is None else [("tt", "ll", "tl").index(part)]
            data = None
            for i in channels:
                if data is None:
                    data = f[key][rows, i]
                else:
                    data += f[key][rows, i]
        if scale is None:
            scale = "density" if self.native is not None else "native"
        if scale not in ("density", "native"):
            raise ValueError("Use density or native scale")
        if self.legacy and scale == "density":
            if self.native is None:
                raise ValueError("Unknown archive supersampling. Supply supersample on ZIP import.")
            data *= self.native
        if not self.legacy and scale == "native":
            if self.source["band"] or self.bands is not None:
                raise ValueError("A band integral has no native spectrum")
            data /= self.native
        return data

    def _shape(self, data, row=None):
        trailing = data.shape[(1 if row is None else 0) + int(self.single):]
        return data.reshape((self.shape if row is None else ()) + trailing)

    def _view(self, data, edges=None):
        return view(self._shape(data), self.axes, self.kind,
                    None if self.single or self.bands is not None else (self.edges if edges is None else edges),
                    self.labels, self.aspect, self.bands)

    def _spin(self, part, row, scale):
        if "sites" not in self.available:
            return self._part("tensor", part, row, scale)
        q = self.array("q", row)
        v = np.exp(-1j * (q @ np.array(self.model["sites"]).T))
        n = v.shape[-1]
        raw = self._part("sites", part, row, scale)
        blocks = raw.reshape(*raw.shape[:-2], n, 3, n, 3)
        return -1j * np.einsum("...i,...j,...wiajb->...wab", v, v.conj(), blocks)

    def tensor(self, part=None, *, row=None, scale=None):
        if self.averaged:
            raise ValueError("Use projected_tensor() for a projected window average")
        return self._shape(self._spin(part, row, scale), row)

    def _direction(self, row=None):
        q, approach = self.array("q", row), self.array("approach", row)
        if self.source.get("instrument"):
            # Entirely forbidden rows have no projector and contain only NaNs.
            empty = ~self.array("accepted", row).any(axis=-1, keepdims=True)
            approach = np.where(empty, [0., 0., 1.], approach)
        return unit_q(q, approach)

    def _magnetic(self, part, row, scale):
        if self.averaged:
            return self._part("magnetic", part, row, scale)
        return projected(self._spin(part, row, scale), self._direction(row)[..., None, :])

    def projected_tensor(self, part=None, *, row=None, scale=None):
        """Neutron tensor P S P, projected at each momentum before averaging."""
        return self._shape(self._magnetic(part, row, scale), row)

    magnetic = projected_tensor

    @aliases(angstrom="angstrom_per_unit")
    def intensity(self, part=None, *, scale=None, form_factor=None, angstrom_per_unit=None):
        data = self._part("intensity", part, None, scale)
        if form_factor is not None:
            if self.averaged or self.source.get("form_factor"):
                raise ValueError("Apply form factors once, before averaging")
            length = self.source.get("angstrom") if angstrom_per_unit is None else angstrom_per_unit
            if length is None or not 0 < length < np.inf:
                raise ValueError("Provide the length unit in angstroms")
            radius = np.linalg.norm(self.array("q"), axis=-1)/length
            data *= factor(form_factor)(radius)[:, None]**2
        return self._view(data)

    def _channel(self, kind, axis, part, incident=None):
        if isinstance(axis, str):
            if axis != "q":
                raise ValueError("Use a Cartesian axis or 'q'")
            if self.averaged:
                odd = self._part("chiral_q", part, None, None)
                if kind == "chiral":
                    return self._view(odd)
                total = self._part("intensity", part, None, None)
                if incident not in (None, "+", "-"):
                    raise ValueError("incident must be '+', '-' or None")
                signal = total + {None:0, "+":1, "-":-1}[incident] * odd
                return self._view(total * 0 if kind == "nsf" else signal)
            p = self._direction()[:, None, :]
        else:
            p = np.asarray(axis, dtype=float)
            if p.shape != (3,):
                raise ValueError("Use a Cartesian axis or 'q'")
        return self._view(polarized(self._magnetic(part, None, None), p, kind, incident))

    def sf(self, axis, *, part=None, incident=None):
        return self._channel("sf", axis, part, incident)

    def nsf(self, axis, *, part=None):
        return self._channel("nsf", axis, part)

    def chiral(self, axis, *, part=None):
        return self._channel("chiral", axis, part)

    def coverage(self):
        n = self.array("drawn")[:, None]
        counts = self.array("accepted")
        coverage = np.divide(counts, n, out=np.zeros_like(counts, dtype=float), where=n > 0)
        if "accepted_bins" in self.available:
            edges = self.array("solver_edges")
            bins = self.array("accepted_bins")
            lo, hi = np.atleast_2d(self.edges).T
            overlap = np.minimum(edges[bins+1], hi[:,None]) - np.maximum(edges[bins], lo[:,None])
            overlap = np.maximum(overlap, 0.)
            coverage = coverage @ (overlap / overlap.sum(axis=1, keepdims=True)).T
        elif self.single and coverage.shape[1] > 1:
            edges = self.array("solver_edges")
            lo, hi = self.edges
            width = np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)
            coverage = np.average(coverage, weights=width[width > 0], axis=1)[:, None]
        return self._view(coverage)

    def stderr(self):
        return self._view(self.array("stderr"))

    def dos(self):
        if "sector_dos" in self.available:
            raise ValueError("Use array('sector_dos') for the distinct rotating momenta, "
                             "in the order of array('rotation_shifts')")
        return self._view(self.array("dos"), self.array("dos_edges"))

    def reference_energies(self):
        """Path energies of the harmonic or converged quartic reference Hamiltonian."""
        if self.kind != "path":
            raise ValueError("Use array('en0') for individual mode energies")
        return view(self.array("en0"), self.axes, "modes", None)

    modes = reference_energies

    @aliases(sigma="energy_sigma")
    def integrate(self, lo, hi, *, energy_sigma=0):
        return self.intensity(scale="density").integrate(lo, hi, energy_sigma=energy_sigma)

    @aliases(sigma="energy_sigma")
    def image(self, energy_sigma=0):
        return self.intensity().image(energy_sigma)

    @aliases(sigma="energy_sigma")
    def plot(self, ax=None, *, energy_sigma=0, **kwargs):
        return self.intensity().plot(ax=ax, energy_sigma=energy_sigma, **kwargs)


def average(results, weights=None):
    """Population average for independently solved domains in one Cartesian frame."""
    from contextlib import ExitStack

    results = list(results)
    weights = np.asarray(np.ones(len(results)) if weights is None else weights, dtype=float)
    if (weights.shape != (len(results),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not weights.sum() > 0):
        raise ValueError("Use nonnegative populations with a positive sum")
    weights = weights / weights.sum()
    first = results[0]
    if any(r.legacy != first.legacy or r.kind != first.kind or r.source["keep"] != first.source["keep"]
           or r.source["keep"] == "sites" or r.nraw != first.nraw for r in results):
        raise ValueError("Use matching tensor or channel results with the same sampling conventions")
    keys = ("omega_edges", "q", "iq", "approach", "solver_edges", "eligible", "drawn",
            "target", "accepted", "accepted_bins", "q_edges", "counts", "sample_domain",
            "domain_eligible", "domain_drawn", "domain_accepted")
    for r in results[1:]:
        for k in ("at", "band", "bands", "sigma", "form_factor", "instrument", "angstrom", "hkl", "window", "grid"):
            if r.source.get(k) != first.source.get(k):
                raise ValueError(f"Mismatched domain setting {k}")
        for k in ("l1", "l2", "l3", "b1", "b2", "b3", "del", "temperature", "statistics",
                  "broadening", "refine_green", "vertex_product", "resummation", "self_consistent",
                  "corrections", "tadpole"):
            if r.model.get(k) != first.model.get(k):
                raise ValueError(f"Mismatched domain setting {k}")
        if r.axes.keys() != first.axes.keys() or any(
                not np.array_equal(v, r.axes[k]) for k, v in first.axes.items()):
            raise ValueError("Mismatched domain axes")
        for k in keys:
            if (k in first.available) != (k in r.available) or (
                    k in first.available and not np.array_equal(first.array(k), r.array(k))):
                raise ValueError(f"Mismatched domain coordinates or coverage for {k}")
    tmp = TemporaryDirectory()
    dest = Path(tmp.name) / "domains.h5"
    source = dict(first.source, populations=weights, inputs=[r.source for r in results])
    with ExitStack() as stack, h5py.File(dest, "w") as out:
        files = [stack.enter_context(h5py.File(r.path, "r")) for r in results]
        original = files[0]
        for k, v in original.attrs.items():
            if k not in ("source", "elapsed_s", "direct_solves", "reuse_reason"):
                out.attrs[k] = v
        if first.legacy:
            out.attrs["source"] = encode(source)
        else:
            out["source"] = encode(source)
        for k in (*keys, "model", "axes"):
            if k in original:
                original.copy(k, out)
        for i, f in enumerate(files):
            domain = out.create_group(f"domains/{i}")
            for k in ("model", "order_bytes", "prepared_order", "ep", "order_relaxation", "prep_log", "domains"):
                if k in f:
                    f.copy(k, domain)
        for key in ("intensity", "tensor", "magnetic", "chiral_q"):
            if key in original:
                a = original[key]
                out.create_dataset(key, a.shape, a.dtype, chunks=a.chunks)
                for row in range(len(a)):
                    out[key][row] = sum(w * f[key][row] for w, f in zip(weights, files) if w)
    return result(dest, tmp)
