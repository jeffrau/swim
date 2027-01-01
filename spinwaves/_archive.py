"""Shared writer for live calculations and read-only legacy archives."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import h5py
import numpy as np

from ._spectra import powder_reduction, indices, project, read_arrays


SCHEMA = "spin-waves/1"
MODEL_KEYS = ("a1", "a2", "a3", "b1", "b2", "b3", "sites", "frames", "exchanges",
              "fields", "S", "l1", "l2", "l3", "pinning", "del", "nw", "wmin", "wmax",
              "ew_dipolar", "ew_lambda", "ew_cutoff")
MODES = ("en0", "sigma_re", "sigma_im", "en2_min", "en2_max")


@contextmanager
def result_file(destination, source):
    """Publish a complete result once. Refuse to replace a different calculation."""
    path = Path(destination)
    recipe = json.dumps(source, sort_keys=True, allow_nan=False)
    if path.exists():
        with h5py.File(path, "r") as previous:
            if (previous.attrs.get("schema") != SCHEMA or not previous.attrs.get("complete")
                    or previous.attrs.get("source") != recipe):
                raise FileExistsError(f"{path} does not match this calculation. Choose a new output.")
        print(f"{path} already complete")
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "result.h5"
        with h5py.File(tmp, "w") as f:
            f.attrs.update(schema=SCHEMA, source=recipe, channels="TT LL TL")
            yield f
            f.attrs["complete"] = True
        os.link(tmp, path)


class reduction:
    """Write small path rows incrementally or accumulate one powder histogram."""

    def __init__(self, f, count, keep, powder, supersample):
        if keep not in ("channels", "tensor", "sites"):
            raise ValueError("Invalid tensor retention setting")
        if supersample is not None and (type(supersample) is not int or supersample <= 0):
            raise ValueError("Supersampling must be a positive integer")
        if powder is not None and keep != "channels":
            raise ValueError("Powder output contains shell averages only")
        if count == 0:
            raise ValueError("Empty calculation")
        self.f = f
        self.count = count
        self.keep = keep
        self.powder = powder
        self.supersample = supersample
        self.rows = 0
        self.datasets = {}

    def start(self, m, model):
        f = self.f
        self.model = model
        f["model"] = json.dumps(model, allow_nan=False)
        f.attrs["kind"] = "powder" if self.powder is not None else "path"
        nw, lo, hi = m["nw"], m["wmin"], m["wmax"]
        if nw < 2 or hi <= lo or m["del"] <= 0:
            raise ValueError("Invalid energy grid or linewidth")
        f["omega_edges"] = np.linspace(lo, hi, nw + 1)
        if self.supersample is not None:
            # The nonlinear solver sums internal samples in each bin.
            nraw = max(nw, int(np.floor((hi - lo) / m["del"] * self.supersample + 0.5)))
            f.attrs.update(supersample=self.supersample, nw_raw=nraw)
        if self.powder is not None:
            self.average = powder_reduction(m, **self.powder)
            if self.average.seen.size != self.count:
                raise ValueError("Powder requires exactly one spectrum per grid point")
            return
        # The DOS histogram uses ws.back(), one bin short of wmax.
        f["dos_edges"] = np.linspace(lo, hi - (hi - lo) / nw, nw + 1)
        n = len(m["sites"])
        shapes = dict(iq=(3,), q=(3,), approach=(3,), en0=(n,), sigma_re=(n,),
                      sigma_im=(n,), en2_min=(), en2_max=(), dos=(nw,), intensity=(3, nw))
        for key, shape in shapes.items():
            self.datasets[key] = f.create_dataset(key, (self.count, *shape),
                                                  dtype="i8" if key == "iq" else "f8")
        if self.keep in ("tensor", "sites"):
            dim = 3 if self.keep == "tensor" else 3 * n
            self.datasets[self.keep] = f.create_dataset(
                self.keep, (self.count, 3, nw, dim, dim), dtype="c16",
                chunks=(1, 1, min(nw, max(1, 65536 // dim**2)), dim, dim))

    def add(self, m, read, direction=None, point_ms=None):
        model = {key: m[key] for key in MODEL_KEYS}
        for key in ("self_consistent", "corrections", "tadpole", "resummation"):
            if key in m:
                model[key] = m[key]
        if m.get("vertex_product", False):
            model["vertex_product"] = True
        if m.get("refine_green", False):
            model["refine_green"] = True
        if m.get("broadening", "legacy") != "legacy":
            model["broadening"] = m["broadening"]
        if m.get("statistics", "quantum") != "quantum":
            model["statistics"] = m["statistics"]
        if m.get("temperature", 0):
            model["temperature"] = m["temperature"]
        if not self.rows:
            self.start(m, model)
            if point_ms is not None and self.powder is None:
                self.datasets["point_ms"] = self.f.create_dataset("point_ms", (self.count,), dtype="f8")
        elif self.model != model:
            raise ValueError(f"Inconsistent model or energy grid at row {self.rows}")
        iq = indices(m, "iq")
        physical = np.divide(iq, indices(m, "l")) @ indices(m, "b")
        if not np.allclose(physical, m["q"], rtol=2e-12, atol=2e-12):
            raise ValueError(f"Inconsistent physical momentum at {iq}")
        raw, dos = read_arrays(m, read)
        if self.powder is not None:
            self.average.add(iq, raw)
        else:
            approach = np.asarray(m["approach"])
            if direction is not None:
                # Without dipoles a single batch can span several segments.
                # Each visit to Q=0 still has its own polarization direction.
                approach = np.divide(direction, indices(m, "l")) @ indices(m, "b")
                if np.linalg.norm(approach):
                    approach /= np.linalg.norm(approach)
                if m["ew_dipolar"] and not np.allclose(approach, m["approach"], atol=1e-13):
                    raise ValueError(f"Dipolar approach mismatch at {iq}")
            intensity, tensor = project(raw, m["sites"], m["q"], approach, self.keep == "tensor")
            values = dict(iq=iq, q=m["q"], approach=approach, intensity=intensity, point_ms=point_ms,
                          tensor=tensor, sites=raw, dos=dos, **{k: m[k] for k in MODES})
            for key, ds in self.datasets.items():
                value = np.asarray(values[key])
                if value.shape != ds.shape[1:] or not np.isfinite(value).all():
                    raise ValueError(f"Invalid {key} at row {self.rows}")
                ds[self.rows] = value
        self.rows += 1

    def finish(self):
        if self.rows != self.count:
            raise ValueError(f"Expected {self.count} rows, received {self.rows}")
        if self.powder is not None:
            self.f["intensity"] = self.average.finish()
            self.f["q_edges"] = self.average.edges
            self.f["counts"] = self.average.counts


def convert(archive, destination, *, keep="channels", powder=None, supersample=None):
    """Read a numbered path or a complete powder ZIP without extracting files."""
    archive = Path(archive)
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Ambiguous ZIP with duplicate member names")
        manifests = [n for n in names if n.endswith("-manifest.data")]
        if powder is None:
            manifests.sort(key=lambda n: int(n.rsplit("-", 2)[1]))
            if any(n != f"{archive.stem}-{i}-manifest.data" for i, n in enumerate(manifests)):
                raise ValueError("Expected a contiguous zero-based path matching the archive stem")
        source = dict(archive=str(archive.resolve()), mtime_ns=archive.stat().st_mtime_ns,
                      powder=powder, keep=keep, supersample=supersample)
        with result_file(destination, source) as f:
            if f is None:
                return
            reducer = reduction(f, len(manifests), keep, powder, supersample)
            for i, name in enumerate(manifests):
                m = json.loads(z.read(name))
                if i == 0 and m.get("file_order") in z.NameToInfo:
                    f["order_bytes"] = np.frombuffer(z.read(m["file_order"]), dtype="u1")
                reducer.add(m, z.read)
            reducer.finish()
