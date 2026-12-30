"""Load native modules on demand so saved measurements work without a build."""
import ctypes
import hashlib
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import math
import os
from pathlib import Path
import sys
from threading import RLock

import numpy as np


def grid_size(grid, dim):
    if isinstance(grid, (int, np.integer)):
        grid = (grid,) * dim
    grid = tuple(grid)
    if len(grid) == dim:
        grid += (1,) * (3 - dim)
    if (len(grid) != 3 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
                              or n < 1 for n in grid) or any(n != 1 for n in grid[dim:])):
        raise ValueError(f"Use a positive grid length or {dim} lengths for this cell")
    grid = tuple(map(int, grid))
    if math.prod(grid) >= 2**31:
        raise ValueError("Grid exceeds the solver index range")
    return grid


def _array(x, shape):
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite values with shape {shape}")
    return a


def _gpu_ready():
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        n = ctypes.c_int()
        return cuda.cuInit(0) == cuda.cuDeviceGetCount(ctypes.byref(n)) == 0 and n.value > 0
    except (OSError, AttributeError):
        return False


_lock = RLock()


def _locations(build=None):
    root = Path(build or os.getenv("spinwaves_build") or Path(__file__).resolve().parents[1] / "build")
    return [str(p.resolve()) for p in (root, root / "cpu", root / "gpu")]


def _extension(name, build=None):
    with _lock:
        paths = _locations(build)
        spec = PathFinder.find_spec(name, paths)
        if not spec:
            raise ImportError(f"Missing {name} under {paths[0]}. Build the spinwaves_python target.")
        if name in sys.modules:
            module = sys.modules[name]
            if module.__file__ != spec.origin:
                raise ImportError(f"Already loaded {name} from {module.__file__}. Restart Python to change builds.")
            return module
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.sha256 = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
        sys.modules[name] = module
        return module


def models():
    return _extension("_spinwaves_model")


def backend(build, use_gpu):
    if use_gpu is None:
        use_gpu = bool(PathFinder.find_spec("_spinwaves_gpu", _locations(build))) and _gpu_ready()
    if type(use_gpu) is not bool:
        raise ValueError("use_gpu must be True, False or None")
    if use_gpu and not _gpu_ready():
        raise RuntimeError("No CUDA device available")
    return _extension("_spinwaves_gpu" if use_gpu else "_spinwaves_cpu", build), use_gpu


def describe(model, cuda):
    # Retain the historical HDF5 header keys for old analysis tools.
    cell = model.cell
    a = 2*np.pi * np.linalg.inv(cell.reciprocal).T
    a[:cell.dim] = cell.vectors
    info = dict(dim=cell.dim, units=cell.angstrom or 1., cuda=cuda,
                fields=model.fields.tolist(), order=model.order.tolist(),
                sites=cell.sites.tolist(), frames=cell.frames.tolist(),
                exchanges=[[i,j,d.tolist(),v.tolist()] for i,j,d,v in model.exchanges])
    if model.spin is not None:
        info["default_spin"] = model.spin
    for i, (v, b) in enumerate(zip(a, cell.reciprocal), 1):
        info[f"a{i}"] = v.tolist()
        info[f"b{i}"] = b.tolist()
    return info
