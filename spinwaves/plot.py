"""Plot-ready NumPy data, with Matplotlib imported only on request."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ._keywords import aliases


class panel(NamedTuple):
    data: np.ma.MaskedArray
    extent: tuple


@dataclass
class image:
    data: np.ma.MaskedArray
    x_edges: np.ndarray
    y_edges: np.ndarray
    xlabel: str
    ylabel: str
    panels: tuple = ()
    ticks: np.ndarray | None = None
    labels: list | None = None
    aspect: float | str = "auto"

    def plot(self, ax=None, **kwargs):
        ax = _axes(ax)
        kwargs.setdefault("cmap", "turbo")
        kwargs.setdefault("rasterized", True)
        ax.pcolormesh(self.x_edges, self.y_edges, self.data, **kwargs)
        ax.set(xlabel=self.xlabel, ylabel=self.ylabel, aspect=self.aspect)
        if self.ticks is not None:
            if self.labels:
                ax.set_xticks(self.ticks, self.labels)
            for x in self.ticks[1:-1]:
                ax.axvline(x, color="0.65", lw=0.65, ls="--")
        ax.set_xlim(self.x_edges[0], self.x_edges[-1])
        ax.set_ylim(self.y_edges[0], self.y_edges[-1])
        return ax


def _axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()
    return ax


def _edges(x):
    return np.r_[x[0], (x[1:] + x[:-1]) / 2, x[-1]]


def _panels(x, edges, data):
    # Match plot-mnf2.py. A transparent outside half-pixel at each end
    # lets neighboring panels meet on the waypoint without overpainting it.
    breaks = np.flatnonzero(np.diff(x) == 0) + 1
    panels = []
    for rows in np.split(np.arange(len(x)), breaks):
        steps = np.diff(x[rows])
        if not len(steps) or not np.allclose(steps, steps[0]):
            return ()
        half = steps[0] / 2
        doubled = np.ma.repeat(data[:, rows], 2, axis=1)
        doubled[:, [0, -1]] = np.ma.masked
        extent = (x[rows[0]] - half, x[rows[-1]] + half, edges[0], edges[-1])
        panels.append(panel(doubled, extent))
    return tuple(panels)


@dataclass
class view:
    values: np.ndarray
    axes: dict
    kind: str
    edges: np.ndarray | None
    labels: list | None = None
    aspect: float | str = "auto"

    bands: np.ndarray | None = None

    @property
    def energy_windows(self):
        return self.bands

    def energy_window(self, index):
        """Return the integrated map for one of the requested energy windows."""
        if self.bands is None or not isinstance(index, (int, np.integer)):
            raise ValueError("Select an energy window by index from a stack")
        return view(self.values[..., index], self.axes, self.kind, None, self.labels, self.aspect)

    band = energy_window

    def _smooth(self, sigma):
        if not sigma:
            return self.values
        if not np.isfinite(sigma) or sigma < 0 or self.edges is None:
            raise ValueError("A positive energy sigma needs a spectrum")
        from scipy.ndimage import gaussian_filter1d
        valid = np.isfinite(self.values)
        values = gaussian_filter1d(np.where(valid, self.values, 0.), sigma / np.diff(self.edges)[0],
                                   axis=-1, mode="constant")
        return np.where(valid, values, np.nan)

    @aliases(sigma="energy_sigma")
    def integrate(self, lo, hi, *, energy_sigma=0):
        if self.edges is None or not self.edges[0] <= lo < hi <= self.edges[-1]:
            raise ValueError("Integration needs bounds inside the spectrum")
        width = np.minimum(self.edges[1:], hi) - np.maximum(self.edges[:-1], lo)
        use = width > 0
        data = self._smooth(energy_sigma)[..., use]
        integral = np.nansum(data * width[use], axis=-1)
        integral = np.where(np.isfinite(data).any(axis=-1), integral, np.nan)
        return view(integral, self.axes, self.kind, None, self.labels, self.aspect)

    def slice(self, **where):
        if self.kind != "volume" or len(where) != 1:
            raise ValueError("Select one volume coordinate, e.g. slice(l=0)")
        key, value = next(iter(where.items()))
        pos = np.flatnonzero(np.isclose(self.axes[key], value, rtol=0, atol=1e-10))
        if len(pos) != 1:
            raise ValueError(f"No unique slice at {key}={value}")
        data = self.values.take(pos[0], axis=list(self.axes).index(key))
        axes = {k:v for k,v in self.axes.items() if k != key}
        return view(data, axes, "plane", self.edges, bands=self.bands)

    @aliases(sigma="energy_sigma")
    def image(self, energy_sigma=0):
        if self.bands is not None:
            raise ValueError("Use .energy_window(index) to select an integrated map")
        data = np.ma.masked_invalid(self._smooth(energy_sigma).T)
        if data.ndim != 2 or self.kind not in ("plane", "powder", "path"):
            raise ValueError("Select a cut or plane before making an image")
        if self.kind == "plane":
            (k, x), (l, y) = self.axes.items()
            return image(data, _edges(x), _edges(y), k, l, aspect=self.aspect)
        if self.kind == "powder":
            return image(data, self.axes["q_edges"], self.edges, "|Q| (1/Å)", "Energy")
        x = self.axes["x"]
        edges = _edges(x)
        if (np.diff(edges) <= 0).any():
            raise ValueError("Path contains consecutive zero-width cells")
        return image(data, edges, self.edges, "Momentum path", "Energy",
                     _panels(x, self.edges, data), self.axes.get("ticks"), self.labels)

    @aliases(sigma="energy_sigma")
    def plot(self, ax=None, *, energy_sigma=0, **kwargs):
        if self.bands is not None:
            raise ValueError("Use .energy_window(index) to select an integrated map")
        ax = _axes(ax)
        if self.kind == "point" and self.edges is not None:
            ax.stairs(self._smooth(energy_sigma), self.edges, baseline=None, **kwargs)
            ax.set_xlabel("Energy")
        elif self.kind == "modes":
            ax.plot(self.axes["x"], self.values, **kwargs)
        elif self.kind in ("path", "powder") and self.edges is None:
            if self.kind == "path":
                ax.plot(self.axes["x"], self.values, **kwargs)
            else:
                ax.stairs(self.values, self.axes["q_edges"], baseline=None, **kwargs)
        else:
            self.image(energy_sigma).plot(ax, **kwargs)
        return ax


def plot(data, ax=None, **kwargs):
    return data.plot(ax=ax, **kwargs)
