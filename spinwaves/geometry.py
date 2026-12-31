"""All momenta are row vectors. Only the solver index is reduced modulo the grid."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ._keywords import aliases
from .native import _array
from .shells import shells


def point(q, *, frame="hkl", approach=None):
    return dict(kind="point", q=q, frame=frame, approach=approach)


def path(points, *, frame="hkl", count=None, labels=None):
    """Keep the two one-sided visits to every interior waypoint."""
    if len(points) < 2 or (labels is not None and len(labels) != len(points)):
        raise ValueError("A path needs at least two points and one label per waypoint")
    if count is not None and (type(count) is not int or count < 2 or len(points) != 2):
        raise ValueError("count applies to a straight path and must be at least two")
    return dict(kind="path", points=points, frame=frame, count=count, labels=labels)


def plane(pattern=None, *, u=None, v=None, u_range, v_range, origin=(0, 0, 0),
          frame="hkl", approach=None):
    """Explicit vectors or the short plane notation used by gpu-monte-carlo."""
    if pattern is not None:
        names = sorted(set(pattern) - {"0"})
        if (len(pattern) != 3 or len(names) != 2 or not set(names) <= set("hkl")
                or u is not None or v is not None):
            raise ValueError("Use e.g. 'hhk', 'hk0' or supply explicit u and v")
        u, v = [[int(c == name) for c in pattern] for name in names]
    if u is None or v is None:
        raise ValueError("Supply a plane pattern or both u and v")
    return dict(kind="plane", origin=origin, u=u, v=v, u_range=u_range, v_range=v_range,
                frame=frame, approach=approach, pattern=pattern)


def volume(*, h, k, l, frame="hkl", approach=None):
    return dict(kind="volume", h=h, k=k, l=l, frame=frame, approach=approach)


@aliases(q="q_range", bins="q_bins")
def powder(*, q_range, q_bins):
    """Radial shells in inverse angstroms."""
    lo, hi = q_range
    if not 0 < lo < hi < math.inf or type(q_bins) is not int or q_bins <= 0:
        raise ValueError("Use positive shell limits in inverse angstroms and a positive bin count")
    return dict(kind="powder", q=q_range, bins=q_bins)


def box(*directions, axes=None, half_width=None):
    """Pairs of (direction, half width) relative to each requested center."""
    if directions:
        if axes is not None or half_width is not None:
            raise ValueError("Use direction/width pairs or axes and half_width")
        axes, half_width = zip(*directions)
    if axes is None or half_width is None or not 1 <= len(axes) <= 3:
        raise ValueError("Supply one to three (axis, half width) pairs")
    widths = np.broadcast_to(half_width, (len(axes),)).astype(float)
    if not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("Half widths must be finite and positive")
    return dict(axes=_array(axes, (len(axes), 3)).tolist(), half_width=widths.tolist())


def sample(n, seed=0):
    if type(n) is not int or n <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("Use a positive sample count and a nonnegative integer seed")
    return dict(n=n, seed=seed)


def _axis(spec):
    lo, hi, n = spec
    if type(n) is not int or n < 2 or not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Use (start, stop, count) with increasing limits and count >= 2")
    return np.linspace(lo, hi, n)


def _nodes(lo, hi):
    lo = np.ceil(np.asarray(lo) - 1e-9).astype(int)
    hi = np.floor(np.asarray(hi) + 1e-9).astype(int)
    shape = np.maximum(0, hi - lo + 1)
    return np.indices(shape).reshape(3, -1).T + lo


def _exact(coords, step, dim):
    # Only translations of the physical cell quantize momentum. The padded
    # rows complete a coordinate system but impose no boundary condition.
    if not np.isfinite(coords).all():
        raise ValueError("Invalid or oversized grid coordinates")
    if dim < 3:
        coords = coords.copy()
        coords[..., dim:] = 0.
    iq = np.rint(coords)
    if (np.abs(iq) >= 2**31).any():
        raise ValueError("Invalid or oversized grid coordinates")
    bad = np.any(np.abs(coords - iq) > 1e-8, axis=-1)
    if bad.any():
        pos = coords[bad][0]
        # Rounding alone is not nearest on an oblique reciprocal lattice.
        radius = np.linalg.norm((np.rint(pos) - pos) @ step)
        reach = np.linalg.norm(np.linalg.inv(step), axis=0) * radius
        reach[dim:] = 0.
        nodes = _nodes(pos - reach, pos + reach)
        errors = np.linalg.norm((nodes - pos) @ step, axis=1)
        i = errors.argmin()
        raise ValueError(f"Off-grid Q at grid coordinates {pos}. Nearest index {nodes[i]}, "
                         f"Cartesian offset {(nodes[i] - pos) @ step}")
    return iq.astype(np.int64)


def _centers(g, frame, step, dim, other_steps=()):
    kind = g["kind"]
    if kind == "path":
        way = _array(g["points"], (len(g["points"]), 3)) @ frame
        if g["count"] is None:
            # A path with implicit sampling visits the common exact points.
            nodes = np.hstack([_exact(way @ np.linalg.inv(s), s, dim) for s in (step, *other_steps)])
        segments, directions, ticks = [], [], [0.]
        for i, (a, b) in enumerate(zip(way, way[1:])):
            # A purely transverse segment still has two distinct endpoints.
            n = g["count"] or max(2, 1 + math.gcd(*(nodes[i+1] - nodes[i])))
            length = np.linalg.norm(b - a)
            if length < 1e-12:
                raise ValueError("Zero length path segment")
            segments.append(np.linspace(a, b, n))
            directions.extend([(b - a) / length] * n)
            ticks.append(ticks[-1] + length)
        q = np.concatenate(segments)
        x = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        return q, np.array(directions), dict(x=x, ticks=np.array(ticks))
    if kind == "point":
        q = _array(g["q"], (3,))[None, :] @ frame
        axes = {}
    elif kind == "plane":
        u, v = _array([g["u"], g["v"]], (2, 3))
        if np.linalg.matrix_rank([u, v]) != 2:
            raise ValueError("Dependent plane axes")
        x, y = _axis(g["u_range"]), _axis(g["v_range"])
        names = sorted(set(g["pattern"]) - {"0"}) if g["pattern"] else ("u", "v")
        axes = dict(zip(names, (x, y)))
        q = (_array(g["origin"], (3,)) + x[:, None, None] * u
             + y[None, :, None] * v).reshape(-1, 3) @ frame
    else:
        axes = {k: _axis(g[k]) for k in ("h", "k", "l")}
        q = np.stack(np.meshgrid(*axes.values(), indexing="ij"), axis=-1).reshape(-1, 3) @ frame
    direction = np.zeros(3)
    if g["approach"] is not None:
        direction = _array(g["approach"], (3,)) @ frame
        if not np.linalg.norm(direction):
            raise ValueError("Zero approach direction")
        direction /= np.linalg.norm(direction)
    return q, np.broadcast_to(direction, q.shape), axes


def _boxes(q, window, frame, step, dim):
    # A two-axis box is a rectangle with exactly zero thickness in the
    # remaining direction. Widths use the reciprocal metric of each axis.
    axes = np.array(window["axes"])
    vectors = axes @ frame
    lengths = np.linalg.norm(vectors, axis=1)
    if (lengths == 0).any():
        raise ValueError("Zero box axis")
    unit = vectors / lengths[:, None]
    if not np.allclose(unit @ unit.T, np.eye(len(unit)), atol=1e-10):
        raise ValueError("Box axes must be perpendicular")
    widths = window["half_width"] * lengths / np.linalg.norm(axes, axis=1)
    inv = np.linalg.inv(step)
    reach = widths @ np.abs(unit @ inv)
    # A grid window enumerates periodic nodes at the center's transverse Q.
    # Never let the arbitrary vacuum padding set its resolution or cost.
    reach[dim:] = 0.
    for center in q:
        c = center @ inv
        c[dim:] = 0.
        nodes = _nodes(c - reach, c + reach)
        offset = (nodes - c) @ step
        along = offset @ unit.T
        inside = (np.abs(along) <= widths + 1e-10).all(axis=1)
        inside &= np.linalg.norm(offset - along @ unit, axis=1) <= 1e-9
        yield nodes[inside]


@dataclass
class geometry:
    kind: str
    axes: dict
    centers: np.ndarray
    directions: np.ndarray
    target: np.ndarray
    iq: np.ndarray
    eligible: np.ndarray
    drawn: np.ndarray
    shells: shells | None = None
    domain: np.ndarray | None = None
    domain_eligible: np.ndarray | None = None
    domain_drawn: np.ndarray | None = None

    @property
    def shape(self):
        if self.kind == "point":
            return ()
        if self.kind in ("powder", "path"):
            return (len(self.drawn),)
        return tuple(map(len, self.axes.values()))


def resolve(calc, g, window, method, *, steps=()):
    kind = g["kind"]
    dim = calc.info["dim"]
    step = steps[0] if steps else calc.step
    if method != "exact":
        if not isinstance(method, dict):
            raise ValueError("Use momentum_sampling='exact' or sw.sample(n, seed)")
        method = sample(**method)
    if kind == "powder":
        if window or calc.dipolar or calc.info["dim"] != 3:
            raise ValueError("Powder requires a 3D nondipolar cell without an additional window")
        edges = np.linspace(*g["q"], g["bins"] + 1)
        axes = dict(q_edges=edges)
        grid = shells(calc, edges, method)
        q = directions = np.zeros((g["bins"], 3))
        target = (np.empty(0, dtype=int) if method == "exact" else
                  np.repeat(np.arange(g["bins"]), grid.drawn))
        return geometry(kind, axes, q, directions, target, grid.iq, grid.counts, grid.drawn, grid)
    else:
        frame = calc.frame(g["frame"])
        q, directions, axes = _centers(g, frame, step, dim, steps[1:])
        if window is None:
            if method != "exact":
                raise ValueError("Sample a window or a powder")
            iq = _exact(q @ np.linalg.inv(step), step, dim)
            drawn = np.ones(len(q), dtype=int)
            return geometry(kind, axes, q, directions, np.arange(len(q)), iq, drawn, drawn)
    if not steps:
        eligible, drawn, iq = _samples(q, window, frame, step, dim, method)
        return geometry(kind, axes, q, directions, np.repeat(np.arange(len(q)), drawn),
                        iq, eligible, drawn)

    # The lab window stays fixed. Enumerate it on each rotated reciprocal
    # lattice and retain the lift and domain of every selected point.
    samples = [_samples(q, window, frame, s, dim, method) for s in steps]
    eligible, drawn, iq = map(list, zip(*samples))
    drawn = np.array(drawn)
    return geometry(kind, axes, q, directions,
                    np.repeat(np.tile(np.arange(len(q)), len(steps)), drawn.ravel()),
                    np.concatenate(iq), np.sum(eligible,axis=0), drawn.sum(axis=0),
                    domain=np.repeat(np.arange(len(steps)), drawn.sum(axis=1)),
                    domain_eligible=np.array(eligible), domain_drawn=drawn)


def _samples(q, window, frame, step, dim, method):
    selections, eligible = [], []
    if method != "exact":
        rng = np.random.default_rng(method["seed"])
    for nodes in _boxes(q, window, frame, step, dim):
        eligible.append(len(nodes))
        if method != "exact" and len(nodes) > method["n"]:
            nodes = nodes[rng.choice(len(nodes), size=method["n"], replace=False)]
        selections.append(nodes)
    drawn = np.array(list(map(len, selections)))
    return np.array(eligible), drawn, np.concatenate(selections)
