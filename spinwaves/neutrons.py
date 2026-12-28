"""Magnetic longitudinal polarization analysis, radial amplitudes and acceptance."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ._keywords import aliases
from .native import _array


_table = json.loads(Path(__file__).with_name("ions.json").read_text())
ions = tuple(_table)
# Free-ion ground multiplets, g = 1 + (J(J+1)+S(S+1)-L(L+1))/(2J(J+1)).
_lande = {"pr3+": 4/5, "nd3+": 8/11, "sm3+": 2/7, "gd3+": 2., "tb3+": 3/2,
          "dy3+": 4/3, "ho3+": 5/4, "er3+": 6/5, "tm3+": 7/6, "yb3+": 8/7}
_source = ("P. J. Brown, International Tables C, 4.4.5, via periodictable 2.1.0 "
           "https://sources.debian.org/src/python-periodictable/2.1.0-1/periodictable/magnetic_ff.py")


@dataclass(frozen=True)
class form_factor:
    """Amplitude F(|Q|). Three or four Gaussian pairs and a constant, Q in inverse angstroms."""
    j0: tuple
    source: str
    j2: tuple | None = None
    g: float = 2.
    name: str = "custom"

    def __post_init__(self):
        def validate(coefficients):
            if np.shape(coefficients) not in ((7,), (9,)):
                raise ValueError("Supply three or four Gaussian pairs followed by a constant")
            _array(coefficients, (len(coefficients),))
        validate(self.j0)
        if self.j2 is not None:
            validate(self.j2)
        if not self.source or not np.isfinite(self.g) or self.g <= 0:
            raise ValueError("Supply a source and a positive g")
        if self.g != 2 and self.j2 is None:
            raise ValueError("A nonzero orbital contribution requires j2")

    def __call__(self, q):
        s2 = (np.asarray(q) / (4 * np.pi))**2
        def radial(coef):
            amplitudes, exponents = coef[0:-1:2], coef[1::2]
            return sum(a*np.exp(-b*s2) for a, b in zip(amplitudes, exponents)) + coef[-1]
        answer = radial(self.j0)
        if self.g != 2:
            answer += (2 / self.g - 1) * s2 * radial(self.j2)
        return answer


def ion(name, *, g=None):
    """Select a recorded amplitude. Transition metals default to spin-only."""
    key = name.lower()
    if key not in _table:
        raise ValueError(f"Unknown ion {name}. See spinwaves.ions or supply a form_factor.")
    row = _table[key]
    source = _source
    if key == "yb3+":
        source = "Legacy rounded Brown coefficients"
    elif key == "pr3+":
        source += " with j2 from Sunny 0.7.8 src/FormFactor.jl (Brown)"
    if "j" in row:
        if g is not None:
            raise ValueError("Ce3+ is a combined J fit with no separate j2")
        return form_factor(tuple(row["j"]), source + ", combined J fit", name=key)
    return form_factor(tuple(row["j0"]), source, tuple(row["j2"]),
                       _lande.get(key, 2.) if g is None else g, key)


def factor(value):
    if value is None or isinstance(value, form_factor):
        return value
    return ion(value)


@dataclass(frozen=True)
class direct:
    """Direct geometry kinematic envelope. Energy loss in meV, full angle in degrees."""
    ei: float
    angle: tuple = (0., 180.)
    flux: str | None = None

    # Keep the dataclass fields used by asdict() in the saved instrument recipe.
    @aliases(angle="two_theta_range_deg")
    def __init__(self, ei, two_theta_range_deg=(0., 180.), flux=None):
        object.__setattr__(self, "ei", ei)
        object.__setattr__(self, "angle", two_theta_range_deg)
        object.__setattr__(self, "flux", flux)
        lo, hi = two_theta_range_deg
        if (not 0 < self.ei < np.inf or not 0 <= lo <= hi <= 180
                or self.flux not in (None, "kf_ki")):
            raise ValueError("Check incident energy, angle bounds or flux option")

    @property
    def two_theta_range_deg(self):
        return self.angle

    def weights(self, q, energy):
        ef = self.ei - np.asarray(energy)
        ki = np.sqrt(self.ei / 2.072)
        kf = np.sqrt(np.maximum(0, ef) / 2.072)
        low, high = np.cos(np.deg2rad(self.angle))
        q2 = np.asarray(q)[..., None]**2
        mid, delta = ki**2 + kf**2, 2 * ki * kf
        valid = (ef > 0) & (mid - delta*low <= q2 + 1e-12) & (q2 <= mid - delta*high + 1e-12)
        return valid, kf / ki if self.flux else np.ones_like(kf)


def unit_q(q, approach):
    q = np.asarray(q)
    v = np.where(np.linalg.norm(q, axis=-1, keepdims=True) < 1e-10, approach, q)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Supply an approach direction for Q = 0")
    return v / norm


def projected(tensor, direction):
    p = np.eye(3) - direction[..., :, None] * direction[..., None, :]
    return p @ tensor @ p


def polarized(magnetic, axis, kind, incident=None):
    """Axis broadcasts over leading dimensions. Signs follow plot-mnf2.py."""
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("Use a nonzero spin axis")
    p = axis / norm
    same = np.einsum("...i,...ij,...j->...", p, magnetic.real, p)
    if kind == "nsf":
        return same
    even = magnetic.trace(axis1=-2, axis2=-1).real - same
    if kind == "sf" and incident is None:
        return even
    # Re(i sum_ab M_ab epsilon_abc p_c), with M = P S P.
    odd = -np.sum(p * (magnetic.imag[..., [1, 2, 0], [2, 0, 1]]
                       - magnetic.imag[..., [2, 0, 1], [1, 2, 0]]), axis=-1)
    if kind == "chiral":
        return odd
    if incident not in ("+", "-"):
        raise ValueError("incident must be '+', '-' or None")
    return even + (odd if incident == "+" else -odd)
