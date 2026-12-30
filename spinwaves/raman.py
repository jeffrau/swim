"""Exchange Raman spectra per magnetic cell and optical polarization analysis."""
from typing import NamedTuple

import numpy as np


class raman_spectrum(NamedTuple):
    """Real densities for a single, potentially complex, Raman operator."""
    energy: np.ndarray
    edges: np.ndarray
    one_magnon: np.ndarray
    magnon_pair: np.ndarray
    thermal_scattering: np.ndarray
    mean: complex
    zero_energy_weight: float
    zeroth_moment: float
    first_moment: float

    @property
    def total(self):
        """Density of all nonzero transfers. zero_energy_weight is a separate area."""
        return self.one_magnon + self.magnon_pair + self.thermal_scattering


def _vector(values, size, name):
    v = np.asarray(values, dtype=complex)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {size} finite {name} components")
    return v


def _polarization(values):
    v = _vector(values, 3, "polarization")
    scale = max(np.max(abs(v.real)), np.max(abs(v.imag)))
    if not scale:
        raise ValueError("Use nonzero Raman polarizations")
    v = (v.real / scale) + 1j*(v.imag / scale)
    return v / np.linalg.norm(v)


def _project(self, *, incoming, outgoing):
    """Normalize both complex lab polarizations and conjugate the outgoing one."""
    x, y, z = _polarization(incoming)
    a, b, c = _polarization(outgoing).conj()
    return self.contract([x*a, y*b, z*c, x*b+y*a, x*c+z*a, y*c+z*b])


class raman_data(NamedTuple):
    """Hermitian spectral matrices and the vector of mean exchange operators."""
    energy: np.ndarray
    edges: np.ndarray
    one_magnon: np.ndarray
    magnon_pair: np.ndarray
    thermal_scattering: np.ndarray
    mean: np.ndarray
    zero_energy_weight: np.ndarray
    zeroth_moment: np.ndarray
    first_moment: np.ndarray

    components = ("xx", "yy", "zz", "xy", "xz", "yz")

    @property
    def total(self):
        """Sum of the three nonzero-transfer densities in each energy bin."""
        return self.one_magnon + self.magnon_pair + self.thermal_scattering

    def contract(self, coefficients):
        """Form a linear combination in components order, preserving its scale."""
        c = _vector(coefficients, 6, "Raman coefficient")

        def weight(tensor):
            return np.einsum("i,...ij,j->...", c.conj(), tensor, c).real

        return raman_spectrum(self.energy, self.edges, weight(self.one_magnon),
                              weight(self.magnon_pair), weight(self.thermal_scattering),
                              complex(c @ self.mean), float(weight(self.zero_energy_weight)),
                              float(weight(self.zeroth_moment)), float(weight(self.first_moment)))

    project = _project


class perturbative_raman_spectrum(NamedTuple):
    """Signed projected densities by absolute power of the integrated weight."""
    energy: np.ndarray
    edges: np.ndarray
    order_s3: np.ndarray
    order_s2: np.ndarray
    mean: complex
    zero_energy_weight: float
    zeroth_moment: float
    first_moment: float

    @property
    def total(self):
        return self.order_s3 + self.order_s2


class perturbative_raman_data(NamedTuple):
    """Strict optical tensor through order S**2. Corrections can have either sign."""
    energy: np.ndarray
    edges: np.ndarray
    order_s3: np.ndarray
    order_s2: np.ndarray
    mean: np.ndarray
    zero_energy_weight: np.ndarray
    zeroth_moment: np.ndarray
    first_moment: np.ndarray

    components = raman_data.components

    @property
    def total(self):
        return self.order_s3 + self.order_s2

    def contract(self, coefficients):
        """Form a linear combination in components order, preserving its scale."""
        c = _vector(coefficients, 6, "Raman coefficient")

        def weight(tensor):
            return np.einsum("i,...ij,j->...", c.conj(), tensor, c).real

        return perturbative_raman_spectrum(
            self.energy, self.edges, weight(self.order_s3), weight(self.order_s2),
            complex(c @ self.mean), float(weight(self.zero_energy_weight)),
            float(weight(self.zeroth_moment)), float(weight(self.first_moment)))

    project = _project
