"""Import a bilinear model by value, without importing GLC or sharing native types."""

import numpy as np

from .native import models


def _real(name, values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite real {name} with shape {shape}")
    return a.astype(float, copy=False)


def from_glc(model, *, order=None, angstrom_per_unit=None, hkl_basis=None):
    """Read the public, binary64 spin_model_data snapshot supplied by GLC."""
    export = getattr(model, "spin_model_data", None)
    if not callable(export):
        raise TypeError("Expected a GLC model with spin_model_data(). Check your GLC version.")
    data = export()
    spin = float(_real("spin", data["spin"], ()))
    if spin <= 0 or not (2*spin).is_integer():
        raise ValueError("Expected a positive integer or half-integer spin")

    d, n = len(data["vectors"]), len(data["sites"])
    if d not in (1, 2, 3) or not n:
        raise ValueError("Expected a populated cell with one to three periodic vectors")
    vectors = _real("vectors", data["vectors"], (d, 3))
    if np.any(vectors[:, d:]):
        raise ValueError("GLC import requires chains along x and layers in xy. Reorient the model first.")
    cell = models().unit_cell(vectors, sites=_real("sites", data["sites"], (n, 3)),
                              frames=_real("frames", data["frames"], (n, 3, 3)),
                              angstrom_per_unit=angstrom_per_unit, hkl_basis=hkl_basis)
    fields = _real("fields", data["fields"], (n, 3))
    if order is not None:
        order = _real("order", order, (n, 3))
    result = models().spin_model(cell, fields=fields, order=order)
    result.spin = spin

    # GLC emits one tensor per physical link. Swim adds its transposed reverse.
    seen = set()
    for i, j, shift, tensor in data["exchanges"]:
        if any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
               or not 0 <= k < n for k in (i, j)):
            raise ValueError("Invalid GLC exchange site index")
        shift = _real("shift", shift, (3,))
        if i == j and not shift.any():
            raise ValueError("Single-ion terms cannot be imported as bilinear exchange")
        key = min((i, j, tuple(shift)), (j, i, tuple(-shift)))
        if key in seen:
            raise ValueError("Expected each physical GLC bond once")
        seen.add(key)
        result.add_exchange(i, j, shift, _real("exchange", tensor, (3, 3)))
    return result
