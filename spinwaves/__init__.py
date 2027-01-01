"""Build spin models, run native calculations and analyze measurements."""
from . import experimental
from .native import models as _models
from .calculation import calculation, queue
from .geometry import point, path, plane, volume, powder, box, sample
from .neutrons import direct, form_factor, ion, ions
from .result import info, load, average
from .plot import plot


def minimize(model, order=None, **options):
    """Relax the model's order, keeping any specified spiral pitch fixed."""
    return model.minimize(order, **options)


def __getattr__(name):
    if name in ("neighbours", "neighbors"):
        return _models().neighbours
    if name in ("unit_cell", "spin_model", "model"):
        return getattr(_models(), "spin_model" if name == "model" else name)
    raise AttributeError(name)

from .symmetry import space_group, layer_group
