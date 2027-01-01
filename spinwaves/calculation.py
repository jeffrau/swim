"""Plan measurements and reduce native solver rows in memory."""
from contextlib import nullcontext
from copy import copy, deepcopy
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

from . import experimental
from ._keywords import aliases
from ._spectra import indices
from .domains import preserves_grid, rotations, select_domains
from .geometry import point, resolve, _exact, _centers
from .native import backend, models, describe, grid_size, _array
from .neutrons import factor, unit_q
from .raman import raman_data, perturbative_raman_data
from .reduction import reduction
from .result import result, load, publish, encode, order_solution, _reference_summary, _tadpole


class reference_data(NamedTuple):
    classical: np.ndarray
    fluctuation: np.ndarray
    remaining: np.ndarray
    displacement: np.ndarray
    residual: float


class zero_mode(NamedTuple):
    index: tuple
    nullity: int
    singular: int
    tolerance: float


class zero_mode_report(NamedTuple):
    points: tuple
    minimum_index: tuple
    minimum: float
    first_positive: float
    unstable: bool
    suggested: float | None
    trial_gap: float | None
    trial_density: tuple
    reason: str


class energy_terms(NamedTuple):
    classical: float
    normal_ordering: float
    zero_point: float
    thermal: float
    total: float


class interacting_energy_terms(NamedTuple):
    classical: float
    normal_ordering: float
    zero_point: float
    thermal: float
    quartic: float
    tadpole: float
    three_magnon: float

    @property
    def harmonic(self):
        return self.classical + (self.normal_ordering + self.zero_point) + self.thermal

    @property
    def cubic(self):
        return self.tadpole + self.three_magnon

    @property
    def correction(self):
        return self.quartic + self.cubic

    @property
    def total(self):
        return self.harmonic + self.correction


class thermal_values(NamedTuple):
    """One contribution per cell. Entropy and heat capacity are in k_B."""
    free_energy: float
    internal_energy: float
    entropy: float
    heat_capacity: float

    def _plus(self, other):
        return thermal_values(*(a + b for a, b in zip(self, other)))


class thermodynamic_data(NamedTuple):
    """Temperature derivatives at fixed order, fields and interactions."""
    harmonic: thermal_values
    quartic: thermal_values
    tadpole: thermal_values
    three_magnon: thermal_values

    @property
    def cubic(self):
        return self.tadpole._plus(self.three_magnon)

    @property
    def correction(self):
        return self.quartic._plus(self.cubic)

    @property
    def free_energy(self):
        return self.harmonic.free_energy + self.correction.free_energy

    @property
    def total(self):
        return self.free_energy

    @property
    def internal_energy(self):
        return self.harmonic.internal_energy + self.correction.internal_energy

    @property
    def entropy(self):
        return self.harmonic.entropy + self.correction.entropy

    @property
    def heat_capacity(self):
        return self.harmonic.heat_capacity + self.correction.heat_capacity


class quartic_energy_terms(NamedTuple):
    classical: float
    normal_ordering: float
    zero_point: float
    thermal: float
    counterterm: float

    @property
    def gaussian(self):
        return self.classical + (self.normal_ordering + self.zero_point) + self.thermal

    @property
    def total(self):
        return self.gaussian + self.counterterm


class quartic_thermal_data(NamedTuple):
    """Per-cell thermodynamics and the linear solve on the accepted branch."""
    energy: quartic_energy_terms
    internal_energy: float
    entropy: float
    heat_capacity: float
    fixed_heat_capacity: float
    response_heat_capacity: float
    response_iterations: int
    response_residual: float
    response_gain: float

    @property
    def free_energy(self):
        return self.energy.total

    @property
    def total(self):
        return self.energy.total


class mode_shifts(NamedTuple):
    bare: np.ndarray
    energies: np.ndarray
    linewidths: np.ndarray
    shifts: np.ndarray

    @property
    def reference_energies(self):
        """Energies before on-shell shifts, already self-consistent in quartic mode."""
        return self.bare


class self_energies(NamedTuple):
    normal: np.ndarray
    anomalous: np.ndarray


class convergence_data(NamedTuple):
    residuals: np.ndarray
    rejected: int = 0
    backtracks: int = 0
    restarts: int = 0

    @property
    def iterations(self):
        return self.residuals.size

    @property
    def residual(self):
        return float(self.residuals[-1])


class site_data(NamedTuple):
    density: np.ndarray
    longitudinal: np.ndarray
    fraction: np.ndarray
    one: np.ndarray
    pair: np.ndarray
    spin: np.ndarray
    moment: np.ndarray

    longitudinal_fraction = property(lambda self: self.fraction)
    boson_mean = property(lambda self: self.one)
    boson_pair = property(lambda self: self.pair)


class perturbative_data(NamedTuple):
    magnitude: np.ndarray
    density: np.ndarray
    pair: np.ndarray
    one: np.ndarray
    magnitude_correction: np.ndarray
    density_correction: np.ndarray
    pair_correction: np.ndarray
    normal: np.ndarray | None
    anomalous: np.ndarray | None
    normal_correction: np.ndarray | None
    anomalous_correction: np.ndarray | None

    boson_mean = property(lambda self: self.one)
    boson_pair = property(lambda self: self.pair)
    boson_pair_correction = property(lambda self: self.pair_correction)


class static_data(NamedTuple):
    q: np.ndarray
    approach: np.ndarray
    tt: np.ndarray
    ll: np.ndarray
    tl: np.ndarray
    bragg: np.ndarray | None
    sites: bool

    @property
    def connected(self):
        return self.tt + self.ll + self.tl

    @property
    def total(self):
        if self.bragg is None:
            raise ValueError("Bragg weight was not requested")
        return self.connected + self.bragg

    def intensity(self, part=None):
        """Unpolarized weight, without a magnetic form factor."""
        if self.sites:
            raise ValueError("Use sites=False to combine the site tensors before projection")
        if part is None:
            part = "connected" if self.bragg is None else "total"
        if part not in ("tt", "ll", "tl", "bragg", "connected", "total"):
            raise ValueError("Use tt, ll, tl, bragg, connected or total")
        w = getattr(self, part)
        if w is None:
            raise ValueError("Bragg weight was not requested")
        v = unit_q(self.q, self.approach)
        return (w.trace(axis1=-2, axis2=-1) -
                np.einsum("...i,...ij,...j->...", v, w, v)).real


class susceptibility_data(NamedTuple):
    q: np.ndarray
    approach: np.ndarray
    tt: np.ndarray
    ll: np.ndarray
    tl: np.ndarray
    sites: bool

    @property
    def total(self):
        return self.tt + self.ll + self.tl


def _drive(polarization):
    b = np.asarray(polarization, dtype=complex)
    if b.shape != (3,) or not np.isfinite(b).all():
        raise ValueError("Supply three finite polarization components")
    scale = max(np.max(abs(b.real)), np.max(abs(b.imag)))
    if not scale:
        raise ValueError("Supply a nonzero polarization")
    b = b.real / scale + 1j * (b.imag / scale)
    return b / np.linalg.norm(b)


class polarized_response(NamedTuple):
    """Complex response to a normalized field phasor, with frequency last."""
    q: np.ndarray
    approach: np.ndarray
    energy: np.ndarray
    polarization: np.ndarray
    tt: np.ndarray
    ll: np.ndarray
    tl: np.ndarray
    moments: bool

    @property
    def total(self):
        return self.tt + self.ll + self.tl

    @property
    def loss(self):
        return self.total.imag

    @property
    def absorption(self):
        """Energy times loss. Omits drive amplitude and power prefactors."""
        return self.energy * self.loss


class dynamic_susceptibility_data(NamedTuple):
    """Retarded response to -b.M on the energy samples, in site or summed form."""
    q: np.ndarray
    approach: np.ndarray
    energy: np.ndarray
    tt: np.ndarray
    ll: np.ndarray
    tl: np.ndarray
    sites: bool
    moments: bool

    @property
    def total(self):
        return self.tt + self.ll + self.tl

    @property
    def loss(self):
        """Hermitian dissipative tensor (chi - chi†)/(2i)."""
        x = self.total
        return (x - x.swapaxes(-1, -2).conj()) / (2j)

    def project(self, polarization):
        """Contract with a normalized real or complex three-vector b as b† chi b."""
        if self.sites:
            raise ValueError("Use sites=False to project the summed response")
        b = _drive(polarization)
        parts = [np.einsum("i,...ij,j->...", b.conj(), x, b)
                 for x in (self.tt, self.ll, self.tl)]
        return polarized_response(self.q, self.approach, self.energy, b, *parts, self.moments)


class first_moment_data(NamedTuple):
    q: np.ndarray
    approach: np.ndarray
    tt: np.ndarray
    ll: np.ndarray
    tl: np.ndarray
    sites: bool
    moments: bool
    symmetrized: bool

    @property
    def total(self):
        return self.tt + self.ll + self.tl

    def intensity(self, part="total"):
        """Transverse trace in common Cartesian axes, without a form factor."""
        if self.sites:
            raise ValueError("Use sites=False to combine the site tensors before projection")
        if part not in ("tt", "ll", "tl", "total"):
            raise ValueError("Use tt, ll, tl or total")
        w = getattr(self, part)
        v = unit_q(self.q, self.approach)
        return (w.trace(axis1=-2, axis2=-1) -
                np.einsum("...i,...ij,...j->...", v, w, v)).real


class mode_data(NamedTuple):
    q: np.ndarray
    approach: np.ndarray
    energies: np.ndarray
    gain_energies: np.ndarray
    x: np.ndarray
    y: np.ndarray
    amplitudes: np.ndarray
    weights: np.ndarray
    gain_weights: np.ndarray
    equal_time: np.ndarray

    def intensity(self, *, gain=False):
        """Unpolarized neutron weight per pole without a magnetic form factor."""
        w = self.gain_weights if gain else self.weights
        v = unit_q(self.q, self.approach)
        return (w.trace(axis1=-2, axis2=-1) -
                np.einsum("...i,...bij,...j->...b", v, w, v)).real


# Translate only at the Python boundary. The solver and saved recipes keep
# their existing keys, including those needed to replay older measurements.
_solver_keys = dict(initial_shift="mu", quartic_tol="mf_tol", quartic_max_iter="mf_iter",
                    order_max_iter="order_iter", ewald_cutoff="ew_cutoff", ewald_lambda="ew_lambda")
_measurement_keywords = aliases(window="momentum_window", method="momentum_sampling",
                                at="energy_bin_at", band="energy_window", bands="energy_windows",
                                sigma="energy_sigma")


class calculation:
    """Spin waves with quantum (default) or classical statistics.

    Use statistics="classical" with positive kbt in energy units
    for equipartition. The spin parameter gives the classical spin length.
    At zero temperature broadening="window" applies the Lorentzian to
    positive transitions. The default "legacy" clips after broadening.
    Both use the same thermal response at positive temperature.
    Set refine_green=True to re-sum sensitive cubic Green functions in
    extended precision on the host. This can slow down soft modes.
    self_consistent="quartic" alone gives a Gaussian response. Add
    corrections="one_loop" to include the remaining interactions, with
    tadpole="perturbative" after convergence or "iterate" during the solve.
    order="quartic_minimize" first relaxes model.order at fixed pitch
    using the centred Gaussian free energy.
    """

    @aliases(temperature="kbt", build="build_dir")
    def __init__(self, model, *, grid=32, spin=None, order="ansatz", energy=(0., 2.),
                 bins=1024, delta=0.001, supersample=2, threads=8, use_gpu=None,
                 build_dir=None, dipolar=False, pinning=0., solver=None, kbt=0.,
                 diagrams="auto", linear=False, self_consistent=None, statistics="quantum",
                 broadening="legacy", refine_green=False, spiral_q="exact", vertex_product=False,
                 corrections="auto", tadpole="auto", order_approach=None, resummation="dyson"):
        if not isinstance(model, models().spin_model):
            raise TypeError("Expected a spin_model")
        if spin is None:
            spin = model.spin if model.spin is not None else .5
        if diagrams not in ("auto", "full", "number_conserving"):
            raise ValueError("Use auto, full or number_conserving diagrams")
        if type(vertex_product) is not bool or (vertex_product and linear):
            raise ValueError("vertex_product must be boolean and requires nonlinear spin waves")
        if type(refine_green) is not bool:
            raise ValueError("refine_green must be boolean")
        if type(linear) is not bool:
            raise ValueError("linear must be boolean")
        if self_consistent is not None and (self_consistent != "quartic" or linear
                                            or diagrams == "number_conserving"):
            raise ValueError("Use self_consistent='quartic' with linear=False and auto or full diagrams")
        if corrections not in ("auto", "none", "one_loop"):
            raise ValueError("Use corrections='auto', 'none' or 'one_loop'")
        if tadpole not in ("auto", "off", "perturbative", "iterate"):
            raise ValueError("Use tadpole='auto', 'off', 'perturbative' or 'iterate'")
        if not self_consistent and (corrections != "auto" or tadpole != "auto"):
            raise ValueError("Reference corrections and tadpole require self_consistent='quartic'")
        if tadpole == "perturbative" and corrections != "one_loop":
            raise ValueError("A perturbative tadpole requires corrections='one_loop'")
        self.relaxation = None
        if isinstance(kbt, (bool, np.bool_)) or not math.isfinite(kbt) or kbt < 0:
            raise ValueError("Temperature kbt must be finite and nonnegative")
        if broadening not in ("legacy", "window"):
            raise ValueError("Use broadening='legacy' or 'window'")
        if statistics not in ("quantum", "classical"):
            raise ValueError("Use statistics='quantum' or 'classical'")
        if statistics == "classical" and not kbt:
            raise ValueError("Classical spin waves require a positive temperature (kbt)")
        self.resummation = experimental._resolve(resummation, vertex_product, linear, corrections,
                                                   statistics, self_consistent, refine_green)
        self._spiral = None
        self.grid = grid_size(grid, model.cell.dim)
        if spiral_q not in ("exact", "nearest"):
            raise ValueError("Use spiral_q='exact' or 'nearest'")
        if hasattr(model, "_rotation"):
            from ._rotation import transform
            if dipolar:
                raise ValueError("Ewald dipoles are unsupported in a rotating frame")
            self._spiral = transform(model, self.grid, spiral_q)
            self._model = self._spiral.parent
        else:
            if spiral_q != "exact":
                raise ValueError("spiral_q requires model.rotating_frame()")
            self._model = model.copy()
        if not isinstance(order, str):
            self._model.order = order
            order = "ansatz"
        if order == "quartic_minimize" and not self_consistent:
            raise ValueError("Gaussian order relaxation needs self_consistent='quartic'")
        if order_approach is not None and order != "quartic_minimize":
            raise ValueError("order_approach only applies to quartic_minimize")
        if not len(self._model.order) and order != "minimize":
            raise ValueError("Supply an order array with one unit vector per site")
        self._backend, self.use_gpu = backend(build_dir, use_gpu)
        self.info = describe(self._model, self.use_gpu)
        self.angstrom = model.angstrom
        self.basis = np.asarray(indices(self.info, "b"))
        self.step = self.basis / np.array(self.grid)[:, None]
        self.hkl = 2*np.pi * np.eye(3) if model.hkl is None else _array(model.hkl, (3, 3))
        if np.linalg.matrix_rank(self.hkl) < 3:
            raise ValueError("Supply three independent conventional reciprocal vectors")
        self._auto_pinning = isinstance(pinning, str)
        if self._auto_pinning:
            if pinning != "auto":
                raise ValueError("Use numerical pinning or pinning='auto'")
            pinning = 0.
        lo, hi = energy
        if (not np.isfinite([lo, hi, delta, spin, pinning]).all() or lo >= hi or delta <= 0
                or spin <= 0 or order not in ("ansatz", "minimize", "quartic_minimize")
                or any(type(v) is not int or not 1 <= v < 2**31 for v in (bins, threads, supersample))
                or bins < 2 or (hi-lo)/delta*supersample >= 2**31):
            raise ValueError("Invalid order, energy, spin or numerical settings")
        self.edges = np.linspace(lo, hi, bins+1)
        self.nraw = max(bins, math.floor((hi-lo)/delta*supersample + 0.5))
        if type(dipolar) is not bool:
            raise ValueError("dipolar must be boolean")
        self.dipolar = dipolar
        self.threads = threads
        cell = self._model.cell
        self._directional_dipoles = dipolar and cell.dim == 3
        # The auxiliary axes complete Cartesian coordinates only.
        splitting = math.sqrt(np.pi / abs(cell.volume))
        if dipolar and cell.dim == 1:
            splitting = math.sqrt(np.pi) / float(np.linalg.norm(cell.vectors[0]))
        elif dipolar and cell.dim == 2:
            splitting = math.sqrt(np.pi / float(np.linalg.norm(np.cross(*cell.vectors))))
        opts = dict(order_iter=1000000, order_tol=1e-14, ew_cutoff=8, ew_lambda=splitting)
        if self_consistent:
            opts.update(mu=0., mixing=.5, mf_tol=1.e-8, mf_iter=1000, quartic_sum="auto",
                        quartic_solver="auto")
        if order == "quartic_minimize":
            opts.update(angular_tol=1.e-7, angular_max_iter=100)
        for name, value in (solver or {}).items():
            key = _solver_keys.get(name, name)
            if key != name and key in solver:
                raise TypeError(f"Supply either {name} or {key}, not both")
            if key not in opts:
                raise ValueError(f"Unsupported native solver option {name}")
            if key == "quartic_sum":
                if value not in ("auto", "fft", "direct"):
                    raise ValueError("Use quartic_sum='auto', 'fft' or 'direct'")
            elif key == "quartic_solver":
                if value not in ("auto", "anderson", "broyden", "mixing"):
                    raise ValueError("Use quartic_solver='auto', 'anderson', 'broyden' or 'mixing'")
            elif type(opts[key]) is int:
                if type(value) is not int or not 0 < value < 2**31:
                    raise ValueError(f"Invalid {name}")
            elif (isinstance(value, (bool, np.bool_)) or not math.isfinite(value)
                  or (key != "mu" and value <= 0) or (key == "mixing" and value > 1)):
                raise ValueError(f"Invalid {name}")
            opts[key] = value
        # Persist the concrete method so a saved recipe keeps its iteration.
        if opts.get("quartic_solver") == "auto":
            opts["quartic_solver"] = "anderson"
        self.settings = dict(spin=spin, order=order, energy=(lo, hi), bins=bins, delta=delta,
                             supersample=supersample, threads=threads, pinning=pinning,
                             dipolar=dipolar, solver=opts, diagrams=diagrams)
        self.header = dict(self.info, S=spin, pinning=pinning, wmin=lo, wmax=hi, nw=bins,
                           l1=self.grid[0], l2=self.grid[1], l3=self.grid[2], ew_dipolar=dipolar,
                           ew_lambda=opts["ew_lambda"], ew_cutoff=opts["ew_cutoff"])
        self.header["del"] = delta
        self.settings["broadening"] = self.header["broadening"] = broadening
        if self.resummation == experimental.vertex_product:
            # Canonical spelling in pre-existing archives and older native builds.
            self.settings["vertex_product"] = self.header["vertex_product"] = True
        elif self.resummation != "dyson":
            self.settings["resummation"] = self.header["resummation"] = self.resummation
        if refine_green:
            self.settings["refine_green"] = self.header["refine_green"] = True
        if statistics != "quantum":
            self.settings["statistics"] = self.header["statistics"] = statistics
        if kbt:
            self.settings["temperature"] = self.header["temperature"] = float(kbt)
        if linear:
            self.settings["linear"] = self.header["linear"] = True
        if self_consistent:
            self.settings["self_consistent"] = self.header["self_consistent"] = self_consistent
            if corrections != "auto" or tadpole != "auto":
                self.settings.update(corrections=corrections, tadpole=tadpole)
                self.header.update(corrections=corrections, tadpole=tadpole)
            if order == "quartic_minimize":
                if self._directional_dipoles or order_approach is not None:
                    self.settings["order_approach"] = self._berry_direction(order_approach).tolist()
        if self._spiral is not None:
            self.settings["spiral_q"] = spiral_q
            self.header["rotation"] = self._spiral.metadata()
            if self._rotating and len(self._model.order):
                self._spiral.periodic.order = self._model.order
        self._state = None
        self._lock = Lock()
        if self._auto_pinning:
            # Resolve before any plan or archive can record the settings.
            self.settings["pinning"] = self.header["pinning"] = self._get_state(auto=True).pinning

    @property
    def pinning(self):
        """Actual pinning in exchange units, including a resolved auto choice."""
        return self.settings["pinning"]

    @property
    def kbt(self):
        """Thermal energy in the same units as exchange."""
        return self.settings.get("temperature", 0.)

    @property
    def hkl_basis(self):
        return self.hkl

    @property
    def angstrom_per_unit(self):
        return self.angstrom

    @property
    def requested_q(self):
        """Requested spiral pitch in the input reciprocal frame."""
        return None if self._spiral is None else np.array(self._spiral.spec.q)

    @property
    def effective_q(self):
        """Spiral pitch used by the whole calculation, in the input frame."""
        return None if self._spiral is None else self._spiral.effective.copy()

    @property
    def _rotating(self):
        return self._spiral is not None and self._spiral.active

    def _get_state(self, *, auto=False):
        with self._lock:
            if self._state is None:
                s = self.settings
                opts = s["solver"]
                model = self._spiral.periodic if self._rotating else self._model
                if s["order"] == "minimize":
                    model = model.copy()
                    model.order = model.minimize(
                        spin=s["spin"], tol=opts["order_tol"], max_iter=opts["order_iter"],
                        dipolar=self.dipolar, ew_lambda=opts["ew_lambda"], ew_cutoff=opts["ew_cutoff"])
                if self._rotating and s["order"] != "quartic_minimize":
                    self._spiral.check_order(model, s["spin"])
                iteration = ()
                if "self_consistent" in s:
                    iteration = (s["self_consistent"], opts["mu"], opts["mixing"],
                                 opts["mf_tol"], opts["mf_iter"], opts["quartic_sum"])
                options = {key: s[key] for key in ("statistics", "broadening", "refine_green", "vertex_product", "resummation", "corrections", "tadpole") if key in s}
                if "quartic_solver" in opts:
                    options["quartic_solver"] = opts["quartic_solver"]
                if options.get("broadening") == "legacy":
                    del options["broadening"]  # Older native modules only support this convention.
                if auto:
                    options["auto_pinning"] = True
                def build(m, pin):
                    return self._backend.state(
                        m, s["spin"], self.grid, self.threads, pin,
                        self.dipolar, opts["ew_lambda"], opts["ew_cutoff"],
                        s.get("temperature", 0.), s["diagrams"], s.get("linear", False),
                        *iteration, **options)
                state = build(model, s["pinning"])
                if s["order"] == "quartic_minimize":
                    values = state.relax_order(self._berry_direction(s.get("order_approach")),
                                               opts["angular_tol"], opts["angular_max_iter"])
                    self.relaxation = order_solution(*map(np.asarray, values[:4]), *values[4:])
                    model = model.copy()
                    model.order = self.relaxation.order
                    options.pop("auto_pinning", None)
                    state = build(model, state.pinning)
                self._state = state
            return self._state

    def prepare(self):
        """Prepare the order and solver. Linear spectra evaluate only the requested momenta."""
        self._get_state()
        return self

    @property
    def diagram_path(self):
        """The active nonlinear reduction, or 'linear' for a one-magnon calculation."""
        return self._get_state().diagram_path

    @property
    def _gaussian_only(self):
        return "self_consistent" in self.settings and self.settings.get("corrections") != "one_loop"

    @property
    def effective_tadpole(self):
        """Tadpole placement after resolving defaults for this calculation."""
        return _tadpole(self.settings)

    def reference(self, *, approach=None):
        """Linear source components, their sum before inversion and the displacement."""
        return reference_data(*self._get_state().reference(self._berry_direction(approach)))

    def reference_shift(self, q=(0., 0., 0.), *, frame="hkl", approach=None):
        """Accepted static shift X at one grid point, in Nambu order."""
        p, v, shape = self._continuous(q, frame, approach)
        if len(p) != 1:
            raise ValueError("Supply one reference momentum")
        k = _exact(p @ np.linalg.inv(self.step), self.step, self.info["dim"]) % self.grid
        return self._get_state().reference_shift(k[0], v[0])

    def order_gradient(self, *, approach=None):
        """Tangent derivative per cell of the centred Gaussian free energy."""
        return self._get_state().order_gradient(self._berry_direction(approach))

    def relax_order(self, *, approach=None, tol=1.e-7, max_iter=100):
        """Search a local centred Gaussian branch at fixed pitch without changing this state."""
        if isinstance(tol, (bool, np.bool_)) or type(max_iter) is not int:
            raise ValueError("Use a positive tolerance and integer iteration limit")
        values = self._get_state().relax_order(self._berry_direction(approach), tol, max_iter)
        return order_solution(*map(np.asarray, values[:4]), *values[4:])

    def with_corrections(self, corrections="one_loop", *, tadpole=None, approach=None):
        """Independent readout reusing the solved reference, without re-iteration."""
        if tadpole is None:
            tadpole = "iterate" if self.effective_tadpole == "iterate" else "auto"
        state = self._get_state().with_corrections(self._berry_direction(approach),
                                                    corrections, tadpole)
        other = copy(self)
        other._lock = Lock()
        other.settings, other.header = deepcopy(self.settings), deepcopy(self.header)
        other.settings.update(corrections=corrections, tadpole=tadpole)
        other.header.update(corrections=corrections, tadpole=tadpole)
        other._state = state
        return other

    def convergence(self, *, approach=None):
        """Solve the quartic fixed point and return the unmixed residuals in energy units.

        Set initial_shift, mixing, quartic_tol and quartic_max_iter in solver.
        The default quartic_solver='auto' selects 'anderson'. Choose
        'broyden' for the other accelerator or 'mixing' for fixed mixing.
        quartic_sum='auto' chooses FFT for Ewald and bonds for finite exchange.
        Use 'direct' for the reference momentum sum or 'fft' to force FFTs.
        An unstable iterate or exhausted iteration budget raises RuntimeError.
        """
        if "self_consistent" not in self.settings:
            raise ValueError("Convergence requires self_consistent='quartic'")
        history = self._get_state().convergence(self._berry_direction(approach))
        if isinstance(history, tuple):
            return convergence_data(np.asarray(history[0]), *history[1:])
        return convergence_data(np.asarray(history))  # Older native modules.

    def site_averages(self, *, approach=None, cell=None):
        """Local boson averages and physical spin and moment at a cell (default origin)."""
        values = self._get_state().site_averages(self._berry_direction(approach))
        result = site_data(*map(np.asarray, values))
        if self._spiral is None:
            if cell is not None:
                raise ValueError("A translated cell requires a rotating frame")
            return result
        spin = result.spin if cell is None else result.spin @ self._spiral.at(cell).T
        return result._replace(spin=spin, moment=np.einsum("nij,nj->ni", self._spiral.frames, spin))

    def perturbative_averages(self, *, matrices=False, approach=None):
        """Local spin magnitude, density and pair through absolute order 1/S.

        Corrections are additive to S - n0, n0 and p0, respectively. The
        one-point function is retained at leading order. With matrices=True,
        normal[..., i, j] = <a†(k,i) a(k,j)> and anomalous[..., i, j] =
        <a(k,i) a(-k,j)> on the internal grid. Both include the disconnected
        contribution at k=0. The spin length uses the connected density,
        before applying the site g tensor. Requires nonlinear spin waves
        with corrections="one_loop" if using a quartic reference.
        Cubic interactions require a double momentum sum, evaluated
        with CPU threads on either backend.
        """
        if type(matrices) is not bool:
            raise ValueError("matrices must be boolean")
        if self.settings.get("linear") or self._gaussian_only:
            raise ValueError("Perturbative averages require nonlinear spin waves without self-consistency or a quartic reference with corrections='one_loop'")
        values = self._get_state().perturbative_averages(self._berry_direction(approach), matrices)
        local = tuple(map(np.asarray, values[:7]))
        n = local[0].size
        shape = self.grid[:self.info["dim"]] + (n, n)
        blocks = tuple(np.asarray(v).reshape(shape) for v in values[7:]) if matrices else (None,)*4
        return perturbative_data(*local, *blocks)

    def _continuous(self, q, frame, approach):
        if isinstance(q, dict):
            if frame != "hkl" or approach is not None:
                raise ValueError("Specify frame and approach on the geometry")
            if q["kind"] not in ("point", "path", "plane", "volume"):
                raise ValueError("Supply a point, path, plane or volume")
            p, v, axes = _centers(q, self.frame(q["frame"]), self.step, self.info["dim"])
            shape = (len(p),) if q["kind"] == "path" else tuple(map(len, axes.values()))
        else:
            p = np.asarray(q, dtype=float)
            if not p.size or p.shape[-1:] != (3,) or not np.isfinite(p).all():
                raise ValueError("Supply finite momenta with shape (..., 3)")
            shape = p.shape[:-1]
            basis = self.frame(frame)
            p = p.reshape(-1, 3) @ basis
            v = np.zeros(3)
            if approach is not None:
                v = _array(approach, (3,)) @ basis
                if not np.linalg.norm(v):
                    raise ValueError("Zero approach direction")
                v /= np.linalg.norm(v)
            v = np.broadcast_to(v, p.shape)
        return p, v, shape

    def harmonic_modes(self, q, *, frame="hkl", approach=None):
        """Continuous bare harmonic modes. Rows of (x,y) have unit bosonic norm.

        Weights include site frames, basis phases and either Bose or
        equipartition factors. Only the sum over degenerate modes is unique.
        """
        p, v, shape = self._continuous(q, frame, approach)
        solve = self._get_state().modes
        if self._rotating:
            columns = zip(*(self._spiral.modes(solve, k, d) for k, d in zip(p, v)))
        else:
            columns = zip(*(solve(k, d) for k, d in zip(p, v)))
        arrays = [np.stack(c).reshape(shape + np.shape(c[0])) for c in columns]
        return mode_data(p.reshape(shape + (3,)), v.reshape(shape + (3,)), *arrays)

    modes = harmonic_modes

    def harmonic_raman(self, *, approach=None):
        """Harmonic Loudon–Fleury response of the exchange bonds per magnetic cell.

        Use project(incoming=..., outgoing=...) or contract(coefficients) on the
        returned optical tensor. The densities are Lorentzian bin averages with
        half-width delta. Moments cover both signs before broadening or clipping.
        The connected zero-energy area is separate from total. Fields, pinning,
        single-ion and dipolar terms affect the modes only. For 3D dipoles supply
        a Cartesian approach to the zone center.
        """
        if "self_consistent" in self.settings:
            raise ValueError("Harmonic Raman requires a bare calculation without self_consistent")
        direction = self._berry_direction(approach)
        values = self._get_state().harmonic_raman(direction, self.edges[0], self.edges[-1],
                                                  len(self.edges)-1, self.settings["delta"])
        return raman_data(*map(np.asarray, values))

    def perturbative_raman(self, *, approach=None):
        """Strict connected optical response through integrated weight S**2.

        order_s3 is the bare one-magnon signal. order_s2 combines pair and
        transfer terms, interference and single-line corrections. This is
        the first relative correction when order_s3 is nonzero. A channel
        starting at S**2 receives its leading weight only. The signed
        expansion can have negative bins, especially near a shifted pole.
        """
        if self.settings.get("linear") or "self_consistent" in self.settings:
            raise ValueError("Perturbative Raman requires linear=False without self_consistent")
        direction = self._berry_direction(approach)
        values = self._get_state().perturbative_raman(direction, self.edges[0], self.edges[-1],
                                                      len(self.edges)-1, self.settings["delta"])
        return perturbative_raman_data(*map(np.asarray, values))

    def harmonic_structure_factor(self, q, *, frame="hkl", approach=None):
        """Connected equal-time one-magnon tensor, summed over both signs of energy.

        Includes site frames and basis phases. Excludes elastic Bragg peaks,
        multi-magnon terms, form factors and the neutron polarization projector.
        """
        if self._rotating:
            return self.harmonic_modes(q, frame=frame, approach=approach).equal_time
        p, v, shape = self._continuous(q, frame, approach)
        solve = self._get_state().harmonic_structure_factor
        return np.stack([solve(k, d) for k, d in zip(p, v)]).reshape(shape + (3, 3))

    def _correlation(self, name, q, frame, approach, sites, moments, *options, drive=None):
        p, v, shape = self._continuous(q, frame, approach)
        dim = self.info["dim"]
        coords = p @ np.linalg.inv(self.step)
        iq = _exact(coords, self.step, dim)
        solve = getattr(self._get_state(), name)
        def arguments(site, moment):
            if name == "first_moment":
                return site, moment, *options
            return *options, site, moment
        if self._rotating:
            rows = [self._spiral.correlation(solve, k, pos, d, arguments(True, False),
                                             sites, moments, drive)
                    for k, pos, d in zip(iq, p, v)]
        elif not sites and np.any(coords[:, dim:]):
            # Native grid indices alone cannot supply the open-direction
            # phases. Contract the same site tensors at the physical Q.
            positions = np.asarray(self.info["sites"])
            rows = []
            for k, pos, d in zip(iq, p, v):
                phases = np.exp(-1j * (positions @ pos))
                vertex = np.kron(phases, np.eye(3))
                raw = solve(k, d, *arguments(True, moments))
                rows.append([vertex @ x @ vertex.conj().T if x.size else x for x in raw])
        else:
            rows = [solve(k, d, *arguments(sites, moments)) for k, d in zip(iq, v)]
        arrays = [np.stack(col).reshape(shape + col[0].shape) if col[0].size else None
                  for col in zip(*rows)]
        return p.reshape(shape+(3,)), v.reshape(shape+(3,)), *arrays

    def static_structure_factor(self, q, *, frame="hkl", approach=None, include_bragg=True,
                                sites=False, moments=True):
        """Ordered equal-time tensors per cell on the exact finite grid.

        Nonlinear mode retains the connected response and the expanded Bragg
        tensor through absolute order S**0. At a reciprocal vector, requesting
        Bragg weight can require a second grid sum. Connected fluctuations
        at exactly zero energy stay in their channels. Linear mode stops at S.
        The default quartic response omits H3. With corrections="one_loop",
        both connected and Bragg terms use the remaining corrections once.
        Set sites=True for site-major blocks before basis phases, moments=False
        for spin coordinates before the site moment tensors.
        """
        if any(type(x) is not bool for x in (include_bragg, sites, moments)):
            raise ValueError("include_bragg, sites and moments must be boolean")
        values = self._correlation("static_structure_factor", q, frame, approach,
                                   sites, moments, include_bragg)
        return static_data(*values, sites)

    def first_moment(self, q, *, frame="hkl", approach=None, sites=False, moments=True,
                     symmetrized=False):
        """Signed first energy moment per cell, integrated over both energy signs.

        Use symmetrized=True for half the sum with the transposed tensor at
        -q (the quantum double commutator divided by two). Linear mode uses
        the bare poles. Nonlinear mode adds the strict relative 1/S correction.
        On a quartic reference use corrections="one_loop". Neither method
        uses the broadened spectrum or an energy window. Classical
        symmetrized moments vanish. Site blocks omit the basis phases.
        """
        if self._gaussian_only:
            raise ValueError("First moment requires a calculation without self-consistency or a quartic reference with corrections='one_loop'")
        if any(type(x) is not bool for x in (sites, moments, symmetrized)):
            raise ValueError("sites, moments and symmetrized must be boolean")
        values = self._correlation("first_moment", q, frame, approach,
                                   sites, moments, symmetrized)
        return first_moment_data(*values, sites, moments, symmetrized)

    def static_susceptibility(self, q, *, frame="hkl", approach=None, sites=False, moments=True):
        """Connected isothermal response per cell on the exact finite grid.

        Integrates the imaginary-time correlation, including degenerate
        fluctuations. Returns tt, ll, tl and their total in squared moments
        per energy. Use moments=False for spin coordinates, sites=True for
        site-major blocks before basis phases. Linear mode gives the bare
        transverse response. Nonlinear mode adds the first 1/S correction.
        A quartic reference requires corrections="one_loop" and the
        response holds the converged fields fixed.
        """
        if self._gaussian_only:
            raise ValueError("Static susceptibility requires a calculation without self-consistency or a quartic reference with corrections='one_loop'")
        if type(sites) is not bool or type(moments) is not bool:
            raise ValueError("sites and moments must be boolean")
        values = self._correlation("static_susceptibility", q, frame, approach,
                                   sites, moments)
        return susceptibility_data(*values, sites)

    def mori_static_susceptibility(self, q, *, frame="hkl", approach=None, sites=False, moments=True):
        if self.resummation not in (experimental.mori, experimental.mori_angular):
            raise ValueError("Choose mori or mori_angular for the Mori metric")
        if type(sites) is not bool or type(moments) is not bool:
            raise ValueError("sites and moments must be boolean")
        return susceptibility_data(*self._correlation("mori_static_susceptibility", q,
                                                      frame, approach, sites, moments), sites)

    def susceptibility(self, q=(0., 0., 0.), frequencies=None, *, frame="hkl", approach=None,
                       sites=False, moments=True):
        """Complex retarded susceptibility at Q and energy + i delta, per cell.

        Defaults to Q=0 and point samples at the calculation's bin centers.
        A vector of signed frequencies overrides those samples. The trailing
        axes are (frequency, component, component). Use sites=True for 3N
        components before basis phases, moments=False for raw spin axes.
        loss is the dissipative tensor. project(polarization) contracts
        a summed tensor with a unit complex drive. No neutron projection,
        Bose conversion, bin averaging or zero-frequency thermal variance.
        """
        return self._response(q, frequencies, frame, approach, sites, moments)

    def _response(self, q, frequencies, frame, approach, sites, moments, drive=None):
        if type(sites) is not bool or type(moments) is not bool:
            raise ValueError("sites and moments must be boolean")
        if frequencies is None:
            w = .5 * (self.edges[:-1] + self.edges[1:])
        else:
            w = np.asarray(frequencies)
            if w.ndim != 1 or not w.size or w.dtype.kind not in "fiu":
                raise ValueError("Supply a nonempty vector of finite real frequencies")
            w = w.astype(float)
        if not np.isfinite(w).all():
            raise ValueError("Supply a nonempty vector of finite real frequencies")
        p, v, *parts = self._correlation("susceptibility", q, frame, approach,
                                         sites, moments, w, self.settings["delta"], drive=drive)
        return dynamic_susceptibility_data(p, v, w, *parts, sites, moments)

    def esr(self, *, polarization, frequencies=None, approach=None):
        """Uniform magnetic response for a lab field Re[b exp(-i omega t)].

        The complex polarization is normalized. Supply a Cartesian approach
        for 3D dipoles. absorption is energy times projected loss per cell.
        """
        return self._response((0.,0.,0.), frequencies, "cartesian", approach, False, True,
                              _drive(polarization) if self._rotating else None).project(polarization)

    def quantum_pitch(self, *, order=1):
        """Perturbative zero-temperature pitch of a classical single-q minimum.

        Use an exact rotating frame with stationary pitch and reference spins.
        Supply a positive pinning or 'auto' for zero modes. The calculation
        stays at the input pitch. The result gives classical_q, shift_1,
        optional shift_2 and their sum q in the original reciprocal frame.
        Stiffness and energy derivatives use primitive turns per cell.

        order=1 uses the harmonic vacuum torque. order=2 requires ordinary
        nonlinear spin waves and adds interaction and curvature terms. Its
        cubic contribution can require a double grid sum.
        """
        from ._pitch import quantum_pitch
        return quantum_pitch(self, order)

    def thermodynamics(self, *, approach=(0., 0., 0.), interacting=False, derivatives=False):
        """Free energy per cell, harmonic by default. The approach is Cartesian.

        Without self-consistency, interacting=True adds the strict quartic,
        tadpole and three-magnon corrections on a stable, stationary order.
        On a centred quartic reference with corrections="one_loop", it uses
        the dressed modes, Gaussian counterterm and remaining cubic terms.
        The three-magnon term can require a double grid sum. Use
        quartic_thermodynamics() for the centred Gaussian energy alone.
        Interacting derivatives require self-consistency off.

        derivatives=True returns free_energy, internal_energy, entropy and
        heat_capacity at fixed spin directions and fields. Entropy and heat
        capacity are in k_B per cell. The same four values are available on
        harmonic, quartic, tadpole, three_magnon, cubic and correction.
        """
        if type(interacting) is not bool or type(derivatives) is not bool:
            raise ValueError("interacting and derivatives must be boolean")
        if derivatives:
            terms = self._get_state().thermal_properties(_array(approach, (3,)), interacting)
            return thermodynamic_data(*(thermal_values(*part) for part in terms))
        if interacting:
            terms = self._get_state().interacting_thermodynamics(_array(approach, (3,)))
            return interacting_energy_terms(*terms)
        return energy_terms(*self._get_state().thermodynamics(_array(approach, (3,))))

    def zero_point_energy(self, *, approach=(0., 0., 0.)):
        """Half the grid-averaged sum of positive energies, or zero for classical spins."""
        return self.thermodynamics(approach=approach).zero_point

    def thermal_free_energy(self, *, approach=(0., 0., 0.)):
        """Thermal contribution only, in exchange units per magnetic cell."""
        return self.thermodynamics(approach=approach).thermal

    def free_energy(self, *, approach=(0., 0., 0.), interacting=False):
        """Total per magnetic cell. Pass interacting=True for the leading correction."""
        return self.thermodynamics(approach=approach, interacting=interacting).total

    def internal_energy(self, *, approach=(0., 0., 0.), interacting=False):
        """Internal energy per cell at fixed fields and order."""
        return self.thermodynamics(approach=approach, interacting=interacting,
                                   derivatives=True).internal_energy

    def entropy(self, *, approach=(0., 0., 0.), interacting=False):
        """Entropy in k_B per cell at fixed fields and order."""
        return self.thermodynamics(approach=approach, interacting=interacting,
                                   derivatives=True).entropy

    def heat_capacity(self, *, approach=(0., 0., 0.), interacting=False):
        """Heat capacity in k_B per cell at fixed fields and order."""
        return self.thermodynamics(approach=approach, interacting=interacting,
                                   derivatives=True).heat_capacity

    def _quartic_direction(self, approach):
        if "self_consistent" not in self.settings:
            raise ValueError("Quartic thermodynamics requires self_consistent='quartic'")
        return self._berry_direction(approach)

    def quartic_thermodynamics(self, *, approach=None, derivatives=False,
                               response_tol=1.e-11, response_max_iter=200):
        """Gaussian free energy per magnetic cell for self_consistent='quartic'.

        Requires a centred reference (tadpole="off" or "perturbative"
        after resolving "auto"). Omits H3 at fixed order. The gaussian
        subtotal includes the classical term and the dressed quadratic terms.
        Add counterterm once to get total. 3D dipoles require a nonzero Cartesian
        approach direction, as in convergence(). With derivatives=True, energy
        holds that breakdown. Entropy and heat capacity are in k_B per cell.
        Heat capacity includes the response at fixed order on the same branch.
        response_residual measures the relative linear residual, independently
        of the nonlinear tolerance. Tighten both near an instability.
        """
        direction = self._quartic_direction(approach)
        if type(derivatives) is not bool:
            raise ValueError("derivatives must be boolean")
        if derivatives:
            if not isinstance(response_tol, (float, int, np.floating, np.integer)) or not 0 < response_tol < 1:
                raise ValueError("response_tol must be between zero and one")
            if (isinstance(response_max_iter, bool) or not isinstance(response_max_iter, (int, np.integer))
                    or not 0 < response_max_iter <= np.iinfo(np.int32).max):
                raise ValueError("response_max_iter must be a positive integer")
            e, *values = self._get_state().quartic_thermal_properties(
                direction, float(response_tol), int(response_max_iter))
            return quartic_thermal_data(quartic_energy_terms(*e), *values)
        return quartic_energy_terms(*self._get_state().quartic_thermodynamics(direction))

    def quartic_internal_energy(self, *, approach=None):
        """Internal energy per cell on the converged branch, including the counterterm."""
        direction = self._quartic_direction(approach)
        return self._get_state().quartic_internal_energy(direction)

    def quartic_entropy(self, *, approach=None):
        """Entropy of the converged Gaussian state in k_B per cell."""
        direction = self._quartic_direction(approach)
        return self._get_state().quartic_entropy(direction)

    def quartic_heat_capacity(self, *, approach=None, response_tol=1.e-11, response_max_iter=200):
        """Heat capacity in k_B per cell including the self-consistent response."""
        return self.quartic_thermodynamics(
            approach=approach, derivatives=True, response_tol=response_tol,
            response_max_iter=response_max_iter).heat_capacity

    def quartic_free_energy(self, *, approach=None):
        """Total of quartic_thermodynamics() per magnetic cell, including the counterterm."""
        return self.quartic_thermodynamics(approach=approach).total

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
            if self._directional_dipoles and not k.any() and not direction.any():
                raise ValueError("A dipolar zone center needs an approach direction")
            rows.append(evaluate(k, direction, *args, self.settings["delta"]))
        return tuple(np.asarray(v).reshape(g.shape + np.shape(v[0])) for v in zip(*rows))

    def zero_modes(self, *, approach=None, require_gap=False):
        """Scan the unpinned bare grid, independently of any prepared solution.

        Each point gives primitive grid indices, nullity of H, and the number
        of null directions singular in the bosonic metric. Trial gap and
        per-site density refer only to the affected nodes. A nonempty reason
        explains why a field could not be estimated.
        """
        if type(require_gap) is not bool:
            raise TypeError("require_gap must be boolean")
        raw = self._get_state().zero_modes(self._berry_direction(approach), require_gap)
        points, index, minimum, first, unstable, field, gap, density, reason = raw
        return zero_mode_report(tuple(zero_mode(tuple(p), *values) for p, *values in points),
                                tuple(index), minimum, first, unstable, None if reason else field,
                                gap or None, tuple(density), reason)

    def pinning_scale(self, *, approach=None, require_gap=False):
        """Suggest a field on this grid without changing the calculation.

        Shift stiffness by 5% of the smallest resolved positive stiffness.
        Return zero when unnecessary. At zero temperature use require_gap=True
        for a static inverse even at a regular ferromagnetic zero.
        """
        report = self.zero_modes(approach=approach, require_gap=require_gap)
        if report.reason:
            raise ValueError(report.reason)
        return report.suggested

    def stability(self, q, *, level=None, frame="hkl", approach=None):
        """Hermitian static stiffness on exact grid momenta, independent of delta.

        Harmonic needs no positive modes. Quartic uses just H4, converged
        for a self-consistent calculation. Dressed includes the active
        zero-frequency self-energy. The default follows this calculation.
        """
        from .ordering import order_spectrum
        if level is None:
            level = ("harmonic" if self.settings.get("linear") else
                     "quartic" if self._gaussian_only else "dressed")
        if level not in ("harmonic", "quartic", "dressed"):
            raise ValueError("Choose harmonic, quartic or dressed stiffness")
        p, v, shape = self._continuous(q, frame, approach)
        iq = _exact(p @ np.linalg.inv(self.step), self.step, self.info["dim"]) % self.grid
        state = self._get_state()
        rows = [state.stability(k, direction, level) for k, direction in zip(iq, v)]
        e, modes, h = [np.asarray(x).reshape(shape+np.shape(x[0])) for x in zip(*rows)]
        ep = state.ep
        axes = np.concatenate([ep.real,ep.imag])*np.sqrt(2.)
        cartesian = p.reshape(shape+(3,))
        return order_spectrum(level, cartesian, cartesian @ np.linalg.inv(self.hkl), e,
                              modes, axes, None, self._model, h, self._rotating)

    def quasiparticles(self, q, *, frame="hkl", approach=None):
        """Reference and on-shell energies, half widths and complex shifts, band last.

        For quartic self-consistency the reference (reference_energies) is the converged
        quadratic Hamiltonian. Only corrections="one_loop" adds shifts and widths.
        """
        return mode_shifts(*self._diagnostics(q, frame, approach, "quasiparticles"))

    def self_energy(self, q, frequencies, *, frame="hkl", approach=None):
        """Retarded site matrices with trailing axes (frequency, site, site).

        Relative to the original Hamiltonian, including the reference shift X.
        """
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
            if self._directional_dipoles:
                raise ValueError("3D dipoles require a nonzero Cartesian approach direction")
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
        """Quantum thermal Hall contributions to (yz, zx, xy), including grid weights."""
        selected, shape = self._bands(bands)
        units = self._hall_units(si)
        return self._get_state().thermal_hall_spectrum(
            selected, *self._transport(method, approach)).reshape(shape) * units

    def thermal_hall(self, *, si=False, method="velocity", approach=None):
        """Quantum thermal Hall conductivity (yz, zx, xy). SI assumes energies in meV."""
        units = self._hall_units(si)
        return self._get_state().thermal_hall(*self._transport(method, approach)) * units

    @property
    def order(self):
        return self._get_state().order

    def order_at(self, cell):
        """Prepared unit directions at an integer cell translation."""
        if self._spiral is None:
            raise ValueError("A translated cell requires a rotating frame")
        return self.order @ self._spiral.at(cell).T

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
            raise ValueError("Specify angstrom_per_unit, the physical length of one Cartesian model unit")
        return self.angstrom

    def symmetries(self, *, grid_compatible=False):
        """Hamiltonian point operations, optionally restricted to the full momentum grid."""
        if self._rotating:
            raise ValueError("Symmetry operations on rotating frames are unsupported")
        ops = rotations(self.info, model=self._model)
        if grid_compatible:
            return np.asarray([r for r in ops if preserves_grid(r, self.step, self.info["dim"])])
        return ops

    def domains(self):
        """Distinct spatial orientations of the prepared order, reference first.

        Each domain has a rotation, translation, magnetic cell, local order and
        Cartesian moments per unit spin. Chemical translations count only once.
        """
        if self._rotating:
            raise ValueError("Domains of rotating frames are unsupported")
        return rotations(self.info, model=self._model, order=self.order, cell=self._model.cell)

    def domain_rotations(self):
        """Cartesian rotation matrices in the same order as domains()."""
        if self._rotating:
            raise ValueError("Domains of rotating frames are unsupported")
        return rotations(self.info, model=self._model, order=self.order)

    @_measurement_keywords
    def plan(self, geometry, *, momentum_window=None, momentum_sampling="exact", keep=None,
             energy_bin_at=None, energy_window=None, energy_windows=None, energy_sigma=0.,
             form_factor=None, instrument=None, domains=None, domain_populations=None,
             symmetry_reuse=False, **legacy):
        """Plan a measurement. Choose one energy bin or integrate one or more windows.

        Use momentum_sampling="exact" or sw.sample(n, seed=...) for a momentum
        window or powder shell. Set domains="average" to average the prepared order.
        symmetry_reuse=True shares selected energy responses where the prepared
        order, Hamiltonian and grid permit it. Dipolar requests stay direct.
        """
        return plan(self, geometry, window=momentum_window, method=momentum_sampling, keep=keep,
                    at=energy_bin_at, band=energy_window, bands=energy_windows, sigma=energy_sigma,
                    form_factor=form_factor, instrument=instrument, domains=domains,
                    domain_populations=domain_populations, symmetry_reuse=symmetry_reuse, **legacy)

    @_measurement_keywords
    def run(self, geometry, *, momentum_window=None, momentum_sampling="exact", keep=None,
            energy_bin_at=None, energy_window=None, energy_windows=None, energy_sigma=0.,
            form_factor=None, instrument=None, domains=None, domain_populations=None,
            symmetry_reuse=False, save=None, scratch=None, **legacy):
        """Calculate a measurement with the same selections as plan().

        energy_bin_at returns a bin density. energy_window integrates an interval.
        energy_windows stacks integrals in input order. The optional energy_sigma
        is a Gaussian standard deviation applied before integration.
        """
        job = self.plan(geometry, momentum_window=momentum_window, momentum_sampling=momentum_sampling,
                        keep=keep, energy_bin_at=energy_bin_at, energy_window=energy_window,
                        energy_windows=energy_windows, energy_sigma=energy_sigma, form_factor=form_factor,
                        instrument=instrument, domains=domains, domain_populations=domain_populations,
                        symmetry_reuse=symmetry_reuse, **legacy)
        return job.run(save=save, scratch=scratch)


class plan:
    def __init__(self, calc, geometry, *, window=None, method="exact", keep=None,
                 at=None, band=None, bands=None, sigma=0., form_factor=None, instrument=None,
                 domains=None, domain_populations=None, rotations=None, weights=None, symmetry_reuse=False):
        if type(symmetry_reuse) is not bool:
            raise ValueError("symmetry_reuse must be boolean")
        self.symmetry_reuse = symmetry_reuse
        self.calc = calc
        self.request = deepcopy(geometry)
        self.window, self.method = deepcopy(window), deepcopy(method)
        selected = domains is not None or rotations is not None
        self.sectors = None
        if calc._rotating:
            if symmetry_reuse or selected:
                raise ValueError("Domains and symmetry reuse are unsupported for a rotating frame")
            self.sectors = list(calc._spiral.sectors())
        self.rotations, self.weights = select_domains(calc, domains, domain_populations, rotations, weights)
        self.rotated_grid = selected and any(
            not preserves_grid(r, calc.step, calc.info["dim"]) for r in self.rotations)
        steps = tuple(calc.step @ r.T for r in self.rotations) if self.rotated_grid else ()
        self.g = g = resolve(calc, geometry, window, method, steps=steps)
        self.average = window is not None or g.kind == "powder"
        self.keep = keep or ("channels" if g.kind == "powder" else "tensor")
        if self.keep not in ("channels", "tensor", "sites") or (g.kind == "powder" and self.keep != "channels"):
            raise ValueError("Use channels for powder, channels/tensor/sites for individual Q")
        if self.keep == "sites" and (self.average or selected):
            raise ValueError("Site diagnostics require individual Q and a single unrotated state")
        self.factor, self.instrument = factor(form_factor), instrument
        if self.factor or instrument:
            calc.length()
        self._energies(at, band, bands, sigma)
        self.exact_powder = g.kind == "powder" and method == "exact"
        if self.exact_powder:
            # Rotating each domain's grid with the domain leaves its complete
            # radial shell and scalar neutron weights unchanged.
            self.groups = {(0,0,0): g.shells.active}
            self.count = len(g.shells.active)
            return
        dim = calc.info["dim"]
        def lift(take, step):
            q = g.iq[take] @ step
            if dim < 3:
                transverse = g.centers[g.target[take]] @ np.linalg.inv(step)[:, dim:]
                q += transverse @ step[dim:]
            return q

        if g.domain is not None:
            self.q = np.empty_like(g.iq, dtype=float)
            for i, step in enumerate(steps):
                take = g.domain == i
                self.q[take] = lift(take, step)
        elif not self.average and (self.rotated_grid or dim < 3):
            self.q = g.centers
        else:
            self.q = lift(slice(None), calc.step)
        self.directions = g.directions[g.target]
        self.active = np.ones(len(self.q), dtype=bool)
        if instrument:
            energy = self.centers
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
            if g.domain is not None or (g.kind == "powder" and self.rotated_grid):
                # Non-coincident windows already carry lifted reference indices.
                # For sampled powder, rotate the same random shell draw with each domain.
                iq = g.iq
            else:
                iq = _exact(self.q @ r @ inv, calc.step, calc.info["dim"])
            self.queries.append(iq)
            active = self.active if g.domain is None else self.active & (g.domain == domain)
            samples = np.flatnonzero(active)
            reduced = iq[samples] % calc.grid
            limits = self.directions[samples] @ r if calc._directional_dipoles else None
            for i, (sample, k) in enumerate(zip(samples, reduced)):
                direction = tuple(limits[i]) if calc._directional_dipoles else (0,0,0)
                if calc._directional_dipoles and not any(k) and not any(direction):
                    raise ValueError("A dipolar zone center needs an approach direction")
                group = groups.setdefault(direction, {})
                group.setdefault(tuple(k), []).append((domain, sample))
        self.groups = groups
        self.count = sum(map(len, groups.values()))

    momentum_window = property(lambda self: self.window)
    momentum_sampling = property(lambda self: self.method)
    energy_bin_at = property(lambda self: self.at)
    energy_window = property(lambda self: self.band)
    energy_windows = property(lambda self: self.bands)
    energy_sigma = property(lambda self: self.sigma)

    def _energies(self, at, band, bands, sigma):
        c = self.calc
        edges = c.edges
        bins = len(edges)-1
        if sum(x is not None for x in (at, band, bands)) > 1:
            raise ValueError("Choose one of energy_bin_at, energy_window and energy_windows")
        self.integrated = band is not None or bands is not None
        if not np.isscalar(sigma) or not np.isfinite(sigma) or sigma < 0 or (sigma and not self.integrated):
            raise ValueError("Use a nonnegative energy_sigma with energy_window or energy_windows")
        self.sigma = float(sigma)
        self.at, self.band, self.bands = at, None, None
        self.selection = slice(None)
        self.native_selection = None
        if at is not None:
            if not edges[0] <= at < edges[-1]:
                raise ValueError("Choose one energy inside [min, max)")
            i = np.searchsorted(edges, at, side="right") - 1
            self.selection = slice(i, i+1)
        elif self.integrated:
            bounds = np.asarray([band] if band is not None else bands, dtype=float)
            if (bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds)
                    or not np.isfinite(bounds).all() or np.any(bounds[:,0] >= bounds[:,1])
                    or bounds.min() < edges[0] or bounds.max() > edges[-1]):
                raise ValueError("Supply one or more increasing windows inside the energy range")
            if band is not None:
                self.band = tuple(bounds[0])
            else:
                self.bands = tuple(map(tuple, bounds))
            lo, hi = bounds.T
            width = np.minimum(edges[1:], hi[:,None]) - np.maximum(edges[:-1], lo[:,None])
            width = np.maximum(width, 0.)
            # The discrete zero-padded Gaussian is symmetric. Move it onto
            # the integration weights before taking the union of their supports.
            self.sigma_bins = self.sigma / (edges[1] - edges[0])
            kernel = width
            if self.sigma:
                from scipy.ndimage import gaussian_filter1d
                kernel = gaussian_filter1d(width, self.sigma_bins, axis=-1, mode="constant")
            use = np.flatnonzero(kernel.any(axis=0))
            self.selection = slice(use[0], use[-1]+1) if len(use) == use[-1]-use[0]+1 else use
            self.overlap = width[:, self.selection]
            self.kernel = kernel[:, self.selection]

        self.bin_indices = np.arange(bins)[self.selection]
        self.centers = (edges[:-1][self.selection] + edges[1:][self.selection]) / 2
        self.bin_width = np.diff(edges)[self.selection]
        self.nw = len(self.kernel) if self.integrated else len(self.centers)
        if at is not None or self.integrated:
            args = (edges[0], edges[-1], bins, c.nraw, self.bin_indices.tolist())
            if self.integrated and self.instrument is None:
                args += (self.kernel / self.bin_width,)
            self.native_selection = c._backend.energy_selection(*args)
        if self.integrated:
            self.energy_edges = self.band if self.band is not None else self.bands
        elif at is not None:
            self.energy_edges = edges[i:i+2]
        else:
            self.energy_edges = edges

    def _weights(self, valid):
        # With a kinematic mask, smooth zero-filled data and discard missing
        # output bins exactly as view.integrate does. Gaps in the union of
        # requested bins must not bring distant intervals closer together.
        if not self.sigma or valid.all():
            return self.kernel
        from scipy.ndimage import gaussian_filter1d
        width = np.zeros((self.nw, len(self.calc.edges)-1))
        width[:, self.selection] = self.overlap * valid
        return gaussian_filter1d(width, self.sigma_bins, axis=-1, mode="constant")[:, self.selection]

    @property
    def domain_rotations(self):
        """Active Cartesian domain rotations in measurement order."""
        return self.rotations

    @property
    def domain_populations(self):
        """Normalized populations in measurement order."""
        return self.weights

    def summary(self):
        ns = len(self.calc.info["sites"])
        dim = {"channels": 0, "tensor": 3, "sites": 3*ns}[self.keep]
        nw = self.nw
        q_chiral = self.window is not None and self.keep == "tensor"
        size = len(self.g.drawn) * 3 * nw * (8 + 16*dim**2 + 8*q_chiral)
        return dict(eligible=int(self.g.eligible.sum()), samples=int(self.g.drawn.sum()),
                    solver_points=self.count*(len(self.sectors) if self.sectors else 1),
                    **({"rotation":self.calc._spiral.metadata()} if self.calc._spiral else {}),
                    **_reference_summary(self.calc.settings),
                    batches=len(self.groups), grid=self.calc.grid, use_gpu=self.calc.use_gpu,
                    keep=self.keep, response_bytes=size, symmetry_reuse=self.symmetry_reuse)

    def source(self):
        c = self.calc
        return dict(interface="0.11.0", geometry=self.request, window=self.window, method=self.method, keep=self.keep,
                    at=self.at, band=self.band, rotations=self.rotations, weights=self.weights,
                    **({"symmetry_reuse":True} if self.symmetry_reuse else {}),
                    **({"bands":self.bands} if self.bands is not None else {}),
                    **({"sigma":self.sigma} if self.sigma else {}),
                    form_factor=asdict(self.factor) if self.factor else None,
                    instrument=asdict(self.instrument) if self.instrument else None,
                    hkl=c.hkl, angstrom=c.angstrom, grid=c.grid, cuda=c.use_gpu,
                    settings=c.settings, backend=c._backend.__name__,
                    **({"pinning_requested":"auto"} if c._auto_pinning else {}),
                    **({"rotation":c._spiral.metadata()} if c._spiral else {}),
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
            work = len(self.centers) if self.instrument else self.nw
            size += size // self.nw * work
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
                    if c.relaxation is not None:
                        # Keep diagnostics out of source(), which identifies a resumable job.
                        f["order_relaxation"] = encode(c.relaxation._asdict())
                    # Preserve the original order record for older readers.
                    record = (np.int32(len(z)).tobytes() + z.tobytes()
                              + np.hstack((ep.real, ep.imag)).tobytes())
                    f["order_bytes"] = np.frombuffer(record, dtype="u1")
                reducer = reduction(self, f, Path(work) if work else None)
                diagnostics = "en0" in f
                sharing = None
                if self.symmetry_reuse:
                    from ._reuse import reuse
                    sharing = reuse(self, state if self.count else None)
                    f.attrs.update(direct_solves=sharing.count, reuse_reason=sharing.reason)
                    if sharing.reason:
                        sharing = None
                for direction, group in self.groups.items():
                    reducer.group = group
                    def solve(k):
                        return state.solve(k, direction, c.edges[0], c.edges[-1],
                                           len(c.edges)-1, c.nraw, c.settings["delta"],
                                           diagnostics, self.native_selection)
                    for i,k in enumerate(group):
                        t0 = time.perf_counter()
                        if self.sectors:
                            raw, dos, modes = c._spiral.spectrum(k, self.sectors, solve, diagnostics)
                        else:
                            raw, dos, modes = sharing.row(i, k, solve) if sharing else solve(k)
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
