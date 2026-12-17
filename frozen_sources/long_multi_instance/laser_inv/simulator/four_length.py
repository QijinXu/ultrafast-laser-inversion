"""Extracted legacy SSFM with explicit EDF, DCF, PMF, SMF lengths in metres.

SciPy is optional and preferred: install ``scipy`` for the legacy FFT backend.
NumPy FFT is the fallback; the actual backend/version enters the fingerprint.
Wavelengths label the fftshifted propagation omega bins exactly. The temporal
observable is output-coupled instantaneous power; the spectrum is power per
FFT bin and obeys Parseval. The default time grid is periodic and endpoint
exclusive; the historical endpoint-inclusive grid remains opt-in only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

try:
    import scipy
    from scipy.fft import fft, fftshift, ifft
    FFT_BACKEND = "scipy.fft"
    FFT_VERSION = scipy.__version__
except ImportError:
    from numpy.fft import fft, fftshift, ifft
    FFT_BACKEND = "numpy.fft"
    FFT_VERSION = np.__version__


LEGACY_SOURCE_SHA256 = "5bb4d3bf7f21cd3f1ff3b6e14ff1056f852447fa925b8043e9c7423bd5212e86"
SEGMENT_ORDER = ("EDF", "DCF", "PMF", "SMF")
AXIS_CONVENTION = "fftshifted_propagation_omega"
TIME_GRID_CONVENTION = "periodic_endpoint_exclusive"
_IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class SimulatorConfig:
    """Immutable physical and numerical settings, with legacy production defaults."""

    round_trips: int = 500
    output_coupler_ratio: float = 0.1
    temporal_samples: int = 2**10
    time_grid_convention: str = TIME_GRID_CONVENTION
    time_window_s: float = 10e-12
    speed_of_light_m_s: float = 3e8
    central_wavelength_m: float = 1550e-9
    initial_chirp: float = 0.0
    initial_pulse_width_s: float = 5e-12
    initial_power_w: float = 100.0
    noise_seed: int = 42
    alpha_ray: float = 0.0
    gain_saturation_energy_j: float = 15e-11
    small_signal_gain: float = 30.0
    gain_wavelength_limits_m: tuple[float, float] = (1400e-9, 1700e-9)
    sa_saturation_power_w: float = 50.0
    sa_unsaturable_loss: float = 0.2
    sa_modulation_depth: float = 0.3
    beta2_s2_m: tuple[float, ...] = (-0.018 * (1e-12)**2, 0.016 * (1e-12)**2 * 10, -0.0217 * (1e-12)**2, -0.0217 * (1e-12)**2)
    beta3_s3_m: tuple[float, ...] = (106e-6 * (1e-12)**3, 0.0, 0.0, 0.0)
    gamma_w_m: tuple[float, ...] = (1.3e-3, 2.5e-3, 1.3e-3, 1.3e-3)
    steps_per_metre: tuple[float, ...] = (200, 400, 200, 200)

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "time_grid_convention":
                if value not in ("periodic_endpoint_exclusive", "legacy_endpoint_inclusive"):
                    raise ValueError("time_grid_convention must be periodic_endpoint_exclusive or legacy_endpoint_inclusive")
                continue
            size = 2 if field.name == "gain_wavelength_limits_m" else 4
            if field.name in ("gain_wavelength_limits_m", "beta2_s2_m", "beta3_s3_m", "gamma_w_m", "steps_per_metre"):
                array = _real_array(value, field.name)
                if array.shape != (size,) or not np.all(np.isfinite(array)):
                    raise ValueError(f"{field.name} must have {size} finite values")
                object.__setattr__(self, field.name, tuple(float(x) for x in array))
            elif field.name in ("round_trips", "temporal_samples", "noise_seed"):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                    raise TypeError(f"{field.name} must be an integer")
                object.__setattr__(self, field.name, int(value))
            else:
                array = _real_array(value, field.name)
                if array.shape != () or not np.isfinite(array):
                    raise ValueError(f"{field.name} must be a finite scalar")
                object.__setattr__(self, field.name, float(array))
        if self.round_trips < 1 or self.temporal_samples < 2 or self.temporal_samples % 2:
            raise ValueError("round_trips must be positive; temporal_samples must be positive and even")
        if self.noise_seed < 0:
            raise ValueError("noise_seed must be nonnegative")
        for name in ("time_window_s", "speed_of_light_m_s", "central_wavelength_m", "initial_pulse_width_s", "gain_saturation_energy_j", "sa_saturation_power_w"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if min(self.steps_per_metre) <= 0 or min(self.gain_wavelength_limits_m) <= 0:
            raise ValueError("spatial density and wavelengths must be positive")
        if self.gain_wavelength_limits_m[0] >= self.gain_wavelength_limits_m[1]:
            raise ValueError("gain wavelength limits must be increasing")
        if not 0 < self.output_coupler_ratio < 1:
            raise ValueError("output_coupler_ratio must lie strictly between zero and one")
        if self.initial_power_w < 0 or self.small_signal_gain < 0:
            raise ValueError("initial power and small-signal gain must be nonnegative")
        if min(self.sa_unsaturable_loss, self.sa_modulation_depth) < 0 or self.sa_unsaturable_loss + self.sa_modulation_depth > 1:
            raise ValueError("saturable absorber losses must be nonnegative and sum to at most one")

    @property
    def gain_band_hz(self) -> float:
        lower, upper = self.gain_wavelength_limits_m
        return self.speed_of_light_m_s / lower - self.speed_of_light_m_s / upper

    def fingerprint(self) -> str:
        payload = {
            "schema_version": 2, "settings": asdict(self),
            "legacy_source_sha256": LEGACY_SOURCE_SHA256,
            "implementation_sha256": _IMPLEMENTATION_SHA256,
            "fft_backend": FFT_BACKEND, "fft_version": FFT_VERSION,
            "numpy_version": np.__version__, "segment_order": SEGMENT_ORDER,
            "axis_convention": AXIS_CONVENTION,
            "time_grid_convention": self.time_grid_convention,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _real_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric values")
    return np.array(array, dtype=np.float64, copy=True)


def _immutable(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _validate_lengths(lengths_m: Any) -> np.ndarray:
    lengths = _real_array(lengths_m, "lengths_m")
    if lengths.shape != (4,):
        raise ValueError("lengths_m must have shape (4,) in EDF, DCF, PMF, SMF order")
    if not np.all(np.isfinite(lengths)) or not np.all(lengths > 0):
        raise ValueError("lengths_m must be finite and strictly positive")
    return _immutable(lengths)


def _freeze_metadata(value: Any) -> Any:
    """Copy JSON-like metadata recursively into immutable containers."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("metadata must contain JSON-like scalar values and containers")


@dataclass(frozen=True)
class RawObservation:
    time_axis_s: np.ndarray
    wavelength_axis_m: np.ndarray
    time_intensity: np.ndarray
    spectrum_power: np.ndarray
    lengths_m: np.ndarray
    config_hash: str
    metadata: Mapping[str, Any]

    def __post_init__(self):
        object.__setattr__(self, "lengths_m", _validate_lengths(self.lengths_m))
        shape = None
        for name in ("time_axis_s", "wavelength_axis_m", "time_intensity", "spectrum_power"):
            array = _real_array(getattr(self, name), name)
            if array.ndim != 1 or array.size < 2 or (shape is not None and array.shape != shape):
                raise ValueError("observation axes and curves must be equal nonempty vectors")
            if not np.all(np.isfinite(array)):
                raise FloatingPointError(f"{name} must be finite")
            if name in ("time_intensity", "spectrum_power") and np.any(array < 0):
                raise ValueError(f"{name} must be nonnegative")
            shape = array.shape
            object.__setattr__(self, name, _immutable(array))
        if not np.all(np.diff(self.time_axis_s) > 0):
            raise ValueError("time axis must be strictly increasing")
        if not np.all(np.diff(self.wavelength_axis_m) < 0) or np.any(self.wavelength_axis_m <= 0):
            raise ValueError("wavelength axis must be positive and strictly decreasing")
        object.__setattr__(self, "metadata", _freeze_metadata(dict(self.metadata)))


@dataclass(frozen=True)
class _SegmentGrid:
    name: str
    length_m: float
    points: int
    half_step_m: float


def _discretize(lengths_m: Any, config: SimulatorConfig) -> tuple[_SegmentGrid, ...]:
    lengths = _validate_lengths(lengths_m)
    grids = []
    for name, length, density in zip(SEGMENT_ORDER, lengths, config.steps_per_metre):
        points = max(2, round(density * float(length)))
        grids.append(_SegmentGrid(name, float(length), points, float(length) / (points - 1) / 2))
    return tuple(grids)


def _build_arrays(config: SimulatorConfig):
    n = config.temporal_samples
    window = config.time_window_s
    if config.time_grid_convention == "legacy_endpoint_inclusive":
        t = np.linspace(-window / 2, window / 2, n)
        dt = t[1] - t[0]
    else:
        dt = window / n
        t = -window / 2 + np.arange(n) * dt
    omega = np.zeros(n)
    omega[:n//2] = 2*np.pi*(1/window)*np.arange(n//2)
    omega[n//2:] = (2*np.pi*(1/window)*np.arange(n//2)
                    - omega[n//2-1] - 2*np.pi*(1/window))
    # Label exactly the same bins as fftshift(fft(u)); DC is at index n//2.
    # Reuse omega so output labels cannot drift from propagation conventions.
    freq_axis = fftshift(omega)
    # Equivalent carrier-relative form makes the zero-offset bin exactly lambda0.
    wavelength = config.central_wavelength_m / (
        1.0 + freq_axis * config.central_wavelength_m / (2*np.pi*config.speed_of_light_m_s)
    )
    rng = np.random.default_rng(seed=config.noise_seed)
    noise = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    u = (config.initial_power_w**0.5 * (1.0 / np.cosh(t / config.initial_pulse_width_s))
         * np.exp(1j * config.initial_chirp * (t / config.initial_pulse_width_s)**2) + noise)
    return t, dt, omega, wavelength, u


def _propagate_edf(u, grid, config, omega, dt, base_dispersion):
    h = grid.half_step_m
    for _ in range(grid.points - 1):
        energy = np.dot(u.real**2 + u.imag**2, np.ones(config.temporal_samples)) * dt
        gain = config.small_signal_gain * np.exp(-energy / config.gain_saturation_energy_j)
        exp_h = np.exp((base_dispersion - (gain / config.gain_band_hz**2 / 2) * omega**2
                        + (gain + config.alpha_ray) / 2) * h)
        f = fft(u)
        f *= exp_h
        u = ifft(f)
        u *= np.exp(1j * (u.real**2 + u.imag**2) * config.gamma_w_m[0] * 2 * h)
        f = fft(u)
        f *= exp_h
        u = ifft(f)
    return u


def _propagate_passive(u, grid, gamma, exp_h, exp_2h):
    f = fft(u)
    f *= exp_h
    u = ifft(f)
    for j in range(grid.points - 1):
        u *= np.exp(1j * (u.real**2 + u.imag**2) * gamma * 2 * grid.half_step_m)
        f = fft(u)
        f *= exp_2h if j < grid.points - 2 else exp_h
        u = ifft(f)
    return u


def _saturable_absorber(u, config):
    intensity = u.real**2 + u.imag**2
    transmission = 1.0 - config.sa_unsaturable_loss - config.sa_modulation_depth / (1.0 + intensity / config.sa_saturation_power_w)
    np.maximum(transmission, 0.0, out=transmission)
    u *= transmission**0.5
    return u


def _output_coupler(u, config, record):
    spectrum = (fftshift(np.abs(fft(u))**2) * config.output_coupler_ratio
                / u.size**2) if record else None
    intensity = (u.real**2 + u.imag**2) * config.output_coupler_ratio if record else None
    u *= (1.0 - config.output_coupler_ratio)**0.5
    return u, spectrum, intensity


def simulate_four_lengths(lengths_m: Any, config: SimulatorConfig = SimulatorConfig()) -> RawObservation:
    """Simulate four positive explicit lengths, without imposing a total length.

    The cavity order is EDF, DCF, PMF, saturable absorber, SMF, output
    coupler. No rendering, per-curve normalization, or dataset writes occur.
    """
    if not isinstance(config, SimulatorConfig):
        raise TypeError("config must be a SimulatorConfig")
    lengths = _validate_lengths(lengths_m)
    grids = _discretize(lengths, config)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        t, dt, omega, wavelength, u = _build_arrays(config)
        operators = []
        for index in range(1, 4):
            linear = (-1j * config.beta3_s3_m[index] * omega**3 / 6
                      + 1j * config.beta2_s2_m[index] / 2 * omega**2 + config.alpha_ray / 2)
            exp_h = np.exp(linear * grids[index].half_step_m)
            operators.append((exp_h, exp_h**2))
        base_dispersion = (-1j * config.beta3_s3_m[0] * omega**3 / 6
                           + 1j * config.beta2_s2_m[0] / 2 * omega**2)
        for trip in range(1, config.round_trips + 1):
            u = _propagate_edf(u, grids[0], config, omega, dt, base_dispersion)
            u = _propagate_passive(u, grids[1], config.gamma_w_m[1], *operators[0])
            u = _propagate_passive(u, grids[2], config.gamma_w_m[2], *operators[1])
            u = _saturable_absorber(u, config)
            u = _propagate_passive(u, grids[3], config.gamma_w_m[3], *operators[2])
            u, spectrum, intensity = _output_coupler(u, config, trip == config.round_trips)
            if not np.all(np.isfinite(u)):
                raise FloatingPointError("cavity field must remain finite")
    return RawObservation(
        t, wavelength, intensity, spectrum, lengths, config.fingerprint(),
        {"segment_order": SEGMENT_ORDER, "grid_points": tuple(grid.points for grid in grids),
         "round_trips": config.round_trips, "fft_backend": FFT_BACKEND,
         "fft_version": FFT_VERSION, "legacy_source_sha256": LEGACY_SOURCE_SHA256,
         "representation": "raw_output_coupled", "wavelength_order": "descending",
         "axis_convention": AXIS_CONVENTION,
         "time_grid_convention": config.time_grid_convention,
         "time_grid_dt_s": float(dt),
         "time_observable": "instantaneous_output_power_w",
         "spectrum_observable": "fft_bin_power_w",
         "frequency_bin_hz": float(1 / config.time_window_s),
         },
    )
