"""Detached, local-window single-pulse diagnostics; not a full-cavity guarantee."""

from dataclasses import dataclass
from dataclasses import asdict
import hashlib
import json
import math

import torch


AVERAGING_WINDOW = 100
DIAGNOSTIC_VERSION = "single-pulse-v2-average100"
DATA_PROTOCOL_VERSION = "laser-s-adaptive-steady100-v1"
GRADIENT_MODE = "adaptive_detached_prefix_plus_100_round_tail"


@dataclass(frozen=True)
class DiagnosticRules:
    check_every: int = 100
    min_round_trips: int = 1000
    max_round_trips: int = 4000
    stable_checks: int = 6
    average_round_trips: int = AVERAGING_WINDOW
    shape_tolerance: float = 0.002
    energy_cv_tolerance: float = 0.003
    peak_fraction: float = 0.15
    main_fraction: float = 0.80
    edge_fraction: float = 0.01
    pump_mW: float = 47.0
    pump_nm: float = 980.0

    def __post_init__(self):
        if (self.check_every < 1 or self.min_round_trips < 1 or
                self.max_round_trips < self.min_round_trips or
                self.stable_checks < 1 or self.average_round_trips < 1):
            raise ValueError("Invalid diagnostic horizon")
        if (not all(math.isfinite(x) and x >= 0 for x in
                    (self.shape_tolerance, self.energy_cv_tolerance, self.peak_fraction,
                     self.main_fraction, self.edge_fraction)) or
                not 0 < self.peak_fraction < 1 or not 0 < self.main_fraction <= 1 or
                not 0 <= self.edge_fraction <= 1 or
                not math.isfinite(self.pump_mW) or self.pump_mW <= 0 or
                not math.isfinite(self.pump_nm) or self.pump_nm <= 0):
            raise ValueError("Invalid diagnostic thresholds or pump budget")


def formal_rules_eligible(rules):
    """Only the versioned, frozen rule set may emit a formal binary label."""
    return rules == DiagnosticRules()


def protocol_sha256():
    payload = {
        "data_protocol_version": DATA_PROTOCOL_VERSION,
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "gradient_mode": GRADIENT_MODE,
        "rules": asdict(DiagnosticRules()),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class ConvergenceTracker:
    def __init__(self, rules=DiagnosticRules()):
        self.rules = rules
        self.reset()

    def reset(self):
        self.block_power = None
        self.block_spectrum = None
        self.energies = []
        self.previous = None
        self.completed_blocks = 0
        self.stable_checks = 0
        self.shape_relative_l2 = None
        self.energy_cv = None
        self.converged = False
        self.all_finite = True
        self.check_history = []

    def update(self, power, spectrum, energy, trip):
        power, spectrum, energy = power.detach(), spectrum.detach(), energy.detach()
        self.all_finite = self.all_finite and bool(
            torch.isfinite(power).all() & torch.isfinite(spectrum).all() & torch.isfinite(energy))
        self.block_power = power.clone() if self.block_power is None else self.block_power + power
        self.block_spectrum = spectrum.clone() if self.block_spectrum is None else self.block_spectrum + spectrum
        self.energies.append(energy)
        if trip % self.rules.check_every:
            return self.status()
        self.completed_blocks += 1
        tiny = torch.finfo(power.dtype).tiny
        current = torch.cat((self.block_power / self.block_power.sum().clamp_min(tiny),
                             self.block_spectrum / self.block_spectrum.sum().clamp_min(tiny)))
        if self.previous is not None:
            e = torch.stack(self.energies)
            shape = (current - self.previous).norm() / self.previous.norm().clamp_min(tiny)
            cv = e.std(unbiased=True) / e.mean().clamp_min(tiny) if e.numel() > 1 else None
            self.shape_relative_l2 = float(shape) if bool(torch.isfinite(shape)) else None
            self.energy_cv = float(cv) if cv is not None and bool(torch.isfinite(cv)) else None
            good = (trip >= self.rules.min_round_trips and
                    self.shape_relative_l2 is not None and self.energy_cv is not None and
                    self.shape_relative_l2 < self.rules.shape_tolerance and
                    self.energy_cv < self.rules.energy_cv_tolerance)
            self.stable_checks = self.stable_checks + 1 if good else 0
        self.previous = current
        self.block_power = self.block_spectrum = None
        self.energies.clear()
        self.converged = (self.stable_checks >= self.rules.stable_checks and
                          trip >= self.rules.average_round_trips)
        self.check_history.append({"round_trip": trip, "shape_relative_l2": self.shape_relative_l2,
                                   "energy_cv": self.energy_cv,
                                   "shape_computed": self.previous is not None and self.completed_blocks > 1})
        return self.status()

    def status(self):
        return {"converged": self.converged, "stable_checks": self.stable_checks,
                "completed_blocks": self.completed_blocks,
                "shape_relative_l2": self.shape_relative_l2, "energy_cv": self.energy_cv,
                "all_finite": self.all_finite}


def majority_label(labels):
    if len(labels) != 3 or any(label not in (0, 1) for label in labels):
        raise ValueError("Formal configuration label requires exactly three binary seed labels")
    return int(sum(labels) >= 2)


def diagnose_pulse(*, time_ps, time_power_W, frequency_per_ps, spectrum_fft_raw,
                   converged, pulse_energy_J, repetition_Hz, gain_supplied_energy_J,
                   reference_wavelength_nm=1563.5, rules=DiagnosticRules()):
    """Return JSON-compatible hard diagnostics; inputs are never differentiated."""
    t, p = time_ps.detach(), time_power_W.detach()
    f, s = frequency_per_ps.detach(), spectrum_fft_raw.detach()
    reasons = []
    scalars = (pulse_energy_J, repetition_Hz, gain_supplied_energy_J)
    scalar = [float(x.detach()) if isinstance(x, torch.Tensor) else float(x) for x in scalars]
    if not (bool(torch.isfinite(t).all() & torch.isfinite(p).all() &
                 torch.isfinite(f).all() & torch.isfinite(s).all()) and
            all(math.isfinite(x) for x in scalar)):
        reasons.append("nonfinite")
    if not converged:
        reasons.append("not_converged")
    result = {"label": 0, "failure_reasons": reasons, "n_peaks": None,
              "fwhm_ps": None, "main_pulse_fraction": None,
              "time_edge_fraction": None, "spectral_edge_fraction": None,
              "mean_output_mW": None, "mean_gain_supply_mW": None,
              "pump_quantum_limit_mW": rules.pump_mW * rules.pump_nm / reference_wavelength_nm}
    if "nonfinite" in reasons:
        return result
    if p.sum() <= 0 or s.sum() <= 0 or bool((p < 0).any() | (s < 0).any()):
        reasons.append("zero_or_invalid_energy")
        return result
    n = p.numel()
    peak = p.max()
    peaks = (p > p.roll(1)) & (p >= p.roll(-1)) & (p > rules.peak_fraction * peak)
    result["n_peaks"] = int(peaks.sum())
    if result["n_peaks"] != 1:
        reasons.append("peak_count")
    k = int(p.argmax())
    half = peak / 2
    left = torch.where(p[:k] < half)[0]
    right = torch.where(p[k + 1:] < half)[0]
    dt = float(t[1] - t[0])
    if not len(left) or not len(right):
        reasons.append("fwhm_missing")
    else:
        l, r = int(left[-1]), k + 1 + int(right[0])
        xleft = t[l] + (half - p[l]) * (t[l + 1] - t[l]) / (p[l + 1] - p[l])
        xright = t[r - 1] + (half - p[r - 1]) * (t[r] - t[r - 1]) / (p[r] - p[r - 1])
        width = float(xright - xleft)
        result["fwhm_ps"] = width
        if not math.isfinite(width) or width <= dt:
            reasons.append("fwhm_too_narrow")
        else:
            result["main_pulse_fraction"] = float(p[(t - t[k]).abs() < max(3 * width, 1)].sum() / p.sum())
            if result["main_pulse_fraction"] < rules.main_fraction:
                reasons.append("main_pulse_fraction")
    window = dt * n
    result["time_edge_fraction"] = float(p[t.abs() > .45 * window].sum() / p.sum())
    result["spectral_edge_fraction"] = float(s[f.abs() > .45 * n / window].sum() / s.sum())
    if result["time_edge_fraction"] > rules.edge_fraction:
        reasons.append("time_edge")
    if result["spectral_edge_fraction"] > rules.edge_fraction:
        reasons.append("spectral_edge")
    output_j, rep_hz, gain_j = scalar
    result["mean_output_mW"] = output_j * rep_hz * 1e3
    result["mean_gain_supply_mW"] = gain_j * rep_hz * 1e3
    if max(result["mean_output_mW"], result["mean_gain_supply_mW"]) > result["pump_quantum_limit_mW"]:
        reasons.append("pump_budget")
    result["label"] = int(not reasons)
    return result
