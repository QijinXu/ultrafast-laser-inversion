"""Differentiable scalar Laser_S runtime for data, training and verification.

Source: user-supplied Laser_S(1).m, SHA256
4d340936558939c0b65734f24641bd63d9f5ec29128ca63d3a9a4436c99478c8.
Ports the enabled scalar/fast-CNT/no-Raman branch, including distributed ASE.
Supports fixed-horizon training and adaptive diagnostic data generation.
The MATLAB source supplies equations and diagnostics, not a server runtime.
Random streams are reproducible within Torch; explicit replay supports bounded checks.
"""
from collections.abc import Mapping
from collections import deque
from dataclasses import dataclass, fields, asdict
import math

import torch

from laser_inv.simulator.single_pulse import (ConvergenceTracker, DiagnosticRules,
    AVERAGING_WINDOW, DIAGNOSTIC_VERSION, diagnose_pulse, formal_rules_eligible)


@dataclass(frozen=True)
class LaserSConfig:
    samples: int = 8192
    time_window_ps: float = 256.0
    dz_m: float = 0.025
    round_trips: int = 4000
    average_round_trips: int = AVERAGING_WINDOW
    seed: int = 7
    ase_enabled: bool = True
    recenter: bool = True
    checkpoint_round_trips: int = 0

    def __post_init__(self):
        if (self.samples < 2 or self.samples % 2 or self.round_trips < 1
                or self.average_round_trips < 1 or self.time_window_ps <= 0
                or self.dz_m <= 0 or type(self.checkpoint_round_trips) is not int
                or self.checkpoint_round_trips < 0):
            raise ValueError("Invalid grid, propagation horizon or averaging window")


@dataclass(frozen=True)
class LaserSNoiseReplay:
    """Explicit standard-complex noise for bounded deterministic checks."""

    initial: torch.Tensor
    ase: torch.Tensor


@dataclass(frozen=True)
class LaserSPhysics:
    """Reference-effective Laser_S parameters; not a commercial device spec."""

    reference_wavelength_nm: float = 1563.5
    gain_center_nm: float = 1563.472155607598
    gain_wavelength_bounds_nm: tuple[float, float] = (1525.0, 1575.0)
    beta2_ps2_m: tuple[float, float] = (0.020653471905870278, -0.021366347298257884)
    beta3_ps3_m: tuple[float, float] = (5.0024157297088163e-5, 0.00012707186795656765)
    gamma_W_inv_m_inv: tuple[float, float] = (0.002890359229194459, 0.0013008876756053205)
    attenuation_db_m: tuple[float, float] = (0.0002, 0.0002)
    group_indices: tuple[float, float] = (1.4682, 1.4682)
    output_fraction: float = 0.1
    coupler_excess_loss_db: float = 0.0
    sa_depth: float = 0.13176027083902608
    sa_nonsaturable_loss: float = 0.35
    sa_saturation_power_W: float = 41.66934002177633
    gain_db_m: float = 17.0
    gain_saturation_energy_pJ: float = 65.21017934410716
    lumped_loss_db: float = 0.5
    ase_nsp: float = 1.5
    initial_energy_pJ: float = 0.0001
    fixed_delay_s: float = 0.0

    def __post_init__(self):
        pair_names = ("gain_wavelength_bounds_nm", "beta2_ps2_m", "beta3_ps3_m",
                      "gamma_W_inv_m_inv", "attenuation_db_m", "group_indices")
        if any(not isinstance(getattr(self, name), tuple) or len(getattr(self, name)) != 2
               for name in pair_names):
            raise ValueError("Expected immutable pairs for bounds and per-fibre parameters")
        values = [getattr(self, field.name) for field in fields(self)]
        if not all(math.isfinite(float(value)) for value in values for value in
                   (value if isinstance(value, tuple) else (value,))):
            raise ValueError("Physics parameters must be finite")
        low, high = self.gain_wavelength_bounds_nm
        if not (0 < low < self.gain_center_nm < high) or self.reference_wavelength_nm <= 0:
            raise ValueError("Invalid physical wavelength bounds")
        if (any(value <= 0 for value in self.gamma_W_inv_m_inv + self.group_indices)
                or self.sa_saturation_power_W <= 0 or self.gain_saturation_energy_pJ <= 0
                or self.ase_nsp <= 0 or self.initial_energy_pJ <= 0):
            raise ValueError("Physical scales must be positive")
        if (any(value < 0 for value in self.attenuation_db_m)
                or self.coupler_excess_loss_db < 0 or self.lumped_loss_db < 0
                or self.gain_db_m < 0 or self.fixed_delay_s < 0):
            raise ValueError("Loss, gain and delay magnitudes must be nonnegative")
        if not (0 < self.output_fraction < 1):
            raise ValueError("Output fraction must lie strictly between zero and one")
        if (self.sa_depth < 0 or self.sa_nonsaturable_loss < 0
                or self.sa_depth + self.sa_nonsaturable_loss >= 1):
            raise ValueError("CNT transmission must remain in (0, 1]")


def _propagate_constant_segment(field, half, full, nonlinear_scale, steps):
    """Strang propagation with adjacent constant linear half-steps merged."""
    field = torch.fft.ifft(torch.fft.fft(field) * half)
    for step in range(steps):
        field = field * torch.exp(1j * nonlinear_scale * field.abs().square())
        operator = half if step == steps - 1 else full
        field = torch.fft.ifft(torch.fft.fft(field) * operator)
    return field


def _physics(value):
    if value is None:
        return LaserSPhysics()
    if isinstance(value, LaserSPhysics):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("physics must be LaserSPhysics, a complete mapping, or None")
    names = {field.name for field in fields(LaserSPhysics)}
    if set(value) != names:
        raise ValueError("Physics mappings must specify every LaserSPhysics field exactly")
    pairs = {"gain_wavelength_bounds_nm", "beta2_ps2_m", "beta3_ps3_m",
             "gamma_W_inv_m_inv", "attenuation_db_m", "group_indices"}
    values = {name: tuple(item) if name in pairs else item for name, item in value.items()}
    return LaserSPhysics(**values)


def simulate_laser_s(lengths_m: torch.Tensor, config: LaserSConfig, physics=None, *,
                     mode="fixed", diagnostics=False, diagnostic_rules=None,
                     noise_replay=None, initial_field=None, initial_rng_state=None):
    """Length order EDF, equivalent SMF; no imposed total or inverse prior.

    Length derivatives are pathwise derivatives at fixed spatial step counts.
    Keep the noise seed fixed for a direction check; an expectation over ASE
    would require separately specified noise sampling, not a calibrated posterior.
    Power is W, internal time ps, internal energy pJ. Returned energy is J.
    """
    physics = _physics(physics)
    if mode not in ("fixed", "adaptive"):
        raise ValueError("mode must be fixed or adaptive")
    rules = diagnostic_rules or DiagnosticRules()
    formal_horizon = (formal_rules_eligible(rules)
                      and config.round_trips == rules.max_round_trips
                      and config.average_round_trips == rules.average_round_trips)
    if mode == "adaptive":
        if torch.is_grad_enabled() or lengths_m.requires_grad:
            raise ValueError("adaptive mode requires no grad")
        if config.round_trips < rules.min_round_trips or config.round_trips > rules.max_round_trips:
            raise ValueError("adaptive horizon must respect diagnostic rules")
        if config.average_round_trips != rules.average_round_trips:
            raise ValueError("adaptive tail must match diagnostic rules")
    if (lengths_m.shape != (2,) or lengths_m.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(lengths_m).all()) or not bool((lengths_m > 0).all())):
        raise ValueError("Expected two finite positive floating-point lengths")
    device, dtype = lengths_m.device, lengths_m.dtype
    n, window = config.samples, config.time_window_ps
    complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    if initial_field is not None:
        if (not isinstance(initial_field, torch.Tensor)
                or initial_field.shape != (n,) or initial_field.dtype != complex_dtype
                or initial_field.device != device
                or not bool(torch.isfinite(initial_field).all())):
            raise ValueError("initial_field shape, complex dtype, device and values must match")
    dt = window / n
    t = (torch.arange(n, device=device, dtype=dtype) - n / 2) * dt
    f = torch.fft.fftfreq(n, d=dt, device=device, dtype=dtype)
    w = 2 * math.pi * f
    wavelength0 = physics.reference_wavelength_nm
    nu0 = 299792.458 / wavelength0
    wavelength = 299792.458 / (nu0 - torch.fft.fftshift(f))
    if not bool((wavelength > 0).all()):
        raise ValueError("Grid includes nonpositive physical optical frequencies")
    wavelength, order = wavelength.sort()
    gain_f0 = -(299792.458 / physics.gain_center_nm - nu0)
    gain_low, gain_high = physics.gain_wavelength_bounds_nm
    gain_band = 299792.458 * (1 / gain_low - 1 / gain_high)
    gain_filter = 1 - 2 * ((f - gain_f0) / gain_band).square()
    b2, b3, gamma = physics.beta2_ps2_m, physics.beta3_ps3_m, physics.gamma_W_inv_m_inv
    alpha = tuple(value * math.log(10) / 10 for value in physics.attenuation_db_m)
    # Only the integer topology is detached; each actual propagation step is L/n.
    steps = [max(1, math.ceil(float(x.detach()) / config.dz_m)) for x in lengths_m]
    rng = torch.Generator(device=device).manual_seed(config.seed)
    if initial_rng_state is not None:
        if (initial_field is None or noise_replay is not None
                or not isinstance(initial_rng_state, torch.Tensor)
                or initial_rng_state.dtype != torch.uint8
                or initial_rng_state.device.type != 'cpu'
                or initial_rng_state.ndim != 1):
            raise ValueError("initial_rng_state requires a matching field and no noise replay")
        rng.set_state(initial_rng_state)
    noise_index = 0
    if noise_replay is not None:
        if not isinstance(noise_replay, LaserSNoiseReplay):
            raise TypeError("noise_replay must be LaserSNoiseReplay or None")
        if (noise_replay.initial.shape != (n,) or noise_replay.ase.ndim != 2 or
                noise_replay.ase.shape[1:] != (n,) or
                noise_replay.initial.dtype != complex_dtype or
                noise_replay.ase.dtype != complex_dtype or
                noise_replay.initial.device != device or noise_replay.ase.device != device):
            raise ValueError("noise replay shape, complex dtype and device must match the simulation")

    def noise(kind):
        nonlocal noise_index
        if noise_replay is not None:
            if kind == "initial":
                return noise_replay.initial
            if noise_index >= noise_replay.ase.shape[0]:
                raise ValueError("noise replay has too few ASE draws")
            value = noise_replay.ase[noise_index]
            noise_index += 1
            return value
        real = torch.randn(n, generator=rng, device=device, dtype=dtype)
        imag = torch.randn(n, generator=rng, device=device, dtype=dtype)
        if kind == "ase":
            noise_index += 1
        return torch.complex(real, imag) / math.sqrt(2)

    def gain(energy_pj):
        return (physics.gain_db_m * math.log(10) / 10
                * torch.exp(-energy_pj / physics.gain_saturation_energy_pJ))

    def center(field):
        moment = (field.abs().square() * torch.exp(2j * math.pi * t / window)).sum()
        offset = torch.angle(moment) * window / (2 * math.pi)
        return torch.fft.ifft(torch.fft.fft(field) * torch.exp(1j * w * offset))

    dispersion = tuple(1j * b2[index] * w.square() / 2
                       - 1j * b3[index] * w**3 / 6 - alpha[index] / 2
                       for index in range(2))
    smf_h = lengths_m[1] / steps[1]
    smf_half = torch.exp(dispersion[1] * smf_h / 2)

    def propagate(field, segment):
        h = lengths_m[segment] / steps[segment]
        if segment == 1:
            return _propagate_constant_segment(field, smf_half, smf_half.square(),
                                               gamma[segment] * h, steps[segment])
        half = torch.exp(dispersion[segment] * h / 2)
        for _ in range(steps[segment]):
            energy = field.abs().square().sum() * dt
            ga = gain(energy)
            power = torch.fft.fft(field).abs().square()
            effective = (ga * (power * gain_filter).sum()
                         / power.sum().clamp_min(torch.finfo(dtype).tiny) - alpha[segment])
            ga = gain(energy * torch.exp(effective * h / 2))
            half = torch.exp((dispersion[segment] + ga * gain_filter / 2) * h / 2)
            field = torch.fft.ifft(torch.fft.fft(field) * half)
            field = field * torch.exp(1j * gamma[segment] * h * field.abs().square())
            field = torch.fft.ifft(torch.fft.fft(field) * half)
            if config.ase_enabled:
                q = ga * gain_filter.clamp_min(0)
                net = ga * gain_filter - alpha[segment]
                nz = (net * h).abs() > 1e-8
                safe_net = torch.where(nz, net, torch.ones_like(net))
                integral = torch.where(nz, torch.expm1(net * h) / safe_net, h.expand_as(net))
                photon_j = 6.62607015e-34 * (nu0 - f) * 1e12
                step_psd = physics.ase_nsp * photon_j * q * integral
                # Avoid sqrt'(0) at inactive spectral bins without adding power.
                positive = step_psd > 0
                amplitude = torch.where(positive,
                    (n / (dt * 1e-12) * torch.where(positive, step_psd, torch.ones_like(step_psd))).sqrt(),
                    torch.zeros_like(step_psd))
                field = field + torch.fft.ifft(noise("ase") * amplitude)
        return field

    if initial_field is None:
        field = noise("initial")
        field = field * (physics.initial_energy_pJ / (field.abs().square().sum() * dt)).sqrt()
    else:
        field = initial_field
    powers, spectra = [], []
    if mode == "adaptive":
        powers, spectra = deque(maxlen=config.average_round_trips), deque(maxlen=config.average_round_trips)
    tracker = ConvergenceTracker(rules) if mode == "adaptive" else None
    gain_tail = deque(maxlen=config.average_round_trips) if mode == "adaptive" or diagnostics else None
    coupler_transmission = 10 ** (-physics.coupler_excess_loss_db / 10)
    def round_trip(field, trip):
        if gain_tail is not None:
            before_edf = field.abs().square().sum() * dt
        field = propagate(field, 0)
        gain_increment = None
        if gain_tail is not None:
            gain_increment = (field.abs().square().sum() * dt - before_edf).detach()
        output = math.sqrt(physics.output_fraction * coupler_transmission) * field
        feedback = math.sqrt((1 - physics.output_fraction) * coupler_transmission) * field
        field = propagate(feedback, 1)
        transmission = (1 - physics.sa_nonsaturable_loss
                        - physics.sa_depth / (1 + field.abs().square()
                                              / physics.sa_saturation_power_W))
        field = field * transmission.sqrt() * 10**(-physics.lumped_loss_db / 20)
        output_power = output_spectrum = None
        if mode == "adaptive" or trip >= config.round_trips - config.average_round_trips:
            output_power = center(output).abs().square()
            output_spectrum = torch.fft.fft(output).abs().square()
        if config.recenter:
            field = center(field)
        return field, output, output_power, output_spectrum, gain_increment

    checkpointed = (config.checkpoint_round_trips > 0 and mode == "fixed"
                    and not diagnostics and torch.is_grad_enabled())
    if checkpointed:
        from torch.utils.checkpoint import checkpoint

        for start in range(0, config.round_trips, config.checkpoint_round_trips):
            end = min(start + config.checkpoint_round_trips, config.round_trips)
            saved_state, saved_index = rng.get_state().clone(), noise_index

            def chunk(input_field, start=start, end=end, state=saved_state, index=saved_index):
                nonlocal noise_index
                rng.set_state(state)
                noise_index = index
                tail_power, tail_spectrum = [], []
                for trip in range(start, end):
                    input_field, _, power_step, spectrum_step, _ = round_trip(input_field, trip)
                    if power_step is not None:
                        tail_power.append(power_step)
                        tail_spectrum.append(spectrum_step)
                if tail_power:
                    return input_field, torch.stack(tail_power), torch.stack(tail_spectrum)
                return input_field

            chunk_result = checkpoint(chunk, field, use_reentrant=False,
                                      preserve_rng_state=False)
            field = chunk_result[0] if isinstance(chunk_result, tuple) else chunk_result
            if isinstance(chunk_result, tuple):
                powers.extend(chunk_result[1].unbind())
                spectra.extend(chunk_result[2].unbind())
        trip = config.round_trips - 1
    else:
        for trip in range(config.round_trips):
            field, output, output_power, output_spectrum, gain_increment = round_trip(field, trip)
            if gain_tail is not None:
                gain_tail.append(gain_increment)
            if output_power is not None:
                powers.append(output_power)
                spectra.append(output_spectrum)
                if tracker is not None:
                    status = tracker.update(output_power, output_spectrum,
                                            output_power.sum() * dt, trip + 1)
            if mode == "adaptive" or diagnostics:
                finite = bool(torch.isfinite(field).all() & torch.isfinite(output).all())
                bounded = bool((output.abs().square().sum() * dt) < 1e7)
            if (mode == "adaptive" or diagnostics) and (not finite or not bounded):
                if mode == "adaptive":
                    return {"round_trips": trip + 1, "steady_state_verified": False,
                            "statistical_steady_state_verified": False,
                            "convergence_round_trip": None,
                            "averaging_window": config.average_round_trips,
                            "stable_single_pulse": 0, "diagnostic_horizon_valid": formal_horizon,
                            "diagnostic_version": DIAGNOSTIC_VERSION,
                            "diagnostic_rules": asdict(rules), "curves_available": False,
                            "noise_draws_consumed": noise_index,
                            "diagnostics": {"label": 0,
                                            "failure_reasons": ["nonfinite" if not finite else "energy_divergence"]},
                            "convergence": tracker.status(), "convergence_checks": tracker.check_history}
                raise FloatingPointError("Nonfinite or divergent scalar Laser_S propagation")
            if tracker is not None and status["converged"]:
                break
    power = torch.stack(tuple(powers)).mean(0)
    raw_fft = torch.stack(tuple(spectra)).mean(0)
    if not bool(torch.isfinite(power).all() & torch.isfinite(raw_fft).all()):
        raise FloatingPointError("Nonfinite scalar Laser_S output")
    sorted_fft = torch.fft.fftshift(raw_fft)[order]
    energy_j = power.sum() * dt * 1e-12
    repetition_hz = 299792458 / (
        physics.group_indices[0] * lengths_m[0]
        + physics.group_indices[1] * lengths_m[1]
        + 299792458 * physics.fixed_delay_s)
    # A local 256 ps window is NOT the full cavity period (~30 ns).
    pulse_energy_bin_j = sorted_fft * (dt * 1e-12) / n
    average_bin_w = pulse_energy_bin_j * repetition_hz
    spectrum_psd_hz = average_bin_w * window * 1e-12
    result = {
        "time_ps": t, "time_power_W": power, "wavelength_nm": wavelength,
        "spectrum_fft_raw": raw_fft, "window_bin_power_W": sorted_fft / n**2,
        "average_bin_power_W": average_bin_w,
        "spectrum_W_per_Hz": spectrum_psd_hz,
        "spectrum_W_per_nm": spectrum_psd_hz * 299792458 * 1e9 / wavelength.square(),
        "pulse_energy_J": energy_j, "repetition_Hz": repetition_hz,
        "round_trips": trip + 1, "steady_state_verified": False,
        "statistical_steady_state_verified": False,
        "convergence_round_trip": None,
        "averaging_window": config.average_round_trips,
        "noise_draws_consumed": noise_index, "final_field": field,
        "final_rng_state": rng.get_state().clone(),
    }
    if mode == "adaptive" or diagnostics:
        result["diagnostic_horizon_valid"] = formal_horizon
        result["diagnostic_version"] = DIAGNOSTIC_VERSION
        result["diagnostic_rules"] = asdict(rules)
        result["curves_available"] = True
        gain_energy_j = torch.stack(tuple(gain_tail)).mean() * 1e-12
        hard = diagnose_pulse(
            time_ps=t, time_power_W=power, frequency_per_ps=f,
            spectrum_fft_raw=raw_fft, converged=tracker.converged if tracker else False,
            pulse_energy_J=energy_j, repetition_Hz=repetition_hz,
            gain_supplied_energy_J=gain_energy_j,
            reference_wavelength_nm=physics.reference_wavelength_nm, rules=rules)
        result["diagnostics"] = hard
        if tracker is not None:
            result["convergence"] = tracker.status()
            result["convergence_checks"] = tracker.check_history
            if not tracker.all_finite:
                hard["label"] = 0
                hard["failure_reasons"].append("nonfinite_history")
        statistical = bool(tracker is not None and tracker.converged and tracker.all_finite)
        result["statistical_steady_state_verified"] = statistical
        result["convergence_round_trip"] = trip + 1 if statistical else None
        result["stable_single_pulse"] = int(formal_horizon and hard["label"])
        result["steady_state_verified"] = statistical
    return result
