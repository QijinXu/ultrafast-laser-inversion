"""Differentiable Torch port of the enabled 1017 CNT vector-laser branch."""
from collections import deque
from dataclasses import dataclass
import math

import torch

from laser_inv.data.second_dataset import classify_candidate
from laser_inv.simulator.single_pulse import ConvergenceTracker, DiagnosticRules


@dataclass(frozen=True)
class CNTLaserConfig:
    samples: int = 4096
    time_window_ps: float = 32.0
    dz_m: float = .025
    round_trips: int = 4000
    min_round_trips: int = 1200
    check_every: int = 100
    stable_checks: int = 5
    average_round_trips: int = 400
    shape_tolerance: float = .002
    energy_cv_tolerance: float = .003
    seed: int = 7
    ase_enabled: bool = True
    recenter: bool = True

    def __post_init__(self):
        if (self.samples < 2 or self.samples % 2 or self.time_window_ps <= 0
                or self.dz_m <= 0 or self.round_trips < 1
                or not 1 <= self.min_round_trips <= self.round_trips
                or self.check_every < 1 or self.stable_checks < 1
                or not 1 <= self.average_round_trips <= self.round_trips
                or self.shape_tolerance < 0 or self.energy_cv_tolerance < 0
                or type(self.seed) is not int or self.seed < 0):
            raise ValueError("invalid CNT simulation configuration")


@dataclass(frozen=True)
class CNTLaserPhysics:
    reference_wavelength_nm: float = 1559.293214054084
    gain_center_nm: float = 1559.3176395755718
    gain_bandwidth_nm: float = 27.156290159285042
    gain_reference_db_m: float = 31.16519367696482
    edf_reference_m: float = .4093001747937448
    pump_reference_mW: float = 100.0
    gain_saturation_energy_pJ: float = 52.82496253187656
    beta2_ps2_m: tuple[float, float] = (-.014171138664868473,
                                        -.021277930340735555)
    beta3_ps3_m: tuple[float, float] = (5e-5, .0001288553002077363)
    gamma_W_inv_m: tuple[float, float] = (.0010400678147353673,
                                         .001281818448494359)
    attenuation_db_m: float = .0002
    group_indices: tuple[float, float] = (1.4682, 1.4682)
    extra_loss_db: float = .39973912364230335
    sa_depth: float = .1460393524210648
    sa_nonsaturable_loss: float = .2
    sa_saturation_power_W: float = 55.546357842413144
    sa_recovery_ps: float = .2541215319442568
    beat_length_m: float = 3.8067764937732598
    dgd_ps_m: float = .0013663114473501023
    axis_rotation_rad: float = .3461863717267518
    pc_retardance_rad: float = 1.554231132070377
    pdl_db: float = .07909022430415936
    pdl_axis_rad: float = .5343198120211561
    ac_angle_rad: float = 1.44120459541196
    ac_phase_rad: float = 1.3994904731467828
    ase_nsp: float = 1.5
    pump_nm: float = 980.0
    initial_energy_pJ: float = .0001

    def __post_init__(self):
        values = tuple(value for item in self.__dict__.values()
                       for value in (item if isinstance(item, tuple) else (item,)))
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("CNT physics must be finite")
        if (self.reference_wavelength_nm <= 0 or self.gain_bandwidth_nm <= 0
                or self.gain_reference_db_m <= 0 or self.edf_reference_m <= 0
                or self.pump_reference_mW <= 0 or self.gain_saturation_energy_pJ <= 0
                or min(self.gamma_W_inv_m + self.group_indices) <= 0
                or self.sa_depth <= 0 or self.sa_nonsaturable_loss < 0
                or self.sa_depth + self.sa_nonsaturable_loss >= 1
                or self.sa_saturation_power_W <= 0 or self.sa_recovery_ps <= 0
                or self.beat_length_m <= 0 or self.ase_nsp < 1
                or self.initial_energy_pJ <= 0):
            raise ValueError("invalid CNT physics")


def dynamic_absorber_loss(power, *, depth, saturation_power_W, recovery_ps, dt_ps):
    """Exact differentiable affine scan for the MATLAB dynamic-CNT recurrence."""
    if (power.ndim != 1 or not bool(torch.isfinite(power).all())
            or bool((power < 0).any()) or min(depth, saturation_power_W,
                                              recovery_ps, dt_ps) <= 0):
        raise ValueError("invalid dynamic absorber input")
    work = power.to(torch.float64)
    equilibrium = depth / (1 + work / saturation_power_W)
    log_a = -(1 + work / saturation_power_W) * dt_ps / recovery_ps
    a = torch.exp(log_a)
    b = equilibrium * (1 - a)
    log_prefix = torch.cumsum(log_a, 0)
    log_terms = torch.log(b) - log_prefix
    log_sum = torch.logcumsumexp(log_terms, 0)
    previous_after = torch.exp(log_prefix + torch.logaddexp(
        torch.full_like(log_sum, math.log(depth)), log_sum))
    previous_before = torch.cat((torch.as_tensor([depth], device=power.device,
                                                 dtype=work.dtype),
                                 previous_after[:-1]))
    half = equilibrium + (previous_before - equilibrium) * torch.exp(log_a / 2)
    return half.to(power.dtype)


def vector_kerr_step(field, *, gamma_h):
    if field.ndim != 2 or field.shape[0] != 2 or not torch.is_complex(field):
        raise ValueError("vector field must have shape (2, samples)")
    root_two = math.sqrt(2)
    plus = (field[0] + 1j * field[1]) / root_two
    minus = (field[0] - 1j * field[1]) / root_two
    plus_power, minus_power = plus.abs().square(), minus.abs().square()
    plus = plus * torch.exp(1j * 2 * gamma_h / 3
                            * (plus_power + 2 * minus_power))
    minus = minus * torch.exp(1j * 2 * gamma_h / 3
                              * (minus_power + 2 * plus_power))
    return torch.stack(((plus + minus) / root_two,
                        (plus - minus) / (1j * root_two)))


def _center(field, time, omega, window):
    power = field.abs().square().sum(0)
    moment = (power * torch.exp(2j * math.pi * time / window)).sum()
    offset = torch.angle(moment) * window / (2 * math.pi)
    return torch.fft.ifft(torch.fft.fft(field, dim=1)
                          * torch.exp(1j * omega * offset), dim=1), offset


def _jones_devices(field, physics):
    dtype, device = field.real.dtype, field.device
    angle = physics.axis_rotation_rad
    rotation = torch.tensor([[math.cos(angle), -math.sin(angle)],
                             [math.sin(angle), math.cos(angle)]],
                            dtype=dtype, device=device)
    field = torch.complex(rotation, torch.zeros_like(rotation)) @ field
    phase = physics.pc_retardance_rad / 2
    field = field * torch.tensor([[complex(math.cos(phase), math.sin(phase))],
                                  [complex(math.cos(phase), -math.sin(phase))]],
                                 dtype=field.dtype, device=device)
    angle = physics.pdl_axis_rad
    rotation = torch.tensor([[math.cos(angle), math.sin(angle)],
                             [-math.sin(angle), math.cos(angle)]],
                            dtype=dtype, device=device)
    diagonal = torch.diag(torch.tensor([1., 10 ** (-physics.pdl_db / 20)],
                                       dtype=dtype, device=device))
    pdl = rotation.T @ diagonal @ rotation
    return torch.complex(pdl, torch.zeros_like(pdl)) @ field


def _fwhm(axis, curve):
    peak_index, half = int(curve.argmax()), curve.max() / 2
    left = torch.where(curve[:peak_index] < half)[0]
    right = torch.where(curve[peak_index + 1:] < half)[0]
    if not len(left) or not len(right):
        return None
    left_index, right_index = int(left[-1]), peak_index + 1 + int(right[0])
    left_x = axis[left_index] + ((half - curve[left_index])
        * (axis[left_index + 1] - axis[left_index])
        / (curve[left_index + 1] - curve[left_index]))
    right_x = axis[right_index - 1] + ((half - curve[right_index - 1])
        * (axis[right_index] - axis[right_index - 1])
        / (curve[right_index] - curve[right_index - 1]))
    return float(right_x - left_x)


def simulate_cnt_laser(parameters, *, output_fraction, config=CNTLaserConfig(),
                       physics=CNTLaserPhysics(), mode="adaptive", initial_field=None):
    if mode not in {"fixed", "adaptive"}:
        raise ValueError("mode must be fixed or adaptive")
    if (parameters.shape != (3,) or parameters.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(parameters).all())
            or not bool((parameters > 0).all()) or not 0 < output_fraction < 1):
        raise ValueError("expected EDF, SMF and pump plus an output fraction")
    if mode == "adaptive" and (torch.is_grad_enabled() or parameters.requires_grad):
        raise ValueError("adaptive mode requires torch.no_grad")
    edf, smf, pump = parameters
    device, dtype = parameters.device, parameters.dtype
    complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    samples, window = config.samples, config.time_window_ps
    dt = window / samples
    time = (torch.arange(samples, device=device, dtype=dtype) - samples / 2) * dt
    frequency = torch.fft.fftfreq(samples, d=dt, device=device, dtype=dtype)
    omega = 2 * math.pi * frequency
    nu0 = 299792.458 / physics.reference_wavelength_nm
    wavelength = 299792.458 / (nu0 - torch.fft.fftshift(frequency))
    if not bool((wavelength > 0).all()):
        raise ValueError("grid includes nonpositive optical frequencies")
    wavelength, wavelength_order = wavelength.sort()
    gain_f0 = -(299792.458 / physics.gain_center_nm - nu0)
    low = physics.gain_center_nm - physics.gain_bandwidth_nm / 2
    high = physics.gain_center_nm + physics.gain_bandwidth_nm / 2
    gain_band = 299792.458 * (1 / low - 1 / high)
    gain_filter = 1 - 2 * ((frequency - gain_f0) / gain_band).square()
    alpha = physics.attenuation_db_m * math.log(10) / 10
    lengths = (edf, smf)
    steps = tuple(max(1, math.ceil(float(value.detach()) / config.dz_m))
                  for value in lengths)
    rng = torch.Generator(device=device).manual_seed(config.seed)

    def noise():
        real = torch.randn((2, samples), generator=rng, device=device, dtype=dtype)
        imag = torch.randn((2, samples), generator=rng, device=device, dtype=dtype)
        return torch.complex(real, imag) / math.sqrt(2)

    if initial_field is None:
        field = noise()
        field = field * (physics.initial_energy_pJ
                         / (field.abs().square().sum() * dt)).sqrt()
    else:
        if (initial_field.shape != (2, samples) or initial_field.dtype != complex_dtype
                or initial_field.device != device or not bool(torch.isfinite(initial_field).all())):
            raise ValueError("initial field does not match the vector grid")
        field = initial_field
    b2, b3, gamma = physics.beta2_ps2_m, physics.beta3_ps3_m, physics.gamma_W_inv_m
    birefringence = 1j * math.pi / physics.beat_length_m + 1j * physics.dgd_ps_m * omega / 2

    def propagate(value, segment):
        length, count = lengths[segment], steps[segment]
        h = length / count
        base = 1j * b2[segment] * omega.square() / 2 - 1j * b3[segment] * omega**3 / 6 - alpha / 2
        dispersion = torch.stack((base + birefringence, base - birefringence))
        fixed_half = torch.exp(dispersion * h / 2) if segment == 1 else None
        for _ in range(count):
            if segment == 0:
                energy = value.abs().square().sum() * dt
                gain_db_m = (physics.gain_reference_db_m * physics.edf_reference_m
                             * (pump / physics.pump_reference_mW) / edf)
                gain = gain_db_m * math.log(10) / 10 * torch.exp(
                    -energy / physics.gain_saturation_energy_pJ)
                spectrum = torch.fft.fft(value, dim=1).abs().square().sum(0)
                effective = gain * (spectrum * gain_filter).sum() / spectrum.sum().clamp_min(
                    torch.finfo(dtype).tiny) - alpha
                gain = gain_db_m * math.log(10) / 10 * torch.exp(
                    -energy * torch.exp(effective * h / 2)
                    / physics.gain_saturation_energy_pJ)
                half = torch.exp((dispersion + gain * gain_filter / 2) * h / 2)
            else:
                half = fixed_half
                gain = None
            value = torch.fft.ifft(torch.fft.fft(value, dim=1) * half, dim=1)
            value = vector_kerr_step(value, gamma_h=gamma[segment] * h)
            value = torch.fft.ifft(torch.fft.fft(value, dim=1) * half, dim=1)
            if segment == 0 and config.ase_enabled:
                source = gain * gain_filter.clamp_min(0)
                net = gain * gain_filter - alpha
                nonzero = (net * h).abs() > 1e-8
                integral = torch.where(nonzero, torch.expm1(net * h)
                                       / torch.where(nonzero, net, torch.ones_like(net)),
                                       h.expand_as(net))
                photon_j = 6.62607015e-34 * (nu0 - frequency) * 1e12
                step_psd = physics.ase_nsp * photon_j * source * integral
                amplitude = (samples / (dt * 1e-12)
                             * step_psd.clamp_min(torch.finfo(dtype).tiny)).sqrt()
                value = value + torch.fft.ifft(noise() * amplitude, dim=1)
        return value

    rules = DiagnosticRules(check_every=config.check_every,
        min_round_trips=config.min_round_trips, max_round_trips=config.round_trips,
        stable_checks=config.stable_checks, average_round_trips=config.average_round_trips,
        shape_tolerance=config.shape_tolerance,
        energy_cv_tolerance=config.energy_cv_tolerance, pump_mW=float(pump.detach()))
    tracker = ConvergenceTracker(rules) if mode == "adaptive" else None
    powers, spectra, ac_powers = (deque(maxlen=config.average_round_trips)
                                  for _ in range(3))
    output_tail, gain_tail = (deque(maxlen=config.average_round_trips)
                              for _ in range(2))
    output_history, gain_history = [], []
    converged = False
    for trip in range(config.round_trips):
        before = field.abs().square().sum() * dt
        field = propagate(field, 0)
        gain_energy = field.abs().square().sum() * dt - before
        gain_tail.append(gain_energy)
        gain_history.append(gain_energy)
        output, field = math.sqrt(output_fraction) * field, math.sqrt(1 - output_fraction) * field
        field = propagate(field, 1)
        field = _jones_devices(field, physics)
        power = field.abs().square().sum(0)
        loss = dynamic_absorber_loss(power, depth=physics.sa_depth,
            saturation_power_W=physics.sa_saturation_power_W,
            recovery_ps=physics.sa_recovery_ps, dt_ps=dt)
        transmission = 1 - physics.sa_nonsaturable_loss - loss
        if not bool((transmission >= 0).all() & (transmission <= 1).all()):
            raise FloatingPointError("unphysical CNT transmission")
        field = field * transmission.sqrt() * 10 ** (-physics.extra_loss_db / 20)
        centered, _ = _center(output, time, omega, window)
        output_power = centered.abs().square().sum(0)
        output_spectrum = torch.fft.fft(output, dim=1).abs().square().sum(0)
        receiver = (math.cos(physics.ac_angle_rad) * centered[0]
                    + math.sin(physics.ac_angle_rad)
                    * complex(math.cos(-physics.ac_phase_rad),
                              math.sin(-physics.ac_phase_rad)) * centered[1])
        powers.append(output_power)
        spectra.append(output_spectrum)
        ac_powers.append(receiver.abs().square())
        output_energy = output_power.sum() * dt
        output_tail.append(output_energy)
        output_history.append(output_energy)
        if not bool(torch.isfinite(field).all()) or float(output_energy.detach()) >= 1e7:
            raise FloatingPointError("nonfinite or divergent CNT propagation")
        if tracker is not None:
            converged = tracker.update(output_power, output_spectrum,
                                       output_energy, trip + 1)["converged"]
            if converged:
                break
        if config.recenter:
            field, _ = _center(field, time, omega, window)
    time_power = torch.stack(tuple(powers)).mean(0)
    ac_power_stack = torch.stack(tuple(ac_powers))
    ac_power = ac_power_stack.mean(0)
    acf_average = torch.fft.fftshift(torch.fft.ifft(
        torch.fft.fft(ac_power_stack, dim=1).abs().square(), dim=1).real,
        dim=1).mean(0)
    spectrum_raw = torch.stack(tuple(spectra)).mean(0)
    sorted_spectrum = torch.fft.fftshift(spectrum_raw)[wavelength_order]
    repetition_hz = 299792458 / (physics.group_indices[0] * edf
                                  + physics.group_indices[1] * smf)
    pulse_energy_j = time_power.sum() * dt * 1e-12
    average_bin_w = sorted_spectrum * (dt * 1e-12) / samples * repetition_hz
    spectrum_per_hz = average_bin_w * window * 1e-12
    spectrum_per_nm = spectrum_per_hz * 299792458 * 1e9 / wavelength.square()
    mean_output_mW = torch.stack(tuple(output_tail)).mean() * repetition_hz * 1e-9
    mean_gain_mW = torch.stack(tuple(gain_tail)).mean() * repetition_hz * 1e-9
    peak = time_power.max()
    pulse_peaks = int(((time_power > time_power.roll(1))
                       & (time_power >= time_power.roll(-1))
                       & (time_power > .15 * peak)).sum())
    time_edge = time_power[time.abs() > .45 * window].sum() / time_power.sum()
    spectral_edge = spectrum_raw[frequency.abs() > .45 * samples / window].sum() / spectrum_raw.sum()
    net_beta2 = edf * b2[0] + smf * b2[1]
    diagnostics = classify_candidate({
        "pump_budget_ok": bool(max(float(mean_output_mW.detach()),
                                    float(mean_gain_mW.detach()))
                               <= float(pump.detach()) * physics.pump_nm
                               / physics.reference_wavelength_nm),
        "time_edge_fraction": float(time_edge.detach()),
        "spectral_edge_fraction": float(spectral_edge.detach()),
        "converged": converged if mode == "adaptive" else False,
        "pulse_peaks": pulse_peaks,
        "net_beta2_ps2": float(net_beta2.detach()), "preview": False,
    })
    return {
        "time_ps": time, "time_power_W": time_power,
        "ac_intensity_W": ac_power, "acf_average": acf_average,
        "wavelength_nm": wavelength,
        "spectrum_fft_raw": spectrum_raw, "spectrum_W_per_nm": spectrum_per_nm,
        "pulse_energy_J": pulse_energy_j, "repetition_Hz": repetition_hz,
        "mean_output_mW": mean_output_mW, "mean_gain_supply_mW": mean_gain_mW,
        "pulse_fwhm_ps": _fwhm(time, time_power), "pulse_peaks": pulse_peaks,
        "net_beta2_ps2": net_beta2, "time_edge_fraction": time_edge,
        "spectral_edge_fraction": spectral_edge, "round_trips": trip + 1,
        "converged": converged, "diagnostics": diagnostics,
        "output_energy_pJ": torch.stack(output_history),
        "gain_supplied_pJ": torch.stack(gain_history),
        "final_field": field,
    }
