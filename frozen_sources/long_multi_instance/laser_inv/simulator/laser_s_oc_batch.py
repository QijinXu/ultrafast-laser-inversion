"""Output-coupling batched adaptive Laser_S propagation."""

from collections import deque
from dataclasses import asdict
import math

import torch

from laser_inv.simulator.laser_s_torch import (
    LaserSConfig,
    LaserSPhysics,
    _physics,
    _propagate_constant_segment,
)
from laser_inv.simulator.single_pulse import (
    ConvergenceTracker,
    DIAGNOSTIC_VERSION,
    DiagnosticRules,
    diagnose_pulse,
    formal_rules_eligible,
)


def simulate_laser_s_oc_batch(lengths_m, config: LaserSConfig, physics,
                              output_fractions, *, diagnostic_rules=None):
    """Run paired OC classes with one shared cold-start and ASE stream."""
    physics = _physics(physics)
    rules = diagnostic_rules or DiagnosticRules()
    fractions = torch.as_tensor(
        output_fractions, dtype=lengths_m.dtype, device=lengths_m.device)
    if (lengths_m.shape != (2,) or lengths_m.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(lengths_m).all()) or not bool((lengths_m > 0).all())):
        raise ValueError("Expected two finite positive floating-point lengths")
    if (fractions.ndim != 1 or fractions.numel() < 1
            or not bool(torch.isfinite(fractions).all())
            or not bool(((fractions > 0) & (fractions < 1)).all())):
        raise ValueError("output_fractions must be a nonempty vector in (0, 1)")
    if torch.is_grad_enabled() or lengths_m.requires_grad:
        raise ValueError("adaptive OC batching requires no grad")
    if (config.round_trips < rules.min_round_trips
            or config.round_trips > rules.max_round_trips
            or config.average_round_trips != rules.average_round_trips):
        raise ValueError("adaptive horizon must respect diagnostic rules")

    device, dtype = lengths_m.device, lengths_m.dtype
    batch, n, window = fractions.numel(), config.samples, config.time_window_ps
    dt = window / n
    t = (torch.arange(n, device=device, dtype=dtype) - n / 2) * dt
    f = torch.fft.fftfreq(n, d=dt, device=device, dtype=dtype)
    w = 2 * math.pi * f
    nu0 = 299792.458 / physics.reference_wavelength_nm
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
    steps = [max(1, math.ceil(float(value.detach()) / config.dz_m)) for value in lengths_m]
    rng = torch.Generator(device=device).manual_seed(config.seed)
    noise_draws = 0

    def noise(kind):
        nonlocal noise_draws
        real = torch.randn(n, generator=rng, device=device, dtype=dtype)
        imag = torch.randn(n, generator=rng, device=device, dtype=dtype)
        if kind == "ase":
            noise_draws += 1
        return torch.complex(real, imag) / math.sqrt(2)

    def gain(energy_pj):
        return (physics.gain_db_m * math.log(10) / 10
                * torch.exp(-energy_pj / physics.gain_saturation_energy_pJ))

    phase = torch.exp(2j * math.pi * t / window)

    def center(field):
        moment = (field.abs().square() * phase).sum(dim=-1)
        offset = torch.angle(moment) * window / (2 * math.pi)
        return torch.fft.ifft(
            torch.fft.fft(field) * torch.exp(1j * offset[:, None] * w), dim=-1)

    dispersion = tuple(1j * b2[index] * w.square() / 2
                       - 1j * b3[index] * w**3 / 6 - alpha[index] / 2
                       for index in range(2))
    smf_h = lengths_m[1] / steps[1]
    smf_half = torch.exp(dispersion[1] * smf_h / 2)

    def propagate(field, segment):
        h = lengths_m[segment] / steps[segment]
        if segment == 1:
            return _propagate_constant_segment(
                field, smf_half, smf_half.square(), gamma[segment] * h, steps[segment])
        for _ in range(steps[segment]):
            energy = field.abs().square().sum(dim=-1) * dt
            ga = gain(energy)
            power = torch.fft.fft(field, dim=-1).abs().square()
            effective = (ga * (power * gain_filter).sum(dim=-1)
                         / power.sum(dim=-1).clamp_min(torch.finfo(dtype).tiny)
                         - alpha[segment])
            ga = gain(energy * torch.exp(effective * h / 2))
            half = torch.exp((dispersion[segment][None, :]
                              + ga[:, None] * gain_filter / 2) * h / 2)
            field = torch.fft.ifft(torch.fft.fft(field, dim=-1) * half, dim=-1)
            field = field * torch.exp(1j * gamma[segment] * h * field.abs().square())
            field = torch.fft.ifft(torch.fft.fft(field, dim=-1) * half, dim=-1)
            if config.ase_enabled:
                q = ga[:, None] * gain_filter.clamp_min(0)
                net = ga[:, None] * gain_filter - alpha[segment]
                nz = (net * h).abs() > 1e-8
                safe_net = torch.where(nz, net, torch.ones_like(net))
                integral = torch.where(nz, torch.expm1(net * h) / safe_net,
                                       h.expand_as(net))
                photon_j = 6.62607015e-34 * (nu0 - f) * 1e12
                step_psd = physics.ase_nsp * photon_j * q * integral
                positive = step_psd > 0
                amplitude = torch.where(
                    positive,
                    (n / (dt * 1e-12)
                     * torch.where(positive, step_psd, torch.ones_like(step_psd))).sqrt(),
                    torch.zeros_like(step_psd))
                field = field + torch.fft.ifft(noise("ase")[None, :] * amplitude, dim=-1)
        return field

    initial = noise("initial")
    initial = initial * (physics.initial_energy_pJ
                         / (initial.abs().square().sum() * dt)).sqrt()
    field = initial.expand(batch, -1).clone()
    active = torch.ones(batch, dtype=torch.bool, device=device)
    trackers = [ConvergenceTracker(rules) for _ in range(batch)]
    powers = [deque(maxlen=config.average_round_trips) for _ in range(batch)]
    spectra = [deque(maxlen=config.average_round_trips) for _ in range(batch)]
    gain_tails = [deque(maxlen=config.average_round_trips) for _ in range(batch)]
    finish_trip = [None] * batch
    finish_field = [None] * batch
    finish_rng = [None] * batch
    finish_draws = [None] * batch
    failed = [None] * batch
    coupler_transmission = 10 ** (-physics.coupler_excess_loss_db / 10)

    for trip in range(config.round_trips):
        previous = field
        before_edf = field.abs().square().sum(dim=-1) * dt
        propagated = propagate(field, 0)
        gain_increment = (propagated.abs().square().sum(dim=-1) * dt - before_edf).detach()
        output = torch.sqrt(fractions[:, None] * coupler_transmission) * propagated
        feedback = torch.sqrt((1 - fractions[:, None]) * coupler_transmission) * propagated
        propagated = propagate(feedback, 1)
        transmission = (1 - physics.sa_nonsaturable_loss
                        - physics.sa_depth / (1 + propagated.abs().square()
                                              / physics.sa_saturation_power_W))
        propagated = propagated * transmission.sqrt() * 10**(-physics.lumped_loss_db / 20)
        output_power = center(output).abs().square()
        output_spectrum = torch.fft.fft(output, dim=-1).abs().square()
        if config.recenter:
            propagated = center(propagated)
        field = torch.where(active[:, None], propagated, previous)

        just_finished = []
        for index in torch.nonzero(active, as_tuple=False).flatten().tolist():
            powers[index].append(output_power[index])
            spectra[index].append(output_spectrum[index])
            gain_tails[index].append(gain_increment[index])
            status = trackers[index].update(
                output_power[index], output_spectrum[index],
                output_power[index].sum() * dt, trip + 1)
            finite = bool(torch.isfinite(field[index]).all()
                          & torch.isfinite(output[index]).all())
            bounded = bool((output[index].abs().square().sum() * dt) < 1e7)
            if not finite or not bounded:
                failed[index] = "nonfinite" if not finite else "energy_divergence"
                just_finished.append(index)
            elif status["converged"]:
                just_finished.append(index)
        if just_finished:
            state = rng.get_state().clone()
            for index in just_finished:
                active[index] = False
                finish_trip[index] = trip + 1
                finish_field[index] = field[index].clone()
                finish_rng[index] = state
                finish_draws[index] = noise_draws
        if not bool(active.any()):
            break

    final_state = rng.get_state().clone()
    for index in torch.nonzero(active, as_tuple=False).flatten().tolist():
        finish_trip[index] = config.round_trips
        finish_field[index] = field[index].clone()
        finish_rng[index] = final_state
        finish_draws[index] = noise_draws

    formal_horizon = (formal_rules_eligible(rules)
                      and config.round_trips == rules.max_round_trips
                      and config.average_round_trips == rules.average_round_trips)
    results = []
    for index in range(batch):
        tracker = trackers[index]
        if failed[index]:
            results.append({
                "round_trips": finish_trip[index], "steady_state_verified": False,
                "statistical_steady_state_verified": False,
                "convergence_round_trip": None,
                "averaging_window": config.average_round_trips,
                "stable_single_pulse": 0, "diagnostic_horizon_valid": formal_horizon,
                "diagnostic_version": DIAGNOSTIC_VERSION,
                "diagnostic_rules": asdict(rules), "curves_available": False,
                "noise_draws_consumed": finish_draws[index],
                "diagnostics": {"label": 0, "failure_reasons": [failed[index]]},
                "convergence": tracker.status(),
                "convergence_checks": tracker.check_history,
            })
            continue
        power = torch.stack(tuple(powers[index])).mean(0)
        raw_fft = torch.stack(tuple(spectra[index])).mean(0)
        sorted_fft = torch.fft.fftshift(raw_fft)[order]
        energy_j = power.sum() * dt * 1e-12
        repetition_hz = 299792458 / (
            physics.group_indices[0] * lengths_m[0]
            + physics.group_indices[1] * lengths_m[1]
            + 299792458 * physics.fixed_delay_s)
        pulse_energy_bin_j = sorted_fft * (dt * 1e-12) / n
        average_bin_w = pulse_energy_bin_j * repetition_hz
        spectrum_psd_hz = average_bin_w * window * 1e-12
        gain_energy_j = torch.stack(tuple(gain_tails[index])).mean() * 1e-12
        hard = diagnose_pulse(
            time_ps=t, time_power_W=power, frequency_per_ps=f,
            spectrum_fft_raw=raw_fft, converged=tracker.converged,
            pulse_energy_J=energy_j, repetition_Hz=repetition_hz,
            gain_supplied_energy_J=gain_energy_j,
            reference_wavelength_nm=physics.reference_wavelength_nm, rules=rules)
        if not tracker.all_finite:
            hard["label"] = 0
            hard["failure_reasons"].append("nonfinite_history")
        statistical = bool(tracker.converged and tracker.all_finite)
        results.append({
            "time_ps": t, "time_power_W": power, "wavelength_nm": wavelength,
            "spectrum_fft_raw": raw_fft, "window_bin_power_W": sorted_fft / n**2,
            "average_bin_power_W": average_bin_w,
            "spectrum_W_per_Hz": spectrum_psd_hz,
            "spectrum_W_per_nm": spectrum_psd_hz * 299792458 * 1e9 / wavelength.square(),
            "pulse_energy_J": energy_j, "repetition_Hz": repetition_hz,
            "round_trips": finish_trip[index], "steady_state_verified": statistical,
            "statistical_steady_state_verified": statistical,
            "convergence_round_trip": finish_trip[index] if statistical else None,
            "averaging_window": config.average_round_trips,
            "noise_draws_consumed": finish_draws[index],
            "final_field": finish_field[index], "final_rng_state": finish_rng[index],
            "diagnostic_horizon_valid": formal_horizon,
            "diagnostic_version": DIAGNOSTIC_VERSION,
            "diagnostic_rules": asdict(rules), "curves_available": True,
            "diagnostics": hard, "convergence": tracker.status(),
            "convergence_checks": tracker.check_history,
            "stable_single_pulse": int(formal_horizon and hard["label"]),
        })
    return results
