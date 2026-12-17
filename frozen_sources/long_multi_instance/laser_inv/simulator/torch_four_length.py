"""Differentiable complex64 implementation of the four-segment SSFM."""

from dataclasses import dataclass

import torch

from .four_length import SimulatorConfig, _build_arrays


@dataclass(frozen=True)
class TorchRawObservation:
    time_axis_s: torch.Tensor
    wavelength_axis_m: torch.Tensor
    time_power_w: torch.Tensor
    spectrum_bin_power_w: torch.Tensor
    lengths_m: torch.Tensor


def _grid(length, density):
    points = max(2, round(density * float(length.detach())))
    return points, length / (2 * (points - 1))


def _propagate_edf(u, points, h, config, omega, dt, base_dispersion):
    for _ in range(points - 1):
        energy = u.abs().square().sum() * dt
        gain = config.small_signal_gain * torch.exp(-energy / config.gain_saturation_energy_j)
        filtering = -.5 * gain * (omega / config.gain_band_hz).square()
        exponent = (base_dispersion + filtering + (gain + config.alpha_ray) / 2) * h
        operator = torch.exp(exponent)
        u = torch.fft.ifft(torch.fft.fft(u) * operator)
        u = u * torch.exp(1j * u.abs().square() * config.gamma_w_m[0] * 2 * h)
        u = torch.fft.ifft(torch.fft.fft(u) * operator)
    return u


def _propagate_passive(u, points, h, gamma, operator):
    u = torch.fft.ifft(torch.fft.fft(u) * operator)
    for index in range(points - 1):
        u = u * torch.exp(1j * u.abs().square() * gamma * 2 * h)
        multiplier = operator.square() if index < points - 2 else operator
        u = torch.fft.ifft(torch.fft.fft(u) * multiplier)
    return u


class TorchCavity(torch.nn.Module):
    """Prepare immutable arrays once; forward propagation uses only tensors."""

    def __init__(self, config=SimulatorConfig()):
        super().__init__()
        self.config = config
        time, self.dt, omega, wavelength, field = _build_arrays(config)
        for name, value, dtype in (("time_axis", time, torch.float64),
                                    ("wavelength_axis", wavelength, torch.float64),
                                    ("omega", omega, torch.float32),
                                    ("initial_field", field, torch.complex64)):
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype))

    def forward(self, lengths_m, initial_field=None):
        return _simulate_prepared(lengths_m, self, initial_field)


def simulate_four_lengths_torch(lengths_m, config=SimulatorConfig(), initial_field=None):
    return TorchCavity(config).to(lengths_m.device)(lengths_m, initial_field)


def _simulate_prepared(lengths_m, cavity, initial_field=None):
    """Return a differentiable observation; grid counts are locally constant."""
    config = cavity.config
    if not isinstance(config, SimulatorConfig):
        raise TypeError("config must be SimulatorConfig")
    if not isinstance(lengths_m, torch.Tensor) or lengths_m.shape != (4,):
        raise ValueError("lengths_m must be a tensor with shape (4,)")
    if not lengths_m.is_floating_point() or not bool(torch.isfinite(lengths_m).all()) or not bool((lengths_m > 0).all()):
        raise ValueError("lengths_m must contain positive finite real values")
    lengths = lengths_m.to(dtype=torch.float32)
    device = lengths.device
    time_axis, wavelength_axis = cavity.time_axis, cavity.wavelength_axis
    dt, omega = cavity.dt, cavity.omega
    if initial_field is None:
        u = cavity.initial_field
    else:
        if not isinstance(initial_field, torch.Tensor) or initial_field.shape != (config.temporal_samples,):
            raise ValueError("initial_field must have shape (temporal_samples,)")
        u = initial_field.to(device=device, dtype=torch.complex64)

    grids = [_grid(length, density) for length, density in zip(lengths, config.steps_per_metre)]
    omega2 = omega.square()
    passive_operators = []
    for index in range(1, 4):
        imaginary = (config.beta2_s2_m[index] * omega2 / 2
                     - config.beta3_s3_m[index] * omega2 * omega / 6)
        linear = torch.complex(torch.full_like(omega, config.alpha_ray / 2), imaginary)
        passive_operators.append(torch.exp(linear * grids[index][1]))
    base_imaginary = (config.beta2_s2_m[0] * omega2 / 2
                      - config.beta3_s3_m[0] * omega2 * omega / 6)
    base_dispersion = torch.complex(torch.zeros_like(omega), base_imaginary)

    spectrum = time_power = None
    for trip in range(config.round_trips):
        u = _propagate_edf(u, *grids[0], config, omega, dt, base_dispersion)
        u = _propagate_passive(u, *grids[1], config.gamma_w_m[1], passive_operators[0])
        u = _propagate_passive(u, *grids[2], config.gamma_w_m[2], passive_operators[1])
        transmission = (1 - config.sa_unsaturable_loss
                        - config.sa_modulation_depth / (1 + u.abs().square() / config.sa_saturation_power_w))
        u = u * transmission.clamp_min(0).sqrt()
        u = _propagate_passive(u, *grids[3], config.gamma_w_m[3], passive_operators[2])
        if trip == config.round_trips - 1:
            spectrum = (torch.fft.fftshift(torch.fft.fft(u).abs().square())
                        * config.output_coupler_ratio / config.temporal_samples**2)
            time_power = u.abs().square() * config.output_coupler_ratio
        u = u * (1 - config.output_coupler_ratio)**.5
    if not bool(torch.isfinite(u).all()):
        raise FloatingPointError("cavity field must remain finite")
    return TorchRawObservation(
        time_axis, wavelength_axis, time_power, spectrum, lengths,  # type: ignore[arg-type]
    )
