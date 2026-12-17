"""Differentiable measurement operators for synthetic laser observations."""

import math

import torch


def _uniform_step(coordinate):
    if coordinate.ndim != 1 or coordinate.numel() < 2 or not torch.isfinite(coordinate).all():
        raise ValueError("coordinate must be one-dimensional and finite")
    steps = coordinate[1:] - coordinate[:-1]
    if not torch.allclose(steps, steps[0].expand_as(steps), rtol=1e-6, atol=1e-12):
        raise ValueError("coordinate must be uniformly sampled")
    return steps[0]


def gaussian_intensity_autocorrelation(time_ps, power_W):
    """Return the normalized intensity autocorrelation on a centred delay grid."""
    dt = _uniform_step(time_ps)
    if power_W.shape != time_ps.shape or not torch.isfinite(power_W).all() or (power_W < 0).any():
        raise ValueError("power must be finite, nonnegative and match time")
    correlation = torch.fft.fftshift(
        torch.fft.ifft(torch.fft.fft(power_W).abs().square()).real)
    peak = correlation.max()
    if peak <= 0:
        raise ValueError("autocorrelation requires positive power")
    delay = (torch.arange(time_ps.numel(), device=time_ps.device, dtype=time_ps.dtype)
             - time_ps.numel() // 2) * dt
    return delay, correlation / peak


def osa_observation(wavelength_nm, spectrum_W_per_nm, *, resolution_nm=0.2,
                    start_nm=1550.0, stop_nm=1580.0, spacing_nm=0.04):
    """Apply a Gaussian OSA line-spread function and return its fixed grid."""
    if (wavelength_nm.ndim != 1 or spectrum_W_per_nm.shape != wavelength_nm.shape
            or wavelength_nm.numel() < 2 or not torch.isfinite(wavelength_nm).all()
            or not torch.isfinite(spectrum_W_per_nm).all()
            or (wavelength_nm[1:] <= wavelength_nm[:-1]).any()
            or (spectrum_W_per_nm < 0).any() or resolution_nm <= 0 or spacing_nm <= 0):
        raise ValueError("invalid wavelength spectrum or OSA settings")
    count = round((stop_nm - start_nm) / spacing_nm) + 1
    target = torch.linspace(start_nm, stop_nm, count, device=wavelength_nm.device,
                            dtype=wavelength_nm.dtype)
    spacing = wavelength_nm[1:] - wavelength_nm[:-1]
    weights = torch.empty_like(wavelength_nm)
    weights[0], weights[-1] = spacing[0] / 2, spacing[-1] / 2
    weights[1:-1] = (spacing[:-1] + spacing[1:]) / 2
    kernel = torch.exp(-4 * math.log(2) * (
        (target[:, None] - wavelength_nm[None, :]) / resolution_nm).square())
    kernel = kernel * weights
    convolved = kernel @ spectrum_W_per_nm / kernel.sum(1).clamp_min(
        torch.finfo(wavelength_nm.dtype).tiny)
    linear = convolved / convolved.max().clamp_min(torch.finfo(convolved.dtype).tiny)
    relative_db = 10 * torch.log10(linear.clamp_min(1e-12))
    return target, linear, relative_db
