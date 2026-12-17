"""Differentiable I0, soft width, curve, and sech-squared losses."""

import math

import torch
from torch.nn import functional as F


SECH_FWHM_ARGUMENT = 1.7627
SECH_FWHM_FROM_STD = SECH_FWHM_ARGUMENT * math.sqrt(12) / math.pi


def _weights(axis, mask):
    if axis.ndim != 1 or mask.shape != axis.shape or axis.numel() < 2:
        raise ValueError("axis and mask must be equal one-dimensional vectors")
    spacing = torch.diff(axis).abs()
    weights = torch.cat((spacing[:1] / 2, (spacing[:-1] + spacing[1:]) / 2, spacing[-1:] / 2))
    return weights * mask.to(weights.dtype)


def sech_observables(axis, curve, mask, *, center=None, power_floor=1e-12):
    """Fit differentiable sech-squared amplitude and moment-based FWHM."""
    if curve.shape != axis.shape or not curve.is_floating_point():
        raise ValueError("curve must be a floating vector matching axis")
    axis, curve = axis.double(), curve.double()
    weights = _weights(axis, mask)
    mass = (weights * curve).sum()
    mass_floor = weights.sum() * power_floor
    if center is None:
        origin = axis.mean()
        center = origin + (weights * curve * (axis-origin)).sum() / (mass + mass_floor)
    else:
        center = torch.as_tensor(center, dtype=axis.dtype, device=axis.device)
    variance_numerator = (weights * curve * (axis - center).square()).sum()
    variance = variance_numerator / (mass + mass_floor)
    width_floor = torch.diff(axis).abs().min() * 1e-3
    fwhm = (SECH_FWHM_FROM_STD**2 * variance.clamp_min(0) + width_floor.square()).sqrt()
    exponent = torch.exp(-2 * (SECH_FWHM_ARGUMENT * (axis-center) / fwhm).abs())
    q = 4 * exponent / (1+exponent).square()
    denominator = (weights * q.square()).sum()
    i0 = (weights * curve * q).sum() / denominator.clamp_min(weights.sum() * 1e-15)
    return {"center": center, "fwhm": fwhm, "i0": i0, "q": q, "weights": weights,
            "width_floor": width_floor}


def _relative_curve_loss(predicted, target, weights, *, denominator_curve=None, power_floor=1e-12):
    denominator_curve = target if denominator_curve is None else denominator_curve
    denominator = (weights * denominator_curve.square()).sum()
    return (weights * (predicted - target).square()).sum() / (
        denominator.clamp_min(weights.sum() * power_floor**2)
    )


def _log_huber(predicted, observed, floor=1e-12):
    ratio = torch.log((predicted + floor) / (observed + floor))
    return F.smooth_l1_loss(ratio, torch.zeros_like(ratio))


def laser_observable_losses(time_axis, predicted_time, observed_time,
                            wavelength_axis, predicted_spectrum, observed_spectrum,
                            *, time_mask=None, spectrum_mask=None, power_floors=(1e-12, 1e-12),
                            spectrum_center=1550e-9):
    """Return the seven dimensionless physical supervision components."""
    time_mask = torch.ones_like(time_axis, dtype=torch.bool) if time_mask is None else time_mask
    spectrum_mask = torch.ones_like(wavelength_axis, dtype=torch.bool) if spectrum_mask is None else spectrum_mask
    predicted_time, observed_time = predicted_time.double(), observed_time.double()
    predicted_spectrum, observed_spectrum = predicted_spectrum.double(), observed_spectrum.double()
    predicted_time_fit = sech_observables(time_axis, predicted_time, time_mask, power_floor=power_floors[0])
    observed_time_fit = sech_observables(time_axis, observed_time, time_mask, power_floor=power_floors[0])
    predicted_spectrum_fit = sech_observables(
        wavelength_axis, predicted_spectrum, spectrum_mask, center=spectrum_center, power_floor=power_floors[1],
    )
    observed_spectrum_fit = sech_observables(
        wavelength_axis, observed_spectrum, spectrum_mask, center=spectrum_center, power_floor=power_floors[1],
    )
    time_weights = predicted_time_fit["weights"]
    spectrum_weights = predicted_spectrum_fit["weights"]
    return {
        "time_curve": _relative_curve_loss(predicted_time, observed_time, time_weights, power_floor=power_floors[0]),
        "spectrum_curve": _relative_curve_loss(predicted_spectrum, observed_spectrum, spectrum_weights, power_floor=power_floors[1]),
        "i0_time": _log_huber(predicted_time_fit["i0"], observed_time_fit["i0"], power_floors[0]),
        "i0_spectrum": _log_huber(predicted_spectrum_fit["i0"], observed_spectrum_fit["i0"], power_floors[1]),
        "width": (_log_huber(predicted_time_fit["fwhm"], observed_time_fit["fwhm"], predicted_time_fit["width_floor"])
                  + _log_huber(predicted_spectrum_fit["fwhm"], observed_spectrum_fit["fwhm"], predicted_spectrum_fit["width_floor"])),
        "sech_time": _relative_curve_loss(
            predicted_time, predicted_time_fit["i0"] * predicted_time_fit["q"], time_weights,
            denominator_curve=observed_time, power_floor=power_floors[0],
        ),
        "sech_spectrum": _relative_curve_loss(
            predicted_spectrum, predicted_spectrum_fit["i0"] * predicted_spectrum_fit["q"], spectrum_weights,
            denominator_curve=observed_spectrum, power_floor=power_floors[1],
        ),
    }
