"""Differentiable long-cavity losses for the frozen dispersion dataset."""

import torch

from laser_inv.data.dispersion_design import OUTPUT_FRACTIONS
from laser_inv.physics.measurement_operators import (
    gaussian_intensity_autocorrelation,
    osa_observation,
)
from laser_inv.physics.observables import laser_observable_losses
from laser_inv.simulator.dispersion_laser import differentiable_dispersion_physics
from laser_inv.simulator.laser_s_torch import simulate_laser_s


def _row(domain, index):
    return tuple(value[index] for value in domain)


def _same_axis(observed, predicted):
    return observed.shape == predicted.shape and torch.allclose(
        observed.to(predicted), predicted, rtol=1e-5, atol=1e-12)


def fixed_tail_physics_terms(parameters, output_fraction, batch, index, config, *,
                             initial_field, initial_rng_state):
    """Measure one differentiable tail in both instrument and absolute domains."""
    physics = differentiable_dispersion_physics(
        parameters, output_fraction=output_fraction)
    result = simulate_laser_s(
        parameters[:2], config, physics, initial_field=initial_field.detach(),
        initial_rng_state=initial_rng_state.detach().cpu())
    ac_x, ac_y = gaussian_intensity_autocorrelation(
        result["time_ps"], result["time_power_W"])
    osa_x, osa_y, _ = osa_observation(
        result["wavelength_nm"], result["spectrum_W_per_nm"])
    time_x, time_y, time_mask = _row(batch["time"], index)
    spectrum_x, spectrum_y, spectrum_mask = _row(batch["spectrum"], index)
    if not (_same_axis(time_x, ac_x * 1e-12)
            and _same_axis(spectrum_x, osa_x * 1e-9)):
        raise ValueError("measurement axes differ from the frozen operators")
    measurement = laser_observable_losses(
        time_x, ac_y, time_y, spectrum_x, osa_y, spectrum_y,
        time_mask=time_mask, spectrum_mask=spectrum_mask,
        spectrum_center=physics.reference_wavelength_nm * 1e-9)
    target = batch["physics"]
    absolute = laser_observable_losses(
        target["time_ps"][index] * 1e-12, result["time_power_W"],
        target["time_power_W"][index],
        target["wavelength_nm"][index] * 1e-9, result["spectrum_W_per_nm"],
        target["spectrum_W_per_nm"][index],
        spectrum_center=physics.reference_wavelength_nm * 1e-9)
    terms = {
        "curve": measurement["time_curve"] + measurement["spectrum_curve"],
        "i0": absolute["i0_time"] + absolute["i0_spectrum"],
        "width": measurement["width"],
    }
    return terms, result


def joint_physics_terms(model, batch, config):
    """Join supervised posterior losses to one differentiable physical tail."""
    terms, clean = model.training_loss(batch)
    if len(clean) != 1:
        raise ValueError("long-cavity physical gate currently requires batch size one")
    oc_class = int(batch["oc_class"][0])
    physical, result = fixed_tail_physics_terms(
        clean[0], OUTPUT_FRACTIONS[oc_class], batch, 0, config,
        initial_field=batch["physics"]["final_field"][0],
        initial_rng_state=batch["physics"]["final_rng_state"][0])
    return {**terms, **physical}, result
