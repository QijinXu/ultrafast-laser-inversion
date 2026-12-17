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


def posterior_supervision_terms(model, batch):
    """Return ordinary or complete-set compatible supervision terms."""
    if "compatible_parameters" not in batch:
        return model.training_loss(batch)
    parameters = batch["compatible_parameters"]
    classes = batch["compatible_oc_class"]
    weights = batch["compatible_weights"]
    if (parameters.ndim != 3 or len(parameters) != 1
            or classes.shape != parameters.shape[:2]
            or weights.shape != parameters.shape[:2]
            or not torch.isfinite(weights).all()
            or not torch.allclose(weights.sum(1), weights.new_ones(1))):
        raise ValueError("invalid compatible target set")
    combined = None
    clean = []
    for index in range(parameters.shape[1]):
        target_batch = dict(batch)
        target_batch["parameters"] = parameters[:, index]
        target_batch["oc_class"] = classes[:, index]
        terms, target_clean = model.training_loss(target_batch)
        weighted = {name: value * weights[0, index]
                    for name, value in terms.items()}
        combined = weighted if combined is None else {
            name: combined[name] + weighted[name] for name in combined}
        clean.append(target_clean)
    selected = int(batch["physics_target_index"][0])
    if selected < 0 or selected >= len(clean):
        raise ValueError("invalid compatible physics target index")
    return combined, clean[selected]


def joint_physics_terms(model, batch, config):
    """Join supervised posterior losses to one differentiable physical tail."""
    terms, clean = posterior_supervision_terms(model, batch)
    if len(clean) != 1:
        raise ValueError("long-cavity physical gate currently requires batch size one")
    oc_class = int(batch["oc_class"][0])
    warm_start = batch.get("warm_start", batch["physics"])
    physical, result = fixed_tail_physics_terms(
        clean[0], OUTPUT_FRACTIONS[oc_class], batch, 0, config,
        initial_field=warm_start["final_field"][0],
        initial_rng_state=warm_start["final_rng_state"][0])
    return {**terms, **physical}, result
