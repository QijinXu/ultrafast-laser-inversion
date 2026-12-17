"""Physical contract for the long dispersion-calibrated Laser_S cavity."""

from dataclasses import dataclass
import math


EDF_RANGE_M = (14.0, 16.0)
SMF_RANGE_M = (10.5, 12.5)
PUMP_RANGE_MW = (25.0, 95.0)
OUTPUT_FRACTIONS = tuple(index / 100 for index in range(5, 41, 5))


@dataclass(frozen=True)
class DispersionLaserConfig:
    samples: int = 4096
    time_window_ps: float = 256.0
    dz_m: float = 0.25
    max_round_trips: int = 4000
    min_round_trips: int = 1200
    check_every: int = 50
    stable_checks: int = 5
    shape_tolerance: float = 0.025
    energy_cv_tolerance: float = 0.003
    average_round_trips: int = 400

    def __post_init__(self):
        if (self.samples < 2 or self.samples % 2 or self.time_window_ps <= 0
                or self.dz_m <= 0 or self.max_round_trips < 1
                or self.min_round_trips < 1 or self.min_round_trips > self.max_round_trips
                or self.check_every < 1 or self.stable_checks < 1
                or self.shape_tolerance <= 0 or self.energy_cv_tolerance <= 0
                or self.average_round_trips < 1
                or self.average_round_trips > self.max_round_trips):
            raise ValueError("invalid dispersion Laser_S configuration")


@dataclass(frozen=True)
class DispersionLaserPhysics:
    edf_length_m: float
    smf_length_m: float
    pump_mW: float
    output_fraction: float
    total_small_signal_gain_db: float
    gain_db_m: float
    reference_wavelength_nm: float
    gain_center_nm: float
    gain_wavelength_bounds_nm: tuple[float, float]
    beta2_ps2_m: tuple[float, float]
    beta3_ps3_m: tuple[float, float]
    gamma_W_inv_m_inv: tuple[float, float]
    attenuation_db_m: tuple[float, float]
    group_indices: tuple[float, float]
    pump_nm: float = 980.0
    gain_threshold_mW: float = 8.0
    gain_slope_db_mW: float = 0.9333137332
    gain_saturation_energy_pJ: float = 90.0
    output_coupler_excess_loss_db: float = 0.0
    lumped_loss_db: float = 1.206870153
    sa_depth: float = 0.049
    sa_nonsaturable_loss: float = 0.20
    sa_saturation_power_W: float = 14.49974043
    ase_nsp: float = 1.5
    initial_energy_pJ: float = 0.0001


def _inside(name, value, bounds):
    value = float(value)
    if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{name} outside frozen design")
    return value


def reference_dispersion_physics(*, pump_mW, output_fraction,
                                 edf_length_m=15.0, smf_length_m=11.5):
    """Return source-linked constants for one point in the frozen design."""
    edf_length_m = _inside("edf_length_m", edf_length_m, EDF_RANGE_M)
    smf_length_m = _inside("smf_length_m", smf_length_m, SMF_RANGE_M)
    pump_mW = _inside("pump_mW", pump_mW, PUMP_RANGE_MW)
    output_fraction = float(output_fraction)
    if output_fraction not in OUTPUT_FRACTIONS:
        raise ValueError("output_fraction outside frozen classes")

    reference_wavelength_nm = 1565.4
    dispersion_factor = reference_wavelength_nm**2 / (2 * math.pi * 299792.458)
    smf_lambda0_nm = 1314.0995565
    smf_slope0 = 0.0864695662
    smf_d = smf_slope0 / 4 * (
        reference_wavelength_nm - smf_lambda0_nm**4 / reference_wavelength_nm**3)
    smf_slope = smf_slope0 / 4 * (
        1 + 3 * (smf_lambda0_nm / reference_wavelength_nm)**4)
    beta2_smf = -dispersion_factor * smf_d / 1000
    beta3_smf = dispersion_factor**2 * (
        smf_slope + 2 * smf_d / reference_wavelength_nm) / 1000
    beta2_edf = -dispersion_factor * -15.5373431 / 1000
    gamma_smf = 2 * math.pi * 2.6e-20 / (
        reference_wavelength_nm * 1e-9 * 81.1183276e-12)
    gamma_edf = 2 * math.pi * 2.6e-20 / (
        reference_wavelength_nm * 1e-9 * 28.5692907e-12)
    total_gain_db = 0.9333137332 * max(pump_mW - 8.0, 0.0)

    return DispersionLaserPhysics(
        edf_length_m=edf_length_m,
        smf_length_m=smf_length_m,
        pump_mW=pump_mW,
        output_fraction=output_fraction,
        total_small_signal_gain_db=total_gain_db,
        gain_db_m=total_gain_db / edf_length_m,
        reference_wavelength_nm=reference_wavelength_nm,
        gain_center_nm=1565.370515,
        gain_wavelength_bounds_nm=(1546.370515, 1584.370515),
        beta2_ps2_m=(beta2_edf, beta2_smf),
        beta3_ps3_m=(1.5e-4, beta3_smf),
        gamma_W_inv_m_inv=(gamma_edf, gamma_smf),
        attenuation_db_m=(0.0002, 0.0002),
        group_indices=(1.4682, 1.4682),
    )


def differentiable_dispersion_physics(parameters, *, output_fraction):
    """Build long-cavity physics while retaining the EDF/pump gain graph."""
    import torch
    from laser_inv.simulator.laser_s_torch import LaserSPhysics

    if (not isinstance(parameters, torch.Tensor) or parameters.shape != (3,)
            or parameters.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(parameters).all())):
        raise ValueError("parameters must be finite EDF, SMF and pump values")
    edf, smf, pump = (float(value.detach()) for value in parameters)
    contract = reference_dispersion_physics(
        pump_mW=pump, output_fraction=output_fraction,
        edf_length_m=edf, smf_length_m=smf)
    gain_db_m = (contract.gain_slope_db_mW
                 * torch.clamp(parameters[2] - contract.gain_threshold_mW, min=0)
                 / parameters[0])
    return LaserSPhysics(
        reference_wavelength_nm=contract.reference_wavelength_nm,
        gain_center_nm=contract.gain_center_nm,
        gain_wavelength_bounds_nm=contract.gain_wavelength_bounds_nm,
        beta2_ps2_m=contract.beta2_ps2_m,
        beta3_ps3_m=contract.beta3_ps3_m,
        gamma_W_inv_m_inv=contract.gamma_W_inv_m_inv,
        attenuation_db_m=contract.attenuation_db_m,
        group_indices=contract.group_indices,
        output_fraction=contract.output_fraction,
        coupler_excess_loss_db=contract.output_coupler_excess_loss_db,
        sa_depth=contract.sa_depth,
        sa_nonsaturable_loss=contract.sa_nonsaturable_loss,
        sa_saturation_power_W=contract.sa_saturation_power_W,
        gain_db_m=gain_db_m,
        gain_saturation_energy_pJ=contract.gain_saturation_energy_pJ,
        lumped_loss_db=contract.lumped_loss_db,
        ase_nsp=contract.ase_nsp,
        initial_energy_pJ=contract.initial_energy_pJ)


def simulate_dispersion_laser(parameters, *, output_fraction, config=None, seed=7,
                              device="cpu"):
    """Run one cold-start long-cavity configuration with the shared Torch SSFM."""
    import torch
    from laser_inv.simulator.laser_s_torch import (
        LaserSConfig,
        LaserSPhysics,
        simulate_laser_s,
    )
    from laser_inv.simulator.single_pulse import DiagnosticRules

    config = config or DispersionLaserConfig()
    if (not isinstance(parameters, torch.Tensor) or parameters.shape != (3,)
            or parameters.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(parameters).all())):
        raise ValueError("parameters must be finite EDF, SMF and pump values")
    edf, smf, pump = (float(value.detach()) for value in parameters)
    contract = reference_dispersion_physics(
        pump_mW=pump,
        output_fraction=output_fraction,
        edf_length_m=edf,
        smf_length_m=smf,
    )
    run_config = LaserSConfig(
        samples=config.samples,
        time_window_ps=config.time_window_ps,
        dz_m=config.dz_m,
        round_trips=config.max_round_trips,
        average_round_trips=config.average_round_trips,
        seed=seed,
        ase_enabled=True,
        recenter=True,
    )
    rules = DiagnosticRules(
        check_every=config.check_every,
        min_round_trips=config.min_round_trips,
        max_round_trips=config.max_round_trips,
        stable_checks=config.stable_checks,
        average_round_trips=config.average_round_trips,
        shape_tolerance=config.shape_tolerance,
        energy_cv_tolerance=config.energy_cv_tolerance,
        pump_mW=pump,
        pump_nm=contract.pump_nm,
    )
    physics = LaserSPhysics(
        reference_wavelength_nm=contract.reference_wavelength_nm,
        gain_center_nm=contract.gain_center_nm,
        gain_wavelength_bounds_nm=contract.gain_wavelength_bounds_nm,
        beta2_ps2_m=contract.beta2_ps2_m,
        beta3_ps3_m=contract.beta3_ps3_m,
        gamma_W_inv_m_inv=contract.gamma_W_inv_m_inv,
        attenuation_db_m=contract.attenuation_db_m,
        group_indices=contract.group_indices,
        output_fraction=contract.output_fraction,
        coupler_excess_loss_db=contract.output_coupler_excess_loss_db,
        sa_depth=contract.sa_depth,
        sa_nonsaturable_loss=contract.sa_nonsaturable_loss,
        sa_saturation_power_W=contract.sa_saturation_power_W,
        gain_db_m=contract.gain_db_m,
        gain_saturation_energy_pJ=contract.gain_saturation_energy_pJ,
        lumped_loss_db=contract.lumped_loss_db,
        ase_nsp=contract.ase_nsp,
        initial_energy_pJ=contract.initial_energy_pJ,
    )
    lengths = parameters[:2].to(device=device)
    with torch.no_grad():
        result = simulate_laser_s(
            lengths, run_config, physics, mode="adaptive", diagnostics=True,
            diagnostic_rules=rules)
    result["repetition_MHz"] = (
        float(result["repetition_Hz"]) / 1e6
        if "repetition_Hz" in result else None)
    result["stable_single_pulse"] = int(
        result.get("statistical_steady_state_verified", False)
        and result.get("diagnostics", {}).get("label", 0))
    return result


def simulate_dispersion_laser_oc_batch(parameters, *, output_fractions, config=None,
                                       seed=7, device="cpu"):
    """Run paired output-coupling classes with one common ASE path."""
    import torch
    from laser_inv.simulator.laser_s_oc_batch import simulate_laser_s_oc_batch
    from laser_inv.simulator.laser_s_torch import LaserSConfig, LaserSPhysics
    from laser_inv.simulator.single_pulse import DiagnosticRules

    config = config or DispersionLaserConfig()
    if (not isinstance(parameters, torch.Tensor) or parameters.shape != (3,)
            or parameters.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(parameters).all())):
        raise ValueError("parameters must be finite EDF, SMF and pump values")
    fractions = tuple(float(value) for value in output_fractions)
    if not fractions:
        raise ValueError("output_fractions must not be empty")
    edf, smf, pump = (float(value.detach()) for value in parameters)
    contracts = [reference_dispersion_physics(
        pump_mW=pump, output_fraction=fraction,
        edf_length_m=edf, smf_length_m=smf) for fraction in fractions]
    contract = contracts[0]
    run_config = LaserSConfig(
        samples=config.samples, time_window_ps=config.time_window_ps,
        dz_m=config.dz_m, round_trips=config.max_round_trips,
        average_round_trips=config.average_round_trips, seed=seed,
        ase_enabled=True, recenter=True)
    rules = DiagnosticRules(
        check_every=config.check_every, min_round_trips=config.min_round_trips,
        max_round_trips=config.max_round_trips, stable_checks=config.stable_checks,
        average_round_trips=config.average_round_trips,
        shape_tolerance=config.shape_tolerance,
        energy_cv_tolerance=config.energy_cv_tolerance,
        pump_mW=pump, pump_nm=contract.pump_nm)
    physics = LaserSPhysics(
        reference_wavelength_nm=contract.reference_wavelength_nm,
        gain_center_nm=contract.gain_center_nm,
        gain_wavelength_bounds_nm=contract.gain_wavelength_bounds_nm,
        beta2_ps2_m=contract.beta2_ps2_m, beta3_ps3_m=contract.beta3_ps3_m,
        gamma_W_inv_m_inv=contract.gamma_W_inv_m_inv,
        attenuation_db_m=contract.attenuation_db_m,
        group_indices=contract.group_indices,
        output_fraction=contract.output_fraction,
        coupler_excess_loss_db=contract.output_coupler_excess_loss_db,
        sa_depth=contract.sa_depth,
        sa_nonsaturable_loss=contract.sa_nonsaturable_loss,
        sa_saturation_power_W=contract.sa_saturation_power_W,
        gain_db_m=contract.gain_db_m,
        gain_saturation_energy_pJ=contract.gain_saturation_energy_pJ,
        lumped_loss_db=contract.lumped_loss_db, ase_nsp=contract.ase_nsp,
        initial_energy_pJ=contract.initial_energy_pJ)
    with torch.no_grad():
        results = simulate_laser_s_oc_batch(
            parameters[:2].to(device=device), run_config, physics, fractions,
            diagnostic_rules=rules)
    for result in results:
        result["repetition_MHz"] = (
            float(result["repetition_Hz"]) / 1e6
            if "repetition_Hz" in result else None)
        result["stable_single_pulse"] = int(
            result.get("statistical_steady_state_verified", False)
            and result.get("diagnostics", {}).get("label", 0))
    return results
