import importlib.util
from pathlib import Path
import sys

import pytest


MODULE_PATH = Path(__file__).resolve().parents[2] / "laser_inv/simulator/dispersion_laser.py"
SPEC = importlib.util.spec_from_file_location("dispersion_laser_contract", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
OUTPUT_FRACTIONS = MODULE.OUTPUT_FRACTIONS
DispersionLaserConfig = MODULE.DispersionLaserConfig
reference_dispersion_physics = MODULE.reference_dispersion_physics


def test_reference_physics_tracks_pump_and_output_fraction():
    physics = reference_dispersion_physics(pump_mW=35.0, output_fraction=0.10)

    assert physics.reference_wavelength_nm == pytest.approx(1565.4)
    assert physics.gain_center_nm == pytest.approx(1565.370515)
    assert physics.edf_length_m == pytest.approx(15.0)
    assert physics.smf_length_m == pytest.approx(11.5)
    assert physics.total_small_signal_gain_db == pytest.approx(0.9333137332 * 27.0)
    assert physics.gain_db_m == pytest.approx(physics.total_small_signal_gain_db / 15.0)
    assert physics.output_fraction == pytest.approx(0.10)


def test_gain_per_metre_changes_with_edf_length_but_total_gain_does_not():
    physics = reference_dispersion_physics(
        pump_mW=95.0, output_fraction=0.40, edf_length_m=16.0, smf_length_m=12.5)

    assert physics.total_small_signal_gain_db == pytest.approx(0.9333137332 * 87.0)
    assert physics.gain_db_m == pytest.approx(physics.total_small_signal_gain_db / 16.0)
    assert physics.edf_length_m == pytest.approx(16.0)
    assert physics.smf_length_m == pytest.approx(12.5)


def test_frozen_ranges_and_classes_reject_out_of_design_values():
    assert OUTPUT_FRACTIONS == tuple(index / 100 for index in range(5, 41, 5))
    with pytest.raises(ValueError, match="pump_mW"):
        reference_dispersion_physics(pump_mW=24.9, output_fraction=0.10)
    with pytest.raises(ValueError, match="output_fraction"):
        reference_dispersion_physics(pump_mW=35.0, output_fraction=0.12)
    with pytest.raises(ValueError, match="edf_length_m"):
        reference_dispersion_physics(
            pump_mW=35.0, output_fraction=0.10, edf_length_m=13.9)


def test_authoritative_config_uses_source_resolution_and_convergence():
    config = DispersionLaserConfig()

    assert config.samples == 4096
    assert config.time_window_ps == pytest.approx(256.0)
    assert config.dz_m == pytest.approx(0.25)
    assert config.max_round_trips == 4000
    assert config.min_round_trips == 1200
    assert config.check_every == 50
    assert config.shape_tolerance == pytest.approx(0.025)
    assert config.energy_cv_tolerance == pytest.approx(0.003)
    assert config.stable_checks == 5
    assert config.average_round_trips == 400
