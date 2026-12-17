"""Read paired native scope and OSA traces without inventing calibration."""

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def _curve(x, y):
    x, y = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    if (len(x) < 2 or x.shape != y.shape or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not (np.diff(x) > 0).all()):
        raise ValueError('finite equal-length curves with increasing coordinates required')
    return x, y


def load_scan(root: Path, manifest: Path) -> list[dict]:
    root = Path(root)
    plan = json.loads(Path(manifest).read_text(encoding='utf-8'))
    rows = []
    for pair in plan['pairs']:
        scope = loadmat(root / pair['scope_file'], simplify_cells=True)['scope']
        osa = loadmat(root / pair['osa_file'], simplify_cells=True)['traces']
        time_s, scope_y = _curve(scope['t'], scope['y'])
        wavelength_nm, spectrum_dbm = _curve(osa['x'], osa['y'])
        rows.append({'smf_increment_m': pair['smf_increment_cm'] / 100,
                     'scope_file': pair['scope_file'], 'osa_file': pair['osa_file'],
                     'time_s': time_s, 'scope_y_native': scope_y,
                     'wavelength_nm': wavelength_nm, 'spectrum_dBm': spectrum_dbm,
                     'spectrum_mW': np.power(10., spectrum_dbm / 10.)})
    return rows


def candidate_repetition_hz(time_s, scope_y_native, low_hz=25e6, high_hz=45e6) -> float:
    time_s, y = _curve(time_s, scope_y_native)
    dt = np.median(np.diff(time_s))
    if not np.allclose(np.diff(time_s), dt, rtol=.01, atol=0) or not np.std(y) > 0:
        raise ValueError('uniform non-flat scope trace required')
    frequencies = np.fft.rfftfreq(len(y), dt)
    amplitudes = np.abs(np.fft.rfft(y - y.mean()))
    band = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not band.any() or not np.max(amplitudes[band]) > 0:
        raise ValueError('no repetition-frequency candidate in band')
    return float(frequencies[band][np.argmax(amplitudes[band])])


def summarize_scan(rows: list[dict], unpaired_osa_files: list[str]) -> dict:
    return {
        'pairs': [{
            'smf_increment_cm': round(row['smf_increment_m'] * 100),
            'scope_file': row['scope_file'],
            'osa_file': row['osa_file'],
            'scope_samples': len(row['time_s']),
            'osa_samples': len(row['wavelength_nm']),
            'repetition_candidate_mhz': round(candidate_repetition_hz(
                row['time_s'], row['scope_y_native']) / 1e6, 3),
            'osa_peak_wavelength_nm': float(row['wavelength_nm'][
                np.argmax(row['spectrum_dBm'])]),
        } for row in rows],
        'unpaired_osa_files': unpaired_osa_files,
        'measurement_limits': {
            'scope_amplitude_unit': 'unknown; not calibrated optical power',
            'osa_rbw': 'unknown; dBm converted to mW per exported reading, not W/nm',
            'scope_resolution': '1 ns samples; not a sub-picosecond pulse shape',
        },
    }
