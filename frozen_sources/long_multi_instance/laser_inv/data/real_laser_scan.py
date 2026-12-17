"""Read paired native scope and OSA traces without inventing calibration."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def load_correlation_spectrum_pair(root: Path, manifest: Path) -> dict:
    """Load the approved monotonic return sweep and its paired OSA export."""
    root = Path(root)
    plan = json.loads(Path(manifest).read_text(encoding='utf-8'))
    correlation_path = root / plan['correlation_file']
    spectrum_path = root / plan['spectrum_file']

    correlation = np.loadtxt(correlation_path, dtype=np.float64)
    if correlation.ndim != 2 or correlation.shape[1] != 2 or not np.isfinite(correlation).all():
        raise ValueError('correlation export must contain two finite numeric columns')
    signs = np.sign(np.diff(correlation[:, 0]))
    turns = np.flatnonzero(signs[1:] != signs[:-1]) + 1
    if len(turns) != 1 or signs[0] <= 0 or signs[-1] >= 0:
        raise ValueError('correlation export must contain one forward-to-return turning point')
    delay_ps, correlation_native = _curve(
        correlation[turns[0]:, 0][::-1], correlation[turns[0]:, 1][::-1])

    spectrum_rows, metadata = [], {}
    with spectrum_path.open(encoding='utf-8-sig', errors='replace', newline='') as handle:
        for row in csv.reader(line.replace('\0', '') for line in handle):
            if len(row) < 2:
                continue
            key = row[0].strip().strip('"')
            if key in {'RESLN', 'SMPLINTVL'}:
                metadata[key] = float(row[1])
            try:
                spectrum_rows.append((float(row[0]), float(row[1])))
            except ValueError:
                pass
    wavelength_nm, spectrum_dbm = _curve(*np.asarray(spectrum_rows).T)

    return {
        'correlation_file': plan['correlation_file'],
        'spectrum_file': plan['spectrum_file'],
        'correlation_measurement': plan.get('correlation_measurement'),
        'correlation_amplitude_unit': plan.get('correlation_amplitude_unit'),
        'delay_ps': delay_ps,
        'correlation_native': correlation_native,
        'wavelength_nm': wavelength_nm,
        'spectrum_dBm': spectrum_dbm,
        'spectrum_mW': np.power(10., spectrum_dbm / 10.),
        'osa_resolution_nm': metadata.get('RESLN'),
        'osa_sampling_nm': metadata.get('SMPLINTVL'),
        'source_sha256': {
            'correlation': hashlib.sha256(correlation_path.read_bytes()).hexdigest(),
            'spectrum': hashlib.sha256(spectrum_path.read_bytes()).hexdigest(),
        },
    }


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
