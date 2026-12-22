"""Refit the conventional-soliton temporal trace. All delays and widths are in ps."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.optimize import brentq, least_squares


def intensity_correlation(delay, pulse_fwhm):
    """Normalized intensity autocorrelation for a sech-squared intensity profile."""
    u = np.abs(np.asarray(delay)) * (2 * np.arccosh(np.sqrt(2)) / pulse_fwhm)
    y = np.zeros_like(u, dtype=float)
    small = u < 0.01
    z = u[small] ** 2
    y[small] = 1 - 2 * z / 5 + 2 * z**2 / 21 - 4 * z**3 / 225
    active = (~small) & (u < 100)
    v = u[active]
    h = np.exp(-2 * v)
    y[active] = 12 * h * ((v - 1) + (v + 1) * h) / (1 - h)**3
    return y


def fit_trace(path):
    """Return the fitted background, amplitude, centre and measured trace FWHM."""
    t, y = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1)).T
    valid = np.isfinite(t) & np.isfinite(y)
    t, y = t[valid], y[valid]
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    # Moving windows shrink at the endpoints. Only the initial peak uses smoothing.
    def moving(v, radius, reduction):
        return np.array([reduction(v[max(0, i - radius):i + radius + 1]) for i in range(len(v))])
    smooth = moving(moving(y, 2, np.median), 4, np.mean)
    centre = t[smooth.argmax()]
    base = np.median(y[np.abs(t - centre) > 3])
    amp = smooth.max() - base
    keep = np.abs(t - centre) <= 2
    x, signal = t[keep], y[keep]
    lower = [base - 0.1 * amp, 0.1 * amp, centre - 0.5, 0.015]
    upper = [base + 0.1 * amp, 3.0 * amp, centre + 0.5, 2.0]
    def residual(p):
        return p[0] + p[1] * intensity_correlation(x - p[2], p[3]) - signal
    fits = [least_squares(residual, [base, amp, centre, initial],
                          bounds=(lower, upper), ftol=1e-12, xtol=1e-11, gtol=1e-10,
                          max_nfev=500) for initial in (0.20, 0.40, 0.70)]
    result = min((f for f in fits if f.success), key=lambda f: f.cost)
    b, a, c, width = result.x
    factor = 2 * brentq(lambda u: float(intensity_correlation(u, 1.0)) - 0.5, 0.1, 2.0)
    return {"base": float(b), "amp": float(a), "center": float(c),
            "ACF_FWHM_ps": float(width * factor)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(fit_trace(args.trace), indent=2))
