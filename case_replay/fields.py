"""Compile one scalar field or one Jones field from the labels of Fig. 5a or 6a.

This module reads only the stated specifications and the frozen envelope family.
No measured trace, bench setting, network output or replay enters the width solves.
All temporal widths are intensity autocorrelation FWHMs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.optimize import brentq
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
C = 299792.458  # nm ps^-1


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(curve):
    curve = np.array(curve, dtype=np.float64)
    if not np.isfinite(curve).all() or curve.max() <= 0:
        raise ValueError("non-finite or dark curve")
    return np.maximum(curve, 0) / curve.max()


def width(x, y):
    k = y.argmax()
    if np.any(np.diff(x) <= 0) or not np.isfinite(y).all() or y[k] <= 0:
        raise ValueError("invalid trace")
    lo = np.flatnonzero(y[:k] < y[k] / 2)
    hi = np.flatnonzero(y[k+1:] < y[k] / 2)
    if not len(lo) or not len(hi):
        raise ValueError("FWHM not bracketed")
    def cross(i):
        return x[i] + (x[i+1] - x[i]) * (y[k]/2 - y[i]) / (y[i+1] - y[i])
    return float(cross(k + hi[0]) - cross(lo[-1]))


def autocorrelation(field):
    intensity = abs(field)**2
    return unit(np.fft.fftshift(np.fft.ifft(abs(np.fft.fft(intensity))**2).real))


def osa_matrix(wavelength, axis, resolution):
    weights = np.gradient(wavelength)
    weights[[0, -1]] *= .5
    kernel = np.exp(-4*np.log(2)*((axis[:,None]-wavelength[None,:])/resolution)**2)
    kernel *= weights[None,:]
    return kernel / kernel.sum(axis=1, keepdims=True)


def compile_target(system, spec, template):
    scalar = system == "long"
    samples = 4096 if scalar else 32768
    dt = 256.0 / samples
    t = (np.arange(samples) - samples//2)*dt
    f = np.fft.fftfreq(samples, dt)
    lam0 = spec["center_nm"]
    lam = C / (C/lam0-f)
    mask = (lam >= 1545.) & (lam <= 1585.)
    ix = np.flatnonzero(mask)[np.argsort(lam[mask])]
    grid = np.linspace(1550.,1580.,751)
    kernel = osa_matrix(lam[ix], grid, .2)
    def observe(power):
        return unit(kernel @ (power[ix] * C / lam[ix]**2))
    if scalar:
        delta = lam-lam0
        # The annotated carrier defines the origin of a skewed flat-top envelope.
        w = spec["spectral_fwhm_nm"]
        ratio = template["blue_to_red_width_ratio"]
        half = w*np.where(delta < 0, ratio, 1.)/(1+ratio)
        order = template["edge_exponent"]
        def intensity(scale):
            log_s = -np.log(2)*(abs(delta)/(scale*half))**order + delta*template["tilt_per_fwhm"]/w
            return unit(np.exp(np.clip(log_s,-80,10))*lam**2/C)
        def spectral_width(scale):
            return width(grid,observe(intensity(scale)))
        band = brentq(lambda x: spectral_width(x)-spec["spectral_fwhm_nm"],.8,1.2)
        power = intensity(band)
        omega = 2*np.pi*f
        u = omega/5.0
        phi = sum(a*u**n for a,n in zip(spec["phase_coefficients"], (2,4,6)))
        def scalar_field(chirp):
            return np.sqrt(power)*np.exp(1j*(phi + chirp*omega**2/2))
        def temporal_width(chirp):
            return width(t,autocorrelation(np.fft.ifft(scalar_field(chirp))))
        chirp = brentq(lambda x: temporal_width(x)-spec["temporal_fwhm_ps"],0.,16.)
        field = scalar_field(chirp)[None,:]
        receiver = np.fft.ifft(field[0])
        parameters = dict(shoulder_scale=band,quadratic_delay_ps2=chirp,reference_resolution_nm=.20)
    else:
        # Specify 4.4 nm at the original spectral resolution. The model sees the 0.20 nm trace.
        fine = np.linspace(1543.,1573.,3001)
        def density(freq, bandwidth):
            return 1/np.cosh(np.clip(1.762747174*freq/bandwidth,-350,350))**2
        def spectral_width(bandwidth):
            sy=density(C/lam0-C/fine,bandwidth)*C/fine**2
            return width(fine,gaussian_filter1d(sy,.05/(np.sqrt(8*np.log(2))*.01),mode="nearest"))
        band = brentq(lambda x: spectral_width(x)-spec["spectral_fwhm_nm"],.25,.85)
        power = density(f,band)
        theta, psi = spec["receiver_theta_rad"],spec["receiver_phi_rad"]
        def projected(s):
            g = np.exp(-2*np.pi**2*s*s*f*f)
            r = template["receiver_wing_scale"]
            return g + r*template["receiver_wing_amplitude"]*g**(r*r)
        def temporal_width(s):
            return width(t,autocorrelation(np.fft.ifft(projected(s))))
        scale = brentq(lambda x: temporal_width(x)-spec["temporal_fwhm_ps"],.05,.60)
        amp = projected(scale)
        active = amp**2>1e-200
        share = template["receiver_safety_factor"]*np.min(power[active]/amp[active]**2)
        U = np.sqrt(share)*amp
        V = np.sqrt(np.maximum(power-abs(U)**2,0.))
        field = np.stack([np.cos(theta)*U-np.sin(theta)*V,
                          np.exp(1j*psi)*(np.sin(theta)*U+np.cos(theta)*V)])
        Et = np.fft.ifft(field,axis=-1)
        receiver = np.cos(theta)*Et[0]+np.sin(theta)*np.exp(-1j*psi)*Et[1]
        parameters = dict(bandwidth_THz=band,receiver_scale_ps=scale,
                          receiver_fraction=float(np.sum(abs(U)**2)/power.sum()),reference_resolution_nm=.05)
    temporal = np.fft.ifft(field,axis=-1)
    recovered = (abs(np.fft.fft(temporal,axis=-1))**2).sum(0)
    ac = autocorrelation(receiver)
    spectrum = observe(recovered)
    assert np.max(abs(recovered-power))<2e-12
    assert abs(width(t,ac)-spec["temporal_fwhm_ps"])<1e-6
    assert abs(spectral_width(band)-spec["spectral_fwhm_nm"])<1e-6
    assert np.max(abs(ac-np.roll(ac[::-1],1)))<1e-10
    crop = np.ones(len(t),bool) if scalar else (t>=-16.) & (t<16.)
    assert int(crop.sum())==4096
    info=dict(specification=spec,fixed_template=template,solved=parameters,
              achieved_acf_ps=width(t,ac),achieved_spectral_nm=spectral_width(band),
              model_spectral_nm=width(grid,spectrum),reference_wavelength_nm=lam0,
              model_peak_nm=float(grid[spectrum.argmax()]),model_resolution_nm=.20,
              field_power_residual=float(np.max(abs(recovered-power))))
    arrays=dict(delay_ps=t[crop],acf=ac[crop],wavelength_nm=grid,osa=spectrum,
                time_full_ps=t,acf_full=ac,spectral_field=field,frequency_THz=f)
    assert all(np.isfinite(v).all() for v in arrays.values())
    return arrays, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    templates=read(HERE/"templates.json")
    for kind,spec in read(HERE/"targets.json").items():
        out=args.root/kind
        out.mkdir(parents=True,exist_ok=True)
        arrays,info=compile_target(kind,spec,templates[kind])
        np.savez_compressed(out/"target.npz",**arrays)
        info.update(target_sha256=sha(out/"target.npz"),code_sha256=sha(Path(__file__)),
                    template_origin=templates["origin"])
        (out/"compiler.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf8")
        print(kind,info["solved"],info["achieved_acf_ps"],info["achieved_spectral_nm"],info["model_spectral_nm"],info["model_peak_nm"])


if __name__=="__main__":
    main()

