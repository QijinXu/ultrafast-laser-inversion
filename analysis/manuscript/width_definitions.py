"""Frozen width definitions for Figures 5 and 6. The functions act on existing simulated and measured curves."""
import numpy as np
from scipy.signal import savgol_filter

# fields.py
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

# rectangle.py
def edges(wavelength,power):
    x,p=np.asarray(wavelength,dtype=float),np.asarray(power,dtype=float)
    if (x.shape!=p.shape or p.ndim!=1 or len(p)<5 or not np.all(np.diff(x)>0)
        or not np.isfinite(p).all() or np.max(p)<=0):
        raise ValueError('Invalid spectrum')
    # This is the original dB-domain estimator, including its odd 0.30 nm span.
    db=10*np.log10(np.maximum(p/p.max(),1e-8))
    span=min(max(5,2*int(.30/np.median(np.diff(x))/2)+1),len(x)-(len(x)+1)%2)
    y=savgol_filter(db,span,2,mode='interp')
    peak=int(y.argmax())
    left=np.flatnonzero((y[:peak]<-10)&(y[1:peak+1]>=-10))
    right=peak+np.flatnonzero((y[peak:-1]>=-10)&(y[peak+1:]<-10))
    if not len(left) or not len(right):raise ValueError('Missing -10 dB crossing')
    # MATLAB gradient uses a central difference over the two neighbours.
    slope=np.gradient(y)/np.gradient(x)
    il=np.flatnonzero(abs(x-x[left[-1]])<.5)
    ir=np.flatnonzero(abs(x-x[right[0]])<.5)
    l=x[il[np.argmax(slope[il])]];r=x[ir[np.argmin(slope[ir])]]
    if not l<r:raise ValueError('Invalid main band')
    return float(l),float(r)

# rectangle.py
def compare_box(obs,ref,shift=0.):
    """Analytic integrals, no clipping, no rescaling. Positive shift moves towards red."""
    l,r=obs;L,R=ref
    a=r-l;b=R-L
    if a<=0 or b<=0:raise ValueError('Nonpositive width')
    overlap=max(0.,min(r+shift,R)-max(l+shift,L))
    d=a+b-2*overlap
    if abs(d)<1e-10:d=0.
    return dict(delta_nm=(L+R-l-r)/2,width_err=abs(a-b)/b,
                iou=1. if not d else overlap/(a+b-overlap),rect_l2=np.sqrt(d/b))

# rect_report.py
def shares(x,residual,box,reference):
    # Orthogonal decomposition on the common band, without changing a trace.
    # The denominator is squared error over the entire measured grid.
    mask=(x>=max(box[0],reference[0])-1e-9)&(x<=min(box[1],reference[1])+1e-9)
    if mask.sum()<2:raise ValueError("Too little common bandwidth")
    y=residual[mask];u=x[mask]-x[mask].mean()
    fit=(y@u)/(u@u)*u
    rem=y-y.mean()-fit
    denom=residual@residual
    if not denom:raise ValueError("No residual to decompose")
    d=dict(tilt=(fit@fit)/denom,offset=(y.mean()**2*len(y))/denom,shape=(rem@rem)/denom,
           outside=(residual[~mask]@residual[~mask])/denom)
    assert abs(sum(d.values())-1)<1e-9
    return d
