"""Reference-model domain, not a calibrated commercial-device specification."""
import hashlib
import json
import math

TASK_VERSION = 'single-pulse-lengths-oc-v2'
OC_FRACTIONS = (.05, .10, .20, .30, .50)
C_M_S = 299792458.
GROUP_INDICES = (1.4682, 1.4682)
LENGTH_BOUNDS_M = ((.4, .5), (C_M_S/(40e6*GROUP_INDICES[1])-.5,
                            C_M_S/(30e6*GROUP_INDICES[1])-.4))
FIXED_TAIL_FLOOR_M = None


def repetition_hz(lengths):
    if len(lengths) != 2 or not all(math.isfinite(x) and x > 0 for x in lengths):
        raise ValueError('two finite positive lengths required')
    return C_M_S / sum(n*x for n, x in zip(GROUP_INDICES, lengths))


def valid_lengths(lengths):
    if len(lengths) != 2 or not all(math.isfinite(x) and lo-1e-12 <= x <= hi+1e-12
                                  for x, (lo, hi) in zip(lengths, LENGTH_BOUNDS_M)):
        return False
    return 30e6-1e-6 <= repetition_hz(lengths) <= 40e6+1e-6


def in_holdout(lengths):
    if not valid_lengths(lengths):
        return False
    u, v = [(x-lo)/(hi-lo) for x, (lo, hi) in zip(lengths, LENGTH_BOUNDS_M)]
    return .2 <= u <= .4 and .6 <= v <= .8


def configuration_id(lengths, oc_class):
    if (not valid_lengths(lengths) or not isinstance(oc_class, int)
            or isinstance(oc_class, bool) or not 0 <= oc_class < len(OC_FRACTIONS)):
        raise ValueError('valid lengths and integer OC class 0..4 required')
    record = [TASK_VERSION, [round(float(x), 12) for x in lengths], oc_class]
    return hashlib.sha256(json.dumps(record, separators=(',', ':')).encode()).hexdigest()
