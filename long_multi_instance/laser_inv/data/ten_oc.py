"""Build ten-class configuration labels from immutable three-seed records."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .adjustable import in_holdout, valid_lengths


TASK_VERSION = 'single-pulse-lengths-oc-v3'
OC_FRACTIONS = tuple(i / 100 for i in range(5, 51, 5))
FORMAL_SEEDS = (1801, 1802, 1803)


def _class_id(fraction):
    index = round(float(fraction) * 20) - 1
    if not 0 <= index < len(OC_FRACTIONS) or abs(OC_FRACTIONS[index] - float(fraction)) > 1e-12:
        raise ValueError('fraction is not in the ten-class taxonomy')
    return index


def load_configuration_labels(record_dirs):
    groups = defaultdict(list)
    for directory in map(Path, record_dirs):
        for path in sorted(directory.glob('*.json')):
            record = json.loads(path.read_text(encoding='utf-8'))
            lengths = tuple(float(value) for value in record['lengths_m'])
            fraction = float(record['oc_fraction'])
            if not valid_lengths(lengths):
                raise ValueError('record has invalid lengths')
            groups[(fraction, tuple(round(value, 12) for value in lengths))].append((path, record))
    rows = []
    for (fraction, rounded), entries in groups.items():
        seeds = {record.get('seed') for _, record in entries}
        if (len(entries) != 3 or seeds != set(FORMAL_SEEDS)
                or any(record.get('status') != 'completed' for _, record in entries)):
            raise ValueError('every configuration requires one complete three-seed group')
        labels = [record.get('stable_single_pulse') for _, record in entries]
        if any(label not in (0, 1) for label in labels):
            raise ValueError('stable_single_pulse must be binary')
        oc_class = _class_id(fraction)
        identity = hashlib.sha256(json.dumps(
            [TASK_VERSION, list(rounded), oc_class], separators=(',', ':')).encode()).hexdigest()
        rows.append({'configuration_id': identity, 'lengths_m': rounded,
                     'oc_fraction': fraction, 'oc_class': oc_class,
                     'label': int(sum(labels) >= 2), 'in_holdout': in_holdout(rounded),
                     'source_records': [str(path) for path, _ in entries]})
    return sorted(rows, key=lambda row: (row['oc_class'], row['lengths_m']))
