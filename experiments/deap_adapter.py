"""Read-only adapter and protocol checks for prepared DEAP-A HDF5 files."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np

SUBJECT_RE = re.compile(r'^sub(\d+)\.hdf$')


def subject_paths(folder, expected_subjects=32):
    """Return the numerically ordered DEAP subject files after membership checks."""
    root = Path(folder).resolve()
    if not root.is_dir():
        raise ValueError(f'DEAP data folder not found: {root}')
    found = {}
    for path in root.glob('sub*.hdf'):
        match = SUBJECT_RE.fullmatch(path.name)
        if match:
            found[int(match.group(1))] = path
    expected = set(range(expected_subjects))
    missing = sorted(expected - set(found))
    extra = sorted(set(found) - expected)
    if missing or extra:
        raise ValueError(f'DEAP subject coverage mismatch; missing={missing}, extra={extra}')
    return {subject: found[subject] for subject in sorted(found)}


def _inspect_file(path, subject, label_id):
    with h5py.File(path, 'r') as handle:
        if 'data' not in handle or 'label' not in handle:
            raise ValueError(f'subject {subject} must contain data and label datasets.')
        data_node = handle['data']
        label_node = handle['label']
        if not isinstance(data_node, h5py.Dataset) or not isinstance(label_node, h5py.Dataset):
            raise ValueError(f'subject {subject} data and label must be datasets.')
        data_shape = tuple(data_node.shape)
        label = np.asarray(label_node)
    if len(data_shape) != 5 or label.ndim != 2:
        raise ValueError(f'subject {subject} has unexpected shapes: {data_shape}, {label.shape}')
    if data_shape[:2] != label.shape:
        raise ValueError(f'subject {subject} data/label trial shape mismatch.')
    if data_shape[2] != 1:
        raise ValueError(f'subject {subject} expected singleton input dimension.')
    if not np.isfinite(label).all() or not np.isin(label, (0, 1)).all():
        raise ValueError(f'subject {subject} {label_id} labels must be finite binary values.')
    trial_constant = bool(np.all(label == label[:, [0]]))
    if not trial_constant:
        raise ValueError(f'subject {subject} labels are not constant across segments.')
    values, counts = np.unique(label[:, 0].astype(np.int64), return_counts=True)
    return {
        'subject_id': subject,
        'path': str(path),
        'data_shape': list(data_shape),
        'label_shape': list(label.shape),
        'label_values': [int(value) for value in values],
        'trial_label_counts': {str(int(value)): int(counts[index])
                               for index, value in enumerate(values)},
        'trial_labels_constant': trial_constant,
    }


def inspect_deap_folder(folder, expected_subjects=32, label_id='arousal'):
    """Validate all prepared DEAP files without loading signal arrays."""
    paths = subject_paths(folder, expected_subjects)
    reports = [_inspect_file(path, subject, label_id) for subject, path in paths.items()]
    shapes = {(tuple(item['data_shape']), tuple(item['label_shape'])) for item in reports}
    if len(shapes) != 1:
        raise ValueError(f'DEAP files do not share one shape: {sorted(shapes)}')
    return {
        'dataset_id': 'DEAP_A',
        'label_id': label_id,
        'n_subjects': len(reports),
        'subjects': reports,
        'common_data_shape': reports[0]['data_shape'],
        'common_label_shape': reports[0]['label_shape'],
    }


def load_subject(path):
    """Load one prepared subject and return float32 data plus int64 labels."""
    with h5py.File(path, 'r') as handle:
        data = np.asarray(handle['data'], dtype=np.float32)
        label = np.asarray(handle['label'], dtype=np.int64)
    return data, label


def load_subjects(folder, subject_ids):
    paths = subject_paths(folder, expected_subjects=max(subject_ids) + 1)
    loaded = {}
    for subject in subject_ids:
        if subject not in paths:
            raise ValueError(f'missing subject {subject}')
        loaded[subject] = load_subject(paths[subject])
    return loaded
