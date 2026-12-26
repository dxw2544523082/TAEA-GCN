"""Versioned, hashable records of the actual train/validation/test split.

A manifest is written at split time. It must never be reconstructed from an
old result after the run, because the latter cannot prove which indices were
actually used.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1


def _jsonable_units(values):
    return [int(x) if isinstance(x, (int, float)) and int(x) == x else str(x)
            for x in values]


def _canonical(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _hash_payload(payload):
    return hashlib.sha256(_canonical(payload).encode('utf-8')).hexdigest()


def payload_hash(payload):
    """Return the deterministic hash used for protocol metadata."""
    return _hash_payload(payload)


def _validate_partition(train, val, test, fold):
    buckets = {'train': set(train), 'val': set(val), 'test': set(test)}
    for name, values in buckets.items():
        if len(values) != len({'train': train, 'val': val, 'test': test}[name]):
            raise ValueError(f'fold {fold} has duplicate {name} unit IDs.')
    pairs = (('train', 'val'), ('train', 'test'), ('val', 'test'))
    for left, right in pairs:
        overlap = sorted(buckets[left] & buckets[right], key=str)
        if overlap:
            raise ValueError(f'fold {fold} overlaps {left}/{right}: {overlap[:10]}')


def make_manifest(*, dataset_id, label_id, seed, unit_level, split_method,
                  folds, subject=None, n_units=None, samples_per_unit=None,
                  protocol=None):
    """Create a validated manifest and deterministic split hash.

    `folds` is a list of dictionaries with train_units, val_units and
    test_units. The returned object can be passed directly to write_manifest.
    """
    if not isinstance(folds, list) or not folds:
        raise ValueError('folds must be a non-empty list.')
    clean_folds = []
    for index, fold in enumerate(folds):
        if not isinstance(fold, dict):
            raise ValueError(f'fold {index} must be an object.')
        train = _jsonable_units(fold.get('train_units', []))
        val = _jsonable_units(fold.get('val_units', []))
        test = _jsonable_units(fold.get('test_units', []))
        if not train or not test:
            raise ValueError(f'fold {index} needs non-empty train_units and test_units.')
        _validate_partition(train, val, test, index)
        clean_folds.append({'fold': int(fold.get('fold', index)),
                            'train_units': train, 'val_units': val,
                            'test_units': test})
    payload = {
        'schema_version': SCHEMA_VERSION,
        'dataset_id': str(dataset_id),
        'label_id': str(label_id),
        'seed': int(seed),
        'unit_level': str(unit_level),
        'split_method': str(split_method),
        'folds': clean_folds,
    }
    if subject is not None:
        payload['subject'] = int(subject) if isinstance(subject, (int, float)) else str(subject)
    if n_units is not None:
        payload['n_units'] = int(n_units)
    if samples_per_unit is not None:
        payload['samples_per_unit'] = int(samples_per_unit)
    if protocol is not None:
        payload['protocol'] = protocol
    payload['split_hash'] = _hash_payload(payload)
    return payload


def validate_manifest(manifest):
    """Validate a manifest and return its canonical split hash."""
    if not isinstance(manifest, dict):
        raise ValueError('manifest must be an object.')
    if manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(f'unsupported manifest schema: {manifest.get("schema_version")}')
    folds = manifest.get('folds')
    if not isinstance(folds, list) or not folds:
        raise ValueError('manifest.folds must be a non-empty list.')
    payload = dict(manifest)
    recorded = payload.pop('split_hash', None)
    for index, fold in enumerate(folds):
        train = _jsonable_units(fold.get('train_units', []))
        val = _jsonable_units(fold.get('val_units', []))
        test = _jsonable_units(fold.get('test_units', []))
        _validate_partition(train, val, test, index)
    expected = _hash_payload(payload)
    if recorded != expected:
        raise ValueError('split_hash does not match the manifest content.')
    return expected


def write_manifest(path, manifest):
    """Atomically write a validated manifest and return its split hash."""
    split_hash = validate_manifest(manifest)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=str(target.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return split_hash


def load_manifest(path):
    try:
        with open(path, encoding='utf-8') as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'cannot read manifest: {path}') from exc
    validate_manifest(manifest)
    return manifest
