"""Versioned global manifests for subject-wise LOSO experiments.

A LOSO manifest records the subject-level fit/validation/test membership for
exactly the folds that were executed.  A partial manifest is valid for a smoke
run; a complete manifest must cover every subject exactly once as test data.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1
MANIFEST_TYPE = 'loso'


def _canonical(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _hash_payload(payload):
    return hashlib.sha256(_canonical(payload).encode('utf-8')).hexdigest()


def _subject_ids(values, name='subject_ids'):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f'{name} must be a non-empty list.')
    result = [int(value) for value in values]
    if len(result) != len(set(result)):
        raise ValueError(f'{name} contains duplicate subject IDs.')
    if any(value < 0 for value in result):
        raise ValueError(f'{name} contains a negative subject ID.')
    return sorted(result)


def make_loso_manifest(*, dataset_id, label_id, seed, subject_ids,
                        val_subjects=2, test_subject_ids=None,
                        split_method='leave-one-subject-out', protocol=None):
    """Create a deterministic complete or partial LOSO manifest.

    ``test_subject_ids`` limits a smoke run to selected held-out subjects.  The
    global ``subject_ids`` list still records the full dataset population.
    """
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError('dataset_id must be a non-empty string.')
    if not isinstance(label_id, str) or not label_id.strip():
        raise ValueError('label_id must be a non-empty string.')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('seed must be an integer.')
    if isinstance(val_subjects, bool) or not isinstance(val_subjects, int) or val_subjects < 1:
        raise ValueError('val_subjects must be a positive integer.')

    all_subjects = _subject_ids(subject_ids)
    test_subjects = all_subjects if test_subject_ids is None else _subject_ids(
        test_subject_ids, 'test_subject_ids')
    if not set(test_subjects).issubset(all_subjects):
        raise ValueError('test_subject_ids must be contained in subject_ids.')

    folds = []
    for fold_index, held_out in enumerate(test_subjects):
        candidates = [subject for subject in all_subjects if subject != held_out]
        rng = random.Random(seed + fold_index)
        rng.shuffle(candidates)
        n_val = min(val_subjects, max(1, len(candidates) - 1))
        validation = sorted(candidates[:n_val])
        fit = sorted(candidates[n_val:])
        folds.append({
            'fold': fold_index,
            'fit_subjects': fit,
            'val_subjects': validation,
            'test_subjects': [held_out],
        })

    payload = {
        'schema_version': SCHEMA_VERSION,
        'manifest_type': MANIFEST_TYPE,
        'dataset_id': dataset_id,
        'label_id': label_id,
        'seed': seed,
        'unit_level': 'subject',
        'split_method': split_method,
        'subject_ids': all_subjects,
        'coverage': 'complete' if set(test_subjects) == set(all_subjects) else 'partial',
        'folds': folds,
    }
    if protocol is not None:
        payload['protocol'] = protocol
        payload['protocol_hash'] = _hash_payload(protocol)
    payload['split_hash'] = _hash_payload(payload)
    validate_loso_manifest(payload)
    return payload


def validate_loso_manifest(manifest, require_complete=False):
    """Validate a LOSO manifest and return its canonical split hash."""
    if not isinstance(manifest, dict):
        raise ValueError('LOSO manifest must be a JSON object.')
    if manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('unsupported LOSO manifest schema.')
    if manifest.get('manifest_type') != MANIFEST_TYPE:
        raise ValueError('manifest_type must be loso.')
    all_subjects = _subject_ids(manifest.get('subject_ids'), 'subject_ids')
    folds = manifest.get('folds')
    if not isinstance(folds, list) or not folds:
        raise ValueError('LOSO manifest folds must be a non-empty list.')

    seen_test = []
    fold_ids = set()
    for index, fold in enumerate(folds):
        if not isinstance(fold, dict):
            raise ValueError(f'fold {index} must be an object.')
        fold_id = fold.get('fold', index)
        if fold_id in fold_ids:
            raise ValueError(f'duplicate fold ID: {fold_id}')
        fold_ids.add(fold_id)
        fit = _subject_ids(fold.get('fit_subjects'), f'fold {index} fit_subjects')
        val = _subject_ids(fold.get('val_subjects'), f'fold {index} val_subjects')
        test = _subject_ids(fold.get('test_subjects'), f'fold {index} test_subjects')
        if len(test) != 1:
            raise ValueError(f'fold {index} must have exactly one test subject.')
        if not set(fit + val + test).issubset(all_subjects):
            raise ValueError(f'fold {index} references an unknown subject.')
        if set(fit) & set(val) or set(fit) & set(test) or set(val) & set(test):
            raise ValueError(f'fold {index} has subject overlap.')
        seen_test.extend(test)

    if len(seen_test) != len(set(seen_test)):
        raise ValueError('a subject is held out in more than one LOSO fold.')
    complete = set(seen_test) == set(all_subjects)
    if (require_complete or manifest.get('coverage') == 'complete') and not complete:
        raise ValueError('complete LOSO manifest does not cover every subject.')
    expected = dict(manifest)
    recorded = expected.pop('split_hash', None)
    calculated = _hash_payload(expected)
    if recorded != calculated:
        raise ValueError('split_hash does not match the LOSO manifest content.')
    return calculated


def write_loso_manifest(path, manifest):
    """Validate and atomically write a LOSO manifest."""
    split_hash = validate_loso_manifest(manifest)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp',
                                     dir=str(target.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise
    return split_hash


def load_loso_manifest(path):
    try:
        with open(path, encoding='utf-8') as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'cannot read LOSO manifest: {path}') from exc
    validate_loso_manifest(manifest)
    return manifest
