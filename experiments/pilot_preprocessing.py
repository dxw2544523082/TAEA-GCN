"""Leakage-safe channel-wise normalization for controlled pilot runs.

The normalization statistics are always fitted on the reference/training
array and then applied to every target array.  Validation and test data must
never fit their own statistics in the pilot protocol.
"""

from __future__ import annotations

import numpy as np


def _validate_array(data, name):
    array = np.asarray(data)
    if array.ndim != 4 or array.shape[2] < 1:
        raise ValueError(f'{name} must have shape (samples, 1, channels, time).')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} contains non-finite values.')
    return array


def fit_channelwise_zscore(reference):
    """Fit per-channel mean/std on the reference array only."""
    reference = _validate_array(reference, 'reference')
    stats = []
    for channel in range(reference.shape[2]):
        values = reference[:, :, channel, :]
        mean = float(np.mean(values))
        std = float(np.std(values))
        # Constant channels carry no scale information; keep them finite.
        stats.append((mean, std if std > 0.0 else 1.0))
    return stats


def apply_channelwise_zscore(data, stats):
    """Apply previously fitted statistics without refitting on ``data``."""
    data = _validate_array(data, 'data')
    if data.shape[2] != len(stats):
        raise ValueError('Channel count does not match normalization statistics.')
    output = np.array(data, copy=True)
    for channel, (mean, std) in enumerate(stats):
        output[:, :, channel, :] = (output[:, :, channel, :] - mean) / std
    return output


def normalize(train, target):
    """Fit on ``train`` and transform both train and target."""
    stats = fit_channelwise_zscore(train)
    return apply_channelwise_zscore(train, stats), apply_channelwise_zscore(target, stats)


def normalize_with_reference(reference, target):
    """Fit on ``reference`` and transform only ``target``."""
    return apply_channelwise_zscore(target, fit_channelwise_zscore(reference))
