# pyright: reportMissingImports=false

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from experiments.deap_adapter import inspect_deap_folder


class DeapAdapterTests(unittest.TestCase):
    def test_inspects_binary_trial_level_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subject in range(2):
                path = root / f'sub{subject}.hdf'
                data = np.zeros((2, 3, 1, 2, 4), dtype=np.float32)
                labels = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int8)
                with h5py.File(path, 'w') as handle:
                    handle.create_dataset('data', data=data)
                    handle.create_dataset('label', data=labels)
            report = inspect_deap_folder(root, expected_subjects=2)
            self.assertEqual(report['n_subjects'], 2)
            self.assertEqual(report['common_data_shape'], [2, 3, 1, 2, 4])
            self.assertEqual(report['subjects'][0]['trial_labels_constant'], True)

    def test_rejects_nonconstant_trial_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subject in range(2):
                path = root / f'sub{subject}.hdf'
                labels = np.array([[0, 1, 0], [1, 1, 1]], dtype=np.int8)
                with h5py.File(path, 'w') as handle:
                    handle.create_dataset('data', data=np.zeros((2, 3, 1, 2, 4)))
                    handle.create_dataset('label', data=labels)
            with self.assertRaisesRegex(ValueError, 'not constant'):
                inspect_deap_folder(root, expected_subjects=2)


if __name__ == '__main__':
    unittest.main()
