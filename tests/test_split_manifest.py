import json
import tempfile
import unittest
from pathlib import Path

from experiments.split_manifest import load_manifest, make_manifest, validate_manifest, write_manifest


class SplitManifestTests(unittest.TestCase):
    def _manifest(self):
        return make_manifest(
            dataset_id='fixture/sub0', label_id='arousal', seed=7,
            unit_level='trial', split_method='KFold', subject=0,
            n_units=6, samples_per_unit=3,
            folds=[
                {'fold': 0, 'train_units': [0, 1, 2], 'val_units': [3], 'test_units': [4, 5]},
                {'fold': 1, 'train_units': [2, 3, 4], 'val_units': [5], 'test_units': [0, 1]},
            ])

    def test_manifest_has_verified_hash_and_round_trips(self):
        manifest = self._manifest()
        split_hash = validate_manifest(manifest)
        self.assertEqual(split_hash, manifest['split_hash'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'split_manifest.json'
            self.assertEqual(write_manifest(path, manifest), split_hash)
            loaded = load_manifest(path)
            self.assertEqual(loaded, manifest)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['split_hash'], split_hash)

    def test_overlap_is_rejected_before_writing(self):
        with self.assertRaisesRegex(ValueError, 'overlaps train/test'):
            make_manifest(
                dataset_id='fixture', label_id='x', seed=1,
                unit_level='trial', split_method='KFold',
                folds=[{'train_units': [0, 1], 'val_units': [2], 'test_units': [1, 3]}])

    def test_tampering_is_detected(self):
        manifest = self._manifest()
        manifest['subject'] = 99
        with self.assertRaisesRegex(ValueError, 'split_hash'):
            validate_manifest(manifest)


if __name__ == '__main__':
    unittest.main()
