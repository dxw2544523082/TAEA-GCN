# pyright: reportMissingImports=false

import tempfile
import unittest
from pathlib import Path

from experiments.loso_manifest import (
    load_loso_manifest,
    make_loso_manifest,
    validate_loso_manifest,
    write_loso_manifest,
)


class LosoManifestTests(unittest.TestCase):
    def test_partial_smoke_manifest_is_reproducible(self):
        manifest = make_loso_manifest(
            dataset_id='DEAP_A', label_id='arousal', seed=3407,
            subject_ids=[0, 1, 2, 3], val_subjects=1, test_subject_ids=[0],
            protocol={'epochs': 40})
        self.assertEqual(manifest['coverage'], 'partial')
        self.assertEqual(validate_loso_manifest(manifest), manifest['split_hash'])
        self.assertEqual(manifest['folds'][0]['test_subjects'], [0])
        self.assertEqual(manifest['folds'][0]['fit_subjects'] + manifest['folds'][0]['val_subjects'],
                         sorted(set(range(4)) - {0}))

    def test_complete_manifest_covers_each_subject_once(self):
        manifest = make_loso_manifest(
            dataset_id='DEAP_A', label_id='arousal', seed=7,
            subject_ids=[0, 1, 2], val_subjects=1, protocol={'epochs': 40})
        self.assertEqual(manifest['coverage'], 'complete')
        self.assertEqual(validate_loso_manifest(manifest, require_complete=True),
                         manifest['split_hash'])
        self.assertEqual(sorted(fold['test_subjects'][0] for fold in manifest['folds']), [0, 1, 2])

    def test_round_trip_and_tamper_detection(self):
        manifest = make_loso_manifest(
            dataset_id='DEAP_A', label_id='arousal', seed=7,
            subject_ids=[0, 1, 2], val_subjects=1, test_subject_ids=[0],
            protocol={'epochs': 40})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'loso.json'
            self.assertEqual(write_loso_manifest(path, manifest), manifest['split_hash'])
            self.assertEqual(load_loso_manifest(path), manifest)
        manifest['subject_ids'] = [0, 1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'split_hash'):
            validate_loso_manifest(manifest)


if __name__ == '__main__':
    unittest.main()
