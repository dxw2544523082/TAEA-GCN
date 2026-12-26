"""Regression tests for future MEEG preparation. No files regenerated."""
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal

# The project's original training imports parse command-line options.
with patch.object(sys,'argv',[sys.argv[0]]),patch('torch.cuda.is_available', return_value=False):
    from train.prepare_data import PrepareData


class NotchRegression(unittest.TestCase):
    def setUp(self):
        self.prep=PrepareData.__new__(PrepareData)

    def test_50_hz_removed_not_25_hz(self):
        for fs in (200,1000):
            t=np.arange(12*fs)/fs
            harm=lambda f:np.sin(2*np.pi*f*t)
            for quality in (20,50):
                raw=harm(25)+harm(50)
                filtered=self.prep.notch_filter(raw[None,None,:],fs,quality)[0,0]
                valid=slice(3*fs,-3*fs)
                amplitude=lambda f:2*np.mean(filtered[valid]*harm(f)[valid])
                self.assertLess(abs(amplitude(50)),.005)
                self.assertLess(abs(1-amplitude(25)),.005)

    def test_no_broadcast_or_inplace_edit(self):
        x=np.random.default_rng(21).normal(size=(2,1,3,1200))
        old=x.copy()
        z=self.prep.notch_filter(x,200)
        self.assertEqual(x.shape,z.shape)
        np.testing.assert_array_equal(x,old)
        self.assertFalse(np.shares_memory(x,z))
        b,a=signal.iirnotch(50.,50,fs=200.)
        for idx in np.ndindex(x.shape[:-1]):
            np.testing.assert_allclose(z[idx],signal.filtfilt(b,a,x[idx]),atol=1e-12)
        self.assertGreater(np.max(abs(z-x)),.001)

    def test_reject_invalid_design(self):
        for fs,q in ((100,50),(0,10),(200,0),(200,-1),(np.nan,20),(200,np.inf)):
            with self.assertRaises(ValueError):
                self.prep.notch_filter(np.ones((1,1,128)),fs,q)
