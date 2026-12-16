"""Optional worker test with the pinned RNNoise wheel."""
import importlib.metadata
import unittest
from unittest.mock import patch


class RNNoiseWorkerTest(unittest.TestCase):
    def test_pcm_without_file_readers(self):
        import builtins
        try:
            importlib.metadata.distribution('pyrnnoise')
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("Optional pyrnnoise extra is absent")
        import numpy as np
        from yunlu_nodes.rnnoise_backend import _frames
        original = builtins.__import__

        def check(name, *args, **kwargs):
            if name.split('.')[0] in {'pyrnnoise', 'av', 'audiolab'}:
                raise AssertionError("Unexpected file reader import: " + name)
            return original(name, *args, **kwargs)

        with patch.object(builtins, '__import__', check):
            wet, vad = _frames(np.zeros(1440, dtype=np.int16))
            self.assertEqual(wet.shape, (1440,))
            self.assertEqual(vad.shape, (3,))
            self.assertTrue(np.isfinite(vad).all())
            self.assertEqual(int(np.max(np.abs(wet))), 0)
