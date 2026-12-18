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

class NativeContractTest(unittest.TestCase):
    def test_missing_symbol_or_wrong_frame_size(self):
        from unittest.mock import Mock
        from yunlu_nodes.rnnoise_backend import _check_native_api
        for name in ("rnnoise_create", "rnnoise_destroy", "rnnoise_process_frame",
                     "rnnoise_get_frame_size"):
            lib = Mock()
            delattr(lib, name)
            with self.assertRaises(AttributeError):
                _check_native_api(lib)
        lib = Mock()
        lib.rnnoise_get_frame_size.return_value = 160
        with self.assertRaises(ValueError):
            _check_native_api(lib)
        lib.rnnoise_get_frame_size.return_value = 480
        _check_native_api(lib)

    def test_existing_wrapper_with_compatible_library(self):
        try:
            dist = importlib.metadata.distribution("pyrnnoise")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("Optional pyrnnoise extra is absent")
        import numpy as np
        from unittest.mock import Mock
        from yunlu_nodes.rnnoise_backend import _frames
        wrapper = Mock(version="0.4.3", locate_file=dist.locate_file)
        with patch.object(importlib.metadata, "distribution", return_value=wrapper):
            wet, vad = _frames(np.zeros(960, dtype=np.int16))
        self.assertEqual(wet.shape, (960,))
        self.assertEqual(vad.shape, (2,))
        self.assertTrue(np.isfinite(vad).all())

class PeakProtectionTest(unittest.TestCase):
    def test_both_polarities_and_constant_gain(self):
        import numpy as np
        from yunlu_nodes.rnnoise_backend import _pcm16
        x = np.array([40000, 20000, -40000, -20000], dtype=np.float32)
        y = _pcm16(x)
        np.testing.assert_array_equal(y, [31128, 15564, -31128, -15564])
        np.testing.assert_array_equal(_pcm16(x[1::2]), [20000, -20000])
        with self.assertRaises(ValueError):
            _pcm16(np.array([np.nan]))
