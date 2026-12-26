import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from yunlu_nodes.diffusion_weight_loader import PPCDiffusionWeightLoader


class DiffusionLoaderTests(unittest.TestCase):
    def setUp(self):
        self.node = PPCDiffusionWeightLoader()
        self.name = "family/tiny.safetensors"
        self.paths = SimpleNamespace(
            get_filename_list=Mock(return_value=[self.name]),
            get_full_path_or_raise=Mock(return_value="/models/family/tiny.safetensors"),
        )
        self.model = SimpleNamespace(is_dynamic=lambda: False)
        self.calls = []

        def loader(path, model_options=None, *, disable_dynamic=False):
            self.calls.append((path, model_options, disable_dynamic))
            return self.model

        self.sd = SimpleNamespace(load_diffusion_model=loader)
        self.native = Mock()
        self.native.load_unet.return_value = ("native",)
        ctx = patch.dict(sys.modules, {
            "folder_paths": self.paths,
            "comfy": SimpleNamespace(sd=self.sd),
            "nodes": SimpleNamespace(UNETLoader=lambda: self.native),
        })
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_schema(self):
        data = self.node.INPUT_TYPES()["required"]
        self.assertEqual(list(data), ["unet_name", "static_weights"])
        self.assertEqual(data["unet_name"], ([self.name],))
        self.assertIs(data["static_weights"][1]["default"], False)
        self.assertEqual(self.node.RETURN_TYPES, ("MODEL",))

    def test_select_per_load(self):
        self.assertEqual(self.node.load(self.name), ("native",))
        self.assertIs(self.node.load(self.name, True)[0], self.model)
        self.assertEqual(self.node.load(self.name, False), ("native",))
        self.assertEqual(self.calls, [("/models/family/tiny.safetensors", {}, True)])
        self.paths.get_full_path_or_raise.assert_called_once_with("diffusion_models", self.name)
        self.native.load_unet.assert_called_with(self.name, "default")
        self.assertEqual(self.native.load_unet.call_count, 2)

    def test_no_coercion(self):
        for bad in [1, 0, "true", "false", None, [], {}]:
            with self.assertRaises(ValueError):
                self.node.load(self.name, bad)
        self.native.load_unet.assert_not_called()
        self.assertFalse(self.calls)

    def test_reject_bad_names_before_resolving(self):
        for bad in ["../x", r"..\x", "C:/x", r"\\server\share\x", "/x", "\x00", "", [], None]:
            self.paths.get_filename_list.return_value = [bad]
            with self.assertRaises(ValueError):
                self.node.load(bad, True)
        with self.assertRaises(ValueError):
            self.node.load("not_installed", False)
        self.paths.get_full_path_or_raise.assert_not_called()
        self.native.load_unet.assert_not_called()

    def test_unsupported_core(self):
        for loader in (lambda path, **kwargs: None, lambda path, disable_dynamic, /: None):
            self.sd.load_diffusion_model = loader
            with self.assertRaisesRegex(RuntimeError, "cannot select"):
                self.node.load(self.name, True)
        self.paths.get_full_path_or_raise.assert_not_called()

    def test_unconfirmed_patcher(self):
        for state in [True, None, 0, "false"]:
            self.model = SimpleNamespace(is_dynamic=lambda: state)
            with self.assertRaisesRegex(RuntimeError, "did not confirm"):
                self.node.load(self.name, True)
        self.model = object()
        with self.assertRaises(RuntimeError):
            self.node.load(self.name, True)
        self.assertEqual(len(self.calls), 5)
        self.native.load_unet.assert_not_called()

    def test_failure_is_not_retried(self):
        def fail(path, model_options=None, disable_dynamic=False):
            self.calls.append(path)
            raise MemoryError("simulation")

        self.sd.load_diffusion_model = fail
        with self.assertRaises(MemoryError):
            self.node.load(self.name, True)
        self.assertEqual(len(self.calls), 1)
        self.native.load_unet.assert_not_called()
