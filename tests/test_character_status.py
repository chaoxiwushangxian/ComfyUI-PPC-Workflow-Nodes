"""Regression checks for the eight-photo maker's terminal status."""
import hashlib
import json
import unittest
from unittest.mock import patch

from yunlu_nodes import character_refmod as maker


class CharacterStatusTests(unittest.TestCase):
    def setUp(self):
        self.node = maker.PPCCharacterRefModMaker()
        self.inputs = {name: object() for name in maker._PHOTOS}
        self.inputs.update(ref_resolution="1024", max_asset_tokens=16384)

    def test_pinned_sources(self):
        for name, expected in (("core", maker.bridge.CORE_SHA256),
                               ("character_common_893c5e8c", maker.bridge.COMMON_SHA256)):
            self.assertEqual(hashlib.sha256(maker._source_bytes(name)).hexdigest(), expected)

    def test_no_false_success_or_private_exception_text(self):
        with patch.object(maker.runtime_single, "create_asset") as create:
            for result in [('{"success":false}', 'dummy'), ('{"success":true}', ''), ('bad json', None)]:
                create.return_value = result
                with self.assertRaisesRegex(RuntimeError, "CHARACTER_ASSET_FAILED"):
                    self.node.make(None, **self.inputs)
            create.side_effect = ValueError("pinned author source mismatch: common")
            with self.assertRaisesRegex(RuntimeError, "CHARACTER_ASSET_FAILED.*mismatch: common"):
                self.node.make(None, **self.inputs)
            create.side_effect = ValueError("private-upload-name")
            with self.assertRaises(RuntimeError) as caught:
                self.node.make(None, **self.inputs)
            self.assertNotIn("private-upload-name", str(caught.exception))

    def test_success_keeps_locator_and_order(self):
        with patch.object(maker.runtime_single, "create_asset", return_value=(
                '{"success":true}', 'asset [output]')) as create:
            report, locator = self.node.make(None, **self.inputs)
            self.assertTrue(json.loads(report)["success"])
            self.assertEqual(locator, 'asset [output]')
            self.assertEqual(create.call_args.args[2], maker._source_bytes("character_common_893c5e8c"))
            self.assertEqual(create.call_args.args[4], [self.inputs[k] for k in maker._PHOTOS])
