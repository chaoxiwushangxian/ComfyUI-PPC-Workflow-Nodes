import base64
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from ppc_workflow_nodes.single_scene_character_asset import (
    PPCSingleSceneCharacterAsset, PPCSingleSceneProductAsset,
)


class SingleSceneCharacterAssetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        folder_paths = patch.dict(sys.modules, {
            "folder_paths": SimpleNamespace(get_input_directory=lambda: directory.name),
        })
        folder_paths.start()
        self.addCleanup(folder_paths.stop)
        self.node = PPCSingleSceneCharacterAsset()

    def test_no_upload_preserves_the_existing_callers_inputs(self):
        previous = (True, "api/character.safetensors", "input_file", "", "", 0)
        self.assertEqual(self.node.prepare("", *previous), previous)
        self.assertEqual(self.node.prepare("None"), (False, "", "input_file", "", "", 0))

    def test_reads_the_asset_member_without_extracting_files(self):
        asset = b"existing native asset bytes"
        digest = hashlib.sha256(asset).hexdigest()
        with ZipFile(self.root / "character.zip", "w") as archive:
            archive.writestr("assets/character.safetensors", asset)
            archive.writestr("readme.txt", "More about this asset")
        with patch("ppc_workflow_nodes.single_scene_character_asset.inspect_asset_bytes",
                   return_value={"sha256": digest, "bytes": len(asset)}) as inspect:
            result = self.node.prepare("character.zip")
        self.assertEqual(result, (True, "", "base64", base64.b64encode(asset).decode(), digest, len(asset)))
        inspect.assert_called_once_with(asset)
        self.assertEqual(list(self.root.iterdir()), [self.root / "character.zip"])

    def test_invalid_archive_gives_an_actionable_message(self):
        for members in (
            ("one.safetensors", "two.safetensors"),
            ("../outside.safetensors",),
        ):
            with self.subTest(members=members):
                with ZipFile(self.root / "character.zip", "w") as archive:
                    for member in members:
                        archive.writestr(member, b"sample")
                with self.assertRaisesRegex(ValueError, "重新上传.*或改用人物照片"):
                    self.node.prepare("character.zip")

    def test_two_character_sources_require_a_choice(self):
        with self.assertRaisesRegex(ValueError, "只选择一种"):
            self.node.prepare("character.zip", use_character=True)

    def test_product_pack_is_optional_and_uses_product_binding(self):
        node = PPCSingleSceneProductAsset()
        self.assertEqual(node.prepare("None"), (False, "", "", 0))
        previous = (True, "already-bound", "legacy-digest", 41)
        self.assertEqual(node.prepare("", *previous), previous)

        asset = b"product asset bytes"
        digest = hashlib.sha256(asset).hexdigest()
        with ZipFile(self.root / "product.zip", "w") as archive:
            archive.writestr("output/product.safetensors", asset)
        with patch("ppc_workflow_nodes.single_scene_character_asset.inspect_asset_bytes",
                   return_value={"sha256": digest, "bytes": len(asset)}):
            result = node.prepare("product.zip")
        self.assertEqual(result, (True, base64.b64encode(asset).decode(), digest, len(asset)))
        with self.assertRaisesRegex(ValueError, "只选择一种商品资产来源"):
            node.prepare("product.zip", *previous)
        with self.assertRaisesRegex(ValueError, "商品资产无法读取"):
            node.prepare("missing.zip")
