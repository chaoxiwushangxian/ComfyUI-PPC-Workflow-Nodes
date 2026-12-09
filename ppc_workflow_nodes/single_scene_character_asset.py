"""Resolve uploaded asset packs into the existing single-scene RefMod inputs."""

import base64
from io import BytesIO
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile
from zlib import error as ZipDataError

from .refmod_pinned.bridge import MAX_ASSET_BYTES, _contained, inspect_asset_bytes

_MAX_CHARACTER_BYTES = 8 * 1024 * 1024
_ARCHIVE_OVERHEAD_BYTES = 1024 * 1024
_EMPTY = ("", "None", "(none)")


def _asset_from_zip(raw, max_asset_bytes):
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        members = archive.infolist()
        if len(members) > 32:
            raise ValueError("too many ZIP entries")
        candidates = []
        for item in members:
            name = PurePosixPath(item.filename)
            mode = item.external_attr >> 16
            if (name.is_absolute() or not name.parts or ".." in name.parts or "\\" in item.filename
                    or stat.S_ISLNK(mode)):
                raise ValueError("invalid ZIP entry")
            if not item.is_dir() and name.suffix.lower() == ".safetensors":
                candidates.append(item)
        if len(candidates) != 1 or not 0 < candidates[0].file_size <= max_asset_bytes:
            raise ValueError("expected one bounded asset")
        with archive.open(candidates[0]) as stream:
            return stream.read(max_asset_bytes + 1)


def _read_asset(zip_file, max_asset_bytes, invalid_message):
    import folder_paths

    try:
        root = Path(folder_paths.get_input_directory()).resolve(strict=True)
        path = _contained(root, zip_file)
        suffix = path.suffix.lower()
        if suffix not in (".zip", ".safetensors"):
            raise ValueError("unsupported asset extension")
        limit = max_asset_bytes + _ARCHIVE_OVERHEAD_BYTES if suffix == ".zip" else max_asset_bytes
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                raise ValueError("invalid upload size")
            raw = stream.read(limit + 1)
        if len(raw) != info.st_size:
            raise ValueError("upload changed while being read")

        asset = _asset_from_zip(raw, max_asset_bytes) if suffix == ".zip" else raw
        if not 0 < len(asset) <= max_asset_bytes:
            raise ValueError("asset too large")
        report = inspect_asset_bytes(asset)
    except (OSError, EOFError, ValueError, TypeError, KeyError, RuntimeError, zipfile.BadZipFile, ZipDataError):
        raise ValueError(invalid_message) from None

    return base64.b64encode(asset).decode("ascii"), report["sha256"], report["bytes"]


class _OptionalAssetUpload:
    @classmethod
    def VALIDATE_INPUTS(cls, zip_file):
        # RH uploads can introduce a filename after the editor loads its options.
        if isinstance(zip_file, str) and len(zip_file) <= 512:
            return True
        return "请选择有效的资产包，或清空该字段后重试。"

    @classmethod
    def IS_CHANGED(cls, zip_file, **legacy):
        return None if zip_file in _EMPTY else float("nan")


class PPCSingleSceneCharacterAsset(_OptionalAssetUpload):
    """Accept a character maker ZIP without asking the user for transport metadata."""

    CATEGORY = "PPC/Single Scene"
    FUNCTION = "prepare"
    RETURN_TYPES = ("BOOLEAN", "STRING", "STRING", "STRING", "STRING", "INT")
    RETURN_NAMES = ("use_character", "character_file", "character_transport",
                    "character_base64", "character_sha256", "character_bytes")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"zip_file": (["None"], {"zip_upload": True})},
            "optional": {
                "use_character": ("BOOLEAN", {"forceInput": True}),
                "character_file": ("STRING", {"forceInput": True}),
                "character_transport": ("STRING", {"forceInput": True}),
                "character_base64": ("STRING", {"forceInput": True}),
                "character_sha256": ("STRING", {"forceInput": True}),
                "character_bytes": ("INT", {"forceInput": True}),
            },
        }

    def prepare(
        self, zip_file, use_character=False, character_file="", character_transport="input_file",
        character_base64="", character_sha256="", character_bytes=0,
    ):
        if zip_file in _EMPTY:
            return (use_character, character_file, character_transport,
                    character_base64, character_sha256, character_bytes)
        if use_character:
            raise ValueError("请只选择一种人物资产来源，再重新生成。")

        encoded, sha256, size = _read_asset(
            zip_file, _MAX_CHARACTER_BYTES,
            "人物资产无法读取。请重新上传「人物资产制作」导出的人物资产包，或改用人物照片。",
        )
        return True, "", "base64", encoded, sha256, size



class PPCSingleSceneProductAsset(_OptionalAssetUpload):
    """Accept an optional product pack through the established joint RefMod transport."""

    CATEGORY = "PPC/Single Scene"
    FUNCTION = "prepare"
    RETURN_TYPES = ("BOOLEAN", "STRING", "STRING", "INT")
    RETURN_NAMES = ("use_product", "product_base64", "product_sha256", "product_bytes")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"zip_file": (["None"], {"zip_upload": True})},
            "optional": {
                "use_product": ("BOOLEAN", {"forceInput": True}),
                "product_base64": ("STRING", {"forceInput": True}),
                "product_sha256": ("STRING", {"forceInput": True}),
                "product_bytes": ("INT", {"forceInput": True}),
            },
        }

    def prepare(self, zip_file, use_product=False, product_base64="", product_sha256="", product_bytes=0):
        if zip_file in _EMPTY:
            return use_product, product_base64, product_sha256, product_bytes
        if use_product:
            raise ValueError("请只选择一种商品资产来源，再重新生成。")

        encoded, sha256, size = _read_asset(
            zip_file, MAX_ASSET_BYTES,
            "商品资产无法读取。请重新上传「商品资产制作」导出的商品资产包，或清空此项。",
        )
        return True, encoded, sha256, size
