"""Fixed eight-photo encoder for the existing character asset application."""
import json
from pathlib import Path
import re

from ppc_workflow_nodes.refmod_pinned import bridge, runtime_single


_PHOTOS = tuple(f"photo_{index}" for index in range(1, 9))
_INTEGER_CONTROLS = ("ref_resolution", "max_asset_tokens")


def _source_bytes(name):
    path = Path(bridge.__file__).with_name(name + ".py")
    return path.read_bytes().replace(b"\r\n", b"\n")


class PPCCharacterRefModMaker:
    """Preserve the eight required images, report and single asset locator."""

    CATEGORY = "PPC/RefMod"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("result", "asset_file")
    FUNCTION = "make"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            **{name: ("IMAGE",) for name in _PHOTOS},
            "owner_tag": ("STRING", {"forceInput": True}),
            "job_id": ("STRING", {"forceInput": True}),
            "ref_resolution": ("INT", {"default": 1024, "min": 256, "max": 2048, "forceInput": True}),
            "max_asset_tokens": ("INT", {"default": 16384, "min": 1, "max": bridge.MAX_ASSET_TOKENS, "forceInput": True}),
            "expected_pixel_shas_json": ("STRING", {"forceInput": True}),
            "source_bindings_json": ("STRING", {"forceInput": True}),
        }}

    @classmethod
    def IS_CHANGED(cls, **_):
        return float("nan")

    def make(self, vae, **values):
        normalization = {"scheme": "rh-strict-json-scalars-v1", "converted_fields": [], "applied": False}
        try:
            converted = []
            for field in _INTEGER_CONTROLS:
                value = values[field]
                if type(value) is int and value >= 0:
                    continue
                if type(value) is not str or re.fullmatch(r"(?:0|[1-9][0-9]*)", value) is None:
                    raise ValueError("Canonical nonnegative integer required for " + field)
                values[field] = int(value)
                converted.append(field)
            normalization.update(converted_fields=sorted(converted), applied=True)

            images = [values.pop(name) for name in _PHOTOS]
            report_text, locator = runtime_single.create_asset(
                bridge, _source_bytes("core"), _source_bytes("character_common_893c5e8c"), vae, images, **values,
            )
            report = json.loads(report_text)
            if type(report) is not dict or report.get("success") is not True:
                raise ValueError("Maker helper did not return a successful report")
            if not isinstance(locator, str) or not locator.strip():
                raise ValueError("Missing character asset locator")
            report["maker_revision"] = "character-asset-0002"
            report["api_input_normalization"] = normalization
            return json.dumps(report, ensure_ascii=False, indent=2), locator
        except Exception as error:
            # A blocked ZIP plus successful text output is billed as SUCCESS
            # on some hosts. Fail the graph so the caller gets a terminal event.
            # Never forward caller-supplied paths or bindings in the message.
            reason = "asset generation failed"
            if str(error) in ("pinned author source mismatch: common",
                              "pinned author source mismatch: core"):
                reason = str(error)
            raise RuntimeError(
                f"CHARACTER_ASSET_FAILED [{type(error).__name__}]: {reason}"
            ) from None


NODE_CLASS_MAPPINGS = {"PPCCharacterRefModMaker": PPCCharacterRefModMaker}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCCharacterRefModMaker": "PPC Character RefMod Maker"}
