"""Fixed eight-photo encoder for the existing character asset application."""
import json
from pathlib import Path
import re
import traceback

from ppc_workflow_nodes.refmod_pinned import bridge, runtime_single


_PHOTOS = tuple(f"photo_{index}" for index in range(1, 9))
_INTEGER_CONTROLS = ("ref_resolution", "max_asset_tokens")


def _source_bytes(name):
    path = Path(bridge.__file__).with_name(name + ".py")
    return path.read_bytes().replace(b"\r\n", b"\n")


def _report_scalar(value):
    return value if type(value) in (str, int, float, bool, type(None)) else {
        "received_type": type(value).__name__,
    }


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
                bridge, _source_bytes("core"), _source_bytes("common"), vae, images, **values,
            )
            report = json.loads(report_text)
            if type(report) is not dict or report.get("success") is not True:
                raise ValueError("Maker helper did not return a successful report")
            report["api_input_normalization"] = normalization
            return json.dumps(report, ensure_ascii=False, indent=2), locator
        except Exception as error:
            from comfy_execution.graph import ExecutionBlocker

            report = {
                "success": False,
                "operation": "create_character_refmod",
                "owner_tag": _report_scalar(values.get("owner_tag")),
                "job_id": _report_scalar(values.get("job_id")),
                "error_type": type(error).__name__,
                "error": str(error)[:2048],
                "traceback": [
                    {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                    for frame in traceback.extract_tb(error.__traceback__, limit=-12)
                ],
                "api_input_normalization": normalization,
                "model_weights_trained": False,
                "asset_export_verified": False,
                "zip_export_blocked": True,
            }
            return json.dumps(report, ensure_ascii=False, indent=2), ExecutionBlocker(None)


NODE_CLASS_MAPPINGS = {"PPCCharacterRefModMaker": PPCCharacterRefModMaker}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCCharacterRefModMaker": "PPC Character RefMod Maker"}
