"""Original product-asset public contract, using fixed ComfyUI node code."""
from pathlib import Path
import json
import traceback

from .product_refmod_asset import MAX_IMAGE_BYTES, _pixel_sha256
from .product_refmod_nodes import MAXAPIProductRefModEncode, MAXAPIProductRefModExport


def _maxapi_normalize_maker_scalars(values):
    import re
    expected = {'vae', 'owner_tag', 'job_id', 'ref_resolution', 'max_asset_tokens',
                'expected_pixel_shas_json', 'source_bindings_json'} | {'photo_' + str(i) for i in range(1, 9)}
    expected.add('unique_source_count')
    if type(values) is not dict or set(values) != expected:
        raise ValueError('Exactly eight photos, one VAE and six maker controls required')
    result = dict(values)
    converted = []
    for name in ('ref_resolution', 'max_asset_tokens', 'unique_source_count'):
        value = values[name]
        if type(value) is int and value >= 0:
            continue
        if type(value) is str and re.fullmatch(r'(?:0|[1-9][0-9]*)', value):
            result[name] = int(value)
            converted.append(name)
        else:
            raise ValueError('Canonical nonnegative integer required for ' + name)
    # Every existing semantic/range/source/tensor guard remains downstream.
    for name in expected - {'ref_resolution', 'max_asset_tokens', 'unique_source_count'}:
        if result[name] is not values[name]:
            raise AssertionError('Maker model/photo/string identity changed')
    return result, sorted(converted)

def _maxapi_apply_upload_count(values):
    # 防串图 + 不拒绝用户：空槽跳过（可不连续）；按与编码核相同的口径
    # sha256(image.detach().cpu().contiguous().numpy().tobytes()) 做像素去重，
    # 独立图按首次出现顺序排到前面交给编码核，重复槽自动忽略并记录。
    uploaded, unique, duplicate_slots, seen = [], [], [], {}
    for slot in range(1, 9):
        image = values['photo_' + str(slot)]
        if image is None:
            continue
        uploaded.append(slot)
        try:
            key = _pixel_sha256(image)
        except Exception:
            key = 'unhashable:' + str(slot)  # 交给编码核原有类型检查报错
        if key in seen:
            duplicate_slots.append({'slot': slot, 'same_pixels_as_slot': seen[key]})
            continue
        seen[key] = slot
        unique.append((slot, image))
    if not unique:
        raise ValueError('输入错误：请至少上传 1 张商品照片；未上传时不会用示例图代替。')
    requested = values['unique_source_count']
    used = len(unique) if requested == 0 else min(requested, len(unique))
    result = dict(values)
    for index in range(1, 9):
        result['photo_' + str(index)] = unique[index - 1][1] if index <= len(unique) else None
    result['unique_source_count'] = used
    return result, {'uploaded_slots': uploaded, 'uploaded_photo_count': len(uploaded),
                    'distinct_photo_count': len(unique), 'duplicate_slots': duplicate_slots,
                    'source_slot_order': [slot for slot, _ in unique[:used]],
                    'unique_source_count_requested': requested,
                    'unique_source_count_auto': requested == 0,
                    'unique_source_count_reduced': requested != 0 and requested > len(unique),
                    'unique_source_count_used': used}
class MAXAPIProductRefModMakerV2:
    """Entry point retaining the old maker's form inputs and two outputs."""

    CATEGORY = "MAX API/Product RefMod"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("result", "asset_file")
    FUNCTION = "make"
    ENCODER = MAXAPIProductRefModEncode

    @classmethod
    def INPUT_TYPES(cls):
        types = cls.ENCODER.INPUT_TYPES()
        required = dict(types["required"])
        required["unique_source_count"] = ("INT", {"default": 0, "min": 0, "max": 8})
        return {"required": required, "optional": dict(types["optional"])}

    @classmethod
    def IS_CHANGED(cls, **_):
        return float("nan")

    def make(self, vae, photo_1, unique_source_count, owner_tag, job_id,
             ref_resolution, max_asset_tokens, expected_pixel_shas_json,
             source_bindings_json, **photos):
        normalization = {"scheme": "rh-strict-json-scalars-v1",
                         "converted_fields": [], "applied": False}
        try:
            values = {f"photo_{index}": photos.get(f"photo_{index}") for index in range(2, 9)}
            values.update(vae=vae, photo_1=photo_1, unique_source_count=unique_source_count,
                          owner_tag=owner_tag, job_id=job_id, ref_resolution=ref_resolution,
                          max_asset_tokens=max_asset_tokens,
                          expected_pixel_shas_json=expected_pixel_shas_json,
                          source_bindings_json=source_bindings_json)
            values, converted = _maxapi_normalize_maker_scalars(values)
            normalization.update(converted_fields=converted, applied=True)
            values, inputs_report = _maxapi_apply_upload_count(values)
            normalization.update(inputs_report)
            (encoded,) = self.ENCODER().encode(**values)
            report_text, locator = MAXAPIProductRefModExport().export(encoded)
            report = json.loads(report_text)
            if type(report) is not dict or report.get("success") is not True:
                raise ValueError("Maker helper did not return a successful report")
            report["api_input_normalization"] = normalization
            return json.dumps(report, ensure_ascii=False, indent=2), locator
        except Exception as error:
            from comfy_execution.graph import ExecutionBlocker

            def safe_scalar(value):
                if type(value) in (str, int, float, bool, type(None)):
                    return value
                return {"received_type": type(value).__name__}

            frames = traceback.extract_tb(error.__traceback__, limit=-12)
            report = {
                "success": False, "operation": "create_product_refmod",
                "owner_tag": safe_scalar(owner_tag), "job_id": safe_scalar(job_id),
                "error_type": type(error).__name__, "error": str(error)[:2048],
                "traceback": [{"file": Path(frame.filename).name, "line": frame.lineno,
                               "function": frame.name} for frame in frames],
                "api_input_normalization": normalization, "model_weights_trained": False,
                "asset_export_verified": False, "zip_export_blocked": True,
            }
            return json.dumps(report, ensure_ascii=False, indent=2), ExecutionBlocker(None)


class _EightSourceEncode(MAXAPIProductRefModEncode):
    # Eight independently bounded inputs may all be present before encoding.
    MAX_INPUT_BYTES = 8 * MAX_IMAGE_BYTES


class MAXAPIProductRefModMakerV3(MAXAPIProductRefModMakerV2):
    """Same form and outputs, with a decoded input budget for eight full-size photos."""

    ENCODER = _EightSourceEncode
