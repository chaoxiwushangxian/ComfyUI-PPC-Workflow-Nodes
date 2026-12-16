"""Single scene: validated inputs and public, bounded error codes."""
import base64
import hashlib
from .refmod_pinned.bridge import inspect_asset_bytes, MAX_ASSET_BYTES

MESSAGES = {
    "VIP_CHARACTER_INVALID": "人物资产无法读取，请重新上传人物资产包。",
    "VIP_PRODUCT_INVALID": "商品资产无法读取，请重新上传商品资产包。",
    "VIP_CHARACTER_UPLOAD_BINDING_MISMATCH": "人物资产与上传记录不符，请重新选择人物资产。",
    "VIP_PRODUCT_BINDING_MISMATCH": "商品资产与上传记录不符，请重新选择商品资产。",
    "VIP_ONE_FILE_CANNOT_BE_PERSON_AND_PRODUCT": "请分别选择人物和商品资产包，不能使用同一份。",
    "VIP_WARDROBE_REQUIRED": "请上传服装参考图，或删除服装参考指令。",
    "VIP_WARDROBE_IDENTITY": "服装图不能提供人物身份，请另选人物资产。",
    "VIP_SCENE_NO_FREE_IMAGE_SLOT": "场景图没有可用位置，请减少参考图片。",
    "VIP_REF_IMAGE_INVALID": "参考图片无法读取，请重新上传。",
    "VIP_REF_IMAGE_TOO_SMALL": "请上传尺寸更大的参考图片。",
    "VIP_SCENE_INVALID": "场景图无法读取，请重新上传或移除场景图。",
    "VIP_MIXED_REF_BUDGET_EXCEEDED": "参考素材过多，请减少素材数量。",
    "VIP_ORAL_CONDITIONING_FAILED": "素材编码未完成，请保留任务号联系支持。",
}


def validate(role, encoded, digest, size):
    limit = 8 * 1024**2 if role == "character" else MAX_ASSET_BYTES
    invalid = "VIP_" + role.upper() + "_INVALID"
    try:
        if not isinstance(encoded, str) or not 0 < len(encoded) <= 4*((limit+2)//3):
            raise ValueError()
        data = base64.b64decode(encoded, validate=True)
        if len(data) > limit:
            raise ValueError()
        inspect_asset_bytes(data)
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise ValueError(invalid) from None
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("VIP_CHARACTER_UPLOAD_BINDING_MISMATCH" if role == "character"
                         else "VIP_PRODUCT_BINDING_MISMATCH")


def public(error):
    code = str(error) if type(error) is ValueError else ""
    if code not in MESSAGES:
        if code in ("VIP_CHARACTER_FILE_REQUIRED", "VIP_CHARACTER_FORMAT_OR_SIZE_INVALID",
                    "VIP_CHARACTER_BASE64_BINDING_REQUIRED", "VIP_CHARACTER_UPLOAD_PATH_INVALID",
                    "VIP_CHARACTER_SIZE_INVALID", "VIP_CHARACTER_TRANSPORT_INVALID"):
            code = "VIP_CHARACTER_INVALID"
        elif code == "VIP_PRODUCT_BASE64_BINDING_REQUIRED":
            code = "VIP_PRODUCT_INVALID"
        else:
            code = "VIP_ORAL_CONDITIONING_FAILED"
    return code + ": " + MESSAGES[code]
