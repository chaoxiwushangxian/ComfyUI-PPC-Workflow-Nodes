"""Lazy routing of existing ComfyUI reference images and voice inputs."""
import json
from collections.abc import Mapping

CATEGORY = "Yunlu/Video"
IMAGE_COUNT = 9
AUDIO_COUNT = 3


def routing_fields(routing_json):
    if isinstance(routing_json, Mapping):
        return routing_json
    try:
        value = json.loads(routing_json)
    except (TypeError, ValueError) as error:
        raise ValueError("素材路由必须是有效的 JSON 对象") from error
    if not isinstance(value, dict):
        raise ValueError("素材路由必须是 JSON 对象")
    return value


def input_name(route, field, limit, prefix, empty):
    raw = route.get(field, 0)
    if isinstance(raw, str) and raw.isdecimal():
        raw = int(raw)
    if type(raw) is not int or not 0 <= raw <= limit:
        raise ValueError(f"{field} 必须是 0–{limit} 的槽位")
    return f"{prefix}_{raw}" if raw else empty


def as_flag(value, field):
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("true", "false", "1", "0"):
        return value.lower() in ("true", "1")
    raise ValueError(f"{field} 必须是布尔值")


class ReferenceRouter:
    FUNCTION = "route"
    CATEGORY = CATEGORY

    @classmethod
    def INPUT_TYPES(cls):
        optional = {name: (cls.MEDIA_TYPE, {"lazy": True}) for name in cls.MEDIA_NAMES}
        optional["empty"] = ("*", {"lazy": True})
        return {
            "required": {"routing_json": ("STRING", {"forceInput": True})},
            "optional": optional,
        }

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        for name, given_type in input_types.items():
            if name == "empty":
                if given_type not in (cls.MEDIA_TYPE, "IMAGE", "*"):
                    return f"无效的空槽输入类型 {given_type}"
            elif name in cls.MEDIA_NAMES and given_type not in (cls.MEDIA_TYPE, "*"):
                return f"{name} 需要 {cls.MEDIA_TYPE}"
            elif name == "routing_json" and given_type not in ("STRING", "*"):
                return "素材路由需要 STRING"
        return True

    def check_lazy_status(self, routing_json, **media):
        names = self.selected(routing_fields(routing_json))
        return [name for name in dict.fromkeys(names) if media.get(name) is None]

    def route(self, routing_json, **media):
        names = self.selected(routing_fields(routing_json))
        for name in names:
            if name not in media and name != "empty":
                raise ValueError(f"分镜引用了未接线的素材 {name}")
        return tuple(media.get(name) for name in names)


class YunluReferenceImageRouter(ReferenceRouter):
    MEDIA_TYPE = "IMAGE"
    MEDIA_NAMES = tuple(f"image_{slot}" for slot in range(1, IMAGE_COUNT + 1)) + ("cropped",)
    RETURN_TYPES = ("IMAGE",) * IMAGE_COUNT
    RETURN_NAMES = tuple(f"参考图 {slot}" for slot in range(1, IMAGE_COUNT + 1))

    def selected(self, route):
        names = []
        for slot in range(1, IMAGE_COUNT + 1):
            flag = f"crop_{slot}"
            if as_flag(route.get(flag, False), flag):
                names.append("cropped")
            else:
                names.append(input_name(route, f"route_slot_{slot}", IMAGE_COUNT, "image", "empty"))
        return names


class YunluReferenceVoiceRouter(ReferenceRouter):
    MEDIA_TYPE = "AUDIO"
    MEDIA_NAMES = tuple(f"audio_{slot}" for slot in range(1, AUDIO_COUNT + 1))
    RETURN_TYPES = ("AUDIO",) * AUDIO_COUNT
    RETURN_NAMES = tuple(f"参考音色 {slot}" for slot in range(1, AUDIO_COUNT + 1))

    def selected(self, route):
        return [
            input_name(route, f"route_audio_slot_{slot}", AUDIO_COUNT, "audio", "empty")
            for slot in range(1, AUDIO_COUNT + 1)
        ]


NODE_CLASS_MAPPINGS = {
    "YunluReferenceImageRouter": YunluReferenceImageRouter,
    "YunluReferenceVoiceRouter": YunluReferenceVoiceRouter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YunluReferenceImageRouter": "参考图路由",
    "YunluReferenceVoiceRouter": "参考音色路由",
}

