"""Read an ordered set of strictly typed scalar values from a JSON object."""

import json
import math


class PPCTypedFields:
    CATEGORY = "PPC/Data"
    FUNCTION = "read"
    RETURN_TYPES = ("STRING",) + ("INT",) * 14 + ("BOOLEAN",) * 20
    RETURN_NAMES = (("text",) + tuple(f"integer_{i}" for i in range(1, 15))
                    + tuple(f"flag_{i}" for i in range(1, 21)))
    DESCRIPTION = ("names is a JSON array of unique top-level keys, in output order: "
                   "one string, fourteen integers and twenty booleans. No coercion.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"data": ("STRING", {"forceInput": True}),
                             "names": ("STRING", {"multiline": True})}}

    def read(self, data, names):
        keys = json.loads(names)
        if (type(keys) is not list or len(keys) != len(self.RETURN_TYPES)
                or not all(type(key) is str and key for key in keys)
                or len(set(keys)) != len(keys)):
            raise ValueError("Expected 35 distinct non-empty key names")
        obj = json.loads(data)
        if type(obj) is not dict:
            raise ValueError("Expected a JSON object")
        values = tuple(obj.get(key) for key in keys)
        kinds = (str,) + (int,) * 14 + (bool,) * 20
        for index, (value, kind) in enumerate(zip(values, kinds)):
            if type(value) is not kind:
                raise ValueError(f"Missing or invalid field at output {index}")
        return values


class PPCWindowFrameFields:
    CATEGORY = "PPC/Data"
    FUNCTION = "read"
    RETURN_TYPES = ("BOOLEAN", "BOOLEAN", "INT", "INT", "INT", "BOOLEAN", "INT", "INT")
    RETURN_NAMES = ("enabled", "crop_enabled", "delivered_frames", "render_frames",
                    "crop_start_frames", "trim_enabled", "trim_render_frames", "trim_delivered_frames")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"data": ("STRING", {"forceInput": True})}}

    def read(self, data):
        obj = json.loads(data)
        if not isinstance(obj, dict) or not isinstance(obj.get("head_trim"), dict):
            raise ValueError("Missing frame plan or head_trim")
        trim = obj["head_trim"]
        values = tuple(obj.get(k) for k in self.RETURN_NAMES[:5]) + (
            trim.get("enabled"), trim.get("render_frames"), trim.get("delivered_frames"))
        for key, value, kind in zip(self.RETURN_NAMES, values, self.RETURN_TYPES):
            if type(value) is not (bool if kind == "BOOLEAN" else int):
                raise ValueError("Missing or invalid frame field " + key)
        return values



class _WindowFields:
    CATEGORY = "PPC/Data"
    FUNCTION = "read"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"data": ("STRING", {"forceInput": True})}}

    def read(self, data):
        obj = json.loads(data)
        if type(obj) is not dict:
            raise ValueError("Expected a window object")
        result = []
        for key, kind in zip(self.RETURN_NAMES, self.RETURN_TYPES):
            value = obj.get(key)
            if kind == "FLOAT" and type(value) in (int, float) and abs(value) <= 1.7976931348623157e308:
                value = float(value)
            if type(value) is not {"INT": int, "BOOLEAN": bool, "FLOAT": float}[kind] or (
                    kind == "FLOAT" and not math.isfinite(value)):
                raise ValueError("Missing or invalid window field " + key)
            result.append(value)
        return tuple(result)


class PPCWindowContextFields(_WindowFields):
    RETURN_NAMES = ("enabled", "crop_enabled", "context_seconds", "donor_start")
    RETURN_TYPES = ("BOOLEAN", "BOOLEAN", "FLOAT", "FLOAT")


class PPCWindowDeliveryFields(_WindowFields):
    RETURN_NAMES = ("delivered_frames", "crop_start_frames", "delivered_seconds", "crop_start_seconds")
    RETURN_TYPES = ("INT", "INT", "FLOAT", "FLOAT")


class PPCWindowAudioFields(_WindowFields):
    RETURN_NAMES = ("target_samples", "pad_samples", "trim_seconds", "fade_in_seconds")
    RETURN_TYPES = ("INT", "INT", "FLOAT", "FLOAT")



class PPCWindowSelectionFields(_WindowFields):
    RETURN_NAMES = ("carry_image", "first_frame_enabled", "model_frames", "keep_count", "keep_start")
    RETURN_TYPES = ("BOOLEAN", "BOOLEAN", "INT", "INT", "INT")


NODE_CLASS_MAPPINGS = {
    "PPCWindowSelectionFields": PPCWindowSelectionFields,
    "PPCWindowAudioFields": PPCWindowAudioFields,
    "PPCWindowDeliveryFields": PPCWindowDeliveryFields,
    "PPCWindowContextFields": PPCWindowContextFields,
    "PPCTypedFields": PPCTypedFields,
    "PPCWindowFrameFields": PPCWindowFrameFields,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCWindowSelectionFields": "PPC Window Selection Fields",
    "PPCWindowAudioFields": "PPC Window Audio Fields",
    "PPCWindowDeliveryFields": "PPC Window Delivery Fields",
    "PPCWindowContextFields": "PPC Window Context Fields",
    "PPCTypedFields": "PPC Typed Fields",
    "PPCWindowFrameFields": "PPC Window Frame Fields",
}
