"""Read an ordered set of strictly typed scalar values from a JSON object."""

import json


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


NODE_CLASS_MAPPINGS = {"PPCTypedFields": PPCTypedFields}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCTypedFields": "PPC Typed Fields"}
