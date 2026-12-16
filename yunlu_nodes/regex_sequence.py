"""Run a bounded list of static text substitutions in their original order."""

import json
import re


_FLAGS = {"case_insensitive": re.I, "multiline": re.M, "dotall": re.S}
_FIELDS = {"regex_pattern", "replace", "count", *_FLAGS}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate rule field")
    return obj


def _parse(rules):
    if not isinstance(rules, str) or len(rules) > 65536:
        raise ValueError("Expected a JSON array up to 65536 characters")
    items = json.loads(rules, object_pairs_hook=_unique)
    if type(items) is not list or not 1 <= len(items) <= 16:
        raise ValueError("Expected 1 to 16 substitutions")
    for item in items:
        if type(item) is not dict or item.keys() != _FIELDS:
            raise ValueError("Unexpected substitution fields")
        if any(type(item[key]) is not bool for key in _FLAGS):
            raise ValueError("Flags must be Boolean")
        if type(item["count"]) is not int or not 0 <= item["count"] <= 100:
            raise ValueError("Invalid substitution count")
        if any(type(item[key]) is not str for key in ("regex_pattern", "replace")):
            raise ValueError("Expected text for pattern and replacement")
    return items


class PPCRegexSequence:
    """Use trusted workflow constants for rules. Only the text is a dynamic input."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "string": ("STRING", {"forceInput": True}),
            "rules": ("STRING", {"multiline": True, "default": "[]", "dynamicPrompts": False}),
        }}

    CATEGORY = "PPC/Text"
    FUNCTION = "apply"
    RETURN_TYPES = ("STRING",)

    def apply(self, string, rules):
        for item in _parse(rules):
            flags = 0
            for key, flag in _FLAGS.items():
                if item[key]:
                    flags |= flag
            string = re.sub(item["regex_pattern"], item["replace"], string,
                            count=item["count"], flags=flags)
        return (string,)


NODE_CLASS_MAPPINGS = {"PPCRegexSequence": PPCRegexSequence}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCRegexSequence": "PPC Ordered Text Substitutions"}
