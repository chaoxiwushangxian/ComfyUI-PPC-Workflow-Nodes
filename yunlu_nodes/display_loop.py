"""Preserve loop events and the resolved progress ID without repeated alias walks."""


def _expand(kind, arity, **params):
    from nodes import NODE_CLASS_MAPPINGS as installed

    cls = installed.get(kind)
    if cls in (None, PPCDisplayForEnd, PPCDisplayWhileEnd) or len(cls.RETURN_TYPES) != arity:
        raise RuntimeError("Requires compatible Easy-Use loop nodes")
    return getattr(cls(), cls.FUNCTION)(**params)


def _resolved(result, dynprompt):
    if (not isinstance(result, dict) or not isinstance(result.get("expand"), dict)
            or not callable(getattr(dynprompt, "get_display_node_id", None))
            or not callable(getattr(dynprompt, "has_node", None))):
        return result
    expanded = result["expand"]
    changed = {}
    for key, node in expanded.items():
        if not isinstance(node, dict):
            return result
        source = node.get("override_display_id")
        if not isinstance(source, str) or source in expanded or not dynprompt.has_node(source):
            return result
        target = dynprompt.get_display_node_id(source)
        if (not isinstance(target, str) or target in expanded or not dynprompt.has_node(target)
                or dynprompt.get_display_node_id(target) != target):
            return result
        if target != source:
            changed[key] = dict(node, override_display_id=target)
    if not changed:
        return result
    return dict(result, expand={**expanded, **changed})


class PPCDisplayWhileEnd:
    CATEGORY = "PPC/Flow"
    FUNCTION = "finish"
    RETURN_TYPES = ("*",) * 20
    RETURN_NAMES = tuple(f"value{i}" for i in range(20))

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"flow": ("FLOW_CONTROL", {"rawLink": True}), "condition": ("BOOLEAN", {})},
            "optional": {f"initial_value{i}": ("*",) for i in range(20)},
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def finish(self, flow, condition, dynprompt=None, unique_id=None, **kwargs):
        result = _expand("easy whileLoopEnd", 20, flow=flow, condition=condition,
                         dynprompt=dynprompt, unique_id=unique_id, **kwargs)
        return _resolved(result, dynprompt)


class PPCDisplayForEnd:
    CATEGORY = "PPC/Flow"
    FUNCTION = "finish"
    RETURN_TYPES = ("*",) * 19
    RETURN_NAMES = tuple(f"value{i}" for i in range(1, 20))

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"flow": ("FLOW_CONTROL", {"rawLink": True})},
            "optional": {f"initial_value{i}": ("*", {"rawLink": True}) for i in range(1, 20)},
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def finish(self, flow, dynprompt=None, unique_id=None, **kwargs):
        result = _expand("easy forLoopEnd", 19, flow=flow, dynprompt=dynprompt,
                         unique_id=unique_id, **kwargs)
        if not isinstance(result, dict) or not isinstance(result.get("expand"), dict):
            return result
        expanded = result["expand"]
        keys = [k for k, n in expanded.items()
                if isinstance(n, dict) and n.get("class_type") == "easy whileLoopEnd"]
        if len(keys) != 1:
            return result
        key = keys[0]
        node = expanded[key]
        if node.get("inputs", {}).get("flow") != flow:
            return result
        return dict(result, expand={**expanded, key: dict(node, class_type="PPCDisplayWhileEnd")})


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (PPCDisplayForEnd, PPCDisplayWhileEnd)}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCDisplayForEnd": "PPC Display For End",
                              "PPCDisplayWhileEnd": "PPC Display While End"}
