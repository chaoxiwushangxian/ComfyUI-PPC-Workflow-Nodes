"""Local, per-iteration view of Easy-Use lazy switches with invariant controls."""


def link(value):
    return (type(value) is list and len(value) == 2 and
            type(value[0]) is str and type(value[1]) is int)


def inspect_loop(prompt, close, head):
    pending = [close]
    nodes, children = {}, {}
    while pending:
        key = pending.pop()
        if key in nodes:
            continue
        node = prompt.get_node(key)
        nodes[key] = node
        for edge in node.get("inputs", {}).values():
            if link(edge):
                children.setdefault(edge[0], set()).add(key)
                pending.append(edge[0])

    owned = set()
    pending = [head]
    while pending:
        key = pending.pop()
        if key not in owned:
            owned.add(key)
            pending.extend(children.get(key, ()))
    if close not in owned:
        raise ValueError("Missing loop boundary")
    return nodes, owned


class View:
    def __init__(self, base, changed):
        self.base = base
        self.changed = changed

    def __getattr__(self, name):
        return getattr(self.base, name)

    def get_node(self, key):
        if key in self.changed:
            return self.changed[key]
        return self.base.get_node(key)


def _constant_path(nodes, controls, edge, hops=0):
    """Trace only literal booleans and links selected by known invariant flags."""
    if not link(edge) or hops > 5:
        return None
    if tuple(edge) in controls:
        return controls[tuple(edge)], edge
    if edge[1] != 0:
        return None
    node = nodes[edge[0]]
    inputs = node.get("inputs", {})
    if node["class_type"] == "PrimitiveBoolean" and type(inputs.get("value")) is bool:
        return inputs["value"], edge
    if node["class_type"] != "easy ifElse" or set(inputs) != {"boolean", "on_true", "on_false"}:
        return None
    condition = _constant_path(nodes, controls, inputs["boolean"], hops+1)
    if condition is None:
        return None
    selected = inputs["on_true" if condition[0] else "on_false"]
    return _constant_path(nodes, controls, selected, hops+1)


def _fold_constants(nodes, owned, controls, changes):
    for key in owned:
        node = nodes[key]
        inputs = node.get("inputs", {})
        if node["class_type"] != "easy ifElse" or set(inputs) != {"boolean", "on_true", "on_false"}:
            continue
        check = _constant_path(nodes, controls, inputs["boolean"])
        if check is None:
            continue
        selected = inputs["on_true" if check[0] else "on_false"]
        if link(selected):
            changes[key] = {**node, "inputs": {"boolean": check[1], "on_true": selected, "on_false": selected}}
    # Keep data links intact except for the existing literal forwarding between lazy switches.
    literals = {}
    conditions = {}
    for key, node in changes.items():
        edge = node["inputs"]["on_true"]
        source = nodes[edge[0]]
        if (edge[1] == 0 and source["class_type"] == "PrimitiveBoolean"
                and type(source["inputs"].get("value")) is bool):
            literals[key] = edge
        elif (edge[1] == 0 and source["class_type"] in ("GetBoolFromJson", "RegexMatch")
              and set(node["inputs"]) == {"boolean", "on_true", "on_false"}
              and node["inputs"]["on_false"] == edge):
            # Only bypass a resolved selector on a boolean input. Keep data paths intact.
            conditions[key] = edge
    for key in owned:
        node = changes.get(key, nodes[key])
        if node["class_type"] != "easy ifElse":
            continue
        patch = {name: literals[value[0]] for name, value in node.get("inputs", {}).items()
                 if name in ("boolean", "on_true", "on_false") and link(value)
                 and value[1] == 0 and value[0] in literals}
        flag = node["inputs"].get("boolean")
        if link(flag) and flag[1] == 0 and flag[0] in conditions:
            patch["boolean"] = conditions[flag[0]]
        if patch:
            changes[key] = {**node, "inputs": {**node["inputs"], **patch}}



def specialize(prompt, close, head, values, *, fold_constants=False):
    nodes, owned = inspect_loop(prompt, close, head)
    controls = {}
    for name, choice in values.items():
        edge = nodes[close]["inputs"].get(name)
        if type(choice) is not bool or not link(edge) or edge[0] in owned:
            continue
        source = tuple(edge)
        if source in controls and controls[source] != choice:
            return prompt
        controls[source] = choice
    if not controls:
        return prompt
    changes = {}
    for key in owned:
        node = nodes[key]
        inputs = node.get("inputs", {})
        if node["class_type"] != "easy ifElse" or not link(inputs.get("boolean")):
            continue
        source = tuple(inputs["boolean"])
        if source not in controls:
            continue
        edge = inputs.get("on_true" if controls[source] else "on_false")
        if not link(edge):
            continue
        # Retain the switch and its output type, removing only the unused edge.
        changes[key] = {**node, "inputs": {**inputs, "on_false": edge, "on_true": edge}}
    if fold_constants is True:
        trial = dict(changes)
        _fold_constants(nodes, owned, controls, trial)
        if trial != changes:
            # An inactive link can still lead to an output node or a raw-link consumer.
            # Fall back if the expansion would discard or add any non-switch node.
            def kept(patch):
                _, keys = inspect_loop(View(prompt, patch), close, head)
                return {key for key in keys if nodes[key]["class_type"] != "easy ifElse"}
            if kept(trial) == kept(changes):
                changes = trial
    return View(prompt, changes) if changes else prompt



class PPCScopedWhileEnd:
    """Reuse the installed Easy-Use implementation, with a local graph view."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"flow": ("FLOW_CONTROL", {"rawLink": True}), "condition": ("BOOLEAN", {})},
            "optional": {**{f"initial_value{i}": ("*",) for i in range(20)},
                         **{f"guard{i}": ("BOOLEAN", {"forceInput": True, "lazy": True}) for i in range(8)},
                         "fold_constants": ("BOOLEAN", {"default": False})},
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"}
        }

    FUNCTION = "finish"
    CATEGORY = "PPC/Flow"
    RETURN_TYPES = ("*",) * 20
    RETURN_NAMES = tuple(f"value{i}" for i in range(20))

    def check_lazy_status(self, flow, condition, dynprompt=None, unique_id=None, **kw):
        if type(condition) is not bool or not condition or dynprompt is None or not link(flow):
            return []
        nodes, owned = inspect_loop(dynprompt, unique_id, flow[0])
        wired = nodes[unique_id]["inputs"]
        return [name for name in (f"guard{i}" for i in range(8))
                if kw.get(name) is None and link(wired.get(name)) and wired[name][0] not in owned]

    def finish(self, flow, condition, dynprompt=None, unique_id=None, **kw):
        from nodes import NODE_CLASS_MAPPINGS
        parent = NODE_CLASS_MAPPINGS.get("easy whileLoopEnd")
        if parent is None or parent is type(self) or len(parent.RETURN_TYPES) != 20:
            raise RuntimeError("Requires Easy-Use whileLoopEnd with 20 state ports")
        fold = kw.pop("fold_constants", False)
        switches = {k: kw.pop(k) for k in [f"guard{i}" for i in range(8)] if k in kw}
        if type(condition) is bool and condition and switches and link(flow) and dynprompt is not None:
            dynprompt = specialize(dynprompt, unique_id, flow[0], switches, fold_constants=fold)
        return getattr(parent(), parent.FUNCTION)(flow=flow, condition=condition, dynprompt=dynprompt,
                                                  unique_id=unique_id, **kw)

NODE_CLASS_MAPPINGS = {"PPCScopedWhileEnd": PPCScopedWhileEnd}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCScopedWhileEnd": "PPC Scoped While End"}
