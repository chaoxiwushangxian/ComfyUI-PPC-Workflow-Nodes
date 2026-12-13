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


def specialize(prompt, close, head, values):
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
    return View(prompt, changes) if changes else prompt



class PPCScopedWhileEnd:
    """Reuse the installed Easy-Use implementation, with a local graph view."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"flow": ("FLOW_CONTROL", {"rawLink": True}), "condition": ("BOOLEAN", {})},
            "optional": {**{f"initial_value{i}": ("*",) for i in range(20)},
                         **{f"guard{i}": ("BOOLEAN", {"forceInput": True, "lazy": True}) for i in range(8)}},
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
        switches = {k: kw.pop(k) for k in [f"guard{i}" for i in range(8)] if k in kw}
        if type(condition) is bool and condition and switches and link(flow) and dynprompt is not None:
            dynprompt = specialize(dynprompt, unique_id, flow[0], switches)
        return getattr(parent(), parent.FUNCTION)(flow=flow, condition=condition, dynprompt=dynprompt,
                                                  unique_id=unique_id, **kw)

NODE_CLASS_MAPPINGS = {"PPCScopedWhileEnd": PPCScopedWhileEnd}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCScopedWhileEnd": "PPC Scoped While End"}
