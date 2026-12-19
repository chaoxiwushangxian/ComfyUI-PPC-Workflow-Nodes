"""Expand an approved timing adjustment only on the selected path."""
import hashlib
import json

_PLAN_SHA256 = 'a272644cd3c3b504f3af6026ccec1af0300d9db5ca86baa58d9174dca1eb2abf'
_PORTS = {
    'base': 'STRING', 'disabled': 'BOOLEAN', 'enabled': 'BOOLEAN',
    'flow': 'FLOW_CONTROL', 'prefix': 'STRING', 'cursor': 'INT',
    'segment': 'STRING', 'shot': 'INT', 'keep': 'INT', 'offset': 'INT',
    'frames': 'INT', 'definition': 'STRING', 'hold': 'FLOAT', 'measured': 'FLOAT',
    'total': 'INT', 'minimum': 'INT', 'storyboard': 'STRING',
}


class PPCDeferredHoldPlan:
    CATEGORY = 'PPC/Timing'
    FUNCTION = 'expand'
    RETURN_TYPES = ('STRING',)

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'plan': ('STRING', {'multiline': True}),
            **{key: (kind, {'rawLink': True, 'forceInput': True})
               for key, kind in _PORTS.items()},
        }}

    def expand(self, plan, **kwargs):
        if type(plan) is not str or hashlib.sha256(plan.encode()).hexdigest() != _PLAN_SHA256:
            raise ValueError('Unrecognized timing plan')
        if kwargs.keys() != _PORTS.keys():
            raise ValueError('Expected all timing inputs')
        inputs = {'$' + key: value for key, value in kwargs.items()}
        for link in inputs.values():
            if not (type(link) is list and len(link) == 2 and type(link[0]) is str
                    and link[0] and type(link[1]) is int and link[1] >= 0):
                raise ValueError("Expected a connected input")
        from comfy_execution.graph_utils import GraphBuilder

        spec = json.loads(plan)
        graph = GraphBuilder()
        nodes = {k: graph.node(n["class_type"], id=k) for k, n in spec["nodes"].items()}
        for k, n in spec["nodes"].items():
            for name, val in n["inputs"].items():
                if isinstance(val, list):
                    key, slot = val
                    val = inputs[key] if key in inputs else nodes[key].out(slot)
                nodes[k].set_input(name, val)
        return {"result": (nodes[spec["root"]].out(0),), "expand": graph.finalize()}


NODE_CLASS_MAPPINGS = {"PPCDeferredHoldPlan": PPCDeferredHoldPlan}
