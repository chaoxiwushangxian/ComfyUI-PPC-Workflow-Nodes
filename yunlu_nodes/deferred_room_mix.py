"""Defer construction of a fixed room-tone processing branch."""
import hashlib
import json


_PLAN_SHA256 = "4def38963fc9d14c6a76182271d2f1460d5baf0f79b00e4315fbddc978648f1d"


class PPCDeferredRoomMix:
    CATEGORY = "PPC/Audio"
    FUNCTION = "expand"
    RETURN_TYPES = ("AUDIO",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("STRING", {"multiline": True}),
            **{key: (kind, {"rawLink": True, "forceInput": True})
               for key, kind in (("audio", "AUDIO"), ("start", "FLOAT"),
                                 ("stop", "FLOAT"), ("neighbor_end", "FLOAT"))},
        }}

    def expand(self, plan, audio, start, stop, neighbor_end):
        if type(plan) is not str or hashlib.sha256(plan.encode()).hexdigest() != _PLAN_SHA256:
            raise ValueError("Unrecognized room mix plan")
        inputs = {"$audio": audio, "$start": start, "$stop": stop, "$neighbor_end": neighbor_end}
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


NODE_CLASS_MAPPINGS = {"PPCDeferredRoomMix": PPCDeferredRoomMix}
