"""Select nine ordered image references for a common consumer.

Request each direct source once. Scene composition keeps the original
per-slot implementation and follows the current dynamic graph's links.
"""
from .reference_slot_image import PPCReferenceSlotImage


_IMAGES = ("cropped", "scene") + tuple(f"value{i}" for i in range(10))
_CONTROLS = ("position", "crop", "compose")


class PPCReferenceSlotBatch:
    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE",) * 9
    RETURN_NAMES = tuple(f"image_{i}" for i in range(9))

    @classmethod
    def INPUT_TYPES(cls):
        single = PPCReferenceSlotImage.INPUT_TYPES()
        fields = single["required"]
        required = {name: fields[name] for name in _IMAGES}
        for i in range(9):
            for name in _CONTROLS:
                kind, options = fields[name]
                required[f"{name}{i}"] = (kind, dict(options))
        return {"required": required, "hidden": single["hidden"]}

    @staticmethod
    def _choices(values):
        return [
            PPCReferenceSlotImage.pick(*(values[f"{name}{i}"] for name in _CONTROLS))
            for i in range(9)
        ]

    def check_lazy_status(self, **values):
        return list(dict.fromkeys(
            key for key, compose in self._choices(values)
            if not compose and values.get(key) is None
        ))

    def select(self, dynprompt, unique_id, **values):
        choices = self._choices(values)
        if not any(compose for _, compose in choices):
            return tuple(values[key] for key, _ in choices)

        from comfy_execution.graph_utils import GraphBuilder

        graph = GraphBuilder()
        inputs = dynprompt.get_node(unique_id)["inputs"]
        images = {name: inputs[name] for name in _IMAGES}
        outputs = []
        for i, (key, compose) in enumerate(choices):
            if compose:
                controls = {name: inputs[f"{name}{i}"] for name in _CONTROLS}
                child = graph.node("PPCReferenceSlotImage", **images, **controls)
                outputs.append(child.out(0))
            else:
                outputs.append(values[key])
        return {"result": tuple(outputs), "expand": graph.finalize()}


NODE_CLASS_MAPPINGS = {"PPCReferenceSlotBatch": PPCReferenceSlotBatch}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCReferenceSlotBatch": "PPC Reference Slot Batch"}
