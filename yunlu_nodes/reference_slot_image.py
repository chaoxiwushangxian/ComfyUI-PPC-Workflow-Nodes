"""Resolve a single reference slot. Only the optional scene path expands.
Requires ComfyUI lazy sockets, dynamic prompts and graph expansion. The scene
path additionally needs the host RMBG node and its model. No model loading
or network activity on import. Use the original typed image selector and crop and scene controls."""


class PPCReferenceSlotImage:
    CATEGORY = "PPC/Shot isolation"
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        sockets = ["cropped", "scene"] + ["value" + str(i) for i in range(10)]
        return {
            "required": dict(
                position=("INT", {"forceInput": True, "min": 0, "max": 9}),
                crop=("BOOLEAN", {"forceInput": True}),
                compose=("BOOLEAN", {"forceInput": True}),
                **{k: ("IMAGE", {"lazy": True}) for k in sockets},
            ),
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    @staticmethod
    def pick(position, crop, compose):
        if type(crop) != bool or type(compose) != bool:
            raise ValueError("Invalid flags")
        if type(position) != int or not 0 <= position <= 9:
            raise ValueError("Invalid reference")
        return ("cropped" if crop else "value" + str(position)), compose

    def check_lazy_status(self, position, crop, compose, **args):
        key, compose = self.pick(position, crop, compose)
        if compose:
            return []
        return [key] if args.get(key) is None else []

    def select(self, position, crop, compose, dynprompt, unique_id, **args):
        key, compose = self.pick(position, crop, compose)
        if not compose:
            return (args[key],)
        from comfy_execution.graph_utils import GraphBuilder

        inputs = dynprompt.get_node(unique_id)["inputs"]
        src = inputs[key]
        g = GraphBuilder()
        size = g.node("GetImageSize", image=src)
        dest = g.node(
            "ImageScale",
            image=inputs["scene"],
            upscale_method="lanczos",
            crop="center",
            width=size.out(0),
            height=size.out(1),
        )
        matte = g.node(
            "RMBG",
            image=src,
            mask_offset=0,
            invert_output=False,
            background_color="#222222",
            background="Alpha",
            process_res=1024,
            model="RMBG-2.0",
            refine_foreground=False,
            sensitivity=1,
            mask_blur=0,
        )
        out = g.node(
            "ImageCompositeMasked",
            destination=dest.out(0),
            source=src,
            x=0,
            y=0,
            resize_source=False,
            mask=matte.out(1),
        )
        return dict(result=(out.out(0),), expand=g.finalize())


NODE_CLASS_MAPPINGS = {"PPCReferenceSlotImage": PPCReferenceSlotImage}
