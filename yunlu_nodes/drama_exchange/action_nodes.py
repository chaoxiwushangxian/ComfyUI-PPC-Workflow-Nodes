from .action_channel import assemble, visual_requests


class PPCPrepareExchangeAction:
    CATEGORY = "PPC/Drama"
    FUNCTION = "prepare"
    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    RETURN_NAMES = ("visual_translation_requests",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"script": ("STRING", {"forceInput": True})}}

    def prepare(self, script):
        return (list(visual_requests(script).values()),)


class PPCRestoreExchangeAction:
    CATEGORY = "PPC/Drama"
    FUNCTION = "restore"
    RETURN_TYPES = ("STRING",)
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"script": ("STRING", {"forceInput": True}),
                             "visual_translations": ("STRING", {"forceInput": True})}}

    def restore(self, script, visual_translations):
        if len(script) != 1:
            raise ValueError("One source segment is required")
        source = script[0]
        lines = visual_requests(source)
        if len(lines) != len(visual_translations):
            raise ValueError("Action translation count mismatch")
        return (assemble(source, dict(zip(lines, visual_translations))),)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in
                       (PPCPrepareExchangeAction, PPCRestoreExchangeAction)}
