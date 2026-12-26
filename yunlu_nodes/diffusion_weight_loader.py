"""Opt into the core non-dynamic patcher for a single diffusion model."""

from inspect import Parameter, signature
from pathlib import PureWindowsPath


class PPCDiffusionWeightLoader:
    CATEGORY = "PPC/model"
    FUNCTION = "load"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = (
        "Loads a diffusion model at the checkpoint's default weight precision. "
        "Static weights opt out of dynamic VRAM for this model only. "
        "Memory demand and load time can increase."
    )

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {"required": {
            "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
            "static_weights": ("BOOLEAN", {"default": False}),
        }}

    def load(self, unet_name, static_weights=False):
        import folder_paths

        if type(static_weights) is not bool:
            raise ValueError("static_weights must be a boolean")
        if (type(unet_name) is not str or not unet_name or "\x00" in unet_name
                or PureWindowsPath(unet_name).anchor or ".." in PureWindowsPath(unet_name).parts
                or unet_name not in folder_paths.get_filename_list("diffusion_models")):
            raise ValueError("Select an installed diffusion model")

        if not static_weights:
            from nodes import UNETLoader

            return UNETLoader().load_unet(unet_name, "default")

        from comfy import sd

        loader = sd.load_diffusion_model
        param = signature(loader).parameters.get("disable_dynamic")
        if param is None or param.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            raise RuntimeError("This core cannot select a static patcher per model")
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = loader(path, model_options={}, disable_dynamic=True)
        check = getattr(model, "is_dynamic", None)
        if not callable(check) or check() is not False:
            raise RuntimeError("Core did not confirm static weights")
        return (model,)


NODE_CLASS_MAPPINGS = {"PPCDiffusionWeightLoader": PPCDiffusionWeightLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCDiffusionWeightLoader": "PPC Diffusion Model Loader (Default Precision)"}
