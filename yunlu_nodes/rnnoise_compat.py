"""Expose RNNoise reference denoising through a standard Boolean widget."""


class PPCRNNoiseDenoiseCompat:
    CATEGORY = "PPC/Audio"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("AUDIO",)
    FUNCTION = "denoise"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "frame_ms": ("INT", {"default": 20, "min": 5, "max": 60, "step": 5}),
                "stereo_mode": (["per_channel", "downmix_mono"], {"default": "per_channel"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "mix_curve": (["equal_power", "linear"], {"default": "equal_power"}),
                "adaptive_mode": (
                    ["off", "more_on_noise", "more_on_speech", "gate_on_noise"],
                    {"default": "more_on_noise"},
                ),
                "adaptive_amount": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "vad_threshold": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "vad_smooth_ms": ("INT", {"default": 50, "min": 0, "max": 500, "step": 5}),
                "post_gain_db": ("FLOAT", {"default": 0.0, "min": -24.0, "max": 24.0, "step": 0.1}),
                "limit_ceiling": ("BOOLEAN", {"default": True}),
                "ceiling": ("FLOAT", {"default": 0.999, "min": 0.1, "max": 1.0, "step": 0.001}),
            },
        }

    def denoise(self, **inputs):
        from .rnnoise_backend import denoise_reference

        try:
            return (denoise_reference(**inputs),)
        except ModuleNotFoundError as exc:
            if exc.name != "pyrnnoise":
                raise
            raise RuntimeError("PPC RNNoise requires pyrnnoise on the execution worker.") from exc

NODE_CLASS_MAPPINGS = {"PPCRNNoiseDenoiseCompat": PPCRNNoiseDenoiseCompat}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCRNNoiseDenoiseCompat": "PPC RNNoise Denoise"}
