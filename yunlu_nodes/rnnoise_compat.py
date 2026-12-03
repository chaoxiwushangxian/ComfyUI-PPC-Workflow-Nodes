"""Expose Egregora RNNoise through the standard ComfyUI boolean widget."""

UPSTREAM_CLASS = "Egregora_RNNoise_Denoise"


class PPCRNNoiseDenoiseCompat:
    CATEGORY = "PPC/Audio"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("AUDIO",)
    FUNCTION = "denoise"

    @classmethod
    def INPUT_TYPES(cls):
        # Keep the editor schema available even on hosts that enumerate this
        # package before registering Egregora.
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
        from nodes import NODE_CLASS_MAPPINGS

        upstream = NODE_CLASS_MAPPINGS.get(UPSTREAM_CLASS)
        if upstream is None:
            raise RuntimeError(f"Required RunningHub node {UPSTREAM_CLASS} is unavailable.")
        instance = upstream()
        return getattr(instance, upstream.FUNCTION)(**inputs)


NODE_CLASS_MAPPINGS = {"PPCRNNoiseDenoiseCompat": PPCRNNoiseDenoiseCompat}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCRNNoiseDenoiseCompat": "PPC RNNoise Denoise"}
