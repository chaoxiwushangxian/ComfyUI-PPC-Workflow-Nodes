"""Repeat a finite audio bed up to a requested length, without materializing the unused tail."""
import math


class PPCBoundedAudioRepeat:
    CATEGORY = "PPC/Audio"
    FUNCTION = "repeat"
    RETURN_TYPES = ("AUDIO",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "duration": ("FLOAT", {"default": 1.0, "min": 0.0}),
            "copies": ("INT", {"default": 128, "min": 2, "max": 128}),
        }}

    def repeat(self, audio, duration, copies=128):
        if audio is None:
            return (None,)
        if type(copies) is not int or not 2 <= copies <= 128:
            raise ValueError("Invalid repeat limit")
        rate = audio["sample_rate"]
        if type(rate) is not int or rate <= 0 or type(duration) not in (float, int) or not math.isfinite(duration):
            raise ValueError("Invalid audio clock")
        wave = audio["waveform"]
        if wave.ndim != 3 or wave.shape[1] < 1:
            raise ValueError("Expected batch, channels, samples")
        if wave.shape[1] == 1:
            wave = wave.expand(-1, 2, -1)
        n = wave.shape[-1]
        end = min(copies * n, round(duration * rate))
        if n and end <= 0:
            raise ValueError("TrimAudioDuration: Start time must be less than end time and be within the audio length.")
        if not n or end <= n:
            result = wave[..., :end].clone()
        else:
            result = wave.repeat(1, 1, (end + n - 1) // n)[..., :end]
        return ({"waveform": result, "sample_rate": rate},)


NODE_CLASS_MAPPINGS = {"PPCBoundedAudioRepeat": PPCBoundedAudioRepeat}
