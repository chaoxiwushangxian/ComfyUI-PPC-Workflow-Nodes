import json
from math import gcd

from .export_alignment import verify_export


class PPCVerifyNativeExport:
    """Private output check using the untrimmed dialogue audio and two ASR receipts."""
    CATEGORY = "PPC/Drama"
    FUNCTION = "verify"
    RETURN_TYPES = ("BOOLEAN", "STRING")
    RETURN_NAMES = ("delivery_ready", "evidence")

    @classmethod
    def INPUT_TYPES(cls):
        required = {name: ("STRING", {"forceInput": True}) for name in (
            "source_words", "source_asr", "film_words", "film_asr")}
        required.update(source_audio=("AUDIO",), film_audio=("AUDIO",), images=("IMAGE",),
                        fps=("FLOAT", {"default":24., "min":1.}),
                        tail_seconds=("FLOAT", {"default":.5,"min":0.}))
        return {"required": required}

    def verify(self, source_words, source_asr, film_words, film_asr, source_audio,
               film_audio, images, fps, tail_seconds):
        def mono(audio, resample_poly):
            tensor = audio["waveform"]
            sr = audio["sample_rate"]
            if tensor.ndim != 3 or tensor.shape[0] != 1 or tensor.shape[-1] < 1 or not isinstance(sr,int) or sr<=0:
                raise ValueError("Expected one native audio batch")
            signal = tensor[0].detach().float().mean(dim=0).cpu().numpy()
            factor = gcd(16000, sr)
            return resample_poly(signal, 16000//factor, sr//factor) if sr != 16000 else signal
        try:
            if fps<=0:
                raise ValueError("Invalid frame rate")
            from scipy.signal import resample_poly

            result = verify_export(mono(source_audio, resample_poly),
                                   mono(film_audio, resample_poly), 16000,
                                   source_words, json.loads(source_asr), film_words,
                                   json.loads(film_asr), images.shape[0]/fps, tail_seconds)
        except ImportError:
            result = {"ready": False, "reason": "SciPy unavailable for native export verification"}
        except (TypeError, ValueError, KeyError) as error:
            result = {"ready":False,"reason":str(error)}
        return bool(result["ready"]), json.dumps(result, ensure_ascii=False)
