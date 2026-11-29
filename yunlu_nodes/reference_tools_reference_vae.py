"""Use the original VAE on cache misses, with an image-latent cache per prompt."""
from collections import OrderedDict
from hashlib import blake2b
from threading import Lock

import torch


_IMAGE_BYTES_LIMIT = 128 * 1024**2
_LATENT_BYTES_LIMIT = 96 * 1024**2
_ENTRY_LIMIT = 12


class ImageReferenceVAE:
    def __init__(self, base):
        self.base = base
        self._values = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def encode(self, pixels):
        if (not isinstance(pixels, torch.Tensor) or pixels.ndim != 4
            or pixels.shape[0] != 1 or pixels.shape[-1] != 3
            or not pixels.is_floating_point() or pixels.requires_grad
            or pixels.numel() * pixels.element_size() > _IMAGE_BYTES_LIMIT):
            return self.base.encode(pixels)

        host = pixels.detach().to("cpu").contiguous()
        digest = blake2b(memoryview(host.view(torch.uint8).numpy()), digest_size=24).digest()
        key = (pixels.shape, pixels.dtype, pixels.device, self.base.vae_dtype,
               self.base.output_device, digest)

        with self._lock:
            saved = self._values.get(key)
            if saved is not None:
                self._values.move_to_end(key)
                value, device, _ = saved
                return value.to(device=device, copy=True)

            result = self.base.encode(pixels)
            if not isinstance(result, torch.Tensor) or result.requires_grad:
                return result

            size = result.numel() * result.element_size()
            if size > _LATENT_BYTES_LIMIT:
                return result
            while self._values and (len(self._values) >= _ENTRY_LIMIT or self._bytes + size > _LATENT_BYTES_LIMIT):
                _, (_, _, removed) = self._values.popitem(last=False)
                self._bytes -= removed
            self._values[key] = (result.detach().to(device="cpu", copy=True), result.device, size)
            self._bytes += size
            return result


class PPCOrderImageReferenceVAEV1:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "enabled": ("BOOLEAN", {"default": True}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # A new ComfyUI prompt creates its own wrapper and storage.
        return float("nan")

    RETURN_TYPES = ("VAE",)
    FUNCTION = "prepare"
    CATEGORY = "PPC/Reference"

    def prepare(self, vae, enabled):
        return (ImageReferenceVAE(vae) if enabled else vae,)


NODE_CLASS_MAPPINGS = {"PPCOrderImageReferenceVAEV1": PPCOrderImageReferenceVAEV1}
