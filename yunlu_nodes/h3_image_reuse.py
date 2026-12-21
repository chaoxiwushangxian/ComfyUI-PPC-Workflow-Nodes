"""Optional task-scoped reuse for a fixed H3 image encoder. No global cache or model modification."""

import asyncio
import weakref


def active_run():
    try:
        from execution import PromptExecutor

        task = asyncio.current_task()
        if task and task.get_coro().cr_code is PromptExecutor.execute_async.__code__:
            return task
    except (ImportError, AttributeError, RuntimeError):
        pass
    return None


def expire(bank):
    ref = weakref.ref(bank)

    def clear(task):
        memo = ref()
        if memo is not None:
            memo.close()

    return clear


from threading import Lock


class ShotImageMemo:
    def __init__(self, vae, *, frozen=False, limit=64 * 1024**2):
        self.vae = vae
        self.enabled = frozen is True
        self.limit = limit
        self.rows = []
        self.hits = self.misses = self.bypass = self.peak = 0
        self.lock = Lock()
        self.closed = False

    def close(self):
        with self.lock:
            self.rows.clear()
            self.closed = True

    def encode(self, image):
        import torch

        if not (
            self.enabled
            and torch.is_inference_mode_enabled()
            and type(image) is torch.Tensor
            and image.ndim == 4
            and image.shape[0] == 1
            and image.shape[3] == 3
            and image.device.type == "cpu"
            and image.dtype == torch.float32
            and image.numel() * 4 < self.limit
        ):
            self.bypass += 1
            return self.vae.encode(image)
        with self.lock:
            if self.closed:
                raise RuntimeError("memo closed")
            key = image.contiguous().view(torch.uint8)
            for i, (pixels, z, size) in enumerate(self.rows):
                if pixels.shape == key.shape and torch.equal(key, pixels):
                    self.rows.append(self.rows.pop(i))
                    self.hits += 1
                    return z.clone()
            self.misses += 1
            pixels = key.clone()
            z = self.vae.encode(image)
            if (
                type(z) is not torch.Tensor
                or z.device.type != "cpu"
                or z.layout != torch.strided
                or not torch.equal(key, pixels)
            ):
                return z
            size = pixels.numel() + z.numel() * z.element_size()
            if size > self.limit:
                return z
            while self.rows and (
                len(self.rows) >= 4 or sum(r[2] for r in self.rows) + size > self.limit
            ):
                self.rows.pop(0)
            self.rows.append((pixels, z.clone(), size))
            self.peak = max(self.peak, sum(r[2] for r in self.rows))
            return z


def context_id():
    from comfy_execution.utils import get_executing_context

    ctx = get_executing_context()
    return (ctx.prompt_id, ctx.node_id) if ctx is not None else (None, None)


def signature(vae):
    try:
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        from comfy.sd import VAE

        model = vae.first_stage_model
        if (
            type(vae) is not VAE
            or type(model) is not MiniMaxH3VideoVAE
            or model.training
            or any(m.training for m in model.encoder.modules())
        ):
            return None
        if (
            getattr(vae.patcher, "object_patches", None)
            or vae.patcher.patches
            or vae.patcher.model is not model
        ):
            return None

        def state(params):
            return tuple((id(p), p._version, tuple(p.shape), p.dtype) for p in params)

        return (
            id(model),
            id(vae.patcher),
            vae.vae_dtype,
            vae.output_device,
            model.tiling,
            model.tile_size,
            model.tile_overlap_min,
            state(model.encoder.parameters()),
            state(model.quant_conv.parameters()),
            state(model.buffers()),
        )
    except (AttributeError, ImportError, RuntimeError, TypeError):
        return None


class TaskImages:
    def __init__(self, vae, dynprompt, pid, stamp):
        self.vae = vae
        self.memo = ShotImageMemo(vae, frozen=True, limit=80 * 1024**2)
        self.pid = pid
        self.stamp = stamp
        self.lock = Lock()
        bank = self.memo
        self.graph = weakref.ref(dynprompt, lambda ref: bank.close())

    def encode(self, x, *args, **kwargs):
        if args or kwargs:
            return self.vae.encode(x, *args, **kwargs)
        pid, nid = context_id()
        graph = self.graph()
        if not graph or not nid or pid != self.pid or not graph.has_node(nid):
            return self.vae.encode(x)
        node = graph.get_node(nid)
        if node.get("class_type") != "MiniMaxH3ReferenceToVideo" or any(
            k.startswith("ref_video") for k in node["inputs"]
        ):
            return self.vae.encode(x)
        with self.lock:
            if self.memo.closed or signature(self.vae) != self.stamp:
                self.memo.close()
                return self.vae.encode(x)
            y = self.memo.encode(x)
            if signature(self.vae) != self.stamp:
                self.memo.close()
            return y

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "vae"), name)


class PPCScopedH3ImageReuse:
    RETURN_TYPES = ("VAE",)
    FUNCTION = "bind"
    CATEGORY = "PPC/Shot isolation"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"vae": ("VAE",), "enabled": ("BOOLEAN", {"default": False})},
            "hidden": {"dynprompt": "DYNPROMPT"},
        }

    @classmethod
    def IS_CHANGED(cls, enabled=False, **kw):
        # ComfyUI passes None for linked inputs during fingerprinting.
        # A later True must bind to the current prompt, never a closed memo.
        return float("nan") if enabled is True or enabled is None else False

    def bind(self, vae, enabled=False, dynprompt=None):
        if enabled is not True or dynprompt is None:
            return (vae,)
        stamp = signature(vae)
        if stamp is None:
            return (vae,)
        try:
            pid, _ = context_id()
            if (
                pid
                and callable(getattr(dynprompt, "has_node", None))
                and callable(getattr(dynprompt, "get_node", None))
            ):
                run = active_run()
                if run is None:
                    return (vae,)
                obj = TaskImages(vae, dynprompt, pid, stamp)
                run.add_done_callback(expire(obj.memo))
                return (obj,)
        except (ImportError, AttributeError, TypeError):
            pass
        return (vae,)


class PPCReleaseH3ImageReuse:
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "finish"
    CATEGORY = "PPC/Shot isolation"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "vae": ("VAE",)}}

    def finish(self, video, vae):
        if isinstance(vae, TaskImages) and context_id()[0] == vae.pid:
            with vae.lock:
                vae.memo.close()
        return (video,)


class PPCTrackedH3Loader:
    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = "PPC/Shot isolation"

    @classmethod
    def INPUT_TYPES(cls):
        from copy import deepcopy

        from nodes import VAELoader

        schema = deepcopy(VAELoader.INPUT_TYPES())
        schema["required"]["track_weights"] = ("BOOLEAN", {"default": False})
        return schema

    def load(self, vae_name, track_weights=False):
        import torch
        from nodes import VAELoader

        loader = VAELoader()
        if track_weights is not True or not vae_name.lower().endswith(".safetensors"):
            return loader.load_vae(vae_name)
        with torch.inference_mode(False), torch.no_grad():
            return loader.load_vae(vae_name)


NODE_CLASS_MAPPINGS = {
    "PPCTrackedH3Loader": PPCTrackedH3Loader,
    "PPCScopedH3ImageReuse": PPCScopedH3ImageReuse,
    "PPCReleaseH3ImageReuse": PPCReleaseH3ImageReuse,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCTrackedH3Loader": "PPC H3 Trackable VAE Loader",
    "PPCScopedH3ImageReuse": "PPC H3 Task Image Reuse",
    "PPCReleaseH3ImageReuse": "PPC H3 Release Image Cache",
}
