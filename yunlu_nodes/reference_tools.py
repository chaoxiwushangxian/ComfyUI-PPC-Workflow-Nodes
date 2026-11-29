"""ComfyUI entry point for reusable reference routing and encoding cache nodes."""
from .reference_tools_reference_vae import NODE_CLASS_MAPPINGS as CACHE_NODES
from .reference_tools_routers import NODE_CLASS_MAPPINGS as ROUTE_NODES, NODE_DISPLAY_NAME_MAPPINGS as ROUTE_NAMES

NODE_CLASS_MAPPINGS = {**ROUTE_NODES, **CACHE_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {
    **ROUTE_NAMES,
    "PPCOrderImageReferenceVAEV1": "跨镜参考图 VAE 缓存",
}

