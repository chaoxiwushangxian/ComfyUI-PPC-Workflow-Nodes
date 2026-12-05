"""Fixed-purpose ComfyUI nodes for making a product reference cache."""
from dataclasses import dataclass
import json
import uuid

from . import product_refmod_asset as asset
from .product_refmod_source import verify_product_photo_sources


@dataclass(frozen=True)
class ProductReference:
    scope: asset.JobScope
    encoded: tuple
    source_receipts: list
    ref_resolution: int
    max_asset_tokens: int


class MAXAPIProductRefModEncode:
    CATEGORY = "MAX API/商品资产"
    RETURN_TYPES = ("MAXAPI_PRODUCT_REFMOD",)
    RETURN_NAMES = ("product_reference",)
    FUNCTION = "encode"
    MAX_INPUT_BYTES = asset.MAX_ALL_IMAGE_BYTES

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "photo_1": ("IMAGE",),
                "unique_source_count": ("INT", {"default": 8, "min": 1, "max": 8}),
                "owner_tag": ("STRING", {"default": ""}),
                "job_id": ("STRING", {"default": ""}),
                "ref_resolution": ("INT", {"default": 1024, "min": 256, "max": 2048}),
                "max_asset_tokens": ("INT", {"default": 16384, "min": 1, "max": asset.MAX_ASSET_TOKENS}),
                "expected_pixel_shas_json": ("STRING", {"default": "[]"}),
                "source_bindings_json": ("STRING", {"default": "[]", "multiline": True}),
            },
            "optional": {f"photo_{index}": ("IMAGE",) for index in range(2, 9)},
        }

    @classmethod
    def IS_CHANGED(cls, **_):
        # Bind source bytes and allocate a private job again even on repeated UI runs.
        return float("nan")

    def encode(self, vae, photo_1, unique_source_count, owner_tag, job_id,
               ref_resolution, max_asset_tokens, expected_pixel_shas_json,
               source_bindings_json, **other_photos):
        import folder_paths
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        from .product_refmod_common import resize_ref

        asset._integer(unique_source_count, "unique_source_count", 1, 8)
        if not isinstance(getattr(vae, "first_stage_model", None), MiniMaxH3VideoVAE):
            raise ValueError("This node requires the MiniMax H3 video VAE.")
        photos = [photo_1, *(other_photos.get(f"photo_{i}") for i in range(2, unique_source_count + 1))]
        if any(photo is None for photo in photos):
            raise ValueError("Connect every photo in the declared contiguous source range.")
        expected = asset._json(expected_pixel_shas_json)
        if type(expected) is not list:
            raise ValueError("The expected pixel hashes must be a JSON list.")
        if expected:
            digests = [asset._pixel_sha256(photo) for photo in photos]
            if expected != digests:
                raise ValueError("Product photos do not match the expected pixel hashes.")
        scope = asset.JobScope.create(folder_paths.get_output_directory(), owner_tag,
                                      job_id or uuid.uuid4().hex)
        receipts = verify_product_photo_sources(scope, photos, source_bindings_json)
        encoded = asset._encode_product_sources(photos, vae.encode, resize_ref,
                                                ref_resolution=ref_resolution,
                                                max_tokens=max_asset_tokens,
                                                max_input_bytes=self.MAX_INPUT_BYTES)
        return (ProductReference(scope, encoded, receipts, ref_resolution, max_asset_tokens),)


class MAXAPIProductRefModExport:
    CATEGORY = "MAX API/商品资产"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("result", "asset_file")
    FUNCTION = "export"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"product_reference": ("MAXAPI_PRODUCT_REFMOD",)}}

    def export(self, product_reference):
        ref = product_reference
        _, report, locator = asset.save_product_latent(
            ref.scope, *ref.encoded, ref_resolution=ref.ref_resolution,
            max_tokens=ref.max_asset_tokens,
        )
        report.update(
            success=True, operation="create_product_refmod", asset_role="product",
            owner_tag=ref.scope.owner_tag, job_id=ref.scope.job_id, asset_locator=locator,
            model_weights_trained=False, asset_export_verified=True,
            original_source_bytes_verified=bool(ref.source_receipts),
            original_sources=ref.source_receipts, unique_views_attested=False,
            same_sku_attested=False,
            authentication="MAX backend must authenticate and bind owner and asset role.",
        )
        return json.dumps(report, ensure_ascii=False, indent=2), locator
