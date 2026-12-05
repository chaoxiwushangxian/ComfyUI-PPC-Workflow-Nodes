from .product_refmod_nodes import MAXAPIProductRefModEncode, MAXAPIProductRefModExport

NODE_CLASS_MAPPINGS = {
    "MAXAPIProductRefModEncode": MAXAPIProductRefModEncode,
    "MAXAPIProductRefModExport": MAXAPIProductRefModExport,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MAXAPIProductRefModEncode": "商品资产 · H3 参考编码",
    "MAXAPIProductRefModExport": "商品资产 · RefMod 封装",
}

from .product_refmod_compat import MAXAPIProductRefModMakerV2, MAXAPIProductRefModMakerV3

NODE_CLASS_MAPPINGS["MAXAPIProductRefModMakerV2"] = MAXAPIProductRefModMakerV2
NODE_DISPLAY_NAME_MAPPINGS["MAXAPIProductRefModMakerV2"] = "Product RefMod Maker (V2 contract)"
NODE_CLASS_MAPPINGS["MAXAPIProductRefModMakerV3"] = MAXAPIProductRefModMakerV3
NODE_DISPLAY_NAME_MAPPINGS["MAXAPIProductRefModMakerV3"] = "Product RefMod Maker (eight full-size sources)"
