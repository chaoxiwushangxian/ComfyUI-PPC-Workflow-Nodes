# Product RefMod assets

- MAXAPIProductRefModMakerV2 accepts the V2 product asset inputs and exports the product RefMod and report in the V2 output layout. It accepts up to eight source slots. Set unique_source_count to 0 for automatic counting.
- MAXAPIProductRefModEncode encodes ordered product references with a compatible H3 VAE.
- MAXAPIProductRefModExport packages the encoded references as a RefMod asset.

Use the PyTorch, Pillow and safetensors dependencies of the host ComfyUI environment. See product_refmod_LICENSE.txt for the upstream MIT notice.
