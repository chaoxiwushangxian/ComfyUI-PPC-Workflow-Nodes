# ComfyUI-H3-HeadGroupQKV

One node: **MiniMax H3 Head-Group QKV (Low VRAM)** (`model/patch/minimax`).

Lowers the activation memory of the MiniMax H3 DiT blocks (the part that grows with clip length and
resolution) without changing the math: every output row is computed exactly as in the stock block.

## Install

Requires ComfyUI with MiniMax H3 support (tested on 0.45.0 and current master) and comfy-kitchen.

```text
cd ComfyUI/custom_nodes
git clone https://github.com/Bartimaeous777/ComfyUI-H3-HeadGroupQKV
```

Or download the repository as a zip and unpack it into `custom_nodes`. Restart ComfyUI; the node is under
`model/patch/minimax`.

Recommended start: defaults (14 groups, recompute, chunked feed-forward, 4096, `final_layer` chunked
norm). Run one short clip with `verify` on to check the console, then turn it off.

## What it does

Inside each of the 50 DiT blocks:

1. **q|k|v per head group.** The stock attention projects q|k|v for all 56 heads at once
   (`[tokens, 21504]`, ≈2.15 GB at 50k tokens in bf16). The node projects one head group at a time
   (default 14 groups of 4 heads) from the matching rows of the `qkv_proj` weight, runs RMS-norm + RoPE
   + attention for that group, writes the group's output into the `[tokens, 7168]` attention buffer and
   drops the group's q|k|v before the next group.
2. **Attention input not stored** (`block_input = recompute`). The normed + modulated input `h` is
   rebuilt from the residual stream in `chunk_tokens` row chunks for each group instead of being kept
   for the whole sequence.
3. **out_proj per chunk** (recompute / release). `out_proj` and the gated residual add run per row
   chunk, written straight into the residual stream, so the full projected attention output is never
   stored.
4. **Feed-forward per chunk** (`chunk_feed_forward`). RMS-norm, modulation, the SwiGLU MLP and the gated
   residual add run per row chunk, written straight into the residual stream. Neither the full MLP input,
   its 28672-wide intermediate, nor its output is ever stored.
5. **Output layer per chunk** (`final_layer`). After the last block, the stock output layer normalizes
   and modulates the whole sequence and makes an fp32 copy of it (~43 KB per token at its peak). With the
   blocks patched, this becomes the highest point of the step. The node runs it per row chunk.

**Same math as stock.** Heads are independent, every `qkv_proj` output row is an independent dot
product, and RMS-norm, modulation and the int8 activation quantization (per row, ConvRot rotation along
the input dimension) are all per row. A chunk of rows therefore gives exactly the stock rows. Chunk tails
shorter than 256 rows are merged into the previous chunk, so every chunk uses the same GPU int8 kernel
as the full-length call (comfy-kitchen switches kernels for 1-2 rows, and on SM75 up to 128 rows).

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `head_groups` | 14 | Number of head groups. Divisors of 56 (2, 4, 7, 8, 14, 28, 56) give equal groups; 14 → 4 heads each. |
| `block_input` | recompute | **recompute**: `h` never stored (lowest VRAM). **release early**: `h` stored, freed after the last group. Both also run `out_proj` per chunk. **keep (stock)**: stock `h` handling and stock `out_proj`. |
| `chunk_feed_forward` | on | Feed-forward half of the block per token chunk. |
| `chunk_tokens` | 4096 | Rows per chunk for the recomputed `h`, `out_proj` and the feed-forward. The feed-forward chunk needs ~93 KB per row (~0.38 GB at 4096). |
| `verify` | off | On the first attention call and the first output-layer call, also run the stock code and log the max/mean difference. It needs the stock peak once and that memory stays reserved for the rest of the run (with sysmem fallback on, the run can slow down): use it on a short clip only. |
| `final_layer` | chunked norm (bit-exact) | **chunked norm**: norm + modulation per chunk into one fp32 buffer, output head in one call as stock (~32 KB/token). **+ head**: the output head per chunk too (~11 KB/token); fp32 matmuls of different sizes may round differently on GPU, check with `verify`. **stock**: unchanged. |

## Memory (estimate)

Estimated from tensor sizes in the code (bf16 activations, int8 weights, comfy kitchen int8 attention),
per token, at the peak inside a block. Not measured on a GPU. Weights, latents and conditioning come on
top and are the same in every row.

| Setup | Peak KB / token | ≈ at 50k tokens |
|---|---|---|
| stock block | ~104 (feed-forward) | ~5.2 GB |
| stock + KJ Chunk FeedForward (8) | ~86 (q\|k\|v during attention) | ~4.3 GB |
| this node, 14 groups, recompute, chunked FF, output layer stock | ~43 (output layer) | ~2.2 GB |
| same, output layer `chunked norm` | ~32 (output layer) / ~30 (blocks) + ~0.2 GB | ~1.8 GB |
| same, output layer `+ head` | ~30 (blocks) + ~0.2 GB | ~1.7 GB |
| 7 groups (+ head) | ~34 + ~0.2 GB | ~1.9 GB |
| 28 groups (+ head) | ~27 + ~0.2 GB | ~1.6 GB |

What remains at the peak: the residual stream (10.75 KB), the gathered attention output (14.3 KB), and
one head group's q|k|v plus its int8 copy. The feed-forward phase is lower (~11 KB/token + the
~0.38 GB chunk workspace).

## Measured

RTX 3060 Laptop (6 GB), 32 GB RAM, Windows, ComfyUI 0.45 with Dynamic VRAM, MiniMax H3 Ref2VA int8
ConvRot (pruned) + turbo LoRA, comfy kitchen attention, one reference image, er_sde / beta, seed fixed.

| Clip | Tokens | Without the node | With the node |
|---|---|---|---|
| 6 s, 1344×768 | 52.7k | 273 s/step, spills to system memory | 118 s/step, no spill |
| 10 s, 1344×768 | 78.2k | – | 215 s/step, dedicated VRAM ~88% |
| 15 s, 1344×768 (sysmem fallback off) | 113.9k | – | completes, ~400 s/step, dedicated VRAM ~89% |
| 3 s, 1920×1088 | 49.8k | – | 104 s/step |

- The 6 s clip came out byte-identical with and without the node (same file hash, video and audio).
- `verify` on GPU: attention max |diff| 0; output layer `chunked norm` max |diff| 0 (video and audio);
  output layer `+ head` max |diff| 1.9e-4 (video), 0 (audio).
- Before the output layer was chunked, 13 s and 15 s ran all 50 blocks and then stopped in the stock
  output layer.
- Step time follows the token count, not how the tokens were obtained: 3 s at 2 MP costs about the
  same as 6 s at 1 MP.

Dedicated VRAM in Task Manager stayed around 88–89% with the node from 3 s to 15 s (Dynamic VRAM keeps
filling part of the freed space with weights); without it, the same 6 s clip sat at 99% and spilled.
"Shared GPU memory" is not a spill indicator with Dynamic VRAM: it includes the pinned system RAM used
for weight streaming (up to 40% of RAM on Windows).

## Weight formats

| Format | q\|k\|v path |
|---|---|
| int8 tensorwise / per-channel / **ConvRot** (comfy-kitchen `TensorWiseINT8Layout`) | rows sliced, full saving |
| bf16 / fp16 / fp32, and any weight ComfyUI dequantizes before the matmul (e.g. LoRA applied on the fly) | rows sliced, full saving |
| anything else (W4A8/W6A8, NVFP4, FP8, …) | one full projection, then per-group attention: correct, **no** q\|k\|v saving; logged once as a warning |

The `qkv_proj` weight is fetched once per block through the module's own forward (Dynamic VRAM, LoRA,
quantization all unchanged) and reused for every group and chunk. `out_proj`, `fc1`, `fc2` are called
per chunk through their own forward (the same way KJ Chunk FeedForward calls them).

## Wiring

`Load Diffusion Model → (LoRAs) → … → MiniMax H3 Head-Group QKV → (Model Attention Backend) → sampler`

- **KJ Chunk FeedForward** is not needed. It may stay in the chain: it only splits inputs larger than its
  own `seq_threshold`, so with `chunk_tokens` at or below that it does nothing.
- KJ **Low VRAM Attention** / **Mem Eff Sage Attention Patch** replace the same attention forward. If one
  of them comes before this node, this node's forward replaces it (logged).
- Model Attention Backend (comfy kitchen / pytorch) and Model Sparse Attention: the per-group attention
  call goes through the same `optimized_attention` dispatch as stock, so the selected backend is used;
  sparse steps keep using the sparse producer (stock path for that step).
- Context windows: unaffected (works per window).
- Zironic **H3 Memory Optimization** replaces the same block and attention forwards: use one or the other.

## Cost

- `head_groups` smaller q|k|v matmuls instead of one (same total FLOPs).
- recompute: RMS-norm + modulation + int8 activation quantization of `h` once per group instead of
  once per block (memory-bound, small next to the matmuls).
- More, smaller matmuls for `out_proj` and the MLP (13 chunks at 50k tokens with 4096).
- Dynamic VRAM: the block's weights are fetched once per block by ComfyUI's block prefetch and stay
  available for every chunk call, so chunking does not re-transfer weights over PCIe. A LoRA'd weight
  that got a VRAM slot is patched once and then reused; one that got no slot is re-patched on the GPU
  per call (as with KJ Chunk FeedForward). Larger `chunk_tokens` means fewer calls.

## Tested

On CPU, against the real MiniMax H3 `Attention` / `DiTBlock` code of ComfyUI v0.45.0 and of current
master (comfy-kitchen 0.2.41), outputs were **bit-identical** to the stock forward for:

- bf16 weights, 2 / 3 / 4 / 8 groups (also uneven group sizes)
- int8 ConvRot weights loaded through ComfyUI's `MixedPrecisionOps` (the real int8 load path), for
  q|k|v alone and for a **fully int8 block** (qkv, out_proj, fc1, fc2), in every combination of
  `block_input` × `chunk_feed_forward`, 7 and 14 groups, chunk 64 and 256
- int8 weights with a runtime LoRA patch (`weight_function`)
- modulation segment borders falling inside chunks
- the unsliceable-format fallback, `verify` mode
- KJ Chunk FeedForward's patch left on the MLP underneath
- the node's `apply()` on a `ModelPatcher`, `patch_model()` / `unpatch_model()`
- each group's q|k|v is freed once the attention backend takes it (as in the stock forward)
- the output layer in both `final_layer` modes, with and without PDD heads, an empty audio stream
- denoise masks (per-token modulation rows, e.g. `SetLatentNoiseMask`) in the blocks and the output
  layer. The previous version stopped with a shape error here.

On GPU (RTX 3060 Laptop): `verify` reported max |diff| 0 for the attention at 52k tokens, and a 6 s
clip came out byte-identical with and without the node (video and audio streams).

Only exception: 1-row chunks with bf16 weights (CPU matmul kernel switch, rounding level); not reachable
from the node (minimum 256).

On GPU, `verify` also reported max |diff| 0 for the output layer in `chunked norm` mode (37k video rows,
several chunks). Not yet tested on GPU: the sparse attention path. ComfyUI's allocation recorder logged
up to two graph breaks in some runs with the node (more with `verify` on) and none in others; the output
was unaffected.

## Related projects

Other work on H3 memory and speed, each with its own approach:

- [Zironic/H3-Optimizations](https://github.com/Zironic/H3-Optimizations): token-chunked q|k|v
  streaming into int8 carriers, chunked MLP and output layer, sparse attention backends.
- [KJNodes](https://github.com/kijai/ComfyUI-KJNodes): MiniMax H3 Chunk FeedForward and Low VRAM
  Attention.
- [star7code/minimax-h3-chunk-star7](https://github.com/star7code/minimax-h3-chunk-star7): chunked H3
  inference.

## Console

```
[H3 HeadGroupQKV] patched 50 blocks, head groups [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], block input: recompute (lowest VRAM), chunked feed-forward: True, chunk 4096, final layer: chunked norm (bit-exact)
[H3 HeadGroupQKV] 52430 tokens, 14 head groups, q|k|v via int8 rows (ConvRot), h recomputed in 4096-token chunks, out_proj in token chunks
[H3 HeadGroupQKV] 52430 tokens, feed-forward in 4096-token chunks
[H3 HeadGroupQKV] final layer: norm (output head in one call) in token chunks
```

## Credits

My contribution towards this node was something like this: I asked Claude "What if?" and he did the
rest, and I was trying my best to act like I understood what he was saying. The code was written by
Claude (Anthropic) and tested on my machine.

## License

GPL-3.0, see [LICENSE](LICENSE). The node reproduces parts of ComfyUI's MiniMax H3 forward code
(ComfyUI is GPL-3.0).
