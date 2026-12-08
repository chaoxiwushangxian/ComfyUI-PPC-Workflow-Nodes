"""MiniMax H3 Head-Group QKV.

The stock H3 attention projects q|k|v for all 56 heads in one GEMM, so the fused
[tokens, 3 * 56 * 128] buffer is alive in full while attention runs. This patch
projects q|k|v one head group at a time from the qkv_proj weight rows that belong
to that group, runs attention for the group, writes its output into a [tokens,
56 * 128] buffer and drops the group's q|k|v before the next group. out_proj then
runs once on the gathered buffer, as in the stock forward.

Heads are independent and every qkv_proj output row is an independent dot product
with the same (per-row quantized, ConvRot-rotated) input, so the result matches the
stock forward. Only the peak q|k|v residency changes: ~1/groups of the full buffer.

Weight handling: the qkv_proj weight is fetched exactly as ComfyUI fetches it
(dynamic VRAM, LoRA patches, quantization) by running the module's own forward with
its final matmul (`_forward`) temporarily redirected to the group loop, so it is cast
once per block, not once per group. Row slicing is done for plain tensors and for
comfy-kitchen TensorWiseINT8Layout (int8 tensorwise / per-channel / ConvRot). Any
other weight format falls back to one full projection (correct, no memory saving)
and logs it once.
"""
import dataclasses
import logging
import types

import torch

import comfy.model_management as mm
import comfy.ops
import comfy.quant_ops
from comfy.ldm.modules.attention import optimized_attention

try:
    from comfy.ldm.modules.attention import AttentionTensorContainer
except ImportError:  # older ComfyUI
    AttentionTensorContainer = None

try:
    from comfy.quant_ops import QuantizedTensor
except ImportError:
    QuantizedTensor = None

from comfy.ldm.minimax.model import Attention as _H3Attention, _mod_scale_shift, _mod_gate

try:
    from comfy.ldm.minimax.model import MiniMaxH3Model as _H3Model
except ImportError:
    _H3Model = None

try:
    from comfy.ldm.minimax.model import FinalLayer as _H3FinalLayer
except ImportError:
    _H3FinalLayer = None

try:
    from comfy.ldm.minimax.model import _pdd_head
except ImportError:
    _pdd_head = None

LOG = "[H3 HeadGroupQKV]"
_INT8_LAYOUT = "TensorWiseINT8Layout"


def _is_quantized(t):
    return QuantizedTensor is not None and isinstance(t, QuantizedTensor)


def _slice_rows(weight, bias, ranges):
    """Rows `ranges` ([(start, stop), ...]) of a [N, K] linear weight, concatenated in order.
    Returns (weight, bias, path) or None when the format can't be sliced safely."""
    if _is_quantized(weight):
        if weight._layout_cls != _INT8_LAYOUT:
            return None
        p = weight._params
        if getattr(p, "transposed", False) or getattr(p, "tiled", False):
            return None
        q = weight._qdata
        n = p.orig_shape[0]
        if q.ndim != 2 or q.shape[0] != n:
            return None
        s = p.scale
        if s.numel() == 1:
            s_rows = s
        elif s.shape[0] == n:  # per-output-channel scale ([N] or [N, 1])
            s_rows = torch.cat([s[a:b] for a, b in ranges], dim=0)
        else:
            return None
        q_rows = torch.cat([q[a:b] for a, b in ranges], dim=0)
        params = dataclasses.replace(p, scale=s_rows, orig_shape=(q_rows.shape[0], p.orig_shape[1]))
        w = QuantizedTensor(q_rows, weight._layout_cls, params)
        path = "int8 rows" + (" (ConvRot)" if getattr(p, "convrot", False) else "")
    elif isinstance(weight, torch.Tensor) and weight.ndim == 2:
        w = torch.cat([weight[a:b] for a, b in ranges], dim=0)
        path = f"{weight.dtype} rows"
    else:
        return None
    b = None if bias is None else torch.cat([bias[a:b] for a, b in ranges], dim=0)
    return w, b, path


def _with_cast_weight(lin, x, fn):
    """Run fn(input, weight, bias) with qkv_proj's weight as ComfyUI would hand it to the matmul."""
    if callable(getattr(type(lin), "_forward", None)):
        # MixedPrecisionOps.Linear: forward() does all casting / LoRA / quantization
        # handling and ends in self._forward(input, weight, bias).
        def hook(inp, weight, bias):
            fn(inp, weight, bias)
            return inp.new_empty(0)
        lin._forward = hook
        try:
            lin(x)
        finally:
            del lin._forward
        return
    if hasattr(comfy.ops, "run_every_op"):
        comfy.ops.run_every_op()
    if (getattr(lin, "comfy_cast_weights", False) or len(getattr(lin, "weight_function", [])) > 0
            or len(getattr(lin, "bias_function", [])) > 0):
        with comfy.ops.CastBiasWeightContext(lin, x, offloadable=True) as (weight, bias):
            fn(x, weight, bias)
    else:
        fn(x, lin.weight, lin.bias)


def _group_attention(attn, qkv, g, s, rope_freqs, transformer_options):
    """The stock H3 Attention.forward from the q/k/v split on, for g heads. Returns [s, g * head_dim].
    qkv is a list [q, k, v] that is emptied here, so (as in the stock forward) only the attention
    containers hold the group's q|k|v and the backend can free it before its kernel runs."""
    q, k, v = qkv
    qkv.clear()
    d = attn.head_dim
    v = v.view(s, g, d)
    if rope_freqs is not None:
        q = q.view(1, s, g, d)
        k = k.view(1, s, g, d)
        qw = mm.cast_to(attn.q_norm.weight, device=q.device)
        kw = mm.cast_to(attn.k_norm.weight, device=q.device)
        rot = rope_freqs.shape[-3] * 2
        if mm.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(
                q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(
                q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        q = q[0]
        k = k[0]
    else:
        q = attn.q_norm(q.view(s, g, d))
        k = attn.k_norm(k.view(s, g, d))
    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    if AttentionTensorContainer is not None:
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
    kwargs = {}
    if getattr(attn, "comfy_attention", None) is not None:
        kwargs["preferred_attention"] = attn.comfy_attention
    out = optimized_attention(q, k, v, g, mask=None, skip_reshape=True,
                              transformer_options=transformer_options, **kwargs)
    return out.squeeze(0)


class _Patch:
    def __init__(self, head_groups, verify, chunk_tokens=4096):
        self.head_groups = head_groups
        self.verify = verify
        self.chunk_tokens = chunk_tokens
        self.logged = set()
        self.verified = False
        self.verified_final = False

    def log_once(self, key, msg, level=logging.INFO):
        if key not in self.logged:
            self.logged.add(key)
            logging.log(level, f"{LOG} {msg}")


def _head_groups(heads, n):
    n = max(1, min(n, heads))
    groups, hs = [], 0
    for i in range(n):
        he = hs + heads // n + (1 if i < heads % n else 0)
        groups.append((hs, he))
        hs = he
    return groups


class _LazyBlockInput:
    """The block's normed + modulated attention input h, recomputed on demand from the residual
    stream x instead of being stored for the whole sequence. x is not modified until attention
    returns (the block adds the gated attention output afterwards), and the norm and modulation
    are per row, so any row range gives exactly the rows of the stock h."""
    __slots__ = ("x", "norm", "shift", "scale", "segments", "chunk", "defer_out_proj")

    def __init__(self, x, norm, shift, scale, segments, chunk, defer_out_proj=False):
        self.x, self.norm, self.shift, self.scale, self.segments, self.chunk = x, norm, shift, scale, segments, chunk
        self.defer_out_proj = defer_out_proj

    @property
    def tokens(self):
        return self.x.shape[0]

    def rows(self, c0, c1):
        h = self.norm(self.x[c0:c1])
        return _mod_scale_shift(h, self.shift, self.scale, _local_segments(self.segments, c0, c1))

    def materialize(self):
        return _mod_scale_shift(self.norm(self.x), self.shift, self.scale, self.segments)


_MIN_TAIL = 256


def _chunk_bounds(s, chunk):
    """Row ranges of at most `chunk` rows. A tail shorter than _MIN_TAIL rows is merged into the
    previous chunk: GPU int8 GEMMs switch to a different kernel for very few rows (GEMV for 1-2 rows,
    SM75 fused kernels up to 128), and every chunk should run the same kernel as the full-length call."""
    chunk = max(1, min(chunk, s))
    bounds = [(c0, min(s, c0 + chunk)) for c0 in range(0, s, chunk)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < _MIN_TAIL:
        bounds[-2:] = [(bounds[-2][0], s)]
    return bounds


class _HandOver(list):
    """[h] handed to the attention so it can drop the only reference to h early."""
    defer_out_proj = False


class _DeferredOut:
    """Attention result before out_proj: the block runs out_proj + the gated residual add per row chunk."""
    __slots__ = ("out",)

    def __init__(self, out):
        self.out = out


def _qkv_ranges(hs, he, d, inner):
    return [(hs * d, he * d), (inner + hs * d, inner + he * d), (2 * inner + hs * d, 2 * inner + he * d)]


def make_attn_forward(patch):
    def attend_groups(self, groups, s, project, rope_freqs, transformer_options, state):
        """project(hs, he) -> (q, k, v) for those heads. Fills state["out"] [s, heads * head_dim]."""
        d, inner = self.head_dim, self.heads * self.head_dim
        for hs, he in groups:
            qkv = list(project(hs, he))
            o = _group_attention(self, qkv, he - hs, s, rope_freqs, transformer_options)
            del qkv
            if state["out"] is None:
                state["out"] = torch.empty((s, inner), dtype=o.dtype, device=o.device)
            state["out"][:, hs * d:he * d] = o
            del o

    def run_stored(self, h, weight, bias, groups, rope_freqs, transformer_options, state):
        """h is a full tensor: project each group from it."""
        s, d, inner = h.shape[0], self.head_dim, self.heads * self.head_dim
        full = {}

        def project(hs, he):
            g = he - hs
            if "t" not in full:
                sliced = _slice_rows(weight, bias, _qkv_ranges(hs, he, d, inner))
                if sliced is not None:
                    w, b, state["path"] = sliced
                    qkv = torch.nn.functional.linear(h, w, b)
                    del w, b
                    return qkv.split(g * d, dim=-1)  # views keep the group buffer alive until attention consumes them
                layout = getattr(weight, "_layout_cls", type(weight).__name__)
                patch.log_once(("fallback", layout), f"weight format {layout} can't be row-sliced; projecting q|k|v "
                               f"in full (correct, but no VRAM saving)", logging.WARNING)
                state["path"] = f"full projection ({layout})"
                full["t"] = torch.nn.functional.linear(h, weight, bias)
            t = full["t"]
            return (t[:, hs * d:he * d], t[:, inner + hs * d:inner + he * d], t[:, 2 * inner + hs * d:2 * inner + he * d])

        attend_groups(self, groups, s, project, rope_freqs, transformer_options, state)

    def forward(self, x, rope_freqs=None, transformer_options={}):
        defer = getattr(x, "defer_out_proj", False)
        if isinstance(x, list):  # block patch hands over the only reference to h
            x = x.pop()
        lazy = isinstance(x, _LazyBlockInput)
        s = x.tokens if lazy else x.shape[0]
        heads, d = self.heads, self.head_dim
        inner = heads * d
        groups = _head_groups(heads, patch.head_groups)
        state = {"out": None, "path": None}

        reference = None
        if patch.verify and not patch.verified:
            h_ref = x.materialize() if lazy else x
            reference = _H3Attention.forward(self, h_ref, rope_freqs=rope_freqs, transformer_options=transformer_options)
            del h_ref

        if lazy:
            bounds = _chunk_bounds(s, x.chunk)
            chunk = bounds[0][1] - bounds[0][0]
            probe = x.rows(*bounds[0])  # also the first chunk of every group
            done = {"ok": False}

            def run_lazy(inp, weight, bias):
                # inp must be our probe untouched (no AWQ pre-scale, no input quantization) to reuse the
                # cast weight on recomputed rows; otherwise fall back to a stored h.
                if inp is not probe or _slice_rows(weight, bias, _qkv_ranges(0, 1, d, inner)) is None:
                    return

                def project(hs, he):
                    g = he - hs
                    w, b, state["path"] = _slice_rows(weight, bias, _qkv_ranges(hs, he, d, inner))
                    qkv = None
                    for c0, c1 in bounds:
                        hc = probe if c0 == 0 else x.rows(c0, c1)
                        y = torch.nn.functional.linear(hc, w, b)
                        del hc
                        if qkv is None:
                            qkv = torch.empty((s, y.shape[1]), dtype=y.dtype, device=y.device)
                        qkv[c0:c1] = y
                        del y
                    del w, b
                    return qkv.split(g * d, dim=-1)

                attend_groups(self, groups, s, project, rope_freqs, transformer_options, state)
                done["ok"] = True

            _with_cast_weight(self.qkv_proj, probe, run_lazy)
            del probe
            if done["ok"]:
                state["path"] = f"{state['path']}, h recomputed in {chunk}-token chunks"
            else:
                patch.log_once(("lazy_fallback",), "this weight format / input path can't recompute h per chunk; "
                               "storing h for this layer type instead", logging.WARNING)
                x = x.materialize()
                lazy = False
                state["out"] = None

        if not lazy:
            _with_cast_weight(self.qkv_proj, x,
                              lambda inp, weight, bias: run_stored(self, inp, weight, bias, groups, rope_freqs,
                                                                   transformer_options, state))
        del x
        out = state["out"]
        state["out"] = None
        if defer and reference is None:
            patch.log_once(("path", s), f"{s} tokens, {len(groups)} head groups, q|k|v via {state['path']}, "
                                        f"out_proj in token chunks")
            return _DeferredOut(out)
        patch.log_once(("path", s), f"{s} tokens, {len(groups)} head groups, q|k|v via {state['path']}")
        result = self.out_proj(out)
        del out

        if reference is not None:
            patch.verified = True
            diff = (result.float() - reference.float()).abs()
            ref_mag = reference.float().abs().mean().clamp_min(1e-12)
            logging.info(f"{LOG} verify (first block call, {s} tokens): max |diff| {diff.max().item():.3e}, "
                         f"mean |diff| {diff.mean().item():.3e}, mean |ref| {ref_mag.item():.3e}")
            del reference, diff
        return result

    return forward


def _slice_row(row, a, s0, s1):
    """A segment's modulation row for absolute rows s0:s1 of a segment starting at a. The row is a mod-row
    index, or (with a denoise mask) a per-token index tensor that has to be cut to the same rows."""
    if torch.is_tensor(row) and row.ndim > 0:
        return row[s0 - a:s1 - a]
    return row


def _local_segments(segments, c0, c1):
    out = []
    for a, b, row in segments:
        if a < c1 and b > c0:
            s0, s1 = max(a, c0), min(b, c1)
            out.append((s0 - c0, s1 - c0, _slice_row(row, a, s0, s1)))
    return out


def make_block_forward(patch, mode, chunk_ff):
    def block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        # Stock DiTBlock.forward except:
        #   attention input h  - "recompute": never stored, the attention rebuilds row chunks of it from x
        #                      - "release":   handed over so the attention can drop it after the last group
        #                      - None:        stock
        #   out_proj           - recompute / release: run per row chunk together with the gated residual add,
        #                        so the full projected attention output is never stored
        #   feed-forward       - chunk_ff: norm2 + modulation + MLP + gated residual add run per row chunk,
        #                        written straight back into x, so the full MLP input and output are never stored
        # Every step involved is per row (RMSNorm, modulation, per-row int8 activation quantization), so the
        # chunked rows are exactly the stock rows.
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        s = x.shape[0]
        if attention is None and mode is not None:
            if mode == "recompute":
                h = _LazyBlockInput(x, self.norm1, shift_msa, scale_msa, mod_segments, patch.chunk_tokens,
                                    defer_out_proj=True)
            else:
                h = _HandOver([_mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)])
                h.defer_out_proj = True
            res = self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
            del h
        else:
            h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
            res = (self.attn if attention is None else attention)(h, rope_freqs=rope_freqs,
                                                                  transformer_options=transformer_options)
            del h

        if isinstance(res, _DeferredOut):
            out = res.out
            res.out = None
            del res
            for c0, c1 in _chunk_bounds(s, patch.chunk_tokens):
                y = self.attn.out_proj(out[c0:c1])
                _mod_gate(x[c0:c1], gate_msa, y, _local_segments(mod_segments, c0, c1))  # in place on x
                del y
            del out
        else:
            x = _mod_gate(x, gate_msa, res, mod_segments)
            del res

        if not chunk_ff:
            h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
            return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)

        bounds = _chunk_bounds(s, patch.chunk_tokens)
        for c0, c1 in bounds:
            xc = x[c0:c1]
            local = _local_segments(mod_segments, c0, c1)
            h = _mod_scale_shift(self.norm2(xc), shift_mlp, scale_mlp, local)
            y = self.mlp(h)
            del h
            _mod_gate(xc, gate_mlp, y, local)  # in place on these rows of x
            del y, xc
        patch.log_once(("ff", s), f"{s} tokens, feed-forward in {bounds[0][1] - bounds[0][0]}-token chunks")
        return x

    return block_forward


def make_final_forward(patch, chunk_head):
    def final_forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        # Stock FinalLayer.forward except that _modulate (RMSNorm + modulation + cast to fp32, all per row) runs
        # per row chunk. Exact mode writes the chunks into one fp32 buffer and runs the output head once, as stock.
        # chunk_head also runs the output head per chunk, so the fp32 copy of the sequence is never built.
        shift, scale = self.adaln_proj(t_emb)
        n = self.pdd_steps
        start = stop = None
        if n > 1:
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)

        reference = None
        if patch.verify and not patch.verified_final:
            reference = _H3FinalLayer.forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)

        def head_out(head, h, grid):
            return head(h) if n == 1 else _pdd_head(head, h, grid, start, stop)

        out = []
        for head, seg, grid in zip((self.video_out, self.audio_out), (video_seg, audio_seg), grids):
            a, b, row = seg
            if b <= a:  # empty stream: nothing to chunk
                out.append(head_out(head, self._modulate(x, shift, scale, seg), grid))
                continue
            res = None
            for c0, c1 in _chunk_bounds(b - a, patch.chunk_tokens):
                hc = self._modulate(x, shift, scale, (a + c0, a + c1, _slice_row(row, a, a + c0, a + c1)))
                if chunk_head:
                    hc = head_out(head, hc, grid)
                if res is None:
                    res = torch.empty((b - a, hc.shape[1]), dtype=hc.dtype, device=hc.device)
                res[c0:c1] = hc
                del hc
            if not chunk_head:
                res = head_out(head, res, grid)
            out.append(res)
            del res

        what = "norm + output head" if chunk_head else "norm (output head in one call)"
        patch.log_once(("final", x.shape[0]), f"final layer: {what} in token chunks")
        if reference is not None:
            patch.verified_final = True
            for name, r, o in zip(("video", "audio"), reference, out):
                if r.numel() == 0:
                    continue
                diff = (o.float() - r.float()).abs()
                logging.info(f"{LOG} verify final layer ({name}, {r.shape[0]} rows): max |diff| {diff.max().item():.3e}, "
                             f"mean |diff| {diff.mean().item():.3e}, mean |ref| {r.float().abs().mean().item():.3e}")
            del reference
        return out

    return final_forward


_FINAL_MODES = {
    "chunked norm (bit-exact)": False,
    "chunked norm + head (lowest VRAM)": True,
    "stock": None,
}

_BLOCK_MODES = {
    "recompute (lowest VRAM)": "recompute",
    "release early": "release",
    "keep (stock)": None,
}


class MiniMaxH3HeadGroupQKV:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "head_groups": ("INT", {"default": 14, "min": 1, "max": 56, "step": 1,
                                    "tooltip": "Number of head groups q|k|v are projected and attended in. "
                                               "Divisors of 56 (2, 4, 7, 8, 14, 28, 56) give equal groups. "
                                               "14 = 4 heads per group."}),
            "block_input": (list(_BLOCK_MODES.keys()), {"default": "recompute (lowest VRAM)",
                            "tooltip": "How the attention input h is handled. recompute: never stored for the whole "
                                       "sequence, rebuilt per token chunk for each head group. release early: stored, "
                                       "freed after the last group. keep: stock. recompute and release also run out_proj "
                                       "+ the residual add per token chunk."}),
            "chunk_feed_forward": ("BOOLEAN", {"default": True,
                                   "tooltip": "Run the block's feed-forward half (norm, modulation, MLP, residual add) "
                                              "per token chunk, writing straight back into the residual stream. "
                                              "Replaces KJ Chunk FeedForward. That node may stay in the chain: it only splits chunks "
                                              "larger than its own seq_threshold, so with chunk_tokens at or below it, it does nothing."}),
            "chunk_tokens": ("INT", {"default": 4096, "min": 256, "max": 262144, "step": 256,
                                     "tooltip": "Token rows per chunk for the recomputed h, out_proj and the feed-forward. "
                                                "The feed-forward chunk needs ~93 KB per row (~0.38 GB at 4096). "
                                                "Larger = fewer, larger matmuls; smaller = less VRAM."}),
            "verify": ("BOOLEAN", {"default": False,
                                   "tooltip": "On the first attention call (and the first final-layer call), also run the "
                                              "stock code and log the difference. Needs the stock peak memory once and "
                                              "keeps that memory reserved for the run: test on a short clip only."}),
            "final_layer": (list(_FINAL_MODES.keys()), {"default": "chunked norm (bit-exact)",
                            "tooltip": "The output layer after the last block normalizes the whole sequence and makes an "
                                       "fp32 copy of it (~43 KB per token at its peak, above the patched blocks). "
                                       "chunked norm: per token chunk into one fp32 buffer, output head in one call as "
                                       "stock (~32 KB per token, bit-exact). + head: the output head per chunk too "
                                       "(~11 KB per token); fp32 matmuls of different sizes may round differently on "
                                       "GPU, check with verify. stock: unchanged."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "model/patch/minimax"
    DESCRIPTION = ("Low-VRAM MiniMax H3 blocks: q|k|v per head group (the full q|k|v buffer is never built), the "
                   "attention input rebuilt per chunk instead of stored, out_proj and the feed-forward run per token "
                   "chunk. Same math as stock.")

    def apply(self, model, head_groups, block_input, chunk_feed_forward, chunk_tokens, verify,
              final_layer="chunked norm (bit-exact)"):
        m = model.clone()
        dm = m.get_model_object("diffusion_model")
        if (_H3Model is not None and not isinstance(dm, _H3Model)) or not hasattr(dm, "blocks") \
                or not hasattr(dm.blocks[0], "attn") or not hasattr(dm.blocks[0].attn, "qkv_proj"):
            raise ValueError("MiniMax H3 Head-Group QKV: the connected MODEL is not a MiniMax H3 model.")

        patch = _Patch(max(1, head_groups), verify, chunk_tokens)
        fwd = make_attn_forward(patch)
        mode = _BLOCK_MODES.get(block_input)
        bfwd = make_block_forward(patch, mode, chunk_feed_forward) if (mode is not None or chunk_feed_forward) else None
        replaced = 0
        for idx, block in enumerate(dm.blocks):
            key = f"diffusion_model.blocks.{idx}.attn.forward"
            if key in m.object_patches:
                replaced += 1
            m.add_object_patch(key, types.MethodType(fwd, block.attn))
            if bfwd is not None:
                m.add_object_patch(f"diffusion_model.blocks.{idx}.forward", types.MethodType(bfwd, block))
        final_mode = _FINAL_MODES.get(final_layer)
        fl = getattr(dm, "final_layer", None)
        final_note = "stock"
        if final_mode is not None:
            usable = (_H3FinalLayer is not None and isinstance(fl, _H3FinalLayer) and hasattr(fl, "_modulate")
                      and (_pdd_head is not None or fl.pdd_steps == 1))
            if usable:
                m.add_object_patch("diffusion_model.final_layer.forward",
                                   types.MethodType(make_final_forward(patch, final_mode), fl))
                final_note = final_layer
            else:
                final_note = "stock (this model's output layer is not the expected MiniMax H3 FinalLayer)"
                logging.warning(f"{LOG} final layer left stock: not the expected MiniMax H3 FinalLayer")
        if replaced:
            logging.info(f"{LOG} replaced an existing attention forward patch on {replaced} blocks "
                         f"(e.g. KJ Low VRAM Attention / Mem Eff Sage); this node's attention forward is used.")
        groups = _head_groups(dm.blocks[0].attn.heads, patch.head_groups)
        logging.info(f"{LOG} patched {len(dm.blocks)} blocks, head groups {[b - a for a, b in groups]}, "
                     f"block input: {block_input}, chunked feed-forward: {chunk_feed_forward}, chunk {chunk_tokens}, "
                     f"final layer: {final_note}")
        return (m,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3HeadGroupQKV": MiniMaxH3HeadGroupQKV}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3HeadGroupQKV": "MiniMax H3 Head-Group QKV (Low VRAM)"}
