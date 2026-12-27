"""Build a native grouped-attention route for a verified H3 A/B layout."""
from contextvars import ContextVar
from dataclasses import dataclass
from types import FunctionType, MethodType

import torch
from torch.nn.functional import scaled_dot_product_attention
from .speaker_route import speaker_rows


@dataclass(frozen=True)
class PackedRange:
    start: int
    stop: int
    scope: tuple[tuple[int, int], ...]


def _sealed_rows(layout, roles, rows):
    """Shared tokens must not relay either private stream across blocks."""
    if len(roles) != 2:
        raise ValueError("Isolation requires two references")
    refs = [(a, b) for a, b, kind in layout.segments if kind == "ref_audio"]
    private = [(a, b, role) for (a, b), role in zip(refs, roles)]
    for start, stop, excluded in rows:
        for ref, role in zip(refs, roles):
            if ref not in excluded:
                private.append((start, stop, role))
    private.sort()
    denied = {role: tuple((a, b) for a, b, owner in private if owner != role)
              for role in (None, *roles)}
    cursor = 0
    for start, stop, role in private:
        if not cursor <= start < stop <= layout.seq_len:
            raise ValueError("Invalid private attention spans")
        if start > cursor:
            yield cursor, start, denied[None]
        yield start, stop, denied[role]
        cursor = stop
    if cursor < layout.seq_len:
        yield cursor, layout.seq_len, denied[None]


def _owner_read_rows(layout, rows):
    """Only a speaking owner's target rows can directly read a reference.

    Reference queries keep their own source stream. Other modalities still
    see the entire generated audio, including previous and upcoming turns.
    This limits direct reads only, not all multi-layer information flow.
    """
    refs = tuple((a, b) for a, b, kind in layout.segments if kind == "ref_audio")
    pieces = list(rows)
    for a, b in refs:
        outside = tuple((lo, hi) for lo, hi in ((0, a), (b, layout.seq_len)) if lo < hi)
        pieces.append((a, b, outside))
    cursor = 0
    for a, b, excluded in sorted(pieces):
        if not cursor <= a < b <= layout.seq_len:
            raise ValueError("Invalid reference or target interval")
        if cursor < a:
            yield cursor, a, refs
        yield a, b, excluded
        cursor = b
    if cursor < layout.seq_len:
        yield cursor, layout.seq_len, refs


def _preserve_shared(route, layout, windows, roles):
    """Preserve original 64/128-row Q quantization neighborhoods for shared outputs.

    Removing another speaker from a mixed group can shift the tile boundary
    of all following video queries. Gather the old whole tiles touching shared
    outputs, but only scatter the shared rows from this pass.
    """
    shared = tuple((a, b) for a, b, kind in layout.segments if kind == "ref_audio")
    if len(roles) == 2:
        return
    if roles:
        old = build_speaker_attention(layout, windows, roles, owner_reads_only=True)
        original = old.queries[shared]
    else:
        original = [PackedRange(0, layout.seq_len, ())]
    targets = route.queries.get(shared, ())
    if not targets:
        return
    source = []
    size = 0
    for item in original:
        source.append((item.start, item.stop, size))
        size += item.stop - item.start
    tiles, offsets = [], []
    for item in targets:
        start, = [offset + item.start - a for a, b, offset in source
                  if a <= item.start < item.stop <= b]
        lo = (start // 128) * 128
        hi = min(size, ((start + item.stop - item.start + 127) // 128) * 128)
        if not tiles or lo > tiles[-1][1]:
            tiles.append([lo, hi])
        else:
            tiles[-1][1] = max(tiles[-1][1], hi)
        offsets.append(sum(b - a for a, b in tiles[:-1]) + start - tiles[-1][0])
    parts = []
    for lo, hi in tiles:
        for a, b, offset in source:
            left = max(a, a + lo - offset)
            right = min(b, a + hi - offset)
            if left < right:
                if parts and parts[-1][1] == left:
                    parts[-1] = (parts[-1][0], right)
                else:
                    parts.append((left, right))
    route.shared_gather[shared] = (parts, offsets)


def build_speaker_attention(layout, windows, ordered_reference_roles, *, head_tile=4, seal_references=False,
                            voice_weights=(1, 1), owner_reads_only=False, separate_turns=False):
    audio_times = layout.signature[-1]
    if separate_turns and (seal_references or bool(ordered_reference_roles) != owner_reads_only):
        raise ValueError("Separate turns need owner-only reads for each supplied reference")
    if separate_turns and not ordered_reference_roles and voice_weights != (1, 1):
        raise ValueError("Cannot weight absent references")
    blocked_rows = speaker_rows(layout.segments, audio_times, windows, ordered_reference_roles,
                                separate_turns=separate_turns)
    if owner_reads_only:
        if seal_references:
            raise ValueError("Choose only one reference control")
        blocked_rows = _owner_read_rows(layout, blocked_rows)
    elif seal_references:
        blocked_rows = _sealed_rows(layout, ordered_reference_roles, blocked_rows)
    spans = []
    matrix_end = layout.seq_len
    cursor = 0
    unrestricted = ()
    for start, stop, excluded in blocked_rows:
        if start > cursor:
            spans.append(PackedRange(cursor, start, unrestricted))
        spans.append(PackedRange(start, stop, excluded))
        cursor = stop
    if cursor < matrix_end:
        spans.append(PackedRange(cursor, matrix_end, unrestricted))

    route = SpeakerAttention(spans, layout, head_tile)
    route.separate_turns = separate_turns
    for span in spans:
        excluded = span.scope
        route.queries.setdefault(excluded, []).append(span)
        if excluded in route.allowed:
            continue
        allowed = []
        cursor = 0
        for lo, hi in excluded:
            if cursor < lo:
                allowed.append((cursor, lo))
            cursor = hi
        if cursor < matrix_end:
            allowed.append((cursor, matrix_end))
        route.allowed[excluded] = allowed
    if separate_turns:
        _preserve_shared(route, layout, windows, ordered_reference_roles)
    if voice_weights != (1, 1):
        refs = [(lo, hi) for lo, hi, kind in layout.segments if kind == "ref_audio"]
        if separate_turns:
            # Derive the weighted scope from the actual audio query, including
            # the additional forbidden intervals. Never weight text or gaps.
            for idx, role in enumerate(ordered_reference_roles):
                scopes = {scope for _, _, scope in speaker_rows(
                    layout.segments, audio_times, windows, ordered_reference_roles, separate_turns=True)
                          if refs[idx] not in scope}
                if len(scopes) != 1:
                    raise ValueError("Missing or ambiguous owner scope")
                scope, = scopes
                route.allowed[scope].extend([refs[idx]] * (voice_weights[idx] - 1))
            return route
        if len(refs) == 1:
            # Owner-only routing is essential here. Otherwise text and video
            # also share the unrestricted scope and would inherit the boost.
            if not owner_reads_only or voice_weights[1] != 1:
                raise ValueError("A single reference must use owner-only reads and slot 1")
            if () not in route.allowed:
                raise ValueError("No owner audio rows for the reference")
            route.allowed[()].extend(refs * (voice_weights[0] - 1))
            return route
        if seal_references or len(refs) != 2:
            raise ValueError("Weighted attention needs unsealed references")
        # Only a speaking audio query excludes exactly the other reference.
        # Repeating post-RoPE K/V pairs adds log(weight) to the matching
        # softmax logits without allocating a dense bias or altering positions.
        for index, weight in enumerate(voice_weights):
            scope = (refs[1 - index],)
            if scope in route.allowed:
                route.allowed[scope].extend([refs[index]] * (weight - 1))
    return route


def minimax_sage_adapter(forward):
    """Bind a model-local copy of the supported KJNodes forward to a scoped kernel."""
    source = getattr(forward, "__func__", None)
    if (source is None or source.__name__ != "minimax_sageattn_forward"
            or source.__module__.rsplit(".", 1)[-1] != "ltxv_nodes"):
        return None
    kernel_name = "_sageattn_int8_fp8_nhd"
    kernel = source.__globals__.get(kernel_name)
    if kernel_name not in source.__code__.co_names or not callable(kernel):
        raise ValueError("Unsupported MiniMax H3 Sage kernel interface")

    dispatch = ContextVar("ppc_minimax_sage_dispatch")

    def route_nhd(qkv, dtype):
        return dispatch.get()(kernel, qkv, dtype)

    scope = {**source.__globals__, kernel_name: route_nhd}
    routed = FunctionType(source.__code__, scope, source.__name__, source.__defaults__, source.__closure__)
    routed.__kwdefaults__ = source.__kwdefaults__
    routed = MethodType(routed, forward.__self__)

    def invoke(handler, *args, **kwargs):
        token = dispatch.set(handler)
        try:
            return routed(*args, **kwargs)
        finally:
            dispatch.reset(token)

    return invoke


def _gather_rows(x, parts, tile):
    # In NHD tensors a partial head tile is strided. For wide multi-head
    # input a direct row copy uses one contiguous destination. Always own
    # the resulting buffer, even for the caller that mutates K in place.
    batch, _, heads, width = x.shape
    count = min(tile.stop, heads) - tile.start
    if not x.is_cuda or count == heads or width < 64:
        return torch.cat([x[:, a:b, tile] for a, b in parts], dim=1)
    dst = x.new_empty((batch, sum(b - a for a, b in parts), count, width))
    cursor = 0
    for a, b in parts:
        end = cursor + b - a
        dst[:, cursor:end].copy_(x[:, a:b, tile])
        cursor = end
    return dst


class SpeakerAttention:
    def __init__(self, spans, layout, head_tile):
        self.ranges = spans
        self.packed_signature = layout.signature, tuple(layout.segments)
        self.queries = {}
        self.allowed = {}
        self.head_tile = head_tile
        self.shared_gather = {}

    def __call__(self, _native, q, k, v, heads, *, mask=None, skip_reshape=False, kernel=None, **_):
        if (mask is not None or not skip_reshape or q.ndim != 4 or q.shape != k.shape
                or q.shape != v.shape or q.shape[1] != heads or q.shape[2] != self.ranges[-1].stop):
            raise ValueError('Incompatible H3 attention tensors or pre-existing mask')
        batch, _, rows, width = q.shape
        out = q.new_empty((batch, rows, heads, width))
        for head in range(0, heads, self.head_tile):
            end = min(heads, head + self.head_tile)
            for scope, queries in self.queries.items():
                intervals = self.allowed[scope]
                query = torch.cat([q[:, head:end, item.start:item.stop] for item in queries], dim=2)
                keys = torch.cat([k[:, head:end, lo:hi] for lo, hi in intervals], dim=2)
                values = torch.cat([v[:, head:end, lo:hi] for lo, hi in intervals], dim=2)
                attended = (scaled_dot_product_attention(query, keys, values)
                            if kernel is None else kernel(query, keys, values, end - head))
                if attended.shape != query.shape:
                    raise ValueError('The packed attention backend changed native head geometry')
                cursor = 0
                for item in queries:
                    next_row = cursor + item.stop - item.start
                    out[:, item.start:item.stop, head:end] = attended[:, :, cursor:next_row].transpose(1, 2)
                    cursor = next_row
        return out.flatten(2)

    def run_block(self, arguments, callbacks, *, compatible_delegate=None, on_routed=None):
        calls = 0

        def apply_route(*args, **kwargs):
            nonlocal calls
            result = self(*args, **kwargs)
            calls += 1
            if on_routed is not None:
                on_routed()
            return result

        result = self._run_block(arguments, callbacks, apply_route, compatible_delegate=compatible_delegate)
        if not calls:
            raise RuntimeError("The active H3 attention implementation bypassed the voice route")
        return result

    def _packed_sage(self, kernel, qkv, dtype):
        """Gather directly in NHD order. Never let a consuming kernel mutate the source K."""
        q, k, v = qkv
        qkv.clear()
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[1] != self.ranges[-1].stop:
            raise ValueError("Incompatible packed QKV")
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        for head in range(0, q.shape[2], self.head_tile):
            tile = slice(head, head + self.head_tile)
            for scope, group in self.queries.items():
                keys = self.allowed[scope]
                plan = self.shared_gather.get(scope)
                parts = plan[0] if plan else [(item.start, item.stop) for item in group]
                packed = [_gather_rows(q, parts, tile)]
                packed.extend(_gather_rows(x, keys, tile) for x in (k, v))
                shape = packed[0].shape
                result = kernel(packed, dtype)
                if result.shape != shape:
                    raise ValueError("Packed attention changed head geometry")
                cursor = 0
                for i, item in enumerate(group):
                    if plan:
                        cursor = plan[1][i]
                    end = cursor + item.stop - item.start
                    out[:, item.start:item.stop, tile] = result[:, cursor:end]
                    cursor = end
                del result, packed
        return out

    def run_sage_block(self, arguments, callbacks, sage, *, on_routed=None):
        layout = arguments["layout"]
        if (layout.signature, tuple(layout.segments)) != self.packed_signature:
            raise ValueError("The attention route was built for another packed layout")
        if arguments.get("attention") is not None:
            raise ValueError("An existing H3 block attention replacement needs explicit composition")
        if arguments["transformer_options"].get("optimized_attention_override") is not None:
            raise ValueError("An existing model attention override needs explicit composition")

        calls = 0

        def group_kernel(kernel, qkv, dtype):
            nonlocal calls
            if getattr(self, "separate_turns", False):
                result = self._packed_sage(kernel, qkv, dtype)
                calls += 1
                if on_routed is not None:
                    on_routed()
                return result
            q, k, v = (tensor.transpose(1, 2) for tensor in qkv)
            qkv.clear()

            def attend(query, keys, values, _heads):
                # The Sage kernel consumes its list and can mutate K in place.
                packed = [t.transpose(1, 2).contiguous() for t in (query, keys, values)]
                return kernel(packed, dtype).transpose(1, 2)

            result = self(None, q, k, v, q.shape[1], skip_reshape=True, kernel=attend)
            calls += 1
            if on_routed is not None:
                on_routed()
            return result.reshape(q.shape[0], q.shape[2], q.shape[1], q.shape[3])

        def attention(*args, **kwargs):
            return sage(group_kernel, *args, **kwargs)

        result = callbacks["original_block"]({**arguments, "attention": attention})
        if not calls:
            raise RuntimeError("The active H3 attention implementation bypassed the voice route")
        return result

    def _run_block(self, arguments, callbacks, apply_route, *, compatible_delegate=None):
        options = arguments['transformer_options']
        previous = options.get('optimized_attention_override')
        if previous is not None and previous is not compatible_delegate:
            raise ValueError('An existing model attention override needs explicit composition')
        layout = arguments['layout']
        if (layout.signature, tuple(layout.segments)) != self.packed_signature:
            raise ValueError('The attention route was built for another packed layout')
        override = apply_route
        if previous is not None:
            def override(native, *args, **kwargs):
                def evaluate(query, key, value, heads):
                    return previous(native, query, key, value, heads, mask=None,
                                    skip_reshape=True, skip_output_reshape=True,
                                    transformer_options=options, _inside_attn_wrapper=True)
                return apply_route(native, *args, kernel=evaluate, **kwargs)
        return callbacks['original_block']({
            **arguments, 'transformer_options': {**options, 'optimized_attention_override': override},
        })
