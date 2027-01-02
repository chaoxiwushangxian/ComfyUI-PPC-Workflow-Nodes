# H3 native speaker windows

`PPCNativeSpeakerWindows` receives a `MODEL` and a connected `STRING` named `prompt` and returns one `MODEL`. Put it on the positive, two-reference H3 model path. The native layout must pack the standalone voice references in A then B order, corresponding to Audio 1 and Audio 2. The host supplies PyTorch and the native H3 DiT replacement and attention callback interfaces.

The node recognizes complete A/B timing in this format:

```text
A alone speaks with <Audio 1> from 0:00.00, finishes by 0:00.20: <d>First sample.</d>
B alone speaks with <Audio 2> from 0:00.30, finishes by 0:00.50: <d>Second sample.</d>
```

Named prompts can bind voice slots on separate lines (for example,
`Lin = <Audio 1>` and `Chen = <Audio 2>`) and give one unambiguous time
range before each named utterance. It accepts the compiled `Within this shot`
speaker line, Chinese `台词（姓名）`, and a named inner monologue.
Positions and names alone do not imply a reference slot. If a time range
contains several speakers without their own ranges, or a spoken line is
unbound or untimed, keep the native model.

For complete timing, a cloned model limits direct attention from each target audio window to its own voice reference. Silent windows exclude both voice references and other streams retain their native attention visibility. Untimed, partly timed and single-speaker prompts return the original model. Conflicting intervals, incompatible callbacks and pre-existing overrides fail explicitly.

The sampler must explicitly mark the block as positive-only via
`transformer_options["cond_or_uncond"]` and pack exactly two audio references.
Negative, mixed, unknown, and positive calls without both references retain the
host block and its current attention unchanged. The optional sampling log
reports these bypass reasons. This does not prove that a managed host batches
or labels its inputs in the same way as upstream ComfyUI.

For the KJNodes MiniMax H3 Memory Efficient Sage patch, the block replacement uses the native H3 `attention` callback and calls the installed Sage kernel on each filtered Q/K/V group. The original Sage forward retains its projections, rotary embeddings, native head groups and output projection. Other implementations may still trigger the bypass error if they do not honor the block or attention override interfaces.

Run the synthetic tests from the repository root with the host Python:

```console
python -B -m unittest discover -s tests -p test_native_speaker_windows.py -v
```

The tests use CPU tensors and synthetic H3 block callbacks, including a consuming Sage-kernel substitute. Cloud Sage compatibility and voice quality still require runtime validation.

### Inspect a private sampler run

Enable the optional `diagnose_sampling` input on the two-reference positive model path.

### Export a diagnostic report from a private run

1. Use `PPCNativeSpeakerCapture` in place of `PPCNativeSpeakerWindows` on the
   model path you want to inspect. Connect its `model` output to the guider for
   exactly one sampler. Leave `diagnose_sampling` false unless server logs are
   also needed.
2. Connect the `capture` output and that same sampler's final `LATENT` output to
   `PPCNativeSpeakerReport`. The latent is an execution dependency only.
3. Connect the report's `json` output to SaveText. It contains the observed
   forwards, attention calls, bypass reasons, packed reference ranges and
   per-window counts. Slot numbers identify the actual packed audio reference
   order, including prompts that reverse the character labels.

Every diagnostic capture invalidates its downstream sampling cache to avoid
reusing an earlier report. A run with no observed forwards returns
`no_sampling_evidence` and a null `route_called`. A forward that runs without
routed attention reports `route_called: false`. The JSON contains no prompt
text or audio. The capture is intended for private diagnosis and leaves the
existing production node and its ports unchanged.
Read worker log lines prefixed with `PPCNativeSpeakerWindows.sampling.v1`. One JSON
record covers one sampler model forward. Use the worker task's log to group records.
`condition_flags` are the host CFG flags, where 0 marks the conditional branch;
`positive_only` is null when the host does not supply the flags. A mixed batch is
reported as such. `route_called` means a route completed at least one attention
call. Each packed layout lists actual reference key spans assigned to Audio 1/A
and Audio 2/B, and each turn's two packed query spans. Spans are half-open.
`applications` counts completed attention calls per window, not the number of
heads, queries or samples. Untimed and partial scripts still use the unwrapped
model. The log contains no request text or audio. Route execution and slot order
do not establish the audible voice identity or independently authenticate the
audio attached to a slot.

## Plan timing before generation

Connect the single `PPCH3TimedSpeakerPlan.prompt` output to both the H3 text
encoder and `PPCNativeSpeakerWindows.prompt`. Supply the actual segment
duration in seconds and explicit `Name = <Audio N>` bindings in the prompt or
`voice_bindings`. Set `is_final` and pass the resolved user hold in
`tail_seconds` for the terminal segment. Standalone numeric pause directions
between utterances are retained and scheduled. Speech duration is estimated
from the text at a bounded speaking pace. A longer segment does not stretch
short speeches. The input passes through unchanged when it includes authored
clocks, lacks an unambiguous binding, or cannot fit the estimated speech,
pauses and final hold. This planning uses no recorded ASR, and it leaves final
delivery and speech-completeness checks in place.

### Experimental dual-reference isolation

On PPCNativeSpeakerCapture, leave seal_references off for the original behavior.
Enabling it requires separate A and B references and complete speaker timing.
On routed positive passes each speaker can attend to shared context and its own
reference and timed audio. Shared text, video and gaps cannot read private
tokens. Negative-only passes remain native. Ambiguous conditioning or missing
references on positive passes raise an error. Check reference_isolation
(sealed_v1) together with route_called, attention_calls and bypass_reasons.
The marker alone indicates configuration. This controls attention paths only.
Check actual speaker identity, lip sync, timing, image quality and runtime
independently, since video also loses direct access to private speech tokens.

### Optional per-turn reference weights

PPCNativeSpeakerCapture accepts voice_weight_1 and voice_weight_2 (integer 1–4,
both default to 1). They follow packed audio slots, even when the second
speaker talks first. Use complete timed turns with seal_references off.
For two references leave single_reference_role disabled. For one reference
set single_reference_role to the actual owner, enable owner_reads_only and
use voice_weight_1 even when the owner is B. Keep voice_weight_2 at 1.
Unreferenced turns, quiet gaps, text, video and the reference itself receive
no extra copies. The default weights keep the existing routing unchanged.

For the active speaker's target audio rows only, the grouped attention kernel
receives additional copies of the matching rotated keys and their values.
For softmax this multiplies the unnormalized attention mass of those keys by
the selected factor. It does not multiply volume or the final voice similarity.
The usual exclusion of the other reference remains. No token positions,
shared video/text queries, gap queries or links between generated turns are
removed. Context costs increase for the affected audio queries. Quantized
kernels can introduce numerical differences. A successful route does not
certify speaker identity or synchronization.

For non-default weights check packed_routes[].weight_mode (speaker_kv_v1),
the voice_weight and applications of each window, attention_calls and
bypass_reasons. A gap has null weight. Only sampling on the returned model
is covered. Independent later models do not inherit its attention patch.

### Restrict direct reads to active speakers

PPCNativeSpeakerCapture accepts an optional owner_reads_only flag. It defaults
to false. Enable it on complete timed single or dual reference routes. Do not
combine it with seal_references. Existing dual voice weights remain available.
Only the active owner's generated audio rows read their matching voice source.
Reference tokens attend to their own source. All non-reference rows retain
access to the full generated audio and video. This excludes direct source reads
from shared context but still allows indirect transfer through past generated
states. It applies only to model passes using the patched attention backend.
Verify the owner_reads_v1 report flag and actual route observations separately.

### Optional generated dialogue context

PPCNativeSpeakerCapture accepts an optional dialogue_context selector.
The default unchanged preserves the original route and report. Use
same_speaker only with owner_reads_only and verified timed voices. Use
same_speaker_no_refs only with no reference controls and complete A/B
lines marked "without a voice reference". This setting belongs to the
internal timing input. It never creates a reference or changes spoken text.

Each speaker can read all their own earlier and later generated audio on
both channels, the shared pauses, visual inputs and text. The other
speaker's generated audio is excluded from direct reads by spoken queries.
Shared context can still transfer information indirectly across layers.
Reference weights remain attached to the original source slots. A slot
label used internally can differ from the original script's actor label.

Inspect generated_dialogue = same_speaker_v1 inside each packed route
together with the run ID, actual layer counts, windows and slot sequence.
Only the patched sampler passes are affected. Do not overlay an existing
block callback. To revert, restore the previous internal timing input
and remove dialogue_context. No new dependencies are required.

The packed path keeps whole 128-row query tiles around shared outputs
when a previously mixed group is split. Extra rows are discarded, never
written over the speech results. This preserves the original 64/128-row
query neighborhoods. It does not guarantee identical results in later
layers or on other quantization layouts.

### Experimental turn isolation

Connect PPCRefineTurnIsolation to the sparse H3 refinement model, the
applied Relay model, its exact routed plan and its paired positive
conditioning. In the default audio_only mode, use the returned model on the refinement path. The
normal low-resolution path remains unchanged. Connect PPCRefineTurnReport
to the trace and the completed sampler latent. Retain the report and
compare observed passes with the intended refinement schedule.

This initial adapter expects Chinese Ref2VA events at 24 fps with one or
two standalone references ordered by first speaker. One spoken turn per
event. Supply an explicit speaker and reference tag on each dual-voice
turn and an explicit speaker on each single-voice turn. Put speech in
local events only. Do not put dialogue in shared scene descriptions.
The filter preserves shared text, allows only the current event's text
and stereo target audio, and admits its owner's reference only during
speech. It excludes visual keys from the recomputed audio rows. The
existing sparse producer still computes non-audio rows. Hidden states,
previous denoising steps and later cross-modal interaction can carry
indirect information. This is not a transcript or identity guarantee.
Host validation is required for memory, runtime, routing and quality.
Restore the original refinement input and remove both nodes to revert.

Two optional context_scope settings isolate rows that can carry other
speakers' features into later attention blocks. In refine_closed mode
use the output on the refinement path. In relay_closed mode use a separate
instance on the low-resolution path. Feed that instance the same sparse
model, bound Relay model, routed plan and positive conditioning. It clones
the bound Relay model and requires the paired attention override. Keep
each stage's trace separate. Verify that both traces report the expected
pass counts and that the host still routes visual queries.

In these two modes, use matching S1 and S2 declarations for a numbered
pair. Either may speak first. Shared text reads shared text. Local text
reads only its event. Each reference reads only itself. Target audio reads
its dialogue event and its assigned voice, excluding shared scene text.
For unspoken events, target audio retains self-attention in both channels
but does not read event text or voice references. This does not mute, trim,
or splice the audio. Encoded
inputs may already carry context. These modes cannot guarantee that
the speaker or the transcript in the final audio will be correct.
Visual rows come
from the original producer in the current block. Later blocks may produce
different visuals as they consume the updated hidden states. This does
not remove signal already in the input to a block or guarantee voice
identity. The larger attention mask can increase memory and latency.
Test host compatibility before deployment. To revert, restore the original
Relay connection for the low-resolution path and choose audio_only for
refinement.

### Optional solo guidance at the native refinement boundary

Select `solo_prosody_v2` on PPCNativePauseAnchor only for automatically
timed, dry Mandarin speech. The standard 20 s, 24 fps, 9+3 configuration
uses one speaker, two to eight contiguous spoken events followed by an
explicit silent hold, and the existing canonical `feedback_text`.
Each event contains 3 to 32 syllables. One tone-marked pinyin syllable in
place of one character is an optional local pronunciation hint. Keep the
canonical text unchanged. User-timed performances, music, protected
sound, and multiple speakers must use their original modes.

A successful original end check takes precedence. An unconfirmed end
permits one paired check across a natural boundary before the complete
last sentence. Both readers independently verify both parts and the
recombined transcript. The final seven characters must match exactly
for this additional check. Timing decisions do not certify pronunciation.
Use the host's existing local speech checkpoints and SciPy. No downloads.

After confirmation, periodic nuclei estimated from the predicted audio
may supply a short pitch-synchronous guide to the high stage. Durations
can grow into quiet room tone by up to 60 ms per affected phrase. Tone
indexing estimates positions within a single contiguous run and is not
forced phoneme alignment. Weak voicing or uncertain phrasing may leave
some or all controls inactive. The report includes the confirmation
route, guide windows and refinement pass count. Evaluate the original
output for speech, lip timing, voice identity, cost and latency.
To revert, select `solo_end_v1`. The original graph schema remains valid.

### Three numbered voice references

The existing turn isolation and pause anchor share the event compiler.
In the default mode, one or two references retain the prior ordering rules. For three
standalone references, declare each binding exactly once in the global
prompt as in "S3 speaks only in the timbre of <Audio 3>." Use one numbered
speaker and its matching audio tag per spoken turn. The order may vary
and a speaker may return. Use all three speakers. Leave pauses untagged.
The static pause anchor supports these turns with feedback off. The
two-speaker feedback mode remains restricted to two speakers. No new
dependencies or input fields are required. The isolation node description
includes the compatibility marker numbered_three_v1.


On a low-resolution relay block using native attention, relay_closed reuses the
native query, key and value projections. The bound visual producer is
called once. An active sparse producer keeps its separate projection. The low
relay report counts reused and separate calls across all passes and layers. This does not isolate information already mixed in conditioning.
Stacked attention advisories may still be emitted. Validate actual speech
and timing on the intended runtime before adopting the optional modes.

### Optional per-turn low-resolution relay

Select `relay_turns` in the existing context scope for a numbered pair on
the low-resolution path. The global prompt is shared. Keep it limited to
speaker definitions and scene-wide instructions without dialogue. Put each
spoken line in its own numbered turn. Non-speaking local cues remain
available to the visual producer. A silent turn retains shared context
and its own stereo audio without reading local directions or voice references.

Within each block, a spoken turn can use its text, both channels of its
own audio, the shared instructions and its numbered reference. Global
text and each reference only attend to themselves. There is no audio
replacement or forced mute. The optional report identifies this mode by
its scope field. Existing modes and their reports retain their defaults.
For a compatible high-resolution stage retain `refine_closed`. To revert,
restore the previous low-resolution connection or scope.

This controls direct attention paths. It cannot undo information already
mixed by an encoder, the input latent or a different layer outside the hook.
Verify speech, motion and runtime on the target system.

Only in relay_turns, the dense branch of a known sparse wrapper directly
delegating to the bound relay may reuse its projection. The installed wrapper
still runs. Explicit attention producers stay on the separate path.
The report counts wrapped reuse within reused, and splits separate calls
into producer and fallback. These are call counts, not timing estimates.
