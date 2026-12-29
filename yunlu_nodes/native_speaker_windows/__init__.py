import logging
import re
from bisect import bisect_left
from fractions import Fraction
from functools import partial

from .named_turns import parse_named_turns
from .speaker_route import VoiceWindow, condition_flags
from .timed_speaker_plan import PPCH3TimedSpeakerPlan


LINE = re.compile(r"^([AB]) alone speaks with <Audio ([12])> from ([0-9]+:[0-5][0-9](?:[.][0-9]+)?), finishes by ([0-9]+:[0-5][0-9](?:[.][0-9]+)?): <d>[^<>]+</d>", re.MULTILINE)


def seconds(clock):
    minutes, value = clock.split(":")
    return int(minutes) * 60 + Fraction(value)


def parse_turns(prompt):
    matches = list(LINE.finditer(prompt))
    if not matches:
        return parse_named_turns(prompt)
    # An untimed or partly timed script already has a native route. Only apply
    # a hard reference window when every authored line has a known interval.
    if len(matches) != prompt.count("<d>") or {m[1] for m in matches} != {"A", "B"}:
        return None
    turns = []
    role_slots = {}
    for role, slot, start, stop in (m.groups() for m in matches):
        lo, hi = seconds(start), seconds(stop)
        if role_slots.setdefault(role, slot) != slot or hi <= lo or (turns and lo < turns[-1][1]):
            raise ValueError("Conflicting speaker, reference or time interval")
        # The attention route uses A/B as labels for the packed reference slots.
        turns.append((lo, hi, "A" if slot == "1" else "B"))
    if role_slots["A"] == role_slots["B"]:
        raise ValueError("Conflicting speaker, reference or time interval")
    return turns



SINGLE_LINE = re.compile(
    r"^([AB]) alone speaks (with <Audio 1>|without a voice reference) "
    r"from ([0-9]+:[0-5][0-9](?:[.][0-9]+)?), finishes by "
    r"([0-9]+:[0-5][0-9](?:[.][0-9]+)?): <d>[^<>]+</d>[ \t]*\r?$",
    re.MULTILINE,
)


def parse_single_reference_turns(prompt, owner):
    matches = list(SINGLE_LINE.finditer(prompt))
    if len(matches) != prompt.count("<d>") or {m[1] for m in matches} != {"A", "B"}:
        return None
    turns = []
    for role, binding, start, stop in (m.groups() for m in matches):
        lo, hi = seconds(start), seconds(stop)
        if (binding == "with <Audio 1>") != (role == owner):
            return None
        if hi <= lo or (turns and lo < turns[-1][1]):
            return None
        turns.append((lo, hi, role))
    return turns


def windows_for(turns, audio_times):
    # Native H3 audio tokens span 0.6 frames at 24 fps.
    centres = [Fraction(2 * i + 1, 80) for i in range(audio_times)]
    cursor = 0
    windows = []
    for start, stop, role in turns:
        lo, hi = bisect_left(centres, start), bisect_left(centres, stop)
        if stop > Fraction(audio_times, 40) or lo >= hi:
            raise ValueError("Voice window outside native H3 audio")
        if cursor < lo:
            windows.append(VoiceWindow(cursor, lo, None))
        windows.append(VoiceWindow(lo, hi, role))
        cursor = hi
    if cursor < audio_times:
        windows.append(VoiceWindow(cursor, audio_times, None))
    return windows


class PPCNativeSpeakerWindows:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), "prompt": ("STRING", {"forceInput": True})},
            "optional": {
                "diagnose_sampling": ("BOOLEAN", {"default": False}),
                "single_reference_role": (["disabled", "A", "B"], {"default": "disabled"}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "PPC/H3"

    def apply(self, model, prompt, diagnose_sampling=False, single_reference_role="disabled"):
        return self._apply(model, prompt, diagnose_sampling, single_reference_role=single_reference_role)

    def _apply(self, model, prompt, diagnose_sampling=False, report=None, head_tile=4,
               single_reference_role="disabled", seal_references=False, voice_weights=(1, 1), owner_reads_only=False, dialogue_context="unchanged"):
        separate = dialogue_context != "unchanged"
        unbound = dialogue_context == "same_speaker_no_refs"
        weighted = voice_weights != (1, 1)
        if single_reference_role not in ("disabled", "A", "B"):
            raise ValueError("Invalid single reference role")
        reference_roles = ("A", "B") if single_reference_role == "disabled" else (single_reference_role,)
        if unbound:
            reference_roles = ()
        try:
            turns = (parse_turns(prompt) if len(reference_roles) == 2
                     else parse_single_reference_turns(prompt, None if unbound else single_reference_role))
        except ValueError:
            turns = None
        if (owner_reads_only or seal_references or weighted or separate) and turns is None:
            raise ValueError("Reference controls require complete A/B timing")
        if turns is None:
            logging.getLogger(__name__).info("Native voice routing retained: incomplete A/B timing")
            if report is not None:
                from .speaker_diagnostics import SamplingDiagnostics

                model = model.clone()
                SamplingDiagnostics(model, report, fallback="incomplete_or_conflicting_timing", log=False)
            return (model,)
        from .speaker_attention import build_speaker_attention, minimax_sage_adapter

        clone = model.clone()
        routes = {}
        diagnostics = None
        if diagnose_sampling or report is not None:
            from .speaker_diagnostics import SamplingDiagnostics

            diagnostics = SamplingDiagnostics(clone, report, log=diagnose_sampling)

        def route_block(args, callbacks, *, index, sage=None):
            flags = condition_flags(args["transformer_options"].get("cond_or_uncond"))
            layout = args["layout"]
            ref_count = sum(kind == "ref_audio" for _, _, kind in layout.segments)
            reason = None
            if not flags:
                reason = "unknown_condition"
            elif 0 not in flags:
                reason = "negative_condition"
            elif 1 in flags:
                reason = "mixed_conditions"
            elif ref_count != len(reference_roles):
                reason = ("unexpected_reference" if unbound else
                          "positive_without_two_audio_references" if len(reference_roles) == 2
                          else "positive_without_one_audio_reference")
            if reason is not None:
                if diagnostics is not None:
                    diagnostics.bypass(reason)
                if (owner_reads_only or seal_references or weighted or separate) and reason != "negative_condition":
                    raise ValueError("Cannot route references: " + reason)
                # The host callback already owns the current attention
                # implementation. Keep its arguments and overrides intact.
                return callbacks["original_block"](args)
            key = layout.signature, tuple(layout.segments)
            if key not in routes:
                windows = windows_for(turns, layout.signature[-1])
                routes[key] = build_speaker_attention(
                    layout, windows, reference_roles, head_tile=head_tile,
                    seal_references=seal_references, voice_weights=voice_weights, owner_reads_only=owner_reads_only,
                    separate_turns=separate
                ), windows
            route, windows = routes[key]
            on_routed = None
            if diagnostics is not None:
                on_routed = diagnostics.block(layout, windows, index, "sage" if sage is not None else "native",
                                              route.head_tile, reference_roles, voice_weights, separate)
            if sage is not None:
                return route.run_sage_block(args, callbacks, sage, on_routed=on_routed)
            return route.run_block(args, callbacks, on_routed=on_routed)
        existing = clone.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        for index, block in enumerate(clone.get_model_object("diffusion_model").blocks):
            if ("double_block", index) in existing:
                raise ValueError("Existing DiT block requires explicit composition")
            sage = None
            if hasattr(block, "attn"):
                forward = clone.get_model_object(f"diffusion_model.blocks.{index}.attn.forward")
                sage = minimax_sage_adapter(forward)
            clone.set_model_patch_replace(partial(route_block, index=index, sage=sage), "dit", "double_block", index)
        return (clone,)


class PPCNativeSpeakerCapture(PPCNativeSpeakerWindows):
    RETURN_TYPES = ("MODEL", "PPC_SPEAKER_REPORT")
    RETURN_NAMES = ("model", "capture")
    FUNCTION = "capture"

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["optional"]["head_tile"] = ("INT", {"default": 4, "min": 4, "max": 8, "step": 4})
        inputs["optional"]["seal_references"] = ("BOOLEAN", {"default": False})
        for slot in (1, 2):
            inputs["optional"][f"voice_weight_{slot}"] = ("INT", {
                "default": 1, "min": 1, "max": 4, "step": 1,
                "tooltip": ("Attention multiplier for this packed reference during its own turns only. "
                            "For one reference enable owner_reads_only and use slot 1."),
            })
        inputs["optional"]["owner_reads_only"] = ("BOOLEAN", {
            "default": False,
            "tooltip": "Restrict direct voice reference reads while retaining generated audio and video links.",
        })
        inputs["optional"]["dialogue_context"] = (
            ["unchanged", "same_speaker", "same_speaker_no_refs"],
            {"default": "unchanged", "tooltip": "Limit generated speech reads to this speaker and shared pauses."},
        )
        return inputs

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # A cached capture would carry observations from an earlier execution.
        return float("nan")

    def capture(self, model, prompt, diagnose_sampling=False, head_tile=4,
                single_reference_role="disabled", seal_references=False,
                voice_weight_1=1, voice_weight_2=1, owner_reads_only=False, dialogue_context="unchanged"):
        from .speaker_diagnostics import SamplingReport

        if type(head_tile) is not int or head_tile not in (4, 8):
            raise ValueError("Speaker attention head tile must be 4 or 8")
        if type(seal_references) is not bool or (seal_references and single_reference_role != "disabled"):
            raise ValueError("Isolation requires a boolean switch and two separate references")
        if type(owner_reads_only) is not bool or (owner_reads_only and seal_references):
            raise ValueError("Owner-only reads and sealed streams are mutually exclusive")
        weights = (voice_weight_1, voice_weight_2)
        if dialogue_context not in ("unchanged", "same_speaker", "same_speaker_no_refs"):
            raise ValueError("Unknown dialogue context")
        if dialogue_context == "same_speaker" and not owner_reads_only:
            raise ValueError("Use owner-only reads with supplied voices")
        if dialogue_context == "same_speaker_no_refs" and (
                seal_references or owner_reads_only or weights != (1, 1) or single_reference_role != "disabled"):
            raise ValueError("No reference settings allowed without references")
        if any(type(w) is not int or not 1 <= w <= 4 for w in weights):
            raise ValueError("Voice weights must be integers from 1 to 4")
        if weights != (1, 1):
            if seal_references:
                raise ValueError("Voice weighting requires unsealed references")
            if single_reference_role != "disabled" and (not owner_reads_only or voice_weight_2 != 1):
                raise ValueError("Single reference weighting requires owner-only reads and slot 1")
        report = SamplingReport()
        report.seal_references = seal_references
        report.owner_reads_only = owner_reads_only
        routed, = self._apply(model, prompt, diagnose_sampling, report, head_tile=head_tile,
                              single_reference_role=single_reference_role, seal_references=seal_references,
                              voice_weights=weights, owner_reads_only=owner_reads_only,
                              dialogue_context=dialogue_context)
        return routed, report


class PPCNativeSpeakerReport:
    CATEGORY = "PPC/H3"
    FUNCTION = "report"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("json",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"capture": ("PPC_SPEAKER_REPORT",), "sampled_latent": ("LATENT",)}}

    def report(self, capture, sampled_latent):
        return (capture.to_json(),)


from .turn_isolation import PPCRefineTurnIsolation, PPCRefineTurnReport

from .pause_anchor import PPCNativePauseAnchor, PPCNativePauseReport

NODE_CLASS_MAPPINGS = {
    "PPCNativePauseAnchor": PPCNativePauseAnchor,
    "PPCNativePauseReport": PPCNativePauseReport,
    "PPCRefineTurnIsolation": PPCRefineTurnIsolation,
    "PPCRefineTurnReport": PPCRefineTurnReport,
    "PPCNativeSpeakerWindows": PPCNativeSpeakerWindows,
    "PPCH3TimedSpeakerPlan": PPCH3TimedSpeakerPlan,
    "PPCNativeSpeakerCapture": PPCNativeSpeakerCapture,
    "PPCNativeSpeakerReport": PPCNativeSpeakerReport,
}
