"""Opt-in, invocation-local evidence for the H3 sampler logs."""

from collections import Counter
from contextvars import ContextVar
import json
import logging
from uuid import uuid4

from .speaker_route import condition_flags


LOGGER = logging.getLogger(__name__)
SCHEMA = "PPCNativeSpeakerWindows.sampling.v1"


class SamplingDiagnostics:
    def __init__(self, model):
        self.current = ContextVar("ppc_speaker_sampling", default=None)
        previous = model.model_options.get("model_function_wrapper")

        def observe(model_function, arguments):
            flags = condition_flags(arguments.get("cond_or_uncond"))
            state = {}
            bypasses = Counter()
            token = self.current.set((state, bypasses))
            outcome = "failed"
            try:
                output = invoke(model_function, arguments)
                outcome = "returned"
                return output
            finally:
                self.current.reset(token)
                LOGGER.warning("%s %s", SCHEMA, json.dumps({
                    "forward_id": uuid4().hex,
                    "condition_flags": flags,
                    "positive_only": 1 not in flags if flags else None,
                    "outcome": outcome,
                    "route_called": any(entry["attention_calls"] for entry in state.values()),
                    "packed_routes": list(state.values()),
                    "bypass_reasons": dict(bypasses),
                }, separators=(",", ":")))

        def invoke(model_function, arguments):
            if previous is not None:
                return previous(model_function, arguments)
            return model_function(arguments["input"], arguments["timestep"], **arguments["c"])

        model.set_model_unet_function_wrapper(observe)

    def bypass(self, reason):
        current = self.current.get()
        if current is not None:
            current[1][reason] += 1

    def block(self, layout, windows, index, backend):
        current = self.current.get()
        if current is None:
            return None
        state, _ = current
        segments = tuple(layout.segments)
        key = layout.signature, segments
        if key not in state:
            audio_start = next(lo for lo, _, kind in segments if kind == "audio")
            audio_times = layout.signature[-1]
            reference_spans = [(lo, hi) for lo, hi, kind in segments if kind == "ref_audio"]
            state[key] = {
                "references": {
                    role: {"audio_slot": slot, "packed_keys": span}
                    for slot, (role, span) in enumerate(zip(("A", "B"), reference_spans), 1)
                },
                "blocks_entered": Counter(),
                "attention_backends": Counter(),
                "attention_calls": 0,
                "windows": [
                    {
                        "role": window.speaker,
                        "audio_tokens": (window.start, window.stop),
                        "packed_queries": [
                            (offset + window.start, offset + window.stop)
                            for offset in (audio_start, audio_start + audio_times)
                        ],
                        "applications": 0,
                    }
                    for window in windows
                ],
            }
        entry = state[key]
        entry["blocks_entered"][index] += 1

        def completed():
            entry["attention_calls"] += 1
            entry["attention_backends"][backend] += 1
            for window in entry["windows"]:
                window["applications"] += 1

        return completed
