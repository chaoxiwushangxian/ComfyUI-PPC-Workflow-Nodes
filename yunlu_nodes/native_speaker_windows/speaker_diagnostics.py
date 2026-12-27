"""Opt-in, invocation-local evidence for the H3 sampler logs."""

from collections import Counter
from contextvars import ContextVar
import copy
import json
import logging
from threading import Lock
from uuid import uuid4

from .speaker_route import condition_flags


LOGGER = logging.getLogger(__name__)
SCHEMA = "PPCNativeSpeakerWindows.sampling.v1"


class SamplingReport:
    """Aggregate only the forwards on one private diagnostic model clone."""

    MAX_LAYOUTS = 16

    def __init__(self):
        self.seal_references = False
        self.owner_reads_only = False
        self.run_id = uuid4().hex
        self.lock = Lock()
        self.forwards = Counter()
        self.conditions = Counter()
        self.bypasses = Counter()
        self.routes = {}
        self.attention_calls = 0
        self.omitted_layout_observations = 0

    def record(self, outcome, flags, routes, bypasses):
        with self.lock:
            self.forwards[outcome] += 1
            self.conditions[",".join(map(str, sorted(set(flags)))) or "unknown"] += 1
            self.bypasses.update(bypasses)
            for layout, route in routes.items():
                self.attention_calls += route["attention_calls"]
                if layout not in self.routes:
                    if len(self.routes) >= self.MAX_LAYOUTS:
                        self.omitted_layout_observations += 1
                        continue
                    self.routes[layout] = copy.deepcopy(route)
                    continue
                saved = self.routes[layout]
                saved["attention_calls"] += route["attention_calls"]
                saved["blocks_entered"].update(route["blocks_entered"])
                saved["attention_backends"].update(route["attention_backends"])
                for aggregate, observed in zip(saved["windows"], route["windows"]):
                    aggregate["applications"] += observed["applications"]

    def to_json(self):
        with self.lock:
            return json.dumps({
                "schema": "PPCNativeSpeakerWindows.report.v1",
                **({"reference_isolation": "owner_reads_v1"} if self.owner_reads_only else {}),
                **({"reference_isolation": "sealed_v1"} if self.seal_references else {}),
                "run_id": self.run_id,
                "status": "observed" if self.forwards else "no_sampling_evidence",
                "forwards": dict(self.forwards),
                "condition_flags": dict(self.conditions),
                "route_called": bool(self.attention_calls) if self.forwards else None,
                "attention_calls": self.attention_calls,
                "bypass_reasons": dict(self.bypasses),
                "packed_routes": list(self.routes.values()),
                "omitted_layout_observations": self.omitted_layout_observations,
            }, separators=(",", ":"))


class SamplingDiagnostics:
    def __init__(self, model, report=None, fallback=None, log=True):
        self.current = ContextVar("ppc_speaker_sampling", default=None)
        previous = model.model_options.get("model_function_wrapper")

        def observe(model_function, arguments):
            flags = condition_flags(arguments.get("cond_or_uncond"))
            state = {}
            bypasses = Counter()
            if fallback is not None:
                bypasses[fallback] += 1
            token = self.current.set((state, bypasses))
            outcome = "failed"
            try:
                output = invoke(model_function, arguments)
                outcome = "returned"
                return output
            finally:
                self.current.reset(token)
                if report is not None:
                    if not state and not bypasses:
                        bypasses["no_routing_block_observed"] += 1
                    report.record(outcome, flags, state, bypasses)
                if log:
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

    def block(self, layout, windows, index, backend, head_tile, reference_roles=("A", "B"),
              voice_weights=(1, 1), separate_turns=False):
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
            slots = {role: slot for slot, role in enumerate(reference_roles, 1)}
            weighted = voice_weights != (1, 1)
            weights = dict(zip(reference_roles, voice_weights))
            state[key] = {
                **({"generated_dialogue": "same_speaker_v1"} if separate_turns else {}),
                **({"weight_mode": "speaker_kv_v1"} if weighted else {}),
                "references": {
                    role: {"audio_slot": slot, "packed_keys": span}
                    for slot, (role, span) in enumerate(zip(reference_roles, reference_spans), 1)
                },
                "blocks_entered": Counter(),
                "attention_backends": Counter(),
                "head_tile": head_tile,
                "attention_calls": 0,
                "windows": [
                    {
                        "role": window.speaker,
                        "audio_slot": slots.get(window.speaker),
                        **({"voice_weight": weights.get(window.speaker)} if weighted else {}),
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
