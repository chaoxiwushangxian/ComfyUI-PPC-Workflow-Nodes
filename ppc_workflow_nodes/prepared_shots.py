"""Prepare invariant shot texts once while retaining per-index failure semantics."""
from typing import NamedTuple

from .auto_duration_nodes import (
    PPCClipTimingAssembly, PPCDurationProjection, PPCEmptySceneScope,
    PPCShotOpening, PPCShotScope, PPCTimingProjectionApply,
)
from .fixed_text_nodes import FIXED_TEXT_CLASS_MAPPINGS
from .fixed_text_sequence import PPCFixedTextSequence


_KEYS = ("7801511", "7801512", "7801513", "7801514", "409612", "7801681")
_OVERRIDES = tuple("phase_" + str(i) for i in range(1, 10))


def _row(index, source, context, plans, message):
    text = str(index)
    for key, timing in zip(_KEYS, plans):
        text = FIXED_TEXT_CLASS_MAPPINGS["PPCFixed" + key]().run(
            input_text=text, input_json=timing)[0]
        if key == "409612":
            metadata = text
    text, _, blocked = FIXED_TEXT_CLASS_MAPPINGS["PPCFixed798241"]().run(
        input_text=text, input_json=context)
    if blocked:
        return metadata, text, True
    for op, timing in zip((PPCDurationProjection, PPCTimingProjectionApply), plans[6:8]):
        text = op().run(input_text=text, input_json=timing)[0]
    text = PPCClipTimingAssembly().run(
        input_text=text, input_json=plans[8], preserve_on_camera_order=False)[0]
    text = PPCShotScope().run(input_text=text, input_json=source)[0]
    text = PPCFixedTextSequence().run(
        input_text=text, input_json=source, group="7801111")[0]
    text = PPCShotOpening().run(input_text=text, input_json=source)[0]
    if text == "AssertionError: shot_start_sections":
        raise ValueError(message)
    text = FIXED_TEXT_CLASS_MAPPINGS["PPCFixed7801112"]().run(
        input_text=text, input_json=source)[0]
    text = PPCEmptySceneScope().run(input_text=text, input_json=source)[0]
    text = PPCFixedTextSequence().run(
        input_text=text, input_json=source, group="7801101")[0]
    return metadata, text, False


class _Bank(NamedTuple):
    count: int
    rows: tuple
    args: tuple


class PPCPrepareShotTexts:
    CATEGORY = "PPC/Fixed workflow operations"
    FUNCTION = "run"
    RETURN_TYPES = ("PPC_SHOT_TEXT_BANK",)

    @classmethod
    def INPUT_TYPES(cls):
        link = ("STRING", {"forceInput": True})
        return {"required": {"count": ("INT", {"forceInput": True}),
                             "source": link, "context": link, "message": link, "plan": link},
                "optional": {key: link for key in _OVERRIDES[1:]}}

    def run(self, count, source, context, message, plan, **kwargs):
        if type(count) is not int or count < 1:
            raise ValueError("Invalid shot count")
        if kwargs and set(kwargs) != set(_OVERRIDES[1:]):
            raise ValueError("Incomplete shot timing inputs")
        plans = (plan,) + tuple(kwargs.get(key, plan) for key in _OVERRIDES[1:])
        args = (source, context, plans, message)
        rows = []
        size = 0
        for i in range(min(count, 120)):
            try:
                row = _row(i, *args)
            except (ValueError, TypeError, IndexError, KeyError, AssertionError):
                # Re-evaluate at the original position, never skip a failed shot.
                break
            size += len(row[0]) + len(row[1])
            if size > 4_000_000:
                break
            rows.append(row)
            if row[2]:
                break
        return (_Bank(count, tuple(rows), args),)


class PPCReadShotText:
    CATEGORY = PPCPrepareShotTexts.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"bank": ("PPC_SHOT_TEXT_BANK",),
                             "index": ("INT", {"forceInput": True})}}

    def run(self, bank, index):
        if type(index) is not int or not 0 <= index < bank.count:
            raise ValueError("Invalid shot index")
        if index < len(bank.rows):
            return bank.rows[index]
        return _row(index, *bank.args)
