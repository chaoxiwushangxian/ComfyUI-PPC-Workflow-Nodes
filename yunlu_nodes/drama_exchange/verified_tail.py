"""Decide if the final native A/V shot can be cut after a verified utterance."""
from dataclasses import dataclass
import math
import unicodedata


@dataclass(frozen=True)
class TailDecision:
    deliver: bool
    cut_frame: int | None
    reason: str


def spoken_text(value):
    return ''.join(c for c in unicodedata.normalize('NFKC', value).casefold()
                   if not c.isspace() and unicodedata.category(c)[0] != 'P')


def final_cut(expected_line, recognized_final_line, aligned_word_end,
              audio_seconds, native_frames, fps, tail_seconds=0.5, fixed_frames=None):
    """Times refer to the decoded final shot, before any padding, trim or concat."""
    if not spoken_text(expected_line) or spoken_text(expected_line) != spoken_text(recognized_final_line):
        return TailDecision(False, None, 'final line unconfirmed')
    if aligned_word_end is None or not all(math.isfinite(v) for v in
            (aligned_word_end, audio_seconds, native_frames, fps, tail_seconds)):
        return TailDecision(False, None, 'missing or invalid timing')
    if min(aligned_word_end, audio_seconds, native_frames, fps) <= 0 or tail_seconds < 0:
        return TailDecision(False, None, 'invalid source duration')
    available = min(int(native_frames), math.floor(audio_seconds * fps + 1e-8))
    needed = math.ceil((aligned_word_end + tail_seconds) * fps - 1e-8)
    if fixed_frames is not None:
        if not isinstance(fixed_frames, int) or fixed_frames < needed:
            return TailDecision(False, None, 'fixed cut precedes completed speech plus hold')
        needed = fixed_frames
    if needed > available:
        return TailDecision(False, None, 'native recording too short for hold')
    return TailDecision(True, needed, 'verified window fits')
