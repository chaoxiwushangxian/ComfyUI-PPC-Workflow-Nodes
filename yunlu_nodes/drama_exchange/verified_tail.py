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


LEADING_TRANSCRIPTION = "additional transcription before scripted opening; full script and ending match"


def transcript_mismatch_detail(script, expected, heard):
    if not expected or not heard:
        return "script or recognition empty"
    if len(heard) > len(expected) and heard.endswith(expected):
        if heard.startswith(expected):
            return "additional transcription; full script matches at both ends, placement ambiguous"
        return LEADING_TRANSCRIPTION
    if heard.startswith(expected):
        return "additional transcription after scripted ending"
    if expected.startswith(heard):
        return "transcription ends before scripted ending"

    lines = [line for raw in script.splitlines() if (line := spoken_text(raw))]
    if len(lines) > 1 and heard.endswith(lines[-1]):
        # Anchor the matching final line, so a missing or added character in
        # the earlier lines cannot make a shifted suffix look like a mismatch.
        before_final = expected[:-len(lines[-1])]
        heard_before_final = heard[:-len(lines[-1])]
        first = next((i for i, (a, b) in enumerate(zip(before_final, heard_before_final))
                      if a != b), min(len(before_final), len(heard_before_final)))
        for number, line in enumerate(lines[:-1], 1):
            if first < len(line):
                break
            first -= len(line)
        return f"transcript differs at line {number}; final line matches"
    return "transcript mismatch including scripted ending"


def final_cut(expected_line, recognized_final_line, aligned_word_end,
              audio_seconds, native_frames, fps, tail_seconds=0.5, fixed_frames=None, *,
              detailed_reason=False):
    """Times refer to the decoded final shot, before any padding, trim or concat."""
    expected = spoken_text(expected_line)
    heard = spoken_text(recognized_final_line)
    if not expected or expected != heard:
        reason = (transcript_mismatch_detail(expected_line, expected, heard)
                  if detailed_reason else "final line unconfirmed")
        return TailDecision(False, None, reason)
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
