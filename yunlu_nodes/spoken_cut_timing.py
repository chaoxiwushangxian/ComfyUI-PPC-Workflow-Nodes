"""Propose shot timing edits while preserving the clock inside speech."""

from fractions import Fraction
from math import ceil, floor


FPS = 24
SPEECH_MARGIN = 2
MIN_QUIET_TEMPO = Fraction(2, 3)
MAX_QUIET_TEMPO = Fraction(3, 2)


def plan_spoken_cut_timing(authored_shots, observed_cuts, speech_frames, frame_count, *, output_frames=None):
    """Return source/output frame intervals, or None if a safe map is unavailable."""
    if output_frames is None:
        output_frames = frame_count
    if type(output_frames) is not int or not 0 < output_frames <= frame_count:
        return None
    if len(authored_shots) < 2 or len(observed_cuts) != len(authored_shots) - 1:
        return None
    if not speech_frames or any(type(frame) is not int for frame in observed_cuts):
        return None
    if any(not 0 <= start < end <= frame_count for start, end in speech_frames):
        return None
    observed = [0, *observed_cuts, frame_count]
    intervals = []
    expected_left = 0
    for shot, left, right in zip(authored_shots, observed, observed[1:]):
        target_left, target_right = shot["start_frame"], shot["end_frame"]
        if (target_left != expected_left or not target_left < target_right <= output_frames
                or right - left < 2 or len(shot["dialogue"]) > 1):
            return None
        expected_left = target_right
        local = [(start, end) for start, end in speech_frames if start < right and left < end]
        if bool(local) != bool(shot["dialogue"]):
            return None
        if local:
            speech_left = floor(min(start for start, _ in local)) - SPEECH_MARGIN
            speech_right = ceil(max(end for _, end in local)) + SPEECH_MARGIN
            if not left <= speech_left < speech_right <= right:
                return None
            # Protect intra-line pauses as well as the detected speech islands.
            source_parts = [speech_left - left, speech_right - speech_left, right - speech_right]
        else:
            source_parts = [right - left, 0, 0]
        lead, speech, tail = source_parts
        quiet = lead + tail
        target_quiet = target_right - target_left - speech
        if target_quiet < 0 or bool(quiet) != bool(target_quiet):
            return None
        target_lead = round(Fraction(lead * target_quiet, quiet)) if quiet else 0
        target_parts = [target_lead, speech, target_quiet - target_lead]
        for source_size, target_size in zip(source_parts, target_parts):
            if source_size == target_size == 0:
                continue
            if (min(source_size, target_size) < 2
                    or not MIN_QUIET_TEMPO <= Fraction(source_size, target_size) <= MAX_QUIET_TEMPO):
                return None
            intervals.append((left, left + source_size, target_left, target_left + target_size))
            left += source_size
            target_left += target_size
    return intervals if expected_left == output_frames else None
