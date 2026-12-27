"""Plan per-role audio reference visibility for a continuous H3 packed layout."""
from dataclasses import dataclass



def condition_flags(flags):
    """Read the host's CFG batch markers (0 conditional, 1 unconditional)."""
    if isinstance(flags, (list, tuple)) and all(type(flag) is int and flag in (0, 1) for flag in flags):
        return tuple(flags)
    return ()

@dataclass(frozen=True)
class VoiceWindow:
    start: int
    stop: int
    speaker: str | None


def speaker_rows(segments, audio_times, windows, reference_roles, *, separate_turns=False):
    """Return target row intervals and excluded reference key intervals.

    The caller supplies the owners in actual packed reference order. Embedded
    soundtracks require their own explicit classification before using this path.
    Rows outside the target audio stream keep the native attention behavior.
    """
    segments = tuple(segments)
    refs = [(lo, hi) for lo, hi, kind in segments if kind == "ref_audio"]
    targets = [(lo, hi) for lo, hi, kind in segments if kind == "audio"]
    if (len(refs) != len(reference_roles) or not (0 if separate_turns else 1) <= len(refs) <= 2
            or len(set(reference_roles)) != len(refs) or set(reference_roles) - {"A", "B"}):
        raise ValueError("Expected identified standalone voice references in packed order")
    if len(targets) != 1 or targets[0][1] - targets[0][0] != 2 * audio_times:
        raise ValueError("Unexpected native target audio layout")
    windows = tuple(windows)
    cursor = 0
    for w in windows:
        if w.start != cursor or not cursor < w.stop <= audio_times or w.speaker not in ("A", "B", None):
            raise ValueError("Invalid speaker timeline")
        cursor = w.stop
    if cursor != audio_times:
        raise ValueError("Incomplete speaker timeline")
    # A spoken query may follow all of its own earlier or later turns.
    # Both channels of the other voice are excluded. Pauses remain shared.
    peers = []
    if separate_turns:
        if {w.speaker for w in windows if w.speaker} != {"A", "B"}:
            raise ValueError("Need two timed voices")
        if any(kind == "cond_audio" for _, _, kind in segments):
            raise ValueError("Unclassified conditioning audio")
        peers = [(base + w.start, base + w.stop, w.speaker)
                 for base in (targets[0][0], targets[0][0] + audio_times)
                 for w in windows if w.speaker is not None]
    rows = []
    for offset in (targets[0][0], targets[0][0] + audio_times):
        for w in windows:
            excluded = tuple(interval for owner, interval in zip(reference_roles, refs) if owner != w.speaker)
            if separate_turns and w.speaker is not None:
                excluded = tuple(sorted((*excluded, *((a, b) for a, b, role in peers if role != w.speaker))))
            rows.append((offset + w.start, offset + w.stop, excluded))
    return rows
