"""Explicit edits outrank automatic opening repairs."""


def protected_opening(segment):
    if not isinstance(segment, dict):
        return True
    if any(segment.get(k) for k in (
        "check_cut_only", "locked_first_frame", "locked_last_frame",
        "protected_frames", "protected_ranges", "authored_insert",
        "authored_insert_enabled", "authored_insert_windows", "locked_speech_windows",
    )):
        return True
    if segment.get("authored_shot_windows"):
        # Compiled cuts use their own per-window checks.
        return False
    return any(segment.get(k) for k in (
        "local_cut_frames", "internal_split_origin", "same_take_group",
    )) or any(segment.get(k) is not None for k in ("authored_start", "authored_end"))
