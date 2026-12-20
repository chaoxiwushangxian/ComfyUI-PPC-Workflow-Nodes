"""ComfyUI custom-node entry. No network and no workflow execution on import."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import ppc_workflow_nodes

from .yunlu_nodes import (
    h3_pause_guard,
    audio_peak_limiter,
    closed_lip_cut,
    oral_lip_batch,
    single_speaker_pause,
    h3_timed_shot_headers,
    native_speaker_windows,
    structured_drama,
    drama_exchange,
    product_refmod,
    character_refmod,
    reference_tools,
    rnnoise_compat,
    regex_sequence,
    scoped_loop,
    display_loop,
    reference_slot_batch,
    deferred_hold_plan,
    deferred_room_mix,
    return_guide_index,
    fixed_lazy_video,
    typed_fields,
    fixed_video_route,
    same_take_plan,
    submitted_take_plan,
    shot_isolation,
    visual_opening_guard,
    visual_opening_continuity,
    silent_boundary_portrait,
    authored_av_cut_align,
    speech_clock,
    ambient_speech_windows,
    dialogue_join,
    identity_sheet,
    silent_expression,
    quiet_tail,
    voiceover_gap,
    indoor_room_tone,
    stationary_foreground,
    steady_room_tail,
    bounded_audio_repeat,
    spoken_reference_guard,
    reference_fragment,
    repair,
    still_guard,
    scene_pagination_cleanup,
    explicit_empty_scene,
    shot_reference_scene_route,
    reference_slot_image,
    ordered_choice,
    shot_return_window,
    wenxi_dialogue_guard,
    wenxi_product_reference,
)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for group in (
    ppc_workflow_nodes,
    reference_tools,
    rnnoise_compat,
    shot_isolation,
    visual_opening_guard,
    visual_opening_continuity,
    silent_boundary_portrait,
    authored_av_cut_align,
    speech_clock,
    ambient_speech_windows,
    dialogue_join,
    identity_sheet,
    silent_expression,
    quiet_tail,
    voiceover_gap,
    indoor_room_tone,
    stationary_foreground,
    steady_room_tail,
    bounded_audio_repeat,
    spoken_reference_guard,
    reference_fragment,
    repair,
    still_guard,
    scene_pagination_cleanup,
    explicit_empty_scene,
    shot_reference_scene_route,
    reference_slot_image,
    ordered_choice,
    shot_return_window,
    regex_sequence,
    scoped_loop,
    display_loop,
    reference_slot_batch,
    deferred_hold_plan,
    deferred_room_mix,
    return_guide_index,
    fixed_lazy_video,
    typed_fields,
    fixed_video_route,
    same_take_plan,
    submitted_take_plan,
    h3_pause_guard,
    audio_peak_limiter,
    closed_lip_cut,
    oral_lip_batch,
    single_speaker_pause,
    h3_timed_shot_headers,
    native_speaker_windows,
    structured_drama,
    drama_exchange,
    wenxi_dialogue_guard,
    wenxi_product_reference,
    product_refmod,
    character_refmod,
):
    duplicates = NODE_CLASS_MAPPINGS.keys() & group.NODE_CLASS_MAPPINGS.keys()
    if duplicates:
        raise RuntimeError(f"Duplicate ComfyUI node IDs in {group.__name__}: {sorted(duplicates)}")
    NODE_CLASS_MAPPINGS.update(group.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(group, "NODE_DISPLAY_NAME_MAPPINGS", {}))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
