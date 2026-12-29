"""Fixed-function nodes. Import does not run a workflow or open a network connection."""

from .auto_duration_nodes import (
    PPCAutoDurationEstimate,
    PPCCausalPace,
    PPCClipTimingAssembly,
    PPCDialogueIntervalSplit,
    PPCDurationProjection,
    PPCEmptySceneScope,
    PPCFrameGridFit,
    PPCLongEstimateSplit,
    PPCNativeWindowSplit,
    PPCShotOpening,
    PPCShotScope,
    PPCTimingHints,
    PPCTimingProjectionApply,
    PPCWithoutVoiceDurationPlan,
)
from .adapter import PPCReferenceInputAdapter
from .clock_bridge import PPCClockBridge
from .caption_box import PPCClosingReferenceSlot, PPCReferenceCaptionBox
from .duration_adjust import PPCCustomDuration, PPCSpeechEdgeTrim
from .guard import PPCResultGuard
from .first_error import PPCRequireRunnerSuccess
from .checked_native_plan import PPCCheckedNativePlan
from .measured_clock import (
    PPCClockToWindows,
    PPCDurationPlan,
    PPCExactLine,
    PPCMeasuredDialogueBind,
)
from .media import PPCMediaMissing
from .minimum_delivery import (
    PPCTerminalCustomMinimumDuration,
    PPCTerminalDeliveryFloorCheck,
    PPCTerminalMinimumDelivery,
)
from .opening_clause_projection import PPCOpeningClauseProjection
from .parser import PPCStoryboardParser
from .pause_policy import PPCPausePolicy
from .single_scene_character_asset import PPCSingleSceneCharacterAsset, PPCSingleSceneProductAsset
from .single_scene_mux import PPCSingleScenePacketMux
from .single_scene_quality import PPCSingleSceneQuality
from .single_scene_segments import PPCSingleSceneAudioPlan, PPCSingleSceneFragment, PPCSingleSceneSegment
from .single_scene_voice import PPCSingleSceneVoiceRoute
from .storyboard_normalize import PPCStoryboardNormalize
from .video_inventory import PPCVideoInventory
from .voice import PPCVoiceRoute
from .prepared_shots import PPCPrepareShotTexts, PPCReadShotText
from .fixed_text_sequence import PPCFixedTextSequence
from .fixed_text_nodes import FIXED_TEXT_CLASS_MAPPINGS, FIXED_TEXT_DISPLAY
from .tranche5 import TRANCHE5_CLASS_MAPPINGS, TRANCHE5_DISPLAY

NODE_CLASS_MAPPINGS = {
    "PPCSingleSceneCharacterAsset": PPCSingleSceneCharacterAsset,
    "PPCSingleSceneProductAsset": PPCSingleSceneProductAsset,
    "PPCSingleSceneAudioPlan": PPCSingleSceneAudioPlan,
    "PPCSingleSceneSegment": PPCSingleSceneSegment,
    "PPCSingleSceneFragment": PPCSingleSceneFragment,
    "PPCSingleScenePacketMux": PPCSingleScenePacketMux,
    "PPCSingleSceneQuality": PPCSingleSceneQuality,
    "PPCSingleSceneVoiceRoute": PPCSingleSceneVoiceRoute,
    "PPCOpeningClauseProjection": PPCOpeningClauseProjection,
    "PPCClosingReferenceSlot": PPCClosingReferenceSlot,
    "PPCReferenceCaptionBox": PPCReferenceCaptionBox,
    "PPCMediaMissing": PPCMediaMissing,
    "PPCVideoInventory": PPCVideoInventory,
    "PPCReferenceInputAdapter": PPCReferenceInputAdapter,
    "PPCStoryboardParser": PPCStoryboardParser,
    "PPCVoiceRoute": PPCVoiceRoute,
    "PPCResultGuard": PPCResultGuard,
    "PPCRequireRunnerSuccess": PPCRequireRunnerSuccess,
    "PPCCheckedNativePlan": PPCCheckedNativePlan,
    "PPCTerminalMinimumDelivery": PPCTerminalMinimumDelivery,
    "PPCTerminalCustomMinimumDuration": PPCTerminalCustomMinimumDuration,
    "PPCTerminalDeliveryFloorCheck": PPCTerminalDeliveryFloorCheck,
    "PPCStoryboardNormalize": PPCStoryboardNormalize,
    "PPCPausePolicy": PPCPausePolicy,
    "PPCClockBridge": PPCClockBridge,
    "PPCClockToWindows": PPCClockToWindows,
    "PPCDurationPlan": PPCDurationPlan,
    "PPCMeasuredDialogueBind": PPCMeasuredDialogueBind,
    "PPCExactLine": PPCExactLine,
    "PPCCustomDuration": PPCCustomDuration,
    "PPCSpeechEdgeTrim": PPCSpeechEdgeTrim,
    "PPCDialogueIntervalSplit": PPCDialogueIntervalSplit,
    "PPCLongEstimateSplit": PPCLongEstimateSplit,
    "PPCNativeWindowSplit": PPCNativeWindowSplit,
    "PPCFrameGridFit": PPCFrameGridFit,
    "PPCWithoutVoiceDurationPlan": PPCWithoutVoiceDurationPlan,
    "PPCTimingHints": PPCTimingHints,
    "PPCCausalPace": PPCCausalPace,
    "PPCAutoDurationEstimate": PPCAutoDurationEstimate,
    "PPCDurationProjection": PPCDurationProjection,
    "PPCTimingProjectionApply": PPCTimingProjectionApply,
    "PPCClipTimingAssembly": PPCClipTimingAssembly,
    "PPCShotScope": PPCShotScope,
    "PPCEmptySceneScope": PPCEmptySceneScope,
    "PPCShotOpening": PPCShotOpening,
    **FIXED_TEXT_CLASS_MAPPINGS,
    "PPCPrepareShotTexts": PPCPrepareShotTexts,
    "PPCReadShotText": PPCReadShotText,
    "PPCFixedTextSequence": PPCFixedTextSequence,
    **TRANCHE5_CLASS_MAPPINGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCSingleSceneCharacterAsset": "PPC Single Scene Character Asset",
    "PPCSingleSceneProductAsset": "PPC Single Scene Product Asset",
    "PPCSingleSceneAudioPlan": "PPC Single Scene Audio Plan",
    "PPCSingleSceneSegment": "PPC Single Scene Segment",
    "PPCSingleSceneFragment": "PPC Single Scene Fragment",
    "PPCSingleScenePacketMux": "PPC Single Scene Packet Mux",
    "PPCSingleSceneQuality": "PPC Single Scene Quality",
    "PPCSingleSceneVoiceRoute": "PPC Single Scene Voice Route",
    "PPCClosingReferenceSlot": "PPC Closing Reference Slot",
    "PPCReferenceCaptionBox": "PPC Reference Caption Box",
    "PPCMediaMissing": "PPC Media Missing",
    "PPCVideoInventory": "PPC Video Inventory",
    "PPCReferenceInputAdapter": "PPC Reference Input Adapter",
    "PPCStoryboardParser": "PPC Storyboard Parser",
    "PPCVoiceRoute": "PPC Voice Route",
    "PPCResultGuard": "PPC Result Guard",
    "PPCRequireRunnerSuccess": "PPC Require Runner Success",
    "PPCCheckedNativePlan": "PPC Checked Native Plan",
    "PPCTerminalMinimumDelivery": "PPC Terminal Minimum Delivery",
    "PPCTerminalCustomMinimumDuration": "PPC Terminal Custom Minimum Duration",
    "PPCTerminalDeliveryFloorCheck": "PPC Terminal Delivery Floor Check",
    "PPCStoryboardNormalize": "PPC Storyboard Normalize",
    "PPCPausePolicy": "PPC Pause Policy",
    "PPCClockBridge": "PPC Clock Bridge",
    "PPCClockToWindows": "PPC Clock To Windows",
    "PPCDurationPlan": "PPC Duration Plan",
    "PPCMeasuredDialogueBind": "PPC Measured Dialogue Bind",
    "PPCExactLine": "PPC Exact Line",
    "PPCCustomDuration": "PPC Custom Duration",
    "PPCSpeechEdgeTrim": "PPC Speech Edge Trim",
    "PPCDialogueIntervalSplit": "PPC Dialogue Interval Split",
    "PPCLongEstimateSplit": "PPC Long Estimate Split",
    "PPCNativeWindowSplit": "PPC Native Window Split",
    "PPCFrameGridFit": "PPC Frame Grid Fit",
    "PPCWithoutVoiceDurationPlan": "PPC Without Voice Duration Plan",
    "PPCTimingHints": "PPC Timing Hints",
    "PPCCausalPace": "PPC Causal Pace",
    "PPCAutoDurationEstimate": "PPC Auto Duration Estimate",
    "PPCDurationProjection": "PPC Duration Projection",
    "PPCTimingProjectionApply": "PPC Timing Projection Apply",
    "PPCClipTimingAssembly": "PPC Clip Timing Assembly",
    "PPCShotScope": "PPC Shot Scope",
    "PPCEmptySceneScope": "PPC Empty Scene Scope",
    "PPCShotOpening": "PPC Shot Opening",
    **FIXED_TEXT_DISPLAY,
    "PPCPrepareShotTexts": "PPC Prepare Shot Texts",
    "PPCReadShotText": "PPC Read Shot Text",
    "PPCFixedTextSequence": "PPC Fixed Text Sequence",
    **TRANCHE5_DISPLAY,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

from .refmod_consumer import PPCRefModVisualWindowV2, PPCRefModVisualReuseV2, PPCRefModPersonReuseV1, PPCRefModShotScopeV1, PPCRefModDualReuseV1
for _node in (PPCRefModVisualWindowV2, PPCRefModVisualReuseV2, PPCRefModPersonReuseV1, PPCRefModShotScopeV1, PPCRefModDualReuseV1):
    if _node.__name__ in NODE_CLASS_MAPPINGS:
        raise RuntimeError("Duplicate RefMod node ID")
    NODE_CLASS_MAPPINGS[_node.__name__] = _node
    NODE_DISPLAY_NAME_MAPPINGS[_node.__name__] = _node.__name__
