from .continuous_drama import NODE_CLASS_MAPPINGS as binding
from .action_nodes import NODE_CLASS_MAPPINGS as actions
NODE_CLASS_MAPPINGS = {**binding, **actions}

from .final_cut_node import PPCProposeImmediateClose, PPCReviewImmediateClose, PPCVerifiedFinalCut
NODE_CLASS_MAPPINGS["PPCVerifiedFinalCut"] = PPCVerifiedFinalCut
NODE_CLASS_MAPPINGS["PPCProposeImmediateClose"] = PPCProposeImmediateClose
NODE_CLASS_MAPPINGS["PPCReviewImmediateClose"] = PPCReviewImmediateClose

from .hold_window_node import PPCNativeHoldWindow
NODE_CLASS_MAPPINGS["PPCNativeHoldWindow"] = PPCNativeHoldWindow

from .export_check_node import PPCVerifyNativeExport
NODE_CLASS_MAPPINGS["PPCVerifyNativeExport"] = PPCVerifyNativeExport

from .terminal_speech_policy import PPCNativeTailAllocation, PPCTerminalSpeechPolicy
NODE_CLASS_MAPPINGS["PPCTerminalSpeechPolicy"] = PPCTerminalSpeechPolicy
NODE_CLASS_MAPPINGS["PPCNativeTailAllocation"] = PPCNativeTailAllocation

from .asr_dispute_node import PPCSingleCharacterASRReview
NODE_CLASS_MAPPINGS["PPCSingleCharacterASRReview"] = PPCSingleCharacterASRReview

from .verified_speech_window import PPCSpeechBoundaryProposal, PPCVerifySpeechBoundary
NODE_CLASS_MAPPINGS["PPCSpeechBoundaryProposal"] = PPCSpeechBoundaryProposal
NODE_CLASS_MAPPINGS["PPCVerifySpeechBoundary"] = PPCVerifySpeechBoundary
