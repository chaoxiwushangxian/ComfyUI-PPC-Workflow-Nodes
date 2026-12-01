# ComfyUI Yunlu H3 Pause Guard

ComfyUI custom node for MiniMax H3 and SelfLift. It analyzes the final narration waveform and limits abrupt video latent changes immediately before speech resumes. It preserves the audio latent and only patches the model supplied to the low-resolution sampler.

## Install

Clone this repository into the ComfyUI custom_nodes directory and restart ComfyUI. The node uses the PyTorch installation supplied by ComfyUI.

## Connect

1. Connect the loaded MiniMax H3 model to the node model input.
2. Connect the final narration waveform to original_audio.
3. Connect the node output to SelfLift low_res_model. Keep the existing connection to high_res_model.
4. Keep the existing audio encode and final mux connections.

The node targets a 24 fps H3 workflow with the packed audio/video latent layout supported by the implementation. Local checks cover pause detection, selective video-latent limiting, and audio-latent identity. RunningHub availability and rendered lip-sync quality depend on separate deployment and verification.

## 中文说明

节点用最终配音的实际静音和接话时点约束低分采样。音频、高清采样和封装沿用原接线。这个仓库仅包含节点及用法，RunningHub 上线和成片效果需独立验证。


## Resume transition candidate

YunluH3PauseMotionGuardV2 supports a separate optional sampling_audio waveform when the internal conditioning clock differs from the delivered narration. original_audio remains the delivered audio clock. Connect the output only to SelfLift low_res_model.

The candidate constrains abrupt spatial changes in video latents, retains per-channel spatial means up to dtype precision, and leaves the packed audio unchanged. The original class and inputs remain available. This V2 requires RunningHub render verification before use in a published workflow.
