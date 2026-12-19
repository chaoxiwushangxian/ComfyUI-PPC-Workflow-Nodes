# PPCOralLipBatch

For a single visible speaker. Input is a frame batch plus a preloaded human LivePortrait pipeline and matching cropper. Output is a frame batch with the original frame count and an integer count of composited frames. No audio processing or model download occurs in this node.

Requires the host PyTorch and NumPy plus the ComfyUI-LivePortrait node classes LivePortraitCropper, LivePortraitProcess and LivePortraitComposite. The implementation needs their Python process methods, 203 landmarks in source-image coordinates and the original-to-crop matrix. Check these interfaces against the installed version before deployment.

Use reduction 0 for bypass. A value of 0.22 requests up to 22 percent less distance between the target inner-lip landmarks. The rendered change can differ. The source crop and its landmarks are not modified. Frames without usable face crops, near-closed lips or small mouth regions pass through. Unexpected schema and frame count changes raise errors. Multiple speakers and identity switches are outside the intended scope.

Validate output with supplied audio, sustained speech, silence, head turns, brief face loss, mask boundaries, texture and long-batch memory checks. Offline tests do not verify the installed renderer.
