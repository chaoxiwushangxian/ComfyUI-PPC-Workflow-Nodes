# PPC RNNoise Denoise

`PPCRNNoiseDenoiseCompat` uses ComfyUI's standard `BOOLEAN` widget for
`limit_ceiling`. It keeps all other inputs, their order and defaults, and
the `AUDIO` output. It delegates execution to the host's already-installed
`Egregora_RNNoise_Denoise` without replacing that class or its algorithm.

Install this package alongside Egregora Audio Super Resolution on the
RunningHub editor and execution environments. Select the PPC class in a
private copy, restore node parameters and connections, and verify a
save-and-readback before exercising the enabled branch.
