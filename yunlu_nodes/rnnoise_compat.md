# PPC RNNoise Denoise

PPCRNNoiseDenoiseCompat keeps the AUDIO ports and BOOLEAN limit_ceiling
widget. The implementation uses the local rnnoise_backend module and no
longer depends on a second node being registered in the worker.

Install the rnnoise extra (pyrnnoise==0.4.6) in each execution environment.
Keep the host torch and torchaudio versions. Other nodes can load without
this extra. Verify the enabled branch on a worker with an actual audio
sample. Verify that the disabled branch passes the original samples through.

See docs/licenses/Egregora-MIT.txt for the upstream license.
