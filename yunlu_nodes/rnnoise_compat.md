# PPC RNNoise Denoise

PPCRNNoiseDenoiseCompat keeps the AUDIO ports and BOOLEAN limit_ceiling
widget. The implementation uses the local rnnoise_backend module and no
longer depends on a second node being registered in the worker.

For new installations use the rnnoise extra (pyrnnoise==0.4.6).
Workers with an existing pyrnnoise installation use its bundled native
library if it provides the RNNoise PCM functions and 480-sample frames.
Unsupported libraries raise an error. No file readers or downloads are needed.
Keep the host torch and torchaudio versions. Other nodes can load without
this extra. Verify the enabled branch on a worker with an actual audio
sample. Verify that the disabled branch passes the original samples through.

See docs/licenses/Egregora-MIT.txt for the upstream license.
