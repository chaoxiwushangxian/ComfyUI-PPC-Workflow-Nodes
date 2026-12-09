# H3 single-character ASR review model

`PPCSingleCharacterASRReview` needs a local faster-whisper model to independently check a disputed character window. Installing the node makes it discoverable. Provision the Python dependencies and model files on each worker that runs the review.

| Deployment item | Required value |
| --- | --- |
| Model | [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) |
| Model revision | `536b0662742c02347bc0e980a01041f333bce120` |
| Runtime path | `<ComfyUI models_dir>/whisper/faster-whisper-small/` |
| Files | `config.json`, `model.bin`, `tokenizer.json`, and the snapshot's `vocabulary.txt` |
| `model.bin` SHA-256 | `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671` |
| Runtime | `faster-whisper` with CTranslate2 CPU INT8, NumPy, and SciPy |

Provision the files from the pinned MIT-licensed upstream snapshot before worker startup. The node loads locally and performs no on-demand model download. Keep the model installed as a separate worker asset.

Verify on the target worker with an AUDIO object that has a single batch, its original waveform and its sample rate. Use a known single-character dispute that reaches the independent decoder. The JSON must contain a localized PCM window and a completed recognition decision. A node catalog entry or a `review` result with `error_type: FileNotFoundError` does not prove model readiness. The full-transcript and delivery checks still apply.
