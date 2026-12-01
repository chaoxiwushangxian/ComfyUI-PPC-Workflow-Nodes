# H3 native speaker windows

`PPCNativeSpeakerWindows` receives a `MODEL` and a connected `STRING` named `prompt` and returns one `MODEL`. Put it on the positive, two-reference H3 model path. The native layout must pack the standalone voice references in A then B order, corresponding to Audio 1 and Audio 2. The host supplies PyTorch and the native H3 DiT replacement and attention callback interfaces.

The node recognizes complete A/B timing in this format:

```text
A alone speaks with <Audio 1> from 0:00.00, finishes by 0:00.20: <d>First sample.</d>
B alone speaks with <Audio 2> from 0:00.30, finishes by 0:00.50: <d>Second sample.</d>
```

For complete timing, a cloned model limits direct attention from each target audio window to its own voice reference. Silent windows exclude both voice references and other streams retain their native attention visibility. Untimed, partly timed and single-speaker prompts return the original model. Conflicting intervals, incompatible callbacks and pre-existing overrides fail explicitly.

For the KJNodes MiniMax H3 Memory Efficient Sage patch, the block replacement uses the native H3 `attention` callback and calls the installed Sage kernel on each filtered Q/K/V group. The original Sage forward retains its projections, rotary embeddings, native head groups and output projection. Other implementations may still trigger the bypass error if they do not honor the block or attention override interfaces.

Run the synthetic tests from the repository root with the host Python:

```console
python -B -m unittest discover -s tests -p test_native_speaker_windows.py -v
```

The tests use CPU tensors and synthetic H3 block callbacks, including a consuming Sage-kernel substitute. Cloud Sage compatibility and voice quality still require runtime validation.
