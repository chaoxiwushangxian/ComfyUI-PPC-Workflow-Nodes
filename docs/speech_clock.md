# PPCSpeechAdaptiveClock

Use this node before video generation on a continuous dialogue guide. It takes one mono or stereo AUDIO clip, the available speaking time in seconds, and optional timing text. Supply an empty string for audio alone. It returns AUDIO and STRING.

The transform uses a single time map for both channels and waveform similarity overlap-add. It reserves time for short speech transitions and phrase endings near long quiet intervals. Input shorter than the budget remains unchanged. The caller handles any trailing silence separately. Non-finite input, a silent track, and compression beyond 2× are rejected.

Timing text may contain markers such as ⟦WX0.2|1.3⟧ measured in seconds on the input guide. Each is replaced with its interval on the output clock rounded to hundredths of a second. The map is approximate within the alignment window. It does not detect speakers, recognize speech, or certify lip sync. Verify the full generated track independently before delivery.

Uses the host NumPy, SciPy and PyTorch. No external services or model downloads.
