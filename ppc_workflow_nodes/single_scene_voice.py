"""Select only one fixed narration recipe at execution time."""

PRESET_VOICES = {
    "小何（女声）": "zh_female_xiaohe_uranus_bigtts",
    "Vivi（女声）": "zh_female_vv_uranus_bigtts",
    "云舟（男声）": "zh_male_m191_uranus_bigtts",
    "小天（男声）": "zh_male_taocheng_uranus_bigtts",
}
DEFAULT_PRESET_VOICE = "小何（女声）"


def _preset(graph, text, speaker):
    return graph.node(
        "RH_BytedanceDoubaoSeedTts20", text=text, model="", speaker=speaker,
        format="wav", speech_rate=10, pitch=0, loudness_rate=0, silence_duration=0,
        sample_rate="", explicit_language="", explicit_dialect="", ssml="", section_id="",
        context_texts="像真人口播一样自然地说，语调有起伏、有抑扬顿挫，按标点自然停顿，感叹句和问句要带出情绪，不要平铺直叙。",
        seed=666, skip_error=False, enable_subtitle=False, disable_markdown_filter=False,
        tone_fidelity=False, bit_rate=0, disable_default_bit_rate=False,
        latex_parser="", enable_latex_tn=False, max_length_to_filter_parenthesis=100, disable_emoji_filter=False,
        aigc_metadata_enable=False, aigc_watermark=False, aigc_metadata_content_producer="",
        aigc_metadata_produce_id="", aigc_metadata_content_propagator="", aigc_metadata_propagate_id="",
    ).out(0)


def _reference(graph, text, reference_audio):
    quality = graph.node(
        "T8_IndexTTS25_ReferenceQuality", audio=reference_audio, auto_prepare=False,
        silence_padding_ms=150, maximum_seconds=15,
    )
    analysis = graph.node("LoadJsonFromText", data=quality.out(1))
    summary_text = graph.node(
        "StringFormat", f_string='{{"duration":{a[original][duration_seconds]},"silence":{a[original][silence_ratio]}}}',
        **{"values.a": analysis.out(0)},
    )
    summary = graph.node("LoadJsonFromText", data=summary_text.out(0))
    duration = graph.node("GetFloatFromJson", json=summary.out(0), key="duration")
    silence = graph.node("GetFloatFromJson", json=summary.out(0), key="silence")
    invalid = graph.node(
        "ComfyMathExpression", expression="(a <= 0) + (b >= 1) + (b < 0)",
        **{"values.a": duration.out(0), "values.b": silence.out(0)},
    )
    gate = graph.node("ExecutionBlocker", input=reference_audio, block=invalid.out(2), verbose=True)
    signal = graph.node("Resample Audio (HQ)", audio=gate.out(0), mode="scipy_polyphase", kaiser_beta=14.769, target_sr=48_000)
    info = graph.node("AudioInfoNode", audio=signal.out(0))
    padded = graph.node("AudioPad", audio=signal.out(0), pad_left=4800, pad_right=4800, pad_mode="constant")
    clipped = graph.node("TrimAudioDuration", audio=padded.out(0), duration=info.out(2), start_index=.12)
    return graph.node(
        "IndexTTS2BaseNode", text=text, reference_audio=clipped.out(0), mode="Auto",
        num_beams=3, seed=999, max_tokens_per_sentence=120, max_mel_tokens=1815,
        top_p=.9, top_k=30, temperature=.8, do_sample_mode="off", repetition_penalty=10, length_penalty=0,
    ).out(0)


class PPCSingleSceneVoiceRoute:
    CATEGORY = "PPC/Single Scene"
    FUNCTION = "route"
    RETURN_TYPES = ("AUDIO",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"text": ("STRING", {"forceInput": True}), "use_preset": ("BOOLEAN", {"forceInput": True})},
            "optional": {
                "reference_audio": ("AUDIO", {"rawLink": True}),
                "preset_voice": (list(PRESET_VOICES), {"default": DEFAULT_PRESET_VOICE}),
            },
        }

    def route(self, text, use_preset, reference_audio=None, preset_voice=DEFAULT_PRESET_VOICE):
        from comfy_execution.graph_utils import GraphBuilder, is_link

        if not text.strip():
            raise ValueError("请在口播内容中填写要念出的台词，再生成。")
        if not use_preset and not is_link(reference_audio):
            raise ValueError("参考音频无法读取，请重新上传或留空使用默认配音。")
        graph = GraphBuilder()
        if use_preset:
            speaker = PRESET_VOICES.get(preset_voice)
            if speaker is None:
                raise ValueError("请选择页面提供的配音音色，或上传参考录音。")
            audio = _preset(graph, text, speaker)
        else:
            audio = _reference(graph, text, reference_audio)
        return {"result": (audio,), "expand": graph.finalize()}
