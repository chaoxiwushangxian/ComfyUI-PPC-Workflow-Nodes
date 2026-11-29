"""Fixed-function ComfyUI nodes for locked authored dialogue and visual-only expansion."""
import json
import re
from .wenxi_dialogue_guard_wenxi_native_authored_timeline import WenxiAuthoredTimelineGuard

from .wenxi_dialogue_guard_core import LABELLED, SPEECH, SPOKEN, SYSTEM, allocate, assemble, extract_turns, source_matches

# The compiler targets natural dialogue in a continuous take. Authored cuts
# and existing structured prompts retain their current workflow route.
SPECIAL_DIRECTION = re.compile(
    r"切镜|切到|切至|转场|分镜|内心独白|镜头\s*[2-9二三四五六七八九]|"
    r"<(?:Image|Subject)\b|@(?:图片|音频)|<d>", re.I
)

VOICE_DECLARATION = re.compile(r"(?m)^[ \t]*(?P<role>[\w·-]{1,18})音色[ \t]*[:：][ \t]*<Audio (?P<slot>[12])>[ \t]*$")
OFFSCREEN_TURN = re.compile(r"(?m)^(?P<role>[\w·-]{1,18})[ \t]*[（(](?:画外音|画外|旁白)[）)](?=[^\r\n]*[：:])")

def prepare_source(source, duration, mode, creative, audio1_present=False, audio2_present=False):
    if mode not in (0, 1, 2, 3) or not creative or duration < 5 or SPECIAL_DIRECTION.search(source):
        return "", "", False
    declared = {}
    for match in VOICE_DECLARATION.finditer(source):
        role,slot=match["role"],int(match["slot"])
        if role in declared or slot in declared.values():
            return "", "", False
        declared[role]=slot
    with_no_refs=VOICE_DECLARATION.sub("",source)
    active={i for i, flag in enumerate((audio1_present,audio2_present),1) if flag}
    # A slot-2-only submission has no confirmed H3 compaction contract.
    if (mode==3 and active=={2}) or (mode!=3 and declared) or set(declared.values())!=active or "<Audio" in with_no_refs:
        return "", "", False
    offscreen=[match["role"] for match in OFFSCREEN_TURN.finditer(with_no_refs)]
    normalized=OFFSCREEN_TURN.sub(lambda match:match["role"]+" ",with_no_refs)
    if re.search(r"画外|旁白",normalized):
        return "", "", False
    if not (SPOKEN.search(normalized) or LABELLED.search(normalized) or re.search(rf"{SPEECH}\s*[:：]", normalized)):
        return "", "", False
    matched=source_matches(with_no_refs)
    prelim=extract_turns(normalized)
    if offscreen and len(matched)!=len(prelim):
        return "", "", False
    for index,turn in enumerate(prelim):
        turn["on_camera"]=not (offscreen and bool(OFFSCREEN_TURN.match(matched[index][0])))
        turn["audio_slot"]=declared.get(turn["role"])
    if not any(t["on_camera"] for t in prelim) or set(declared)-{t["role"] for t in prelim}:
        return "", "", False
    turns,frames=allocate(prelim,duration)
    clean=LABELLED.sub("",SPOKEN.sub(lambda match:match["head"].rstrip("，, "),normalized))
    if offscreen:
        role_line = r"(?m)^[ \t]*(?:" + "|".join(re.escape(role) for role in set(offscreen)) + r")[ \t]*$"
        clean = re.sub(role_line, "", clean)
        clean = re.sub(r"[^。！？\r\n]*(?:只在[^。！？\r\n]*(?:说话|讲话)|画外音|旁白)[^。！？\r\n]*[。！？]?", "", clean)
    action_plan = [
        {key: item[key] for key in ("number", "role", "subject", "sourceAction")}
        for item in turns if item["on_camera"]
    ]
    directive = SYSTEM
    if offscreen:
        directive += "\nOnly actors listed in assigned_actions are visible. Return exactly the listed beat numbers. Do not add missing numbers or name any additional actor."
    request=directive+"\n"+json.dumps(
        {"original_visuals":clean,"assigned_actions":action_plan},ensure_ascii=False)
    return request,json.dumps({"turns":turns,"frames":frames},ensure_ascii=False),True

def finish_expansion(plan, reply):
    if len(reply) > 16000:
        raise ValueError("扩写回稿过长")
    # Compatible with a JSON response or a single whole-response Markdown JSON block.
    fenced = re.fullmatch(r"\s*```(?:json)?\s*([\s\S]+?)\s*```\s*", reply, re.I)
    data = json.loads(fenced[1] if fenced else reply)
    source = json.loads(plan)
    if not isinstance(data, dict) or set(data) != {"opening", "beats", "closing", "soundscape"}:
        raise ValueError("扩写回稿字段不符")
    if not isinstance(data["beats"], list) or any(
        not isinstance(beat, dict) or set(beat) != {"number", "subject", "action"}
        or type(beat["number"]) is not int or type(beat["subject"]) is not int
        for beat in data["beats"]
    ):
        raise ValueError("扩写回稿的动作轮次格式不符")
    locked = source["turns"]
    visible = [turn for turn in locked if turn.get("on_camera", True)]
    if len(visible) != len(locked):
        expected = [(turn["number"], turn["subject"]) for turn in visible]
        actual = [(beat["number"], beat["subject"]) for beat in data["beats"]]
        # Returned array order cannot move dialogue. Only the exact one-to-one
        # visible beat keys are admissible, and the original locked order wins.
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise ValueError("Expanded visual beat keys no longer match visible turns")
        by_number = {beat["number"]: beat for beat in data["beats"]}
        data["closing"] = "The view holds on the same visible subjects and settled scene."
        data["beats"] = [
            by_number[turn["number"]] if turn.get("on_camera", True) else
            {"number": turn["number"], "subject": turn["subject"],
             "action": "The visible listener keeps the same posture and maintains visual attention."}
            for turn in locked
        ]
    return assemble(data, source["turns"], source["frames"]) + (
        "\n\nDialogue is spoken audio only. Keep the image free of generated subtitles, captions, titles, labels, added lettering, and watermarks. Preserve existing reference-image details."
    )


class WenxiPrepareLockedDialogue:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source": ("STRING", {"forceInput": True}),
                             "duration": ("FLOAT", {"forceInput": True}),
                             "mode": ("INT", {"forceInput": True}),
                             "creative": ("BOOLEAN", {"forceInput": True}),
                             "audio1_present": ("BOOLEAN", {"forceInput": True, "lazy": True}),
                             "audio2_present": ("BOOLEAN", {"forceInput": True, "lazy": True})}}

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("visual_expansion_request", "locked_dialogue_plan", "eligible")
    FUNCTION = "prepare"
    CATEGORY = "Wenxi/prompt"

    def check_lazy_status(self, source, duration, mode, creative, audio1_present=None, audio2_present=None):
        if mode != 3 or not creative or SPECIAL_DIRECTION.search(source):
            return []
        return [name for name, value in (("audio1_present", audio1_present), ("audio2_present", audio2_present)) if value is None]

    def prepare(self, source, duration, mode, creative, audio1_present=None, audio2_present=None):
        return prepare_source(source, duration, mode, creative, bool(audio1_present), bool(audio2_present))


class WenxiApplyLockedDialogue:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plan": ("STRING", {"forceInput": True}),
                             "visual_reply": ("STRING", {"forceInput": True}),
                             "fallback": ("STRING", {"forceInput": True, "lazy": True})}}

    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("h3_prompt", "expanded")
    FUNCTION = "apply"
    CATEGORY = "Wenxi/prompt"

    def check_lazy_status(self, plan, visual_reply, fallback=None):
        if fallback is None:
            try:
                finish_expansion(plan, visual_reply)
            except (TypeError, ValueError, KeyError):
                return ["fallback"]
        return []

    def apply(self, plan, visual_reply, fallback=None):
        try:
            return finish_expansion(plan, visual_reply), True
        except (TypeError, ValueError, KeyError):
            return fallback, False


NODE_CLASS_MAPPINGS = {
    "WenxiPrepareLockedDialogue": WenxiPrepareLockedDialogue,
    "WenxiApplyLockedDialogue": WenxiApplyLockedDialogue,
}

NODE_CLASS_MAPPINGS["WenxiAuthoredTimelineGuard"] = WenxiAuthoredTimelineGuard
