"""Keep independently generated shots scoped to their authored visual events."""
import json
import re

DIALOGUE = re.compile(r"<d>.*?</d>", re.S)
PICTURE = re.compile(r"<Picture\s+(\d+)>")
SUBJECT = re.compile(r"<Subject\s+(\d+)>|\(S(\d+)\)")
OFFSCREEN = r"\boff[- ]?screen\s+(?:voice[- ]?over|voice|narration|narrator)\b|\bvoice[- ]?over\b|画外音|旁白"
ON_CAMERA = r"\bon[- ]?camera\b|\bto (?:the )?camera\b|对镜头|出镜"
NEGATED_VOICE = r"\b(?:not|never|no)\b[^.;\n]{0,20}(?:" + OFFSCREEN + r")|(?:不是|不用|不要|并非)(?:" + OFFSCREEN + r")"
INVISIBLE = re.compile(
    r"\b(?:no\s+(?:human\s+)?(?:faces?|heads?|people|person)\s+(?:(?:is|are)\s+)?(?:visible|shown|in (?:the )?(?:frame|shot))|"
    r"(?:faces?|heads?)\s+(?:is|are)\s+(?:not visible|not shown|out of frame)|"
    r"(?:no on[- ]screen (?:person|speaker) is speaking)|(?:without showing (?:a |the |any )?(?:face|person)))\b"
    r"|(?:不露脸|不露人脸|画面中没有人脸|无人出镜|画面无人)", re.I,
)
OBJECT_MOUTH = re.compile(
    r"\bmouth\s+of\s+(?:a|an|the)\s+(?:[\w-]+\s+){0,2}"
    r"(?:pot|kettle|cup|bowl|jar|bottle|container|vessel|bag|tube|pipe|cave|river)\b", re.I,
)
VISIBLE = re.compile(
    r"\b(?:face|facial|head|torso|shoulders?|lips|mouth|portrait|selfie|glasses|full[- ]body|"
    r"over[- ]the[- ]shoulder|eye contact|on[- ]camera|mirror|reflection|smil\w*|nods?|"
    r"sits?|seated|stands?|standing|walks?|walking)\b|looks? (?:at|into) the camera"
    r"|\b(?:woman|man|person|speaker|operator)\s+(?:is\s+)?(?:visible|shown|in frame|appears)\b"
    r"|露脸|露出.{0,5}脸|正脸|侧脸|对镜头", re.I,
)
HEADINGS = re.compile(r"(?m)^(subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music):[ \t]*\n")
SHOT = re.compile(r"(?m)^\s*\[Shot\s+(\d+)\]")
SHOT_QUALIFIER = re.compile(
    r"\b(?:in|during)\s+(?:the|a|an)\s+(?:[\w-]+\s+){0,5}(?:close[- ]up|insert|shot)\b"
    r"|(?:在|用于).{0,20}(?:特写|插镜|镜头)(?:中|时)?", re.I,
)
NARRATIVE = re.compile(
    r"\b(?:then\s+(?:shows?|moves?|cuts?|returns?|ends?)|moves?\s+from.+?\b(?:into|to)\b|"
    r"(?:the|this)\s+(?:piece|video|film)\s+(?:starts?|begins?|ends?|opens?|closes?))\b"
    r"|(?:全片|整片).{0,35}(?:先|再|最后)|从.{2,60}(?:切换到|转到)", re.I,
)
PROCESS = re.compile(
    r"\b(?:pours?|trickles?|drops?|lowers?|pushes?|slides?|presses?|adds?)\b[^;。\n]{0,110}"
    r"(?:;|then|followed by)[^。\n]{0,170}\b(?:unfolds?|opens?|turns?|changes?|dissolves?|"
    r"melts?|expands?|forms?|separates?|disperses?)\b"
    r"|(?:倒入|放入|滴入|推入|按下)[^。\n]{0,65}(?:再|然后|随后|；)[^。\n]{0,85}(?:展开|舒展|变色|溶解|融化|分离|散开|成形)", re.I,
)
PROTECTED = ("raw_passthrough", "continuation", "guide_enabled", "internal_split_origin",
             "first_frame_enabled", "boundary_image_inherit")


def subjects(text):
    return {a or b for a, b in SUBJECT.findall(text)}


def isolate_voice_visual(segment, env):
    """Populate the existing reference-narrowing context without touching audio."""
    segment.pop("regex_memo_v1", None)
    inventory = env.get("inventory", {})
    slots = segment.get("original_slots", [])
    units = segment.get("speaker_units", [])
    origins = segment.get("action_provenance", [])
    provenance = {item["source_block"]: item for item in origins}
    if (not env.get("structured") or not inventory.get("audios") or not units
            or any(segment.get(flag) for flag in PROTECTED) or segment.get("reference_scope")
            or sorted(slots) != sorted(inventory.get("images", []))
            or len(provenance) != len(units)):
        return segment

    speakers = set()
    visual = []
    for unit in units:
        item = provenance.get(unit["source_block"])
        if item is None:
            return segment
        speaker = str(unit.get("subject", ""))
        content = item["original_action"]
        # The source parser stores the dialogue separately. Use the joined form
        # for the same rule when a serialized source includes the dialogue.
        label_side = content.split("<d>", 1)[0]
        clauses = [clause for line in label_side.splitlines() for clause in re.split(r"(?<=[.!?。！？])(?=\s+)", line)]
        labels = [
            line for line in clauses if (speaker in subjects(line) or re.match(r"\s*S" + re.escape(speaker) + r"\b", line))
            and re.search(OFFSCREEN, line, re.I)
            and not re.search(ON_CAMERA, line, re.I)
            and not re.search(NEGATED_VOICE, line, re.I)
        ]
        if len(labels) != 1:
            return segment
        speakers.add(speaker)
        # Keep text after the label, including framing or visibility directions.
        remaining = DIALOGUE.sub("", content.replace(labels[0], "", 1))
        # A bare speaker label introduces the following dialogue, without placing
        # its speaker in frame. Keep every line that describes a visible action.
        sid = re.escape(speaker)
        cue = r"(?m)^[ \t]*(?:<Subject\s+" + sid + r">[ \t]*)?(?:\(S" + sid + r"\)[ \t]*)?:[ \t]*$"
        visual.append(re.sub(cue, "", remaining))

    visual_text = OBJECT_MOUTH.sub("", INVISIBLE.sub("", "\n".join(visual)))
    visible_subjects = subjects(visual_text)
    direct = {int(number) for number in PICTURE.findall(visual_text)}
    if visible_subjects & speakers or VISIBLE.search(visual_text) or not direct or not direct <= set(slots):
        return segment
    others = visible_subjects - speakers
    for binding in segment.get("bindings", []):
        if set(binding.get("subject_ids", [])) & others and binding["roles"] == ["speaker_identity"]:
            direct.add(binding["original_slot"])
    selected = [slot for slot in slots if slot in direct]
    if 0 < len(selected) < len(slots):
        segment["scope_pipeline_context_v1"] = {
            "slots": slots, "selected": selected, "speakers": sorted(speakers), "others": sorted(others),
        }
    return segment


def localize_prompt(payload, segment, env):
    """Scope inherited prose and require authored transitions in the visible take."""
    if not env.get("structured") or any(segment.get(flag) for flag in PROTECTED):
        return payload
    provenance = segment.get("action_provenance", [])
    actions = [DIALOGUE.sub("", item.get("original_action", "")) for item in provenance]
    source = env.get("source", "")
    shot_ids = {match for action in actions for match in SHOT.findall(action)}
    if len(shot_ids) != 1 or len(SHOT.findall(source)) <= 1:
        return payload
    original = payload["prompt"]
    marks = {match[1]: match for match in HEADINGS.finditer(original)}
    if list(marks) != ["subject_definitions", "summary", "retention_analysis", "detailed_description",
                       "overall_soundscape", "non_diegetic_music"]:
        return payload
    start = marks["summary"].end()
    stop = marks["retention_analysis"].start()
    summary = original[start:stop]
    sentences = re.split(r"(?<=[.!?。！？])\s+|\n+", summary.strip())
    kept = [sentence for sentence in sentences if not NARRATIVE.search(sentence)]
    prompt = original
    if kept != sentences:
        prompt = original[:start] + "\n".join(kept + [
            "Generate the current authored shot only. Use its detailed_description for all on-screen events."
        ]) + "\n" + original[stop:]
    # Remove only an authored retention sentence that names an explicitly
    # shot-qualified picture used by another source shot and absent here.
    allowed = {int(slot) for slot in PICTURE.findall("\n".join(actions))}
    detail = source.split("detailed_description:", 1)[-1].split("overall_soundscape:", 1)[0]
    foreign = {int(slot) for slot in PICTURE.findall(detail)} - allowed
    retention_source = source.partition("retention_analysis:")[2].partition("detailed_description:")[0]
    candidates = re.split(r"(?<=[.!?。！？])\s+|\n+", retention_source.strip())
    foreign_sentences = {
        PICTURE.sub("<Picture>", sentence.strip())
        for sentence in candidates
        if (refs := {int(slot) for slot in PICTURE.findall(sentence)}) and refs <= foreign
        and SHOT_QUALIFIER.search(sentence)
    }
    if foreign_sentences:
        headers = {match[1]: match for match in HEADINGS.finditer(prompt)}
        begin, end = headers["retention_analysis"].end(), headers["detailed_description"].start()
        parts = re.split(r"((?<=[.!?。！？])\s+|\n+)", prompt[begin:end])
        for index in range(0, len(parts), 2):
            if PICTURE.sub("<Picture>", parts[index].strip()) in foreign_sentences:
                parts[index] = ""
                if index + 1 < len(parts) - 1:
                    parts[index + 1] = ""
        prompt = prompt[:begin] + "".join(parts).rstrip() + "\n" + prompt[end:]
    if any(PROCESS.search(action) for action in actions):
        constraint = (
            "Show the authored physical steps in order within this shot. Start with the state immediately "
            "before the described contact or input, show the contact or input on screen, then show its "
            "effect as a continuous visible progression. Use the objects and physical changes specified "
            "in this shot and preserve their visible form until the authored change occurs.\n"
        )
        prompt = prompt.replace("detailed_description:\n", "detailed_description:\n" + constraint, 1)
    if prompt == original:
        return payload
    if DIALOGUE.findall(prompt) != DIALOGUE.findall(original):
        raise ValueError("SHOT_SCOPE_DIALOGUE_CHANGED")
    return {**payload, "prompt": prompt}


class PPCShotVoiceVisualScopeV2:
    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("result_text", "result_json", "has_error")
    FUNCTION = "apply"
    CATEGORY = "PPC/H3"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {name: ("STRING", {"forceInput": True}) for name in ("input_text", "input_json")}}

    def apply(self, input_text, input_json):
        result = isolate_voice_visual(json.loads(input_text), json.loads(input_json))
        encoded = json.dumps(result, ensure_ascii=False)
        return encoded, encoded, False


class PPCShotLocalPromptV1:
    RETURN_TYPES = ("STRING",)
    FUNCTION = "apply"
    CATEGORY = "PPC/H3"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {name: ("STRING", {"forceInput": True}) for name in
                             ("payload", "segment", "environment")}}

    def apply(self, payload, segment, environment):
        result = localize_prompt(json.loads(payload), json.loads(segment), json.loads(environment))
        return (json.dumps(result, ensure_ascii=False),)


NODE_CLASS_MAPPINGS = {
    "PPCShotVoiceVisualScopeV2": PPCShotVoiceVisualScopeV2,
    "PPCShotLocalPromptV1": PPCShotLocalPromptV1,
}

from .fixed_workflow_ops import NODE_CLASS_MAPPINGS as FIXED_WORKFLOW_OPS

if NODE_CLASS_MAPPINGS.keys() & FIXED_WORKFLOW_OPS.keys():
    raise RuntimeError("Duplicate shot isolation node class")
NODE_CLASS_MAPPINGS.update(FIXED_WORKFLOW_OPS)
