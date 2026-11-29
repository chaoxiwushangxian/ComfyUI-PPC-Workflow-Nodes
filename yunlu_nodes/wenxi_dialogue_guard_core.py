import re
from math import ceil

EXECUTION_LANGUAGE = re.compile(
    r"只说(?:下列|以下)|按(?:下列|以下).*执行|执行说明|原稿对白|验收要求|"
    r"\b(?:read|repeat|say|speak)\s+(?:only\s+)?(?:the\s+)?(?:following|below)\b|"
    r"\b(?:execution instructions|validation instructions|original script verbatim)\b",
    re.IGNORECASE,
)

AUDIO = re.compile(r"<Audio ([1-9]\d*)>", re.IGNORECASE)

def media_prose(text):
    """Validate descriptive content only. Execution notes never enter this renderer."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing descriptive prompt field")
    if EXECUTION_LANGUAGE.search(text) or re.search(r"</?d[>\s]",text,re.I) or AUDIO.search(text):
        raise ValueError("Execution language, dialogue or audio labels in description")
    return text.strip()

def clock(value):
    minutes,seconds=divmod(round(value*1000),60000)
    return f"{minutes:02d}:{seconds/1000:06.3f}"

FPS = 24

SPEECH = r"(?:说|问|答|回答|说道|问道|答道|补充|回应|喊|轻声说|低声问)"

SPOKEN = re.compile(rf"(?P<head>^.+?)(?P<verb>{SPEECH})\s*[:：]\s*(?P<quote>“[^”\r\n]+”|「[^」\r\n]+」|\"[^\"\r\n]+\")(?:[。.!]?[ \t]*)$", re.M)

LABELLED = re.compile(rf"^(?P<role>[\w· -]{{1,18}}?)\s*[:：]\s*(?P<quote>“[^”\r\n]+”|「[^」\r\n]+」|\"[^\"\r\n]+\")\s*$", re.M)

ACTION_START = r"(?:把|将|拿起|接稳|接过|接住|放下|端起|递出|递给|推开|扶着|望向|转身|走向|伸手|指着|抬头|低头|看[着向]|握着|眯起|整理)"

ROLE_IN_ACTION = re.compile(rf"^\s*([^\s、，,：:。.!?]{{1,18}}?)(?={ACTION_START}|[ \t，,])")

VOICE_IN_PROSE = re.compile(r'\b(?:speaks?|says?|asks?|replies?|whispers?|mutters?|shouts?|narrates?)\b|[“”「」"]|</?d[>\s]', re.I)

def source_matches(source):
    spoken = list(SPOKEN.finditer(source))
    spoken_starts = {match.start() for match in spoken}
    labels = [match for match in LABELLED.finditer(source) if match.start() not in spoken_starts]
    return sorted([*spoken, *labels], key=lambda match: match.start())


def extract_turns(source):
    """Require an unambiguous line speaker; keep every character inside speech quotes."""
    found = source_matches(source)
    roles, turns = {}, []
    spans = []
    for match in found:
        spans.append(match.span())
        groups = match.groupdict()
        role = groups.get("role")
        action = ""
        if role is None:
            action = groups["head"].strip().rstrip("，, ")
            head = ROLE_IN_ACTION.match(action + " ")
            if head is None:
                raise ValueError("请在该句写明说话人，可用「角色名：引号内的原话」")
            role = head[1]
        ident = roles.setdefault(role.strip(), len(roles)+1)
        text = groups["quote"][1:-1]
        if not text.strip() or "<" in text or ">" in text:
            raise ValueError("对白为空或含保留标记")
        turns.append({"number":len(turns)+1, "role":role.strip(), "subject":ident,
                      "text":text, "sourceAction":action})
    residue = list(source)
    for left,right in spans:
        residue[left:right] = " "*(right-left)
    if not turns or re.search(rf"{SPEECH}\s*[:：]", "".join(residue)):
        raise ValueError("有对白未能明确归属，请核对说话人与引号")
    return turns

def allocate(turns, seconds):
    """Reserve action lead-ins, minimum speech durations and an independent tail."""
    total = round(seconds*FPS)
    if not 5*FPS <= total <= 20*FPS or abs(total-seconds*FPS)>0.012:
        raise ValueError("文戏候选需要 5–20 秒并对齐帧")
    opening, gap, tail = 18, 10, 42
    action_frames = [16 + min(6,3*t["sourceAction"].count("，")) for t in turns]
    minimum = [max(50,ceil((len(re.findall(r"[\u3400-\u9fff]",t["text"]))/3.35
                            + len(re.findall(r"[A-Za-z0-9]+",t["text"]))/2.4 + .25)*FPS)) for t in turns]
    if sum(minimum)+opening+sum(action_frames)+gap*(len(turns)-1)+tail>total:
        raise ValueError("这段时长放不下原话与收尾，请缩短原稿或增加时长")
    slack = total-sum(minimum)-opening-sum(action_frames)-gap*(len(turns)-1)-tail
    tail_extra = min(round(slack*0.45), FPS)
    tail += tail_extra
    slack -= tail_extra
    extra, remainder = divmod(slack,len(turns))
    cursor, scheduled = opening, []
    for i,(turn,base) in enumerate(zip(turns,minimum,strict=True)):
        begins = cursor+action_frames[i]
        ends = begins+base+extra+(i<remainder)
        scheduled.append({**turn,"actionStart":cursor,"start":begins,"end":ends})
        cursor = ends+gap
    assert scheduled[-1]["end"]+tail==total
    return scheduled, total

SYSTEM = """You are the local creative visual expansion stage of a MiniMax H3 T2VA workflow.
Return the JSON object only. Respond in English. The input dialogue and word order are locked and will
be inserted by the application. Do not write any dialogue, vocal action, on-screen text, alternate plot,
new characters, sound dialogue cues or camera cuts. Do not infer that a prop has changed state. Preserve who does each action, the sequence of objects
and gestures, costume, location, and the single continuous shot. The starting props stay in their authored positions until the first owned action. For each beat use only sourceAction for that beat. An action requested by a speaker is not performed by them. Never borrow actions from another beat, repeat them or reorder them. Use the required numeric subject IDs
for people, writing '<Subject N>' in visual descriptions. The opening establishes every supplied subject.
For every turn, describe only the physical action actually authored in that turn, with precise hand and
prop movement. Keep the opening and soundscape short. The closing is a silent hold with settled props,
not a new gesture or story event. Do not echo input instructions or quote any words.
必须用英文写所有字符串字段，只能用英文。每个人名写成带尖括号的 <Subject N>，例如 <Subject 1>。不写对白，不改动作结果。
Example style: {"opening":"<Subject 1> stands beside a shelf. <Subject 2> waits near the door.","beats":[{"number":1,"subject":1,"action":"<Subject 1> sets the book down and takes one hand off the cover."}],"closing":"Both hold their positions.","soundscape":"Quiet room tone and a brief paper sound."}"""

def visual_text(value):
    text=media_prose(value)
    if VOICE_IN_PROSE.search(text) or re.search(r"[\u3400-\u9fff]",text) or len(text)>640:
        raise ValueError("扩写画面字段包含对白、非英文描述或过长")
    return text

def assemble(result, turns, frame_count):
    beats = result["beats"]
    roles = {t["subject"] for t in turns if t.get("on_camera", True)}
    expected = [(t["number"],t["subject"]) for t in turns]
    if [(b["number"],b["subject"]) for b in beats] != expected:
        raise ValueError("扩写改动了原对白角色或顺序")
    # Preserve an explicitly authored single owner for common transfer motions.
    pushers = {t["number"] for t in turns if re.search(r"推|滑",t["sourceAction"])}
    for turn,beat in zip(turns,beats,strict=True):
        if pushers and turn["number"] not in pushers and re.search(r"\b(?:push\w*|slid\w*)\b",beat["action"],re.I):
            raise ValueError("扩写把推移动作分给了原稿之外的对白轮")
    opening = visual_text(result["opening"])
    if {int(s) for s in re.findall(r"<Subject (\d+)>",opening)}!=roles:
        raise ValueError("扩写开场人员与原稿不一致")
    closing = visual_text(result["closing"])
    sound = visual_text(result["soundscape"])
    def stamp(frames): return clock(frames/FPS)
    def interval(first,last): return f"At {stamp(first)}–{stamp(last)}"
    title = f"integrated_multimodal_description: [Shot 1] {interval(0,turns[0]['actionStart'])}. {opening}"
    output = [title]
    for t,b in zip(turns,beats,strict=True):
        ident = f"<Subject {t['subject']}>"
        action = visual_text(b["action"])
        if (t.get("on_camera", True) and ident not in action) or not {int(s) for s in re.findall(r"<Subject (\d+)>",action)}<=roles:
            raise ValueError("动作主体未绑定原说话人或有未声明角色")
        on_camera = t.get("on_camera", True)
        speaker = ident if on_camera else "Off-screen speaker"
        method = "speaks" if on_camera else "speaks in voiceover without visible lip movement"
        slot = t.get("audio_slot")
        timbre = f" using <Audio {slot}> as timbre only" if slot is not None else ""
        visible_other = roles - {t["subject"]} if on_camera else roles
        others = ", ".join(f"<Subject {s}>" for s in sorted(visible_other))
        listens=f" {others} listens with lips gently closed." if others else ""
        output.extend([
            f"{interval(t['actionStart'],t['start'])}. {action} The visible mouths are at rest.",
            f"{speaker} (S{t['subject']}) {interval(t['start'],t['end'])}, {method}{timbre}: <d>{t['text']}</d>{listens}",
        ])
    output.extend([
        f"{interval(turns[-1]['end'],frame_count)}. {closing} All mouths are closed.",
        f"overall_soundscape: {sound}",
        "non_diegetic_music: None.",
    ])
    final = "\n\n".join(output)
    actual=re.findall(r"(?m)^(?:<Subject \d+>|Off-screen speaker) \(S(\d+)\).*?<d>([^<>\n]+)</d>",final)
    assert actual==[(str(t["subject"]),t["text"]) for t in turns]
    return final
