"""Optional reserve for a naturally spoken line with a hand gesture and explicit return."""

import math
import re
from copy import deepcopy

guard = re.compile(
    r"\b(?:no|never|not|don't|without|avoid|except|unless|instead|may|or|before|after|until|remain\w*|keep\w*|hold\w*|paus\w*|wait\w*|still|immediate\w*|cut\w*|stop\w*|freez\w*|slow\w*|fast\w*|rapid\w*|quick\w*|rush\w*|duration|beat\w*|second\w*|frame\w*|transition\w*|countdown|narrat\w*|voice[ -]?over|off[ -]?(?:screen|camera)|sync\w*|continu\w*|repeat\w*|breath\w*|original audio|sound bridge|music|subtitle\w*|caption\w*|then speaks|once done)\b|\d\s*[:：]|\d\s*(?:ms|s\b)|不|没有|未|莫|禁止|别|不要|除非|或|保持|停|旁白|画外|无声|无对白|静止|定格|马上|立刻|切镜|快|慢|倒计时|音效|字幕|后再|再说|说完|等到|之前|之后|秒|帧|同步|持续|全程|换气",
    re.I,
)


# Require a complete, single-subject action clause. Never match a hand merely
# mentioned in a prepositional phrase after an object, or inherit a second actor.
_FRAME = re.compile(
    r"(?:\[Shot \d+\](?: From \d+:\d+(?:\.\d+)? to \d+:\d+(?:\.\d+)?,)? )?"
    r"(?:(?:(?:medium|wide|close|long|full|static|fixed|tight|tracking|establishing|eye level|at eye level|camera|shot|portrait|angle|soft|natural|warm|cool|studio|morning|afternoon|daylight|lighting|light)[,;]? ?){1,26}\. )?"
    r"<Subject (?P<actor>[1-9]\d*)> (?P<body>[^.!?;。！？；<>]+(?:<Picture [1-9]\d*>[^.!?;。！？；<>]+)?)[.。] "
    r"<Subject (?P=actor)> (?:\(S(?P=actor)\) )?speaks in Mandarin, pace: natural:",
    re.I,
)
# Do not infer the cast from the absence of a second numbered subject.
# Keep spatial complements and untagged descriptions in a closed vocabulary.
_SCENERY = frozenset(
    """
desk table chair counter shelf wall door window floor cabinet board mirror room
studio stage podium screen display backdrop background foreground office kitchen
garden park street road path bridge stairs fence terrace balcony deck lookout
platform beach coast sea water lake river shore cliff cliffs mountain mountains
valley hills canyon forest trees tree field sky horizon railing rail landscape
building city buildings sign signboard sofa bench entrance exit gate camera
""".split()
)
_STYLE = frozenset(
    """
a an the and with in wearing has at his her their black dark light deep short long
straight curly wavy hair brown blue red gray grey blonde blond pink yellow gold
green white orange rust purple round glasses dotted striped plain thin thick top
neck scarf shirt jacket hat sweater dress pants trousers suit coat shoes sleeves
""".split()
)
_SCENE_WORDS = _SCENERY | frozenset(
    """
a an the on by beside in with and of at under single natural daylight studio
observation travel vlog recording view shot indoor outdoor morning evening
afternoon scenic open bright wooden metal large small blue green clear sunny
neutral white grey gray red yellow dark light warm soft wide still product
presentation demonstration interview tutorial tour landscape setting scene
""".split()
)


def _valid_header(text, actor):
    # Classify whole clauses. Unknown standalone prose or a second definition
    # cannot be evidence for a single presenter, even if it names no actor ID.
    if len(text) > 4096:
        return False
    who = rf"<Subject {actor}>"
    picture = r"<Picture [1-9]\d*>"
    identity = False
    for clause in re.split(r"[.\r\n]+", text):
        line = " ".join(clause.split())
        if not line or line in (
            "subject_definitions:",
            "summary:",
            "retention_analysis:",
        ):
            continue
        if any(
            re.fullmatch(rule, line, re.I)
            for rule in (
                rf"{who} \(S{actor}\), voice identity referenced by <Audio [1-9]\d*>",
                rf"{picture} is registered as the identity and wardrobe reference for {who}",
                rf"Declared uploaded references, with their original user roles: {picture}(?:, {picture})*",
                r"Preserve the speaker's identity and the background layout",
            )
        ):
            continue
        desc = re.fullmatch(
            rf"{who} is (?:the |a |an )?(?:sole |single )?(?:adult )?(?:woman|man|presenter|person|speaker|host|model|actor)(.*)",
            line,
            re.I,
        )
        if desc:
            if identity:
                return False
            identity = True
            style = re.sub(
                rf",? (?:exactly )?as in {picture}$", "", desc[1], flags=re.I
            )
            if style and not style.startswith((" ", ",")):
                return False
            if set(style.lower().replace(",", " ").split()) - _STYLE:
                return False
            continue
        scene = re.sub(
            rf"^{picture} is registered as a background anchor: ", "", line, flags=re.I
        )
        if set(scene.lower().replace(",", " ").split()) - _SCENE_WORDS:
            return False
    return identity


_EN = re.compile(
    r"(?:(?:stands|sits)(?: (?:at|on|in|near|by) the (?P<place>[a-z-]+))?(?: in <picture [1-9]\d*>)?, )?"
    r"(?:(?:looks at|faces) the camera, )?(?:briefly |gently )?"
    r"(?:raises|lifts|extends|waves|gestures with|points with) "
    r"(?P<owner>his|her|their) (?:(?P<side>right|left) )?(?P<limb>hand|palm|arm|forearm|finger)"
    r"(?: (?:beside|by|near|above|to|at) (?P=owner) (?:shoulder|chest|face|head|waist)(?: level)?)?"
    r"(?: towards? the (?P<target>[a-z-]+))?(?:,? (?:and then|then|and) )"
    r"(?:(?:lowers|returns|withdraws|retracts) (?:it|(?P=owner) (?:(?P<return_side>left|right) )?(?P<return_limb>hand|arm|forearm|palm|finger))|brings it back)"
    r"(?: back| down)?(?: (?:at|to|by) (?:(?P=owner) (?:side|lap)|rest|the (?:starting|original) position))?"
)
_ZH = re.compile(
    r"(?:抬起|举起|伸出|挥动|抬|举)(?P<side>左|右)?(?P<limb>手臂|手掌|胳膊|手)"
    r"(?:示意|致意|挥动|挥了挥|一下|轻挥|向前|向上|指向前方)?[，, ]*(?:再|随即|随后|然后|并)?"
    r"(?:放下|放回|收回|落回|垂下|复位)(?P<return_side>左|右)?(?P<return_limb>手臂|手掌|胳膊|手)?"
    r"(?:至|到)?(?:原位|身侧|身体一侧|腿侧)?"
)
_BOUND = re.compile(
    r"\d\s*(?:[sm]\b|msec|secs?|seconds?|ms|minutes?|frames?|fps|秒|分钟|帧)|"
    r"\b(?:max(?:imum)?|min(?:imum)?|sec(?:s|onds?)?|length|shorter|longer|under|over|lasts?|locked|cap|end by|deadline|restricted|must|fixed duration|another|other|extra|crowd|people|child|enters?|appears?)\b|"
    r"限长|全长|整片|最多|最少|不得|必须|其他人|另一|入场|入画|出场|时长|时限|上限|下限",
    re.I,
)


def motion(action):
    # Accept only a clock heading, optional camera description, the entire
    # gesture and the same speaker's natural Mandarin attribution.
    text = " ".join(action.split())
    if len(text) > 800:
        return False
    match = _FRAME.fullmatch(text)
    if not match:
        return False
    body = match["body"].lower()
    if _BOUND.search(body) or guard.search(body):
        return False
    m = _EN.fullmatch(body) or _ZH.fullmatch(body)
    if not m:
        return False
    if any(
        x and x not in _SCENERY
        for x in (m.groupdict().get("place"), m.groupdict().get("target"))
    ):
        return False
    if m["return_side"] and (not m["return_limb"] or m["return_side"] != m["side"]):
        return False
    return (
        not m["return_limb"]
        or m["return_limb"] == m["limb"]
        or (m["limb"], m["return_limb"]) == ("finger", "hand")
    )


# The text header and the parsed row are independent inputs. A missing, partial,
# stale or conflicting clock can never justify extending a render window.
_HEADING = re.compile(
    r"^\s*\[Shot ([1-9]\d{0,3})\](?: From (\d{1,3}):([0-5]\d(?:\.\d{1,3})?) to (\d{1,3}):([0-5]\d(?:\.\d{1,3})?),)?\s+",
    re.I,
)


def _clock_agrees(shot, action, index, frames):
    t0, t1 = shot.get("authored_start"), shot.get("authored_end")
    head = _HEADING.match(action)
    if not head:
        return t0 is None and t1 is None and "[" not in action
    number, minute, sec, end_minute, end_sec = head.groups()
    if int(number) != index + 1 or "[" in action[head.end() :]:
        return False
    if minute is None:
        return (
            t0 is None
            and t1 is None
            and not re.match(r"from\b", action[head.end() :], re.I)
        )
    if any(type(t) not in (float, int) or not math.isfinite(t) for t in (t0, t1)):
        return False
    start = int(minute) * 60 + float(sec)
    end = int(end_minute) * 60 + float(end_sec)
    return (
        0 <= start < end <= 120
        and abs(t0 - start) < 1e-7
        and abs(t1 - end) < 1e-7
        and (end - start) * 24 + 1e-7 >= frames
    )


_MULTIPLE = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|several|both|pair|together|duo|group|team|multiple|others?|another|someone|audience|couple|partner|guest|co[- ]?host|friends?|family|companions?|colleagues?|crowd|second|additional|extra|men|women|girls|boys|humans|persons|people|adults|actors|presenters|hosts|speakers|figures|characters|subjects|children|kid|child|baby|joins?|accompanied|beside (?:her|him))\b"
    r"|二人|两|俩|双|三人|多人|同框|同台|父子|父女|母女|母子|一家|其他|另[一有]|其余|搭档|拍档|共同|一起|观众|路人|孩子|小孩|朋友|嘉宾|同事|夫妻|情侣|同伴|众人|群体|群像|[二三四五六七八九十2-9]\s*(?:个|位|人)",
    re.I,
)


def _one_actor(source, row):
    actor = str(row["subject"])
    if not re.fullmatch(r"[1-9]\d*", actor):
        return False
    if "subject_defs" in source and set(source["subject_defs"]) != {actor}:
        return False
    header = source["header"].strip()
    tail = source["tail"].strip()
    if header:
        if not header.startswith("subject_definitions:"):
            return False
        if set(re.findall(r"<Subject\s+(\d+)>", header, re.I)) != {actor}:
            return False
        if not re.search(r"(?im)^<Subject \d+> ", header):
            return False
        if not _valid_header(header, actor):
            return False
        # Reject additional speakers even when referenced without a numbered tag.
        if (
            len(
                re.findall(
                    r"\b(?:man|woman|boy|girl|actor|host|presenter|model|person)\b|男人|女子|女人|男子|男生|女生|主持人|模特",
                    header,
                    re.I,
                )
            )
            > 1
        ):
            return False
    if tail and not re.fullmatch(
        r"(?:clean voice and )?(?:(?:gentle|quiet|soft) )?(?:room|outdoor|indoor|studio|natural|ambient) (?:ambience|tone|sound)\.?(?:\s+non_diegetic_music:\s*(?:n/a|none)\.?)?",
        tail,
        re.I,
    ):
        return False
    return not _MULTIPLE.search(header + "\n" + tail)


def reserve_final_gesture(source, options, plan, enabled=False):
    """Extend sampling and delivery together only for a shortfall in a final completed gesture."""
    if enabled is not True:
        return plan
    try:
        if (
            plan["mode"] != "with_voice"
            or source["mode"] != "with_voice"
            or source["inventory"]["videos"]
        ):
            return plan
        if len(source["rows"]) == 0 or len(source["shots"]) == 0:
            return plan
        if source.get("internal_measured_dialogue_split") or source.get(
            "local_beat_span_seconds"
        ):
            return plan
        if source["tail"].strip() and guard.search(
            re.sub(
                r"(?im)^\s*(?:overall_soundscape|non_diegetic_music):\s*(?:N/A\.?)?\s*$",
                "",
                source["tail"],
            )
        ):
            return plan
        if (
            guard.search(source["header"])
            or _BOUND.search(source["header"])
            or _BOUND.search(source["tail"])
        ):
            return plan
        for part in (source["header"], source["tail"]):
            if re.search(
                r"\b(?:duration|limit|exact(?:ly)?\s+(?:\d+|length|timing|delivery|cadence|tempo|pace)|forbid\w*|edit|locked|offset|deadline|silence|silent|mute|nobody|original\s+(?:timing|duration|speech|recording|audio|sound|voice|pace|speed)|lips?|gesture\w*|soundtrack|voiceover|voice-over|foley|finish|linger|countdown|timing|preserve (?:all|the) (?:audio|timing|speech)|end(?:s|ing)? when)\b|限时|收尾|截止|结束|保留原|禁止|闭嘴|结尾|保持|手势|手部|手臂|动作|静音",
                part,
                re.I,
            ):
                return plan
        shots = source["shots"]
        rows = source["rows"]
        segments = plan["segments"]
        windows = options["measured_windows"]
        if any(
            "local_beat_span_seconds" in shot or "reference_audio" in shot
            for shot in shots
        ):
            return plan
        if (
            len(windows) != len(shots)
            or len(segments) != len(shots)
            or plan["count"] != len(shots)
        ):
            return plan
        if (
            len({str(row["subject"]) for row in rows}) != 1
            or len({str(row["voice"]) for row in rows}) != 1
        ):
            return plan
        if any(
            u.get("participants") or u.get("measured_sentence_window") for u in rows
        ):
            return plan
        idx = len(shots) - 1
        s = shots[-1]
        r = rows[-1]
        v = segments[-1]
        w = windows[-1]
        if any(
            i["shot"] != idx or i["source_blocks"] != [len(rows) - 1] for i in (w, v, s)
        ):
            return plan
        if (
            r["shot"] != idx
            or r["source_block"] != len(rows) - 1
            or v["text"] != r["text"]
            or s["text"] != r["text"]
        ):
            return plan
        if (
            s.get("continuation")
            or r.get("participants")
            or len(s.get("parts", [])) != 1
        ):
            return plan
        if not all(
            s["parts"][0].get(key) == r.get(key)
            for key in (
                "action",
                "subject",
                "voice",
                "text",
                "pause_before",
                "pause_after",
                "raw_dialogue",
                "language",
            )
        ):
            return plan
        if (
            s["visual_only"]
            or v["visual_only"]
            or v["continuation"]
            or s.get("local_beat_span_seconds")
        ):
            return plan
        if (
            r.get("pause_before") != 0
            or r.get("pause_after") != 0
            or s.get("global_action", "").strip()
            or s.get("tail", "").strip()
        ):
            return plan
        if "delivered_frames" in v or any(
            k in v for k in ("internal_split_origin", "authored_visual_delivery_frames")
        ):
            return plan
        if any(
            row.get("pause_before") != 0 or row.get("pause_after") != 0 for row in rows
        ):
            return plan
        if (
            not re.fullmatch(r"[\u3400-\u9fff，。！？、,？！!? ]+", r["text"])
            or r.get("language") != "Chinese"
        ):
            return plan
        if not re.search(
            r"pace\s*[:：]\s*(?:natural|正常|自然)\b|语速(?:自然|正常)",
            r["action"],
            re.I,
        ):
            return plan
        if len(re.findall(r"<d>", s["body"], re.I)) != 1 or not s[
            "body"
        ].strip().endswith(r["raw_dialogue"].strip()):
            return plan
        if (
            s["body"].strip() != r["action"].strip() + " " + r["raw_dialogue"].strip()
            and s["body"].strip() != r["action"].rstrip() + r["raw_dialogue"].strip()
        ):
            return plan
        if not motion(r["action"]) or r["action"].strip() not in s["body"]:
            return plan
        if set(re.findall(r"<Subject\s+(\d+)>", r["action"], re.I)) != {
            str(r["subject"])
        }:
            return plan
        current = v["model_frames"]
        sec = w["seconds"]
        if not (
            math.isfinite(sec)
            and 0 < sec == v["measured_seconds"]
            and current == v["keep_count"]
            and current % 17 == 5
        ):
            return plan
        # Trial estimate for naturally paced Mandarin and one completed gesture.
        # Require evidence of both a crowded line and a looped motion. Never add
        # a second model step. Silent slack over a second stays on the old route.
        chars = len(re.findall(r"[\u3400-\u9fff]", r["text"]))
        min_frames = math.ceil(24 * chars / 4.0) + 4
        proposed = current + 17
        if not current < min_frames <= proposed or proposed / 24 - sec > 1.0:
            return plan
        if not _clock_agrees(s, r["action"], idx, proposed) or not _one_actor(
            source, r
        ):
            return plan
        if proposed > 719 or plan["output_frames"] + 17 > 120 * 24:
            return plan
        if v["output_start"] + current != plan["output_frames"] or v["keep_start"] != 0:
            return plan
        o = deepcopy(plan)
        o["segments"][-1].update(model_frames=proposed, keep_count=proposed)
        o["output_frames"] += 17
        o["actual_seconds"] = o["requested_seconds"] = o["output_frames"] / 24
        return o
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError):
        return plan
