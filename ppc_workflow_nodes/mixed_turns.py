"""Per-turn ownership for explicitly declared native and supplied voices."""
import json
import hashlib
import math
import re
from .parser import build_parser_result
from .clock_bridge import build_clock_bridge
from .measured_clock import build_measured_bind
from .auto_duration_timing import build_timing_hints, build_duration_estimate

MARK = "_explicit_mixed_v1"
TIMING = ("source_blocks","shot","segment_index","text","model_frames","keep_count")

def seal(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

ROLE = re.compile(r'^\s*<Subject ([1-9]\d*)>\s*\(S\1\)\s*[,，:：]\s*(.+)$')
LINE = re.compile(r'(?im)^[ \t]*<Subject ([1-9]\d*)>[ \t]*\(S\1\)[ \t]+(?:speaks?|says?)(?:(?:[,，]| in | from off-screen )[^<>;\n]{0,220})?[:：][ \t]*\Z')
REF = re.compile(r'(?:^|[.;；。]\s*)\s*(?:voice identity (?:is )?referenced by|voice (?:is )?from|音色(?:参考|绑定|来自)|参考音频为)\s*(?:<Audio ([123])>|@(?:参考)?(?:音频|音色)\s*([123]))(?:, timbre only, with the source recording never played)?[。.]?$',re.I)
NATIVE = re.compile(
 r'(?:^|[.;；。]\s*)\s*(?:'
 r'no reference audio,\s*(?:a |an )?native-generated (?:[a-z]+(?:[- ]|, )){0,14}voice'
 r'|(?:his |her |their )?voice is generated natively(?: as (?:a |an )?(?:[a-z]+(?:[- ]|, )){0,14}voice)?'
 r'|(?:未绑定参考音频编号|无参考音频)[，,]\s*(?:由系统自动配音|由模型按[\u4e00-\u9fff]{0,14}声线原生生成)'
 r'|音色[：:]\s*原生生成)[。.]?$',re.I)
AUDIO=re.compile(r'<Audio\s+\d+>|@(?:参考)?(?:音频|音色)\s*\d+',re.I)
CONFLICT=re.compile(r'\b(?:not|never|except|ignore|exclude|if|unless|without|instead|avoid|cannot|nor|neither)\b|禁止|不得|不要|除外|不使用|勿|并非|非原生|不能|忽略|拒绝',re.I)
INTENT=re.compile(r'\b(?:voice|timbre|audio|speaker|natively|native-generated)\b|音色|音频|配音|原生生成',re.I)

def dump(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False)

def role_map(header):
    found={}
    for line in header.splitlines():
        m=ROLE.fullmatch(line)
        if not m:
            continue
        sid,desc=m.groups()
        if sid in found or '<Subject' in desc or re.search(r'\(S\d+\)',desc):
            raise ValueError('duplicate_or_conflicting_role')
        n=NATIVE.search(desc)
        a=REF.search(desc)
        if not n and not a:
            found[sid]='unknown'
            continue
        if INTENT.search(desc[:(n or a).start()]) or (n and AUDIO.search(desc)) or (a and len(AUDIO.findall(desc))!=1) or CONFLICT.search(desc.split(', timbre only, with the source recording never played.')[0]):
            raise ValueError('contradictory_role')
        found[sid]=None if n else int(a[1] or a[2])
    return found

def require(ok, error):
    if not ok:
        raise ValueError(error)


def same(a, b):
    # JSON comparisons must also distinguish integer slots from booleans.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def seconds(value, positive=False):
    require(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 120
            and (not positive or value > 0), "invalid_time")
    return value


def schedule(doc, plan, options, origin_key):
    """Run once before measurement. No native row can enter PPCExactLine."""
    original = eligible(doc)
    require(seal([original,options])==origin_key, "crossed_plan")
    require(options.get("duration_mode") == "自动时长" and
            type(options.get("selected_seconds")) is int and 0 < options["selected_seconds"] <= 120,
            "unsupported_duration_mode")
    require(not original["inventory"]["videos"], "unsupported_source_track")
    require(same({k:v for k,v in plan.items() if k not in ("shots","rows")},
                 {k:v for k,v in original.items() if k not in ("shots","rows")}), "source_changed")
    rows = plan["rows"]
    require(len(rows) == len(original["rows"]) and len(plan["shots"]) == len(original["shots"]), "count_changed")
    for a, b in zip(original["rows"], rows):
        require(same(a, {k:v for k,v in b.items() if k not in ("pause_before","pause_after")}), "voice_or_text_changed")
        for key in ("pause_before", "pause_after"):
            seconds(b.get(key, 0))
    for a, b in zip(original["shots"], plan["shots"]):
        require(b.get("authored_start") is None and b.get("authored_end") is None, "locked_shot")
        expected = dict(a, parts=[rows[i] for i in a["source_blocks"]])
        require(same(expected,{k:v for k,v in b.items() if k not in ("authored_start","authored_end")}), "shot_changed")

    # Use the production native timing estimator, including its original rate and action hints.
    raw = dump(dict(plan, mode="without_voice"))
    hints = build_timing_hints(raw, dump(options))
    estimate = build_duration_estimate(raw, dump(hints))["duration_estimate"]
    require(estimate["decision"] == "estimate_applied" and estimate["budget_sufficient"]
            and not estimate["fallback_reasons"] and len(estimate["shots"]) == len(plan["shots"]),
            "native_timing_uncertain")
    native = {}
    for shot in estimate["shots"]:
        if not shot["rows"]:
            continue
        require(not shot["source_tail"] and not shot["source_local_clock"] and
                not shot["tail_seconds"], "unresolved_timing")
        for timing in shot["rows"]:
            i = timing["source_block"]
            require(not timing["source_clock"] and rows[i]["shot"] == shot["shot"], "locked_line")
            if rows[i]["voice"] is not None:
                continue
            # Use the larger explicit pre-pause exactly once, never shorten the spoken window.
            before = max(seconds(timing["pause_before"]), seconds(rows[i].get("pause_before", 0)))
            length = max(seconds(timing["speech_seconds"], True),
                         seconds(timing["end"] - timing["start"], True))
            native[i] = seconds(before + length + seconds(rows[i].get("pause_after", 0)), True)

    origin = [i for i, row in enumerate(rows) if row["voice"] is not None]
    require(set(native) == set(range(len(rows))) - set(origin) and native and origin, "missing_turn")
    # The old queue requires local consecutive indices. Preserve global ownership in a separate map.
    key = seal(plan)
    reduced = [dict(rows[i], source_block=j, mixed_origin=key) for j,i in enumerate(origin)]
    bridge = build_clock_bridge(dump(dict(plan, rows=reduced)))
    bridge["source"] = plan
    return bridge, origin, native


def finish(plan, schedule_data, queue):
    """Merge actual 400289 measurements by saved source ID. Route references by source, never by turn count."""
    bridge, origin, native = schedule_data
    require(type(queue.get("splits")) is int and queue["splits"] == 0, "split_needs_remap")
    require(type(queue.get("attempts")) is int and queue["attempts"] == len(origin)
            and queue["queue"] == [] and same(bridge["rows"], queue["accepted"])
            and len(queue["timeline"]) == len(origin), "wrong_receipt")
    reduced = dict(plan, rows=[dict(plan["rows"][i], source_block=j) for j,i in enumerate(origin)])
    require(same(bridge["source"], plan), "stale_receipt")
    measured = build_measured_bind(dump(queue), dump(reduced))
    measured = json.loads(measured["timeline"])
    timeline, offsets = [], {}
    cursor = 0.0
    for i, row in enumerate(plan["rows"]):
        keys = {k: row[k] for k in ("source_block","subject","voice","text","shot")}
        if i in native:
            require(row["voice"] is None, "wrong_native_owner")
            timeline.append(dict(keys, seconds=native[i], clock_kind="native_estimate"))
            continue
        j = len(offsets)
        require(type(origin[j]) is int and origin[j] == i, "changed_order")
        receipt = measured[j]
        require(same({k:receipt[k] for k in keys}, dict(keys,source_block=j)), "changed_identity")
        duration = seconds(receipt["audio_seconds"], True)
        for k in ("pause_before","pause_after"):
            require(seconds(receipt[k]) == seconds(row.get(k, 0)), "pause_changed")
        require(seconds(receipt["gap"]) == 0 and max(seconds(receipt[k]) for k in ("edge_head","edge_tail")) <= duration,
                "invalid_measurement")
        require(abs(seconds(receipt["seconds"],True) - (duration+receipt["pause_before"]+receipt["pause_after"])) < 1e-7,
                "clock_mismatch")
        offsets[i] = (cursor, duration)
        cursor += duration
        timeline.append(dict(receipt, source_block=i, clock_kind="reference_measurement"))

    return timeline

# The opt-in contract has one owner declaration per role. A second
# instruction outside a declaration is ambiguous, even in a shot or footer.
EXTRA = re.compile(
    r"\b(?:voice(?:s|over)?|dub(?:bing|bed)?|vocal\w*|speakers?|sound\s+like|"
    r"imitat\w*|clone\w*|impersonat\w*|narrat\w*|recorded|recordings|"
    r"replace(?! the original people\b)|reassign|switch|swap|override|borrow|reuse|mimic\w*|"
    r"(?:use|match|keep|copy|follow|like)\s+(?:the\s+)?(?:subject\s*|s)\d+)\b"
    r"|声音|声线|声源|发声|配声|人声|原声|换声|嗓音|嗓子|声纹|变声|声调|"
    r"音源|发音|拟声|音轨|说话人|配说|代说|模仿|克隆|改用|替换|改为|沿用|借用|复用|跟读|录音|旁白",re.I)


# Limit free-form synopses to supported visual descriptions. Unknown
# directions stay on the original parser error, not on an inferred voice.
_VISUAL = frozenset("""
a an the this that is are on in at of from to as and or with without by for
all every across each throughout no only through their they its it same
one two three four five six seven eight nine ten single multiple few several
short long medium close up wide full establishing fixed static locked moving
shot shots camera views view scene scenes studio interior exterior outdoor indoor
vertical horizontal landscape portrait cinematic natural realistic real life
photo photoreal photorealistic film light lighting lit daylight exposure
depth focus shallow field soft dark white black clean clear smooth sharp rich
warm cool bright airy colors vivid open simple minimal modern classic
high low quality grain textures texture style styled cgi rendering rendered
drama documentary interview product commercial lifestyle comedy family
street office room home bedroom house shop store kitchen garden setting
renovation design designs schemes props wood fabric glass objects materials
character characters person people human subjects group couple actor
actors original cast man woman husband wife father mother son daughter child
children adult boy girl homeowner owner worker contractor host presenter
customer client teacher doctor friend friends student manager
keep keeps retain retains consistent consistency identical faces face looks
hair haircuts hairstyles body types clothes clothing outfits likeness appearance identity
identities provided replace replaced registered references reference images
stable image picture frames screen flicker deformed fingers extra garbled
text watermark watermarks default added subtitles typography graphics
video contain contains exactly named follow follows blended authentic
meet meets gather discuss discussing stand stands sit sits walk walks
""".split())


_FIXED_NOTES = {
    # Known continuation, scene, audio, shot and timing annotations only.
    "1c681a6280c3e8fe02d14ca1d4b5982d14ae87bc42579ccc0822f3c12c2dc2d3",
    "f6388e9c5ea7084f6ab767eeb79da5c3c5c0dfd38089a9c4260ae369b4f744b8",
    "eac20db1132dbb1167f7bda6c203fe3fb521ee627bc2bff5264c9a54df417076",
    "3772683f171288508e4b6ab3ae95dd0879b9e49cecc878ee7e39bcb0e28924ab",
    "cfe18a51a3b683334742518d227b5ce7adb6fe74ccf2208e0ba811705ee4ac5d",
}


def fragments(text, compiled):
    for line in text.splitlines():
        if compiled and line.strip()==TEMPLATE.strip():
            continue
        line=" ".join(line.split())
        line=re.sub(r'<Audio \d+>', 'AUDIO',line)
        line=re.sub(r'Shot [1-9]\d*','this shot',line)
        if compiled:
            line=line.removeprefix("One continuous shot, already established from the first frame. ")
            line=line.replace("From the first frame, show ","Hard cut to ")
            if hashlib.sha256(line.encode()).hexdigest() in _FIXED_NOTES:
                continue
        line=line.removeprefix("[this shot] ").strip()
        if line:
            yield from re.split(r'(?<=[.!?])\s+',line)


_DELIVERY_WORDS = frozenset("""
a an the and in with from off screen tone pace natural normal slow fast brisk even
steady relaxed casual professional friendly cheerful bright curious questioning
quick measured deliberate conversational quiet loud low high raised urgent clear
clearly confident confidently assured firm methodical calm soft gently gentle warm
cold coldly angry happy sad worried excited serious awkward impressed approving
admiring brief immediate responsive organized articulated dissatisfied displeasure
neutral amused softly loudly rapidly softly slowly surprised enthusiastic
""".split())
_VISUAL_DETAIL = re.compile(
    r"\b(?:shots?|cut|frame|view|lens|angle|camera|closeup|framing|focus|zoom|lighting|"
    r"light|daylight|doors?|window|wall|furniture|floor|screen|countertop|table|"
    r"back|hands?|arms?|finger\w*|face|eyes?|head|hair|brows?|lips|mouth|gaze|body|"
    r"stand\w*|sit\w*|walk\w*|nod\w*|gestur\w*|smil\w*|turns?|looks?|"
    r"holding|holds?|reach\w*|lift\w*|moves?|points?|picks?|waves?|steps?|"
    r"visible|shown|appears?|positions?|placed|wears?|clothing|shirt|dress|jacket|"
    r"pants|trousers|collar|outfit|sleeves?|picture|bottle|object|item|product|"
    r"panel|board|display|shelf|cabinet|mirror|opening|curtain|trees?|suitcase|"
    r"balcony|room|layout|bends?|leans?|lowers?|presses|makeup|background|music)\b",re.I)


_TRANSFER_WORDS=frozenset("""
a an the her his their left right both she he they it this that one two
presenter host woman man wife husband mother father child guest person
worker actor customer contractor friend assistant
takes take hold holds lifts lift keeps places sets set picks releases gives
carries grabs reaches turns passes receives brings pushes lowers raises
puts steadies supports tilts opens closes rests fingers hand hands arms arm
thumb grip wrist palm shoulder down up out on in at along to into behind
in front of near over from back only while then after before with and
gently slowly steadily carefully leaving toward towards side other empty
object item glass cup handle mug basket bag bottle jar pack box carton
container product cosmetic skincare lotion book key dish plate food
phone tool desk shelf tray counter countertop surface table chair mirror
display window lighted wooden floor top small large clear white red green blue
""".split())


def restore_pictures(p,segment):
    # Resolve local picture numbers before comparing authored and rendered text.
    text=segment["prompt"]
    images=p["inventory"]["images"]
    require(type(images) is list and all(type(n) is int and 1<=n<=9 for n in images)
            and len(images)==len(set(images)), "bad_picture_inventory")
    if not re.search(r"<Picture\b",text,re.I):
        return text
    mapping=segment.get("original_slots")
    if mapping is None and len(images)==1 and all(k not in segment for k in
            ("bindings","slot_indices",*("slot_"+str(i) for i in range(1,10)))):
        mapping=images
    else:
        require(type(mapping) is list and mapping and
                all(type(n) is int and n in images for n in mapping)
                and len(set(mapping))==len(mapping), "unknown_picture_mapping")
        pins=mapping+[0]*(9-len(mapping))
        require(same(segment["slot_indices"],pins) and
                same([segment["slot_"+str(i)] for i in range(1,10)],pins) and
                same([[b["original_slot"],b["local_picture"]] for b in segment["bindings"]],
                     [[v,i+1]for i,v in enumerate(mapping)]),"changed_picture_slots")
    def restore(m):
        n=int(m[1])
        require(1<=n<=len(mapping),"unknown_picture_number")
        return f"<Picture {mapping[n-1]}>"
    require(not re.search(r"<Picture\b",re.sub(r"<Picture [1-9]>","",text),re.I),
            "unsupported_picture_syntax")
    return re.sub(r"<Picture ([1-9])>",restore,text)


def check_shot_line(line):
    if line.startswith("Transfer"):
        movement=line.partition(":")[2]
        require(re.fullmatch(r"[A-Za-z\s,.-]+",movement) and
                set(re.findall("[a-z]+",movement.lower()))<=_TRANSFER_WORDS,
                "unknown_transfer_direction")
        require(re.fullmatch(r"Transfer \d+: [^:\n]+",line) and
                re.search(r"\b(?:hands?|arms?|fingers?)\b",line,re.I) and
                re.search(r"\b(?:takes|lifts|picks|passes|puts|places|hands|holds|sets)\b",line,re.I),
                "unknown_transfer")
    for part in re.split(r'(?<=[.!?;])\s+',line):
        require(_VISUAL_DETAIL.search(part), "unknown_action_clause")


def check_cue(cue):
    match=re.fullmatch(r"<Subject ([1-9]\d*)>\s*\(S\1\)\s+(?:speaks?|says?)([a-zA-Z ,:，：-]*)[:：]\s*",cue,re.I)
    require(match and set(re.findall("[a-z]+",match[2].lower()))<=_DELIVERY_WORDS, "unknown_delivery")


def selected_fragments(raw,compiled):
    source=list(fragments(raw,False))
    cursor=iter(source)
    for part in fragments(compiled,True):
        require(any(original==part for original in cursor),"unverified_compiled_clause")


def check_header_groups(original,observed):
    # Each identity and all its visual and voice declarations are one unit.
    # The compiler can reorder these units and compact audio numbers only.
    def split(header):
        people={}
        other=[]
        for line in header.splitlines():
            clean=" ".join(line.split())
            if not clean:
                continue
            role=ROLE.fullmatch(clean)
            if role:
                require(role[1] not in people, "duplicate_compiled_role")
                people[role[1]]=AUDIO.sub("AUDIO",clean)
            else:
                require(not re.search(r"<Subject|<Audio",clean,re.I),"unknown_declaration")
                other.append(re.sub(r"Shot [1-9]\\d*","this shot",clean))
        return people,other
    people,other=split(original)
    current,visual=split(observed)
    require(all(people.get(k)==v for k,v in current.items()),"crossed_role_attributes")
    for declaration in visual:
        other.remove(declaration)


def check_turn(p,index,text):
    raw=p["source"]
    row=p["rows"][index]
    lead=re.split(r"(?m)^\[Shot \d+\][ \t]*$",raw,1)[0]
    action=row["action"]
    # The summary may contain the current opening followed by a projection
    # of the source summary. Only the active turn can supply its cue.
    header,div,body=lead.partition("detailed_description:")
    before,marker,after=text.partition("detailed_description:")
    require(div and marker and "detailed_description:" not in after and
            before.count("\nsummary:")==1,"bad_structure")
    original,_,synopsis=header.partition("\nsummary:")
    observed,_,view=before.partition("\nsummary:")
    # The subject header is sorted by visible subjects rather than by upload.
    check_header_groups(original,observed)
    # A single-shot renderer can prepend the current visual opening to its
    # synopsis. Verify this exact envelope before admitting its cue echo.
    tag=re.compile(r"<Subject \d+>\s*\(S\d+\)\s+(?:speaks?|says?)\b",re.I)
    require(len(tag.findall(after))==1 and not tag.search(observed),"extra_speaker")
    if tag.search(view):
        opening,heading,notes=view.partition("retention_analysis:")
        prefix="One continuous shot, already established from the first frame. "
        require(heading and opening.strip().startswith(prefix) and not tag.search(notes)
                and len(tag.findall(opening))==1, "nonvisual_summary")
        expected=list(fragments(action,False))
        if expected and expected[0]=="[this shot]":
            expected=expected[1:]
        actual=list(fragments(opening,True))
        require(expected and actual[:len(expected)]==expected and len(actual)>len(expected),
                "changed_opening")
    selected_fragments(action+"\n"+synopsis,view)
    _,sound,tail=raw.partition("overall_soundscape:")
    selected_fragments(body+"\n[Shot 1]\n"+action+"\n"+row["raw_dialogue"]+"\n"+sound+tail,
                       after.replace(row["raw_dialogue"],"\n"+row["raw_dialogue"]))

_APPEARANCE = frozenset("""
a an the or and with in at on to from as his her their wearing wears
left right top bottom front back center centre side upper lower inner outer
small large big long short medium mid full tall slim thin heavy slightly light dark
young younger old older elderly senior middle age aged adult teenage teen
female male woman man lady gentleman girl boy child person human character
presenter instructor host guest expert professional student teacher doctor nurse
mother father sister brother son daughter husband wife friend worker contractor
owner homeowner designer artist manager assistant customer client model actor
parent speaker presenter shopkeeper visitor doctor colleague guide engineer
black white gray grey charcoal brown beige tan blue yellow purple green red pink
orange silver gold golden navy khaki cream ivory maroon pastel blond blonde
straight wavy curly smooth natural thick thinning length parted part cropped
beard moustache mustache hair eyes head body build hairstyle face facial crown
features skin round oval square rectangular weathered smiling casual formal
shirt t sweater jeans pants trousers shorts dresses dress skirt coat suit jacket
vest turtleneck hoodie uniform blouse tie work scarf boots shoes flats sneakers
heels leather cotton denim loose wide leg sleeve sleeves turned folded cuffs
neck crew matching collar cap hat earrings hoop necklace watch jewelry ring
glasses sunglasses frames bag printed lettering logo print chest left breast
appearance identity wardrobe clothing outfit clothes likeness design picture
reference follow follows match matches based same consistent shown depicted
""".split())


def check_native(label):
    if re.search("[a-z]",label,re.I):
        require(set(re.findall("[a-z]+",label.lower()))<=
                _DELIVERY_WORDS | frozenset("""
                    no reference audio native generated voice his her their is natively as
                    male female adult young mature middle aged older senior elderly plain
                    capable deep resonant crisp bass rich light bright gentle expressive
                    warm soft rough chinese english mandarin man woman
                """.split()), "unverified_native_traits")
    else:
        traits=re.search(r"由模型按(.*?)声线",label)
        if traits:
            require(re.fullmatch(r"(?:低沉|温柔|沉稳|清亮|清脆|浑厚|年轻|中年|成年|成熟|老年|男|女|男性|女性|自然|的|而|且)+",traits[1]),
                    "unverified_native_traits")


def check_description(desc):
    # Role attributes are visual noun phrases only. No free-form subordinate
    # instructions are treated as appearance or identity metadata.
    text=re.sub(r'<Picture [1-9]\d*>','picture',desc)
    text=re.sub(r'["“][\u4e00-\u9fff]{1,12}["”](?= (?:lettering|on the|left-chest|garment|print|label|logo|brand|sign|text)\b)',"logo",text)
    require(re.fullmatch(r"[a-zA-Z\s.,;:—–-]*",text)
            and set(re.findall("[a-z]+",text.lower()))<=_APPEARANCE,
            "unverified_role_description")


def check_mouth_action(line):
    # Accept only a brief facial expression, never a sustained mouth pose.
    if not re.search(r"\b(?:mouths?|lips?|jaw)\b",line,re.I):
        return
    require(not re.search(r"\b(?:entire|whole|full|throughout|duration|continually|every|"
                          r"always|never|start|finish|end|beginning|permanent\w*|continuously|"
                          r"until|during|while|keep\w*|stays?|remain\w*|maintain\w*|hold\w*|"
                          r"fixed|constant\w*|still|seconds?|frames?|locked|uninterrupted)\b",
                          line,re.I),"sustained_mouth_action")
    for clause in re.split(r"[,;.!?]",line):
        if not re.search(r"\b(?:mouths?|lips?|jaw)\b",clause,re.I):
            continue
        require(re.fullmatch(
            r"\s*(?:(?:his|her|their|the) )?mouth (?:slightly )?(?:open|parted)\s*|"
            r"\s*(?:(?:his|her|their) )?lips (?:slightly )?parted\s*|"
            r"\s*(?:(?:(?:the )?[a-z]+|<Subject \d+>) presses (?:her|his|their) lips|"
            r"(?:(?:his|her|their) )?lips pressed) in (?:awkwardness|surprise|discomfort|embarrassment|thought)"
            r"(?: and (?:his|her|their) (?:eyes|gaze) (?:darts?|turns?|looks?) away)?\s*",
            clause,re.I), "unsupported_mouth_action")


def check_actions(text):
    # Each shot has at most one opening visual paragraph followed by
    # explicit speaker lines. Never infer extra directions between turns.
    tail=text.partition("detailed_description:")[2].partition("overall_soundscape:")[0]
    shots=re.split(r"(?m)^\[Shot \d+\][ \t]*$",tail)
    require(len(shots)>1,"no_authored_shots")
    for block in shots[1:]:
        for n,line in enumerate(l.strip() for l in block.splitlines() if l.strip()):
            cue,sep,words=line.partition("<d>")
            if sep:
                check_cue(cue)
                require(LINE.fullmatch(cue) and DIALOGUE.fullmatch(sep+words),"unbound_dialogue")
                continue
            require((n==0 and re.match(r"(?i)(?:hard cut|same-space cut|(?:wide|medium|close|establishing|long|full|static) (?:shot|view)|close-up)\b",line)) or
                    re.match(r"Transfer \d+: ",line),"extra_direction")
            check_shot_line(line)
    # Check the visual part of each role as well as action lines.
    # Strip only the validated terminal assignment, never the entire role.
    lines=[]
    for line in DIALOGUE.sub("",text).splitlines():
        role=ROLE.fullmatch(line)
        if role:
            declaration=REF.search(role[2]) or NATIVE.search(role[2])
            require(declaration is not None, "undeclared_role")
            line=role[2][:declaration.start()]
            check_description(line)
            if NATIVE.search(role[2]):
                check_native(declaration[0])
        lines.append(line)
    scope=" ".join(" ".join(lines).split())
    for sentence in re.split(r"[.;!?]",scope):
        check_mouth_action(sentence)
        if re.search(r"\b(?:mouth|lips?)\b",sentence,re.I):
            require(not re.search(r"\b(?:closed|shut|never|throughout|without|no|stops?|avoid|motionless|doesn|cannot|permanently|sealed|together|all times|entire|"
                                  r"still|immobile|motionless|does not|must not)\b",sentence,re.I),
                    "contradictory_mouth_action")
    scope=re.sub(r"\b(?:all assigned spoken language is heard only|(?:the assigned|all) dialogue,? with no intelligible or speech-like background voices|rolling-wheel sound)\b","",scope,flags=re.I)
    require(not re.search(r"\b(?:heard|hears?|answers?|repl(?:y|ies)|substitut\w*|instead|dubbed|mouths|listens?|voic\w*|dubs?|sings?|singing|sung|sang|chant\w*|recit\w*|words?|impersonat\w*|reads?|narrat\w*|lip-sync\w*|speaking|takes over|portrays?|utters?|dubbing|dialog\w*|speech\w*|sound\w*|spoken|noiseless|noiselessly|wordless\w*|dumb|inaudible|interrupt\w*|audible|pronounce\w*|respond\w*|monologue\w*|monolog\w*)\b",scope,re.I),"unspecified_dialogue")


def authored_scope(text):
    check_actions(text)
    summary=text.partition("\nsummary:")[2].partition("detailed_description:")[0]
    summary=summary.partition("retention_analysis:")[0].strip()
    require(summary and re.fullmatch(r"[a-zA-Z0-9\s.,:;()—–-]+",summary) and
            set(re.findall(r"[a-z]+",summary.lower()))<=_VISUAL, "unsupported_synopsis")
    # Only explicit dialogue cues may assign a line. Keep the literal text
    # inside the dialogue intact, even if it discusses voice selection.
    tail=text.partition("detailed_description:")[2]
    for cue in re.finditer(r"(?m)^([^\n]*?)<d>",tail):
        prefix=cue[1]
        require(LINE.fullmatch(prefix), "unknown_line_owner")
    without_lines=DIALOGUE.sub("",text)
    without_lines=re.sub(r"(?im)^<Subject ([1-9]\d*)>\s*\(S\1\)\s+(?:speaks?|says?)\b", "",without_lines)
    outside=[]
    for line in without_lines.splitlines():
        role=ROLE.fullmatch(line)
        if role:
            desc=role[2]
            assignment=REF.search(desc) or NATIVE.search(desc)
            require(assignment is not None,"unsupported_role")
            line=desc[:assignment.start()]
        outside.append(line)
    body="\n".join(outside)
    # Allow short quoted lettering on physical props. Other free text
    # outside the supported instruction language is not interpreted.
    body=re.sub(r'["“][\u4e00-\u9fff]{1,12}["”](?= (?:lettering|on the|left-chest|garment|print|label|logo|brand|sign|text)\b)',"",body)
    require(not re.search(r"[\u3400-\u9fff]|(?<![A-Za-z])S\s*\d+|\bSubject\s+\d+(?!\d|>)|"
                          r"\b(?:mute\w*|silent\w*|silence\w*|speak\w*|say\w*|said|reads?|"
                          r"deliver\w*|speaking|lines|spoken\s+by|talk\w*|whisper\w*|"
                          r"utter\w*|voiceless|quiet\w*|perform\w*|recite\w*|"
                          r"mouthing|dub\w*|speechless|substitut\w*|translat\w*|"
                          r"recording\s+of|(?:original|other|provided|reference|uploaded)\s+recording)\b",
                          body,re.I), "ambiguous_scope")


def check_instructions(text):
    outside=DIALOGUE.sub("",text)
    head,sep,rest=outside.partition("detailed_description:")
    require(sep and "detailed_description:" not in rest, "missing_description")
    check=[]
    for line in head.splitlines():
        role=ROLE.fullmatch(line)
        if role:
            desc=role[2]
            assignment=REF.search(desc) or NATIVE.search(desc)
            require(assignment is not None, "unknown_role")
            check.append(desc[:assignment.start()])
        else:
            check.append(line)
    check.append(rest)
    scope=" ".join(" ".join(check).split())
    scope=re.sub(r"\b(?:must not introduce unscripted vocals or intelligible words|no intelligible or speech-like background voices)\.", "",scope,flags=re.I)
    require(not INTENT.search(scope) and not EXTRA.search(scope), "extra_voice_instruction")


# Fingerprints of the four fixed lines of visual boilerplate. No user text
# may be inserted, removed or reordered between the two compiled prompts.
_BOILERPLATE=(
    "87f6e99999f30fec9314d4a882acc59bf41ea3ce90c70746a509c620db75cd55",
    "a5495789d0fddb3941da84aa7f6008057fc424138e66df36207eca341d004f12",
    "976d60d1324f78ff174e3c66f67662ed2aeeaa36a61e49d97c3ce5e30ff44632",
    "81711b9d99406b9e12785923704a98ba9ce45259c421e05b756ad687410cdaea",
)


def check_delivery(before,after):
    check_instructions(before.replace(TEMPLATE,"",1))
    if before==after:
        return
    source=[s.strip() for s in before.splitlines() if s.strip()]
    extra=[]
    pos=0
    for line in after.splitlines():
        s=line.strip()
        if not s:
            continue
        if pos<len(source) and s==source[pos]:
            pos+=1
        else:
            extra.append(hashlib.sha256(s.encode()).hexdigest())
    require(pos==len(source) and tuple(extra)==_BOILERPLATE, "compiled_prompt_changed")


def eligible(doc):
    authored_scope(doc["prompt"])
    check_instructions(doc["prompt"])
    slots=doc['audios']
    require(type(slots) is list and all(type(s) is int and 1<=s<=3 for s in slots)
            and len(slots)==len(set(slots)) and not doc['videos'], "invalid_inventory")
    head, sep, rest=doc['prompt'].partition('detailed_description:')
    require(sep and not AUDIO.search(re.sub(r'<d>.*?</d>','',rest,flags=re.S))
            and all(ROLE.fullmatch(line) or not AUDIO.search(line) for line in head.splitlines()),
            "unsupported_binding")
    require(head.count('\nsummary:')==1 and not re.search(r'(?i)<Subject\s+(\d+)>\s*\(S(?!\1\))\d+\)',re.sub(r'<d>.*?</d>', '', doc['prompt'],flags=re.S)), "inconsistent_role")
    roles=role_map(head)
    native={s for s,v in roles.items() if v is None}
    require(native and slots and TEMPLATE not in doc['prompt'], "missing_voice_declaration")
    plan=build_parser_result(dump(doc),scene_scope_contract=True,_native_subjects=native)
    active=set()
    for i,row in enumerate(plan["rows"]):
        sid=row["subject"]
        cue=LINE.search(row["action"])
        require(cue and cue[1]==sid and not row.get('participants') and
                same(row["voice"],roles.get(sid,"unknown")) and same(row["source_block"],i),
                "conflicting_speaker")
        active.add(sid)
    assigned={roles[s] for s in active}
    exact=assigned==set(slots)|{None}
    spare=(None in assigned and len(assigned)>1 and assigned-{None}<set(slots)
           and set(roles)==active and not AUDIO.search(rest))
    require((exact or spare) and
            all(not shot["visual_only"] for shot in plan["shots"]), "unsupported_turn")
    return plan


def start(raw, options):
    options=json.loads(options)
    require(options['duration_mode']=='自动时长' and type(options['selected_seconds']) is int
            and 0 < options['selected_seconds'] <= 120, "unsupported_mode")
    plan=eligible(json.loads(raw))
    require(set(options)=={"duration_mode","selected_seconds"}, "unknown_option")
    return {MARK:dict(options=options, origin=seal([plan,options])), **plan}


def checked(plan):
    meta=plan[MARK]
    base={k:v for k,v in plan.items() if k!=MARK}
    doc=dict(base['inventory'],prompt=base['source'])
    return base,schedule(doc,base,meta['options'],meta["origin"])


def bind(queue, plan):
    base, data = checked(plan)
    timeline=finish(base,data,queue)
    return dict(source=dump(plan),timeline=dump(timeline),
                measurement_attempts=queue['attempts'],split_count=queue['splits'])


ROW_KEYS=("source_block","subject","voice","text","shot","action","raw_dialogue")

def finish_prompt(segment):
    proof=segment[MARK]
    require("compiled" not in proof, "already_compiled")
    proof["compiled"]=seal([proof["origin"],proof["index"],segment["prompt"]])


def confirm(origin,segment,slots):
    require(type(origin)is str and origin, "missing_mixed_source")
    p=json.loads(origin)
    meta=p[MARK]
    proof=segment[MARK]
    require(type(meta) is dict and set(meta)=={"origin","options"} and
            meta["origin"]==proof["origin"]==seal([{k:v for k,v in p.items() if k!=MARK},meta["options"]]),
            "source_proof_changed")
    i=proof['index']
    check_turn(p,i,restore_pictures(p,segment))
    require(proof["compiled"]==seal([proof["origin"],i,segment["prompt"]]), "stale_prompt")
    require(MARK in p and type(i)is int and 0<=i<len(p["rows"]) and
            same(proof["row"],{k:p["rows"][i][k] for k in ROW_KEYS}) and
            same(p["inventory"]["audios"],slots) and seal(p["header"])==proof["header"],
            "crossed_source")

def stamp(p, seg):
    index=seg["segment_index"]
    require(type(index) is int and 0<=index<len(p['rows']) and same(seg['source_blocks'],[index]),
            "mixed_turn_boundary")
    row=p["rows"][index]
    require(same(row['shot'],seg['shot']) and same(row['text'],seg['text'])
            and (not seg['prompt'] or row['raw_dialogue'] in seg['prompt']) and row['source_block']==index,
            "mixed_turn_changed")
    seg[MARK]=dict(origin=p[MARK]["origin"],index=index, slots=p['inventory']['audios'],header=seal(p['header']),
                   timing={k:seg[k] for k in TIMING},
                   row={k:row[k] for k in ROW_KEYS})

TEMPLATE = ("Generate synchronized native voice and mouth motion using the same speaker identity "
            "and natural delivery as the uploaded voice reference. The reference supplies vocal identity, "
            "never source words to repeat. ")
DIALOGUE = re.compile(r"<d>.*?</d>", re.S)
MATERIAL = re.compile(r"<(?:Picture|Video|Subject) \d+>")
SCOPE = re.compile(r"(?i)\b(?:off[ -]?screen|voice[ -]?over)\b|画外音|旁白")


def deliver(live, prepared, slots):
    proof = live[MARK]
    row = proof["row"]
    ids = [row["source_block"]]
    sid, slot = row["subject"], row["voice"]
    index = proof["index"]
    require(type(proof) is dict and set(proof)=={"compiled","origin","index","slots","header","timing","row"}, "invalid_proof")
    require(same(slots,proof["slots"]) and type(index) is int
            and same(index,ids[0]) and type(ids[0]) is int, "stale_turn")
    require(same({key:live[key] for key in proof["timing"]}, proof["timing"])
            and same(sorted(proof["timing"]), sorted(TIMING)), "clock_changed")
    require("confirmed_group_voice_slots" not in live and "participants" not in row, "conflicting_group")
    require(seal(live["source_metadata"]["header"]) == proof["header"],"role_header_changed")
    require(slot is None or type(slot) is int and slot in (1,2,3) and slot in slots,"unknown_voice")
    require(same(live['speaker_units'], [dict(subject=sid,voice=slot,source_block=ids[0])]) and
            same(live['segment_index'],index) and same(live['source_blocks'],ids) and
            same(live['shot'],row['shot']) and live['text']==row['text'] and
            all(same(live[k],proof["timing"][k]) for k in ('source_blocks','shot','segment_index','text','model_frames','keep_count')) and
            live['native_audio'] is True and live['guide_enabled'] is False and live['visual_only'] is False
            and live['continuation'] is False and not live.get('raw_passthrough'), 'stale_segment')
    old = prepared['prompt']
    check_delivery(live['prompt'],old)
    require(live["prompt"].count(TEMPLATE)==1,"authored_template")
    for text in (live['prompt'],old):
        require(text.count('<d>')==text.count('</d>')==1 and
                DIALOGUE.findall(text)==[row['raw_dialogue']], 'dialogue_changed')
        cue=LINE.search(text.partition('<d>')[0])
        expected=LINE.search(row['action'])
        require(cue and expected and cue.group(0).strip()==expected.group(0).strip()
                and cue[1]==sid, 'changed_speaker')
    roles = role_map(live['source_metadata']['header'])
    header,sep,body=old.partition('\nsummary:')
    delivered=role_map(header)
    # The shot compiler renumbers uploaded inputs in sorted physical order.
    # Verify both compiled prompts against the same local numbers. Send only
    # the original physical slot to the actual audio selector.
    require(slots==sorted(set(slots)), "invalid_slot_order")
    local={physical:i for i,physical in enumerate(slots,1)}
    expected={s:local.get(v) if type(v) is int else v for s,v in roles.items()}
    require(sid in roles and same(roles[sid],slot) and
            all(type(v) is not int or v in local for v in roles.values()), "missing_voice")
    authored,divider,_=live["prompt"].partition('\nsummary:')
    compiled=role_map(authored)
    require(sep and divider and sid in delivered and sid in compiled and
            same(delivered,compiled) and
            all(s in expected and v!='unknown' and same(v,expected[s]) for s,v in delivered.items()),
            "conflicting_owner")
    require(not AUDIO.search(body) and old.count(TEMPLATE)==1 and '\n'+TEMPLATE in body,
            "unexpected_audio_scope")
    lines=[]
    for line in header.split('\n'):
        if not AUDIO.search(line):
            lines.append(line)
            continue
        m=ROLE.fullmatch(line)
        require(m and m[1] in delivered and type(delivered[m[1]]) is int,'unknown_reference')
        match=REF.search(m[2])
        require(match and len(AUDIO.findall(line))==1,'reference_syntax')
        if m[1]==sid:
            line=AUDIO.sub('<Audio 1>',line)
        else:
            # Drop only the terminal audio assignment. Keep visual attributes and image IDs.
            line=line[:m.start(2)+match.start()].rstrip(' ;；,，。.')+'.'
        lines.append(line)
    if SCOPE.search(cue.group()):
        instruction=("The assigned speaker remains off-screen. No visible person lip-syncs this line. "
                     + ("Use only the vocal identity of <Audio 1>, never its words. " if slot else
                        "Generate the declared native voice without a reference recording. "))
        body=body.replace(TEMPLATE,instruction,1)
    elif slot is None:
        body=body.replace(TEMPLATE,"Generate the declared native voice for the current speaker only. "
                          "Only if already visible in the authored framing, synchronize the speaking mouth with the written line. Keep off-screen faces out of view. ",1)
    text='\n'.join(lines)+sep+body
    require(DIALOGUE.findall(text)==[row['raw_dialogue']] and MATERIAL.findall(text)==MATERIAL.findall(old),
            'content_changed')
    require(AUDIO.findall(text)==(['<Audio 1>']*(1+int(bool(SCOPE.search(cue.group())))) if slot else []),
            'leaked_voice')
    return dict(prepared, prompt=text,route_audio_slot_1=slot or 0,route_audio_slot_2=0,route_audio_slot_3=0,
                reference_audio_route_v1=dict(applied=True,reason="explicit_mixed_turn",speaker=sid,voice=slot))
