"""Keep explicitly bound hand detail and setting, drop unused trailing stills only."""
import json
import re

from .hand_opening import scope
from .opening_edit_scope import protected_opening


# Interpret only a complete camera exclusion in the active shot. No
# original text participates in this temporary mask outside the current shot.
_EXCLUDE = re.compile(
    r"(?i)(?:^|(?<=[,.;，。；]))[ \t]*(?:(?:her|his|the) face (?:is |stays |remains )"
    r"(?:not in (?:the )?frame|out of (?:the )?frame|off[- ]screen)"
    r"|(?:人物|人物的|她的|他的)?(?:脸部|面部|正脸)(?:不入镜|不出镜|不在画面中)|不露脸)"
    r"[ \t]*(?=[.。;；]|$)", re.M)
_CONFLICT = re.compile(
    r"(?i)\b(?:on[- ]camera|reveal\w*|(?:she|he|subject \d+) (?:enters|returns|appears)|"
    r"heads?|smil\w*|mouth|eyes?|lips?|portraits?|people|persons?|presenters?|"
    r"reflection|mirror|profiles?|cheek\w*|jaw\w*|chin|nose|forehead|facial|selfie|"
    r"men|women|man|woman|girl|boy|child|host|actor|actress|talking.head|"
    r"(?:her|his|their|the|a|my|your|human|subject\s*\d+['’]?s?) face|"
    r"face (?:is|becomes?|appears?|visible|in|on|to|toward\w*|can|must|will|should|clearly|shown|comes)|"
    r"face of (?:the )?(?:woman|man|subject|host)|faces|show (?:a |the )?face|"
    r"(?:pan|tilt|move|switch|return) to|looks? (?:at|towards?|into))\b"
    r"|脸|颜值|面部|面容|侧面像|五官|头部|抬头|转头|回头|露面|正面像|眼睛|眼神|"
    r"鼻子|下巴|嘴|唇|肖像|人像|人物入画|人入镜|入镜|出镜|随后|然后|直到|除外|"
    r"切至|切到|转向|对镜|镜头上移|上摇|倒影|反射")


def _hand_shot(row, source, prompt):
    shot = row.get("shot")
    if type(shot) is not int or shot <= 0 or not isinstance(prompt, str):
        return False
    parts = re.split(r"(?im)(^\s*\[Shot\s+\d+\]\s*)", source)
    if len(parts) <= 2*shot+2 or prompt.count("[Shot 1]") != 1:
        return False
    hits_seen = []
    for text in (parts[2*shot+2], prompt.split("[Shot 1]")[1].split("overall_soundscape:")[0]):
        body = re.sub(r"(?is)<d>.*?</d>", "", text)
        masked, hits = _EXCLUDE.subn("", body)
        # The front face of an object standing on a surface is not a human face.
        # Preserve the surrounding words for all other actor/visibility checks.
        masked = re.sub(
            r"(?i)(\bon (?:the |a )?(?:table|desk|shelf|counter|surface)\b[^.;\n]{0,80}"
            r"\b(?:stands|sits|rests|lies) (?:the |a )?[^,;.\n]{1,60}, )front face toward camera(?=[,;.])",
            r"\1", masked)
        hits_seen.append(hits)
        if hits > 1 or _CONFLICT.search(masked):
            return False
        if hits and re.search(r"(?i)\b(?:later|until|except|initially|briefly)\b", masked):
            return False
    if hits_seen[0] != hits_seen[1]:
        return False
    if hits_seen[0]:
        parts[2*shot+2] = _EXCLUDE.sub("", parts[2*shot+2])
    return scope(row, "".join(parts))


_VOICE = ("Generate synchronized native voice and mouth motion using the same speaker "
          "identity and natural delivery as the uploaded voice reference.")
_SOUND = ("overall_soundscape:\nAll dialogue blocks specify audible speech only, "
          "without on-screen transcription.\n\n")
_OFF = ("Generate native voice off screen using the same speaker identity and natural "
        "delivery as the uploaded voice reference. Keep the camera on the described hand action.")
_KEEP = "Preserve the same person, facial proportions, age, hair, clothing and accessories."


def _hands_only(prompt, source):
    # Limit changes to known generated sentences, never the authored text or dialogue.
    if (_VOICE in source or _KEEP in source or prompt.count(_VOICE) != 1
            or prompt.count("overall_soundscape:") != 1
            or _SOUND + _VOICE not in prompt or prompt.count("[Shot 1]") != 1):
        return prompt
    head, _, body = prompt.partition("[Shot 1]")
    action, _, sound = body.partition("overall_soundscape:")
    if not sound or "<d>" in sound or "</d>" in sound or "<d>" in head or action.count("<d>") != action.count("</d>"):
        return prompt
    if head.count(_KEEP)==1 and "retention_analysis:" in head and _KEEP in head.split("retention_analysis:")[-1]:
        head = head.replace(_KEEP, "Preserve the same hands, sleeves and visible accessories.")
    return head + "[Shot 1]" + action + "overall_soundscape:" + sound.replace(_VOICE, _OFF)



# An explicitly scoped action can be declared once in the header without
# repeating its picture number in the shot. Never import appearance from it.
_HANDS = r"\b(?:both|two) hands (?:gently |slowly |firmly |steadily )?"
_ACTIONS = {
    "downward weight drop": _HANDS + r"(?:sink|drop|lower)\b[^.;!?\n]{0,105}\bweight\b",
    "upward lift": _HANDS + r"(?:lift|raise) (?:(?!(?:and|while|are|is|but) )[a-z-]+ ){0,6}(?:up|upward|upwards|higher)\b",
    "outward pull": _HANDS + r"pull (?!back |away )(?:(?!(?:and|while|are|is|but) )[a-z-]+ ){0,6}(?:apart|outward|outwards)\b",
}
_BLOCK = re.compile(
    r"(?i)\b(?:not|no|never|cannot|don.t|doesn.t|isn.t|won.t|nothing|without|avoid|except|skip|instead|ignore|"
    r"stop\w*|before|after|or|if|unless|whether|while|rather than|apart from)\b|不|禁止|不要|避免|[?？]"
)
_REF = re.compile(
    r"(?i)\b(?:references?|ref|pictures?|images?|photos?|compositions?|inputs?|assets?|motion|action|slots?)\b"
    r"|构图|参考|动作图|图像|图片|图\s*[一二三四五六七八九0-9]|素材"
)
_OVERRIDE = re.compile(
    r"(?i)\b(?:ignore\w*|skip\w*|avoid\w*|except|not|no|never|don.t|doesn.t|cannot|won.t|"
    r"omit\w*|without|exclud\w*|discard\w*|disregard\w*|only use|use only|forbid\w*|disable\w*|"
    r"unused|disabled|unwanted|instead of|except for|leave out)\b"
    r"|不|忽略|跳过|避免|禁止|勿|别用|排除|舍弃|仅用|只用|无需|不用|不得|无须"
)


_LOCAL_SCOPE = re.compile(
    r"(?i)\b(?:shots?|scenes?|frames?|segments?)\s*(?:#?\s*\d+|one\b|two\b|three\b|four\b|five\b|six\b|seven\b|eight\b|nine\b|ten\b)"
    r"|\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|last|opening|closing|previous|next|\d+(?:st|nd|rd|th))\s+(?:shots?|scenes?|frames?|segments?)\b"
    r"|(?:第\s*)?[零一二三四五六七八九十百两\d]+\s*(?:镜|场|帧|段)|(?:镜头|场景|片段)\s*[零一二三四五六七八九十百两\d]+"
    r"|首镜|尾镜|上一镜|下一镜|仅限|只限"
)


def _overrides(raw):
    # Check both orders, including references by plain-language ordinal.
    # Do not let a clause about excluded decorations cancel an unrelated action.
    raw = re.sub(r"(?i)\bin that image are not used\b|\bno further action\b|"
                 r"\bnever rendered as new readable graphic text in the image\b", " ", raw)
    # Strip structural headings, but keep explicit shot restrictions in prose.
    raw = re.sub(r"(?im)^\s*\[shot\s+\d+\]", " ", raw)
    return any(_REF.search(part) and (_OVERRIDE.search(part) or _LOCAL_SCOPE.search(part))
               for part in re.split(r"[.;!?\n。；！？]", raw))


def _action_reference(source, body, prompt, available):
    if not available or len(source)>100000 or prompt.count("\nsummary:")!=1:
        return None
    raw = re.sub(r"(?is)<d>.*?</d>", " ", source)
    header, sep, _ = raw.partition("[Shot ")
    if not sep or not header.startswith("subject_definitions:"):
        return None
    definitions = header.split("\nsummary:",1)[0]
    if _overrides(raw):
        return None

    def match(text, action):
        visual = re.sub(r"(?is)<d>.*?</d>", " ", text)
        clauses = re.split(r"[.;\n。；]", visual)
        hits = [x for x in clauses if re.search(action, x, re.I)]
        return len(hits) == 1 and not _BLOCK.search(hits[0])

    candidates = []
    for slot in available:
        label = f"<Picture {slot}>"
        if source.lower().count(label.lower())!=1:
            continue
        line = re.search(r"(?m)^"+re.escape(label)+r": composition reference for the two-handed ([a-z -]{2,48}) only([.;][^\r\n]{0,200})$", definitions)
        if not line or "<" in line[2] or ">" in line[2]:
            continue
        if line[2]!="." and not re.fullmatch(r"; its [\w -]{1,80}(?: and its [\w -]{1,80})? (?:are|is) not used\.",line[2]):
            continue
        action = _ACTIONS.get(line[1])
        compiled = prompt.partition("[Shot 1]")[2].partition("overall_soundscape:")[0]
        if action and match(body, action) and match(compiled, action):
            candidates.append((slot, line[0][len(label):]))
    return candidates[0] if len(candidates) == 1 else None



# When the subject of an occlusion is ambiguous, avoid adding an inferred image.
_HIDDEN = re.compile(
    r"(?i)\b(?:occlud(?:ed|es|ing)|obscur(?:ed|es|ing)|hid(?:e|es|den|ing)|conceal(?:s|ed|ing)?|"
    r"disappear(?:s|ed|ing)?|(?:fully|entirely|completely|totally)\s+(?:covered|blocked)|"
    r"blocked from view|nothing of (?:it|them) is visible|not visible|out of (?:the )?(?:frame|view)|off[- ]screen)\b"
    r"|遮挡|遮住|挡住|遮蔽|被盖住|完全覆盖|不可见|看不见|消失|移出画面|画面外|不入镜|不入画"
)


# A secondary object can be required without a repeated image tag. Bind
# its visible side only when both versions name the same object uniquely.
def _surface_front(source, body, prompt, available):
    if not available or len(source)>100000 or prompt.count("\nsummary:")!=1:
        return None
    raw = re.sub(r"(?is)<d>.*?</d>", " ", source)
    header, sep, _ = raw.partition("[Shot ")
    if not sep or not header.startswith("subject_definitions:") or _overrides(raw):
        return None
    definitions = header.split("\nsummary:", 1)[0]
    candidates = re.findall(
        r"(?im)^<Picture ([1-9])>: the front face of the single ([^,;:.<>\n]{3,80})(?:, net content [0-9]{1,5}(?:\.[0-9]{1,3})? ?(?:ml|l|g|kg|oz))?\.$",
        definitions)
    if len(candidates)!=1 or len(re.findall(r"(?im)^[ \t]*<Picture [1-9]>:[^\n]*\bfront face of the single\b", definitions))!=1:
        return None
    slot, name = candidates[0]
    if int(slot) not in available or len(re.findall(r"(?im)^[ \t]*<Picture "+slot+r">:", definitions))!=1:
        return None
    if _BLOCK.search(name) or re.search(r"(?i)\b(?:person|subject|man|woman|portrait|model|presenter|child|actor|hands?|face)\b",name):
        return None
    compiled = prompt.partition("[Shot 1]")[2].partition("overall_soundscape:")[0]
    if (not re.fullmatch(r"[\w-]+(?: [\w-]+){1,9}",name)
            or not re.search(r"(?i) (?:pouch|bottle|jar|box|carton|tube|can|packet|bag|case|flask|cup)$",name)
            or re.search(r"(?i)\b(?:caption\w*|subtitle\w*|watermark\w*|people|actors?|persons?|with|including|and|plus|sticker\w*|shot|only)\b",name)):

        return None
    aliases = [re.escape(name)]
    words = name.split()
    if (re.fullmatch(r"[\w-]{2,30}",words[0])
            and words[0].lower() not in {"one","the","red","black","white","blue","green","small","large"}):
        others = [line for line in definitions.splitlines() if line.lstrip().lower().startswith("<picture ")
                  and not line.lower().startswith(f"<picture {slot}>:")]
        if any(words[0].lower() in line.lower() for line in others):
            return None
        aliases.append(re.escape(words[-1]+" of "+words[0]))
    pattern = (r"(?i)^on (?:the |a )?(?:table|desk|shelf|counter|surface)"
               r"(?: (?:at|to) the (?:right|left) of the [\w-]+)? "
               r"(?:stands|sits|rests|lies) the same single (?:"+"|".join(aliases)+")"+
               r", front face toward camera(?=,|$)")
    for text in (body, compiled):
        visual = re.sub(r"(?is)<d>.*?</d>", " ", text)
        owner = re.compile(r"(?i)\b(?:it|its|this|that|object|product|item|package|packaging|"
                           + re.escape(words[-1])+r")\b|"+re.escape(words[0])
                           +r"|商品|物品|产品|包装|主体|它|罐|盒|袋|瓶|杯|管|包")
        if any(_HIDDEN.search(x) and owner.search(x) for x in re.split(r"[.;!?\n。；！？]", visual)):
            return None
        if any((_OVERRIDE.search(x) or re.search(r"(?i)\b(?:hidden|obscured|outside|off[- ]screen|invisible|removed|occluded|behind (?:the )?camera|out of (?:the )?frame|out of view|cropped out|covered|concealed|excluded)\b",x))
               and re.search(r"(?i)\b(?:object|product|item|package|"+re.escape(words[-1])+r")\b|"+re.escape(words[0]),x)
               for x in re.split(r"[.;\n。；]",visual)):
            return None
        hits = [x.strip() for x in re.split(r"[.;\n。；]", visual) if re.search(pattern,x.strip())]
        if len(hits)!=1 or _BLOCK.search(hits[0]) or _OVERRIDE.search(hits[0]):
            return None
    return int(slot)


def isolate(source, metadata, result):
    try:
        row, route = json.loads(metadata), json.loads(result)
        if not isinstance(source, str) or not isinstance(row, dict) or not isinstance(route, dict):
            return result
        if row.get("c1_authored_cut_v1") is not True or protected_opening(row):
            return result
        if row.get("reference_video") or row.get("subject_roles") != {"1": "person"}:
            return result
        if re.search(r"(?i)<Subject (?!1>)|<Video |@视频|多人同框",source):
            return result
        if not _hand_shot(row, source, route.get("prompt")):
            return result
        if any(route.get(k) for k in ("scene_condition_slot", "authored_insert_slot",
                "authored_insert_enabled", "crop_used")):
            return result
        slots = [route["route_slot_" + str(i)] for i in range(1, 10)]
        if any(type(v) is not int or not 0 <= v <= 9 for v in slots):
            return result
        if any(route[p+str(i)] is not False for i in range(1,10)
               for p in ("compose_scene_", "crop_")):
            return result
        live = [v for v in slots if v]
        if live != slots[:len(live)] or len(set(live)) != len(live):
            return result
        prompt = route["prompt"]
        if not isinstance(prompt, str) or prompt.count("[Shot ") != 1:
            return result
        body = re.split(r"(?im)^\s*\[Shot\s+\d+\]\s*", source)[row["shot"]+1]
        if re.search(r"(?i)\b(?:turns? to camera|head turns?|shows? (?:her |his )?face|"
                     r"face comes|facial|cheeks?|chin|mirror|reflection|tilts? up|pan up|"
                     r"(?:all|other|remaining) (?:images|photos|pictures|references))\b"
                     r"|抬头|倒影|反射|上摇|转头|所有参考",body):
            return result
        if re.search(r"(?i)<(?:video|image)|<picture(?! [1-9]>)|@(?:图片|视频)",body+"\n"+prompt):
            return result
        if any(
                not re.fullmatch(r"<Picture [1-9]>",v)
                for v in re.findall(r"(?i)<picture [1-9]>",body+"\n"+prompt)):
            return result
        if re.search(r"(?i)\b(?:all|remaining|other) (?:the )?(?:images|photos|pictures|references)\b|所有参考",source):
            return result
        def ids(text):
            return {int(v) for v in re.findall(r"<Picture ([1-9])>",text)}
        used = ids(prompt)
        n = len(used)
        if not 1 <= n < len(live) or used != set(range(1,n+1)):
            return result
        faces = re.findall(r"(?im)^<Picture ([1-9])>: identity reference for Subject 1['’]s face,[^;\n]{0,180} only[.;]",source)
        hands = re.findall(r"(?im)^<Picture ([1-9])>: hand details for Subject 1\b",source)
        if len(faces)!=1 or len(hands)!=1 or int(faces[0]) not in live[n:]:
            return result
        hand = int(hands[0])
        if hand not in ids(body) or not ids(body).issubset(live[:n]):
            return result
        if f"<Picture {live.index(hand)+1}>: hand details for Subject 1" not in prompt:
            return result
        route["prompt"] = _hands_only(prompt, source)
        for i in range(n+1,len(live)+1):
            route["route_slot_"+str(i)] = 0
        anchor = _action_reference(source,body,route["prompt"],live[n:])
        if anchor:
            slot,decl=anchor
            route["route_slot_"+str(n+1)]=slot
            route["prompt"]=route["prompt"].replace("\nsummary:",f"\n<Picture {n+1}>{decl} Use only the indicated motion. Keep the established hands, objects, count and setting.\nsummary:",1)
            n += 1
        front = _surface_front(source, body, route["prompt"], live[len(used):])
        if front and n < len(live) and (not anchor or front != anchor[0]):
            route["route_slot_"+str(n+1)] = front
            route["prompt"] = route["prompt"].replace(
                "\nsummary:", f"\n<Picture {n+1}>: front appearance of the same object on the surface only. "
                "Keep its specified position and scale. Do not add a copy or change the action.\nsummary:", 1)
        return json.dumps(route,ensure_ascii=False)
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        return result
