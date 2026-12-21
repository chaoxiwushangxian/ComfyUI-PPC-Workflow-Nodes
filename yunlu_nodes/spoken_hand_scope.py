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
        return json.dumps(route,ensure_ascii=False)
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        return result
