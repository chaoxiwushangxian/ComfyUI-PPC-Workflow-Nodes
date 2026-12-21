"""Keep explicitly bound hand detail and setting, drop unused trailing stills only."""
import json
import re

from .hand_opening import scope
from .opening_edit_scope import protected_opening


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
        if not scope(row, source):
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
        for i in range(n+1,len(live)+1):
            route["route_slot_"+str(i)] = 0
        return json.dumps(route,ensure_ascii=False)
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        return result
