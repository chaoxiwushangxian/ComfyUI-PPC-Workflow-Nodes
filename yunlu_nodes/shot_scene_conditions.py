"""Determine whether the current shot needs its identity references isolated from their backgrounds."""
import json
import re
from copy import deepcopy
from .shot_group_metadata import has_grouped_shots
from .shot_reference_scene_route import clauses, ids, PIC, SCENE, SHARED, NO_SCENE, NEG
from .shot_cast_scope import authored_sections as sections,cast_scope
from .explicit_empty_scene import EMPTY, OFF, NEGATED_EMPTY

DIALOGUE=re.compile(r"(<d>.*?</d>)",re.S|re.I)
DIRECT_IMAGE=re.compile(r"original (?:page|image|photo|certificate)|same-source local enlargement|without redrawing|原图|原样展示",re.I)
END=re.compile(r"(?im)^overall_soundscape:|^non_diegetic_music:")
PICTURE=re.compile(r"<Picture\s+([1-9])>",re.I)
SOLE_SOURCE=re.compile(r"\bsole (?:image )?source\b|唯一(?:的)?(?:图像|图片|画面)来源",re.I)
VOICEOVER=re.compile(r"off-screen|voiceover|nobody on screen|画外音|旁白",re.I)
NO_INSERT=re.compile(r"(?:do not|never|avoid|must not)\s+(?:show|insert|display|use)\b[^.!?\n]{0,55}"
                     r"(?:original (?:image|photo|page)|entire page)|(?:不要|禁止|不得|避免)[^。\n]{0,20}(?:原图|原页)",re.I)

IDENTITY=re.compile(r"speaker_identity|product_identity|person_identity|product_reference|人物外观|商品外观",re.I)
DEFAULT=re.compile(r"sole live-action location|唯一实拍场景",re.I)
NO_VISIBLE_PERSON = re.compile(
    r"\bno (?:person|one) (?:is )?(?:visible|in (?:the )?frame)\b|画面无人|无人出镜", re.I)
NEGATED_NO_PERSON = re.compile(r"\b(?:not|never|avoid)\s+(?:showing\s+)?no\s+(?:person|one)\b", re.I)
VISUAL_CAST = re.compile(r"<Subject\s+\d+>|\b(?:enters|walks into|steps into) the frame\b|人物入画", re.I)
EXPLICIT_OFFSCREEN = re.compile(r"\b(?:off[- ]screen (?:voiceover|narration|voice)|voice[- ]over)\b|画外旁白|画外音", re.I)
VISIBLE_BODY = re.compile(
    r"\b(?:hands?|fingers?|forearms?|torso|lips)\b"
    r"|\b(?:his|her|their|the speaker's|the presenter's) (?:face|mouth)\b"
    r"|\b(?:face|mouth) (?:is visible|moves|opens|closes)\b|手部|手指|手臂|露脸|面部|上半身", re.I)
GLOBAL_VISIBLE_PRESENTER = re.compile(
    r"\b(?:"
    r"(?:the )?same (?:female |male )?(?:presenter|host) (?:demonstrates|shows|appears|is visible)"
    r"|(?:the )?(?:presenter|host|speaker)['’]s identity"
    r"|(?:the )?(?:female |male )?(?:presenter|host), identity"
    r"|preserve the same person, facial proportions"
    r"|compare all references assigned to each identity together"
    r"|maintain the same person and a consistent identity throughout"
    r")\b|(?:保留|保持|统一)(?:同一)?(?:主播|主持人|人物)的(?:外貌|五官|面容|服装|穿着)",
    re.I,
)
VISUAL_SUBJECT_DEFINITION = re.compile(
    r"^\s*<Subject\s+\d+>(?:\s+\([^\n)]{1,32}\))?(?:\s+is\s+|\s*:\s*)"
    r"(?:the )?(?:(?:visiting|female|male)\s+)?(?:presenter|host|woman|man)\b"
    r"[^.。\n]*\b(?:hair|glasses|clothing|trousers|wardrobe|gloves|outfit)\b",
    re.I,
)
PROMPT_FIELD = re.compile(
    r"(?im)^(subject_definitions|summary|retention_analysis|detailed_description|"
    r"overall_soundscape|non_diegetic_music):[^\S\n]*\n")
NATIVE_MOUTH = (
    "Generate synchronized native voice and mouth motion using the same speaker identity "
    "and natural delivery as the uploaded voice reference."
)
NATIVE_OFFSCREEN_VOICE = (
    "Generate the specified off-screen voiceover using the same vocal identity and natural "
    "delivery as the uploaded voice reference."
)


def choose(source, meta, plan):
    if protected(meta):
        return None
    header,shots=sections(source)
    index=meta.get("shot")
    if not isinstance(index,int) or not 0<=index<len(shots) or shots[index][0]!=index+1:
        return None
    visual=DIALOGUE.sub("",END.split(shots[index][1],1)[0])
    if insert_source(visual) or NO_SCENE.search(visual):
        return None
    if (EMPTY.search(visual) or OFF.search(visual)) and not NEGATED_EMPTY.search(visual):
        return None
    def scenes(text,global_scope=False):
        found=set()
        for clause in clauses(text):
            fields=ids(clause)
            if len(fields)==1 and SCENE.search(clause) and not NEG.search(clause):
                if not global_scope or SHARED.search(clause) or DEFAULT.search(clause):
                    found.add(fields[0])
        return found
    declared=scenes(header)
    selected=scenes(visual) or (set(ids(visual)) & declared) or scenes(header,True)
    if len(selected)!=1:
        return None
    scene=next(iter(selected))
    current=[plan.get(f"route_slot_{j}",0) for j in range(1,10)]
    current=[n for n in current if n]
    fg={x.get("original_slot") for x in meta.get("bindings",[]) if
        IDENTITY.search(" ".join([str(x.get("role","")),*map(str,x.get("roles",[]))]))}
    if scene not in current or not fg or scene in fg or not set(current).issubset(fg|{scene}):
        return None
    subject=[n for n in current if n!=scene]
    if not subject or any(plan.get(f"crop_{j}") for j in range(1,len(current)+1)):
        return None
    revised=deepcopy(plan)
    new_pos={n:i for i,n in enumerate(subject,1)}
    environment="the shared setting in "+" and ".join(f"<Picture {i}>" for i in new_pos.values())
    def replace(m):
        i=int(m[1])
        if i>len(current):
            return m[0]
        return environment if current[i-1]==scene else f"<Picture {new_pos[current[i-1]]}>"
    parts=DIALOGUE.split(plan["prompt"])
    for i in range(0,len(parts),2):
        parts[i]=PICTURE.sub(replace,parts[i])
    revised["prompt"]="".join(parts)
    for j in range(1,10):
        revised[f"route_slot_{j}"]=subject[j-1] if j<=len(subject) else 0
    return scene,tuple(subject),revised


def protected(meta):
    return len(meta.get("source_blocks",[0]))!=1 or any(meta.get(k) for k in
             ("first_frame_enabled","last_frame_enabled","continuation","guide_enabled","carry_image"))


def insert_source(body):
    visual=DIALOGUE.sub("",body)
    nums=ids(visual)
    if (len(nums)==1 and not NO_INSERT.search(visual) and SOLE_SOURCE.search(visual) and DIRECT_IMAGE.search(visual)
            and (not DIALOGUE.search(body) or VOICEOVER.search(visual))):
        return nums[0]
    return 0


def narrow_explicit_shot(plan, source, visual, meta):
    """Intersect an overfull inventory only when both authored and compiled action agree."""
    if __package__ and "." in __package__:
        from ..ppc_workflow_nodes.parser import scope_picture_context
    else:
        from ppc_workflow_nodes.parser import scope_picture_context
    direct=set(ids(visual))
    old=[plan.get(f"route_slot_{j}",0) for j in range(1,10)]
    old=[slot for slot in old if slot]
    if not direct or not direct.issubset(old) or len(old)<=len(direct):
        return plan
    # Existing global explicit defaults, boundary images and creative inserts
    # have independent contracts. Only process a regular compiled shot.
    header,_=sections(source)
    if any(SHARED.search(v) and SCENE.search(v) and ids(v) for v in clauses(header)):
        return plan
    parts=re.split(r"(?m)^([a-z_]+:[ \t]*\n)",plan.get("prompt",""))
    fields={parts[i].strip():parts[i+1] for i in range(1,len(parts)-1,2)}
    scope={"detailed_description:","summary:"}
    if not scope.issubset(fields):
        return plan
    for key in scope:
        positions={int(m[1]) for m in PICTURE.finditer(DIALOGUE.sub("",fields[key]))}
        if any(n>len(old) for n in positions) or {old[n-1] for n in positions}!=direct:
            return plan
    retained=set(direct)
    offscreen=bool(re.search(r"off-screen voiceover|offscreen narration|画外旁白|画外音",visual,re.I))
    voices={str(unit.get("subject")) for unit in meta.get("speaker_units",[])}
    for b in meta.get("bindings", []):
        slot=b.get("original_slot")
        roles=set(b.get("roles",[]))
        voice_only=offscreen and bool(b.get("subject_ids")) and set(map(str,b["subject_ids"]))<=voices
        if roles-{"declared_reference"} and not (roles=={"speaker_identity"} and voice_only):
            retained.add(slot)
    for j,slot in enumerate(old,1):
        if plan.get(f"crop_{j}"):
            retained.add(slot)
    chosen=[slot for slot in old if slot in retained]
    if chosen==old:
        return plan
    permitted={j for j,slot in enumerate(old,1) if slot in retained}
    for j in range(1,len(parts)-1,2):
        if parts[j].strip() in {"subject_definitions:","retention_analysis:"}:
            parts[j+1]=scope_picture_context(parts[j+1],permitted)
    text="".join(parts)
    chunks=DIALOGUE.split(text)
    for j in range(0,len(chunks),2):
        if any(int(m[1]) not in permitted for m in PICTURE.finditer(chunks[j])):
            return plan
        chunks[j]=PICTURE.sub(lambda m:f"<Picture {chosen.index(old[int(m[1])-1])+1}>",chunks[j])
    text="".join(chunks)
    if DIALOGUE.findall(text)!=DIALOGUE.findall(plan["prompt"]):
        return plan
    revised=dict(plan,prompt=text)
    for j in range(1,10):
        slot=chosen[j-1] if j<=len(chosen) else 0
        revised[f"route_slot_{j}"]=slot
        revised[f"crop_{j}"]=bool(slot and plan.get(f"crop_{old.index(slot)+1}",False))
    return revised


def silent_scene_slot(body, available):
    """Return the explicit image only for an authored no-person, no-dialogue scene."""
    selected = ids(body)
    if (len(selected) != 1 or selected[0] not in available or not NO_VISIBLE_PERSON.search(body)
            or NEGATED_EMPTY.search(body) or NEGATED_NO_PERSON.search(body)
            or VISUAL_CAST.search(body) or DIALOGUE.search(body) or insert_source(body)):
        return None
    return selected[0]


def isolate_silent_scene(plan, body, available):
    """Use the single explicitly named image in an authored no-person shot."""
    prompt = plan.get("prompt", "")
    slot = silent_scene_slot(body, available)
    if slot is None or DIALOGUE.search(prompt) or len(sections(prompt)[1]) != 1:
        return None
    old = [plan.get(f"route_slot_{i}", 0) for i in range(1, 10)]
    audio = END.search(prompt)
    tail = prompt[audio.start():] if audio else ""
    # An audio-section picture mention has no proven meaning after the slot change.
    if ids(tail):
        return None
    visual = re.sub(PIC, "<Picture 1>", body)
    scoped_prompt = ("subject_definitions:\nsummary:\nShow only the authored scene, with no person visible.\n"
                     "detailed_description:\n[Shot 1]\n" + visual)
    if tail:
        scoped_prompt += "\n\n" + tail
    revised = dict(plan, prompt=scoped_prompt)
    crop = bool(slot in old and plan.get(f"crop_{old.index(slot) + 1}"))
    for index in range(1, 10):
        revised[f"route_slot_{index}"] = slot if index == 1 else 0
        revised[f"crop_{index}"] = index == 1 and crop
    return revised


def scope_offscreen_narration(plan, body, metadata):
    """Keep an explicitly off-screen narration out of the visual identity instructions."""
    dialogue = list(DIALOGUE.finditer(body))
    if metadata.get("raw_passthrough") or not dialogue:
        return plan
    visual = []
    cursor = 0
    for line in dialogue:
        lead, _, speaker = body[cursor:line.start()].rpartition("\n")
        if not EXPLICIT_OFFSCREEN.search(speaker):
            return plan
        visual.append(lead)
        cursor = line.end()
    visual.append(body[cursor:])
    visual_text = "\n".join(visual)
    if (not NO_VISIBLE_PERSON.search(visual_text) or NEGATED_NO_PERSON.search(visual_text)
            or NEGATED_EMPTY.search(visual_text) or VISUAL_CAST.search(visual_text)
            or VISIBLE_BODY.search(visual_text)):
        return plan

    prompt = plan.get("prompt", "")
    matches = list(PROMPT_FIELD.finditer(prompt))
    names = [match[1].lower() for match in matches]
    if (names != ["subject_definitions", "summary", "retention_analysis", "detailed_description",
                  "overall_soundscape", "non_diegetic_music"]
            or DIALOGUE.findall(prompt) != [line[0] for line in dialogue]
            or len(sections(prompt)[1]) != 1):
        return plan

    revised = [prompt[:matches[0].start()]]
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(prompt)
        field = prompt[match.end():end]
        name = names[index]
        if name in {"subject_definitions", "summary", "retention_analysis", "detailed_description"}:
            head, tail = field, ""
            if name == "detailed_description":
                local = re.search(r"(?im)^[ \t]*\[Shot[ \t]+1\]", field)
                if local is None:
                    return plan
                head, tail = field[:local.start()], field[local.start():]
            # Scope inherited context, leaving the actual local shot and original dialogue intact.
            pieces = re.split(r"(?<=[.!?。！？])(?=\s)|(?<=\n)", head)
            kept = []
            for part in pieces:
                visual_identity = GLOBAL_VISIBLE_PRESENTER.search(part)
                if name == "subject_definitions" and not visual_identity:
                    visual_identity = VISUAL_SUBJECT_DEFINITION.search(part)
                if not visual_identity or "<Audio " in part:
                    kept.append(part)
            field = "".join(kept) + tail
        if name == "overall_soundscape":
            field = field.replace(NATIVE_MOUTH, NATIVE_OFFSCREEN_VOICE)
        revised.extend((match[0], field))
    result = "".join(revised)
    if DIALOGUE.findall(result) != DIALOGUE.findall(prompt):
        return plan
    return dict(plan, prompt=result)


def scoped(source,body,slots,overlay):
    """Scope visual context and remap only the image tags. Preserve the original dialogue spans."""
    header=re.split(r"(?im)^summary:|^retention_analysis:|^detailed_description:|^\[Shot\s+\d+\]",source,maxsplit=1)[0]
    def allowed(part):
        return set(ids(DIALOGUE.sub("",part))).issubset(set(slots))
    kept=[]
    for paragraph in re.split(r"\n\s*\n",header.strip()):
        if allowed(paragraph):
            kept.append(paragraph)
        else:
            # An editorial reference can share a paragraph with unrelated identity instructions.
            remaining=[s for s in re.split(r"(?<=[.!?。！？])\s*|\n",paragraph) if s and allowed(s)]
            if remaining:
                kept.append(" ".join(remaining))
    header="\n\n".join(kept)
    if overlay:
        body="Maintain a quiet unobtrusive setting. The narration stays off-screen.\n"+"\n".join(
            line for line in body.splitlines() if DIALOGUE.search(line))
    if not allowed(body):
        return None
    content=header+"\ndetailed_description:\n[Shot 1]\n"+body.strip()
    parts=DIALOGUE.split(content)
    for i in range(0,len(parts),2):
        parts[i]=PICTURE.sub(lambda m:f"<Picture {slots.index(int(m[1]))+1}>",parts[i])
    tail=END.search(source)
    return "".join(parts)+("\n\n"+source[tail.start():] if tail else "")


def isolate_planned_silent_scene(plan, source, meta, inventory):
    """Trust only a complete native window carried by the single-shot take."""
    shot = meta.get("shot")
    slot = meta.get("isolated_silent_reference_slot")
    windows = meta.get("authored_shot_windows")
    if (type(shot) is not int or type(slot) is not int
            or meta.get("submitted_authored_cut_group") is not True
            or meta.get("authored_shot_indices") != [shot]
            or not isinstance(windows, list) or len(windows) != 1
            or not isinstance(windows[0], dict)
            or meta.get("source_blocks") != [] or meta.get("speaker_units") or meta.get("text")
            or meta.get("authored_insert_windows")):
        return None
    window = windows[0]
    native = window.get("metadata")
    if (not isinstance(native, dict) or window.get("start") != 0
            or type(meta.get("keep_count")) is not int or meta["keep_count"] <= 0
            or window.get("end") != meta["keep_count"]
            or window.get("end") != native.get("authored_visual_delivery_frames")
            or native.get("shot") != shot or native.get("visual_only") is not True
            or native.get("source_blocks") != [] or native.get("speaker_units") or native.get("text")
            or any(m.get(key) for m in (meta,native) for key in
                   ("first_frame_enabled","last_frame_enabled","continuation","guide_enabled","carry_image"))):
        return None
    _, shots = sections(source)
    flags = inventory.lower().split(",")
    if not 0 <= shot < len(shots) or shots[shot][0] != shot + 1 or len(flags) != 9:
        return None
    available = {i for i, value in enumerate(flags, 1) if value.strip() in ("0", "false")}
    body = END.split(shots[shot][1], 1)[0]
    if silent_scene_slot(body, available) != slot:
        return None
    return isolate_silent_scene(plan, body, available)


def contract(plan_text,source,meta_text,inventory,*,scope_still_intent=False,separate_speaker_scene=False,separate_overhead_cast=False):
    plan=json.loads(plan_text)
    meta=json.loads(meta_text)
    def finish(p,scene=0,composed=(),plate=0,labels=None):
        from .authored_still_presentation import needs_labels,visual_text
        p=dict(p,scene_condition_slot=scene,authored_insert_slot=plate,
               authored_insert_enabled=bool(plate),
               authored_insert_needs_labels=bool(plate and (labels if labels is not None
                                                            else needs_labels(visual_text(source,meta)))))
        for j in range(1,10):
            p[f"compose_scene_{j}"]=j<=len(composed)
        return json.dumps(p,ensure_ascii=False)
    if has_grouped_shots(meta):
        if meta.get("authored_insert_windows"):
            from .authored_still_presentation import grouped_insert_windows
            windows = grouped_insert_windows(source, meta)
            slots = {slot for _, _, slot, _ in windows}
            flags = inventory.lower().split(",")
            available = {i for i, flag in enumerate(flags, 1) if flag.strip() in ("0", "false")}
            if len(slots) != 1 or len(flags) != 9 or not slots <= available:
                raise ValueError("合段原图插镜缺少已核验的参考图或逐镜时窗")
            return finish(plan, plate=slots.pop(), labels=any(
                window["needs_labels"] for window in meta["authored_insert_windows"]))
        return finish(plan)
    if "isolated_silent_reference_slot" in meta:
        if (isolated := isolate_planned_silent_scene(plan,source,meta,inventory)) is not None:
            return finish(isolated)
    silent_single=False
    if protected(meta):
        # The native planner has no speech source block for a standalone silent shot.
        silent_single=(meta.get("visual_only") is True and meta.get("source_blocks")==[] and
                       meta.get("shot")==meta.get("segment_index") and not any(meta.get(k) for k in
                       ("first_frame_enabled","last_frame_enabled","continuation","guide_enabled","carry_image")) and
                       len(sections(plan.get("prompt",""))[1])==1)
        if not silent_single:
            return finish(plan)
    plan=cast_scope(plan,source,meta)
    header,shots=sections(source)
    idx=meta.get("shot")
    if not isinstance(idx,int) or not 0<=idx<len(shots) or [n for n,_ in shots]!=list(range(1,len(shots)+1)):
        return finish(plan)
    bodies=[END.split(body,1)[0].strip() for _,body in shots]
    # Grouped inserts are owned by the compiler and returned above.
    plates=[insert_source(body) for body in bodies]
    if scope_still_intent is True and any(plates):
        from .still_intent import suppress_plate, voice_only
        plates=[0 if slot and suppress_plate(DIALOGUE.sub("", body)) else slot
                for slot,body in zip(plates,bodies)]
    exclusive={p for p in plates if p and not any(
        p in ids(DIALOGUE.sub("",body)) for body,c in zip(bodies,plates) if not c)}
    flags=inventory.lower().split(",")
    available={i for i,v in enumerate(flags,1) if v.strip() in ("0","false")} if len(flags)==9 else set()
    plate=plates[idx]
    if plate and plate not in available:
        return finish(plan)
    excluded=exclusive|({plate} if plate else set())
    if excluded and excluded<=available and (plate or any(
            plan.get(f"route_slot_{j}") in excluded for j in range(1,10))):
        old=[plan.get(f"route_slot_{i}",0) for i in range(1,10)]
        slots=[s for s in old if s and s not in excluded]
        if not slots and plate:
            # Supply a quiet acoustic underlay with no purely editorial photograph bound to H3.
            slots=sorted({b.get("original_slot") for b in meta.get("bindings",[]) if
                          b.get("original_slot") in available-excluded})
        prompt=scoped(source,bodies[idx],slots,plate)
        if prompt is None and plate and scope_still_intent is True:
            voice_body=voice_only(bodies[idx], DIALOGUE, ids)
            if voice_body is not None:
                prompt=scoped(source,voice_body,slots,plate)
        if prompt is None or DIALOGUE.findall(prompt)!=DIALOGUE.findall(plan.get("prompt","")):
            return finish(plan)
        revised=dict(plan,prompt=prompt)
        for i in range(1,10):
            slot=slots[i-1] if i<=len(slots) else 0
            revised[f"route_slot_{i}"]=slot
            revised[f"crop_{i}"]=bool(slot and slot in old and plan.get(f"crop_{old.index(slot)+1}",False))
        plan=revised
    if plate:
        return finish(plan,plate=plate)
    from .shot_location_memory import location_anchor
    visual=DIALOGUE.sub("",bodies[idx])
    if silent_single and not meta.get("raw_passthrough") and not meta.get("speaker_units") and not meta.get("text"):
        isolated = isolate_silent_scene(plan, bodies[idx], available)
        if isolated is not None:
            return finish(isolated)
    plan=narrow_explicit_shot(plan,source,visual,meta)
    if meta.get("protect_explicit_offscreen_narration") is True:
        plan=scope_offscreen_narration(plan,bodies[idx],meta)
    empty=(EMPTY.search(visual) or OFF.search(visual)) and not NEGATED_EMPTY.search(visual)
    location=None if empty else location_anchor(header,bodies,plates,idx,meta)
    if location:
        scene,actors,locations=location
        old=[plan.get(f"route_slot_{j}",0) for j in range(1,10)]
        old=[slot for slot in old if slot]
        mentioned=set(ids(visual))
        role_by_slot={binding.get("original_slot"):binding.get("roles", [])
                      for binding in meta.get("bindings", [])}
        # The native planner's inventory can include every uploaded picture. It is
        # safe to drop an unused generic entry only when the compiled shot itself
        # does not use its local picture index and no protected role needs it.
        prompt_indices={int(m[1]) for m in PICTURE.finditer(DIALOGUE.sub("",plan["prompt"]))}
        unused={slot for j,slot in enumerate(old,1) if j not in prompt_indices
                and slot not in mentioned and role_by_slot.get(slot)==["declared_reference"]}
        foreground=[slot for slot in old if slot!=scene and slot not in unused]
        if (scene in available and actors.issubset(foreground) and set(old)<=available
                and not ((set(foreground)&locations)-{scene})
                and not any(plan.get(f"crop_{j}") for j in range(1,len(old)+1))):
            if separate_overhead_cast is True and not unused and len(actors) == 2:
                from .overhead_cast import eligible
                if eligible(source, meta, plan, scene, actors, unused, enabled=True):
                    return finish(plan)
            if separate_speaker_scene is True and not unused:
                from .speaker_scene import keep_separate, _single_identity_line
                if keep_separate(source, meta, plan, (scene, sorted(actors), None), location=True):
                    return finish(_single_identity_line(plan, source, meta))
            revised=dict(plan)
            actor_tags=" and ".join(f"<Picture {j}>" for j,slot in enumerate(foreground,1) if slot in actors)
            parts=DIALOGUE.split(plan["prompt"])
            def remap_picture(match):
                i=int(match[1])-1
                if not 0<=i<len(old):
                    return match[0]
                if old[i]==scene:
                    return "the setting in "+actor_tags
                return f"<Picture {foreground.index(old[i])+1}>"
            for k in range(0,len(parts),2):
                parts[k]=PICTURE.sub(remap_picture,parts[k])
            revised["prompt"]="Keep the location shown around the subject in "+actor_tags+".\n"+"".join(parts)
            for j in range(1,10):
                revised[f"route_slot_{j}"]=foreground[j-1] if j<=len(foreground) else 0
            out=json.loads(finish(revised,scene))
            for j,slot in enumerate(foreground,1):
                out[f"compose_scene_{j}"]=slot in actors
            return json.dumps(out,ensure_ascii=False)
    if silent_single:
        return finish(plan)
    job=choose(source,meta,plan)
    if not job:
        return finish(plan)
    if separate_speaker_scene is True:
        from .speaker_scene import keep_separate, _single_identity_line
        if keep_separate(source, meta, plan, job):
            return finish(_single_identity_line(plan, source, meta))
    scene,composed,revised=job
    return finish(revised,scene,composed) if {scene,*composed}<=available else finish(plan)
