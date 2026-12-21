"""Match an explicit continued presenter/product view."""

import re
from .opening_edit_scope import protected_opening


def single(pattern, text):
    found = re.findall(pattern, text, re.M | re.I)
    return int(found[0]) if len(found) == 1 else None


_ITEM = r"([a-z][a-z0-9-]*(?:[ \t]+[a-z][a-z0-9-]*){0,4}?)"


def _same_item(previous, current, compiled, front):
    # Require a single exact noun phrase in the two current descriptions and
    # match it to a prior hold or direct front-reference binding. Never infer
    # sameness from "still" alone, nor from the reference index alone.
    def names(pattern, text):
        return [" ".join(v.lower().split()) for v in re.findall(pattern, text, re.I)]

    pattern = r"\bthe[ \t]+" + _ITEM + r"[ \t]+is still in both hands\b"
    spoken = names(pattern, current)
    if len(spoken) != 1 or names(pattern, compiled) != spoken:
        return False
    if re.search(r"\b(?:item|thing|product|one|object|other|or|and)\b", spoken[0]):
        return False
    holds = names(
        r"\b(?:holding|holds) (?:a|an|the) "
        + _ITEM
        + r"(?= (?:at|in|with|per|near|above|below)\b|[.,;])",
        previous,
    )
    bound = names(
        r"(?:^|[,;.]\s*)(?:(?:holding|holds) )?(?:(?:a|an|the) )?"
        + _ITEM
        + rf" per <Picture {front}>",
        previous,
    )
    if holds:
        return holds == spoken and all(
            x == spoken[0] or x.endswith((" position", " placement", " alignment"))
            for x in bound
        )
    return bound == spoken


def cue(source, row, route):
    if (
        not isinstance(row, dict)
        or not isinstance(source, str)
        or not isinstance(route, dict)
    ):
        return route
    if protected_opening(row) or len(source) > 100000:
        return route
    if (
        row.get("subject_roles") != {"1": "person"}
        or row.get("visual_only") is not False
        or row.get("c1_authored_cut_v1") is not True
        or not row.get("text")
    ):
        return route
    if any(
        row.get(k)
        for k in (
            "first_frame_enabled",
            "last_frame_enabled",
            "continuation",
            "guide_enabled",
            "carry_image",
            "raw_passthrough",
            "authored_shot_windows",
            "boundary_image_inherit",
            "locked_first_frame",
            "reference_video",
            "internal_split_origin",
            "authored_insert",
            "protected_ranges",
            "protected_frames",
            "same_take_group",
            "locked_last_frame",
            "check_cut_only",
            "locked_speech_windows",
        )
    ):
        return route
    if any(
        route.get(k)
        for k in (
            "scene_condition_slot",
            "authored_insert_slot",
            "authored_insert_enabled",
            "crop_used",
        )
    ):
        return route
    if any(
        route.get(p + str(i)) is not False
        for p in ("compose_scene_", "crop_")
        for i in range(1, 10)
    ):
        return route
    if re.search(
        r"(?i)<Subject (?!1>)|<Video |<image|@图片|@视频|all (?:the )?(?:pictures|images|references)",
        source,
    ):
        return route
    if len(re.findall(r"(?im)^<Picture \d+>:", source)) != len(
        set(re.findall(r"(?im)^<Picture (\d+)>:", source))
    ):
        return route
    parts = re.split(r"(?im)^\s*\[Shot (\d+)\]\s*", source)
    j = row.get("shot")
    if (
        type(j) != int
        or not 0 < j < len(parts) // 2
        or [int(k) for k in parts[1::2]] != list(range(1, len(parts) // 2 + 1))
    ):
        return route
    # A global preservation directive overrides shot-local pruning. Check the
    # whole script, including trailing instructions, before narrowing the scope.
    if re.search(
        r"(?i)\b(?:must|mandatory|compulsory|required|without exception|do not omit|keep them all|"
        r"(?:all|every|each|any|retain|entire|full set|everywhere|omit|exclude|discard|drop)"
        r"(?:[ \t-]+[a-z0-9]+){0,5}[ \t-]+(?:images?|pictures?|references?|assets?|photos?|inputs?|slots?|views?|materials?|stills?)|"
        r"(?:images?|pictures?|references?|assets?|photos?|inputs?|slots?) (?:are |should be )?(?:all|kept|retained|preserved))\b"
        r"|所有|全部|每张|每一|每幅|每个|全图|全都|都要|必须|必需|必用|保留|不可|不得|不许|"
        r"缺一|一个不|统统|通通|均需|一律|全选|全程|参考图|素材图|使用|都用|漏掉|省略",
        re.sub(r"(?is)<d>.*?</d>", "", source),
    ):
        return route
    header = parts[0]
    face = single(
        r"^<Picture ([1-9])>: identity reference for Subject 1['’]s face,[^;\n]{1,150} only[.;]",
        header,
    )
    hand = single(r"^<Picture ([1-9])>: hand details for Subject 1\b", header)
    front = single(
        r"^<Picture ([1-9])>: (?:the )?front (?:face|view) of (?:the )?(?:single|same)\b",
        header,
    )
    scene = single(r"^Scene per <Picture ([1-9])>:", header)
    keep = {face, hand, front, scene}
    # A product back, an outfit swap, extra cast, or a global instruction
    # to use other images can make apparently unused inputs essential.
    if re.search(
        r"(?i)\b(?:both subjects|other speakers?|several people|multiple products|all provided (?:images|pictures)|reference video|keep all|use every|always use|ignore (?:the )?(?:identity|face|front)|never use|do not use)\b|全部参考|所有参考|不要使用|多人出镜|换装|换人",
        header,
    ):
        return route
    if (
        sum(
            1
            for line in header.splitlines()
            if re.match(
                r"(?i)^<Picture \d+>:\s*(?:(?:the )?(?:front (?:view|face)|identity reference|hand details))\b",
                line,
            )
        )
        != 3
    ):
        return route
    if (
        None in keep
        or len(keep) != 4
        or len(
            re.findall(r"(?im)^Product: (?:one )?single [^\n]*\bthroughout\b", header)
        )
        != 1
    ):
        return route
    prompt = route.get("prompt")
    if (
        not isinstance(prompt, str)
        or prompt.count("[Shot ") != 1
        or prompt.count("[Shot 1]") != 1
        or prompt.count("\nsummary:") != 1
    ):
        return route

    def action(x):
        return re.sub(r"(?is)<d>.*?</d>", "", x.split("overall_soundscape:")[0])

    def refs(x):
        return {int(v) for v in re.findall(r"<Picture ([1-9])>", x)}

    prev = action(parts[2 * j])
    current = action(parts[2 * j + 2])
    compiled = action(prompt.split("[Shot 1]")[1])
    if not _same_item(prev, current, compiled, front):
        return route
    # This branch only understands English camera directions. Do not guess at
    # mixed-language stage directions. Dialogue remains multilingual.
    for text in (current, compiled):
        if re.search(r"[^\x00-\x7f’‘“”–—…°]", text) or re.search(
            r"(?i)\b(?:take[s]? over|hand[s]? (?:it |them |this |that |the \w+ )?(?:off|over)|trade\w*|pass\w*|switch\w*|"
            r"transform\w*|morph\w*|become\w*|rotate\w*|spin\w*|substitut\w*|"
            r"revers\w*|different|instead|another|other|swap\w*|newcomer|guest|"
            r"male|female|someone|somebody|man|woman|boy|girl|partner|assistant|"
            r"change\w*|next product|lift\w* away|display\w* only|move\w* out|leave\w*|"
            r"exit\w*|backward\w*|upside.down|hidden|cover\w*|obstruct\w*|conceal\w*|"
            r"let[s]? go|reveal\w*|reverse|rear|underside|opposite|facing away|"
            r"(?:host|presenter|model|speaker) (?:enters|joins|appears))\b",
            text,
        ):
            return route
    if re.search(
        r"(?i)<(?:picture(?! [1-9]>)|video|image)|@(?:视频|图片)|\b(?:first frame|last frame|picture in picture|flashback|split.screen)\b",
        current + "\n" + compiled,
    ):
        return route
    if any(w not in ("1",) for w in re.findall(r"<Subject (\d+)>", prompt)):
        return route
    if row.get("identity_subjects") != ["1"] or row.get("declared_subjects") != ["1"]:
        return route
    if any(
        re.search(
            r"(?i)\b(?:newly|except|mask|cutaway|fade|montage|overlay|additional|different|behind|hide|remove|drops?|putting down|discards?|offscreen|out of (?:the )?frame|face (?:is )?covered|no longer|backside|reversed|exclude|ignore|avoid|breaks?|opens?|closes|close (?:the|it|this|that)|tears?|unpacks?|detaches?|discards?|multiple|both subjects)\b|摘下|面具|换衣|离场|撤下|放开|移走|撕开|拆开|打开|合上|翻面|剪影|贴纸|画中画|不再|不出镜|不入镜|隐藏|侧面|换货|正反|封面朝下|只拍|不要|禁止",
            v,
        )
        for v in (current, compiled)
    ):
        return route
    if any(
        re.search(r"(?i)<picture (?:[1-9])>", v)
        and re.findall(r"(?i)<picture [1-9]>", v) != re.findall(r"<Picture [1-9]>", v)
        for v in (prompt, source)
    ):
        return route
    if not {face, hand, front} <= refs(prev) or refs(current) != {hand}:
        return route
    if any(
        re.search(
            r"(?i)\b(?:no (?:face|hands?|product|subject|person|speaker|presenter|item|object|visible)|not|never|without|hidden|occluded|except|swap|replaces?|different|changes?|other|second|another|(?<!no )new|back|reverse|alternate|side view|turns?|cut to|insert|reflection|portrait|mirror|off.screen|off.camera|voice.over|switch|rotate\w*|flip\w*|replace\w*|sideways|logo only|hides?|away from camera|turn\w*|exchanges?|puts? down|releases?|obscure\w*|disappear\w*|use (?:all|the other)|poster|photograph|reference sheet)\b|背面|切换|另一|换装|不露脸|画外音|翻转|遮挡|放下|替换|背对|换人|换成|转身|切到|切至|换手|离开|改为",
            x,
        )
        for x in (current, compiled)
    ):
        return route
    for x in (prev, current, compiled):
        if not re.search(
            r"(?i)\bSubject 1 (?:is )?on camera,? with face\b", x
        ) or not re.search(r"(?i)\bfront (?:face|side) toward (?:the )?camera\b", x):
            return route
    for x in (current, compiled):
        if not re.search(r"(?i)\bstill in both hands\b", x) or not re.search(
            r"(?i)\bhand details per <Picture [1-9]> unchanged", x
        ):
            return route
    slots = [route.get("route_slot_" + str(i)) for i in range(1, 10)]
    if any(type(i) != int or not 0 <= i <= 9 for i in slots):
        return route
    active = [i for i in slots if i]
    if row.get("original_slots") != active or row.get("slot_indices") != active:
        return route
    if any(row.get("slot_" + str(i)) != x for i, x in enumerate(active, 1)):
        return route
    binding = row.get("bindings")
    if not isinstance(binding, list) or len(binding) != len(active):
        return route
    if any(
        not isinstance(b, dict)
        or b.get("local_picture") != i
        or b.get("original_slot") != active[i - 1]
        for i, b in enumerate(binding, 1)
    ):
        return route
    if (
        len(active) <= 4
        or len(active) != len(set(active))
        or slots != active + [0] * (9 - len(active))
        or active[:2] != [hand, scene]
        or not {face, front}.issubset(active[2:])
        or refs(prompt) != {1, 2}
        or refs(compiled) != {1}
    ):
        return route
    if (
        "<Picture 1>: hand details for Subject 1" not in prompt
        or "setting shown in <Picture 2>" not in prompt
    ):
        return route
    if "<d>" in prompt.split("\nsummary:")[0]:
        return route
    if any(k in source.lower() for k in ("<video", "reference sheet", "split screen")):
        return route
    if any(v.count("<d>") != v.count("</d>") for v in (source, prompt)):
        return route
    # Declared global or per-shot use of a trailing picture wins over compaction.
    dropped = set(active) - keep
    declared = set()
    for line in header.splitlines():
        tag = re.match(r"^<Picture ([1-9])>:", line)
        if tag:
            number = int(tag[1])
            declared.add(number)
            if number in dropped and re.search(
                r"(?i)\b(?:every|all|always|throughout|required|mandatory|entire|global|each|must|also use|shot\s*\d+)\b|全程|始终|每镜|必须|所有|通用|全片|第.{1,5}镜",
                line,
            ):
                return route
            line = line[tag.end() :]
        if refs(line) & dropped:
            return route
    if not set(active) <= declared:
        return route
    if re.search(
        r"(?i)\b(?:without|avoid|never|do not|not|except|use all|additional|instead|silhouette|off.camera|off.screen|side profile|face.down|out of view|out of shot|out of sight|change\w*|exchang\w*|replac\w*|show only|no face|no product|no hands)\b|禁止|换人|侧脸|不再|不露|不出镜|单独|独自|改成|避开|移出|换为|换掉|背影|画外|人物消失",
        current + "\n" + compiled,
    ):
        return route
    packed = [n for n in active if n in keep]
    anchors = (
        f"\n<Picture {packed.index(face) + 1}> supplies only the established identity of <Subject 1>. "
        f"<Picture {packed.index(front) + 1}> supplies the front appearance of the same item already in hand. "
        "Keep the described pose, hand details and setting."
    )
    copy = dict(route, prompt=prompt.replace("\nsummary:", anchors + "\nsummary:", 1))
    for i, x in enumerate(packed, 1):
        copy["route_slot_" + str(i)] = x
    for k in range(5, 10):
        copy["route_slot_" + str(k)] = 0
    return copy
