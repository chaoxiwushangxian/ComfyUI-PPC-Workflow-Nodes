"""Decide local fixed-camera returns once per plan. No image or audio mutation."""
import json
import re

# Match an explicitly authored, stationary presenter / insert / presenter triplet.
reject=r'<video |<subject (?!1>)|(?:first|last|opening|closing|key)[- ]?frame|split.screen|picture.in.picture|overlay|flashback|match cut|dissolve|wipe transition|camera (?:moves|pans|tracks)|scene change|new (?:prop|location|view)|change of|首帧|尾帧|转场|换装|换人|换景|摇镜|变焦|换机位|挪动|换盘|another|different|\b(?:turn|change|replace|hold|raise|lift|take|move|swap|push|pick|pull|drink|eat|pour|open|close|remove|reach|walk|stand|point|grab|tilt|zoom|pan|adjust|carry|slide|switch|mov|tak|rais|slid|replac|chang|remov|clos|adjust|grabbed|put|set down|drank|took|held|swapp|lifted|pull|moved|转身|拿起|放下|移动|端起|取走|变动)(?:s|es|ing|ed)?\b(?!-up)|\b(?:without|instead of|not|never) (?:the same|return|cut|keep)|\b(?:later|meanwhile|timelapse|elapsed)\b'
section=r'(?:(?!\[Shot |overall_soundscape:).)'
start=r'(?is)\A(?=.{1,22000}\Z)(?!.*(?:'+reject+r'))(?!.*\[Shot (?![123]\]))'
solo=r'(?:Only Subject 1 (?:appears|is visible)|Subject 1 appears alone)'
cut=r'(?:(?:Hard|Direct) )?cut'
camera=r'(?:Fixed|Static|Locked) camera at '
reject_more=r'\b(?:now|missing|disappear\w*|empty|other side|changed|wearing a new|new (?!readable |graphic |text )|hours? (?:pass|have)|second (?:host|person|presenter)|start(?:ing)? image|fade[sd]?|do not reuse|no frame carry|not a return|different|time jump|time skip|replace\w*|rotate\w*|rearrang\w*|bring\w*|brought|interrupt\w*|in place of|no longer|reposition\w*|reframe\w*)|移走|拿走|变暗|改变|俯拍|移开|换成|随后|几分钟后|切至另一|不再'
start+=r'(?!.*(?:'+reject_more+r'))'
start+=section+r'{0,6000}?\[Shot 1\]\s*'+camera+r'(?P<pos>[^.\r\n]{5,115})\.\s*'+solo+r'(?: in (?:a |an |the )?(?P<room>[\w -]{2,90}))?\.'
start+=section+r'{0,1100}?\bhands rest(?:ing)? on (?:the |a )?(?P<base>table|desk|counter|worktop)\b[^.\r\n]{0,95}?\b(?P<item>[a-z]{3,24})\b'
common = start
start+=section+r'{0,300}?<Subject 1>[^\r\n<]{0,135}?\bspeaks\b[^\r\n<]{0,145}?<d>[^<]{1,300}</d>\s*\[Shot 2\]\s*(?:From [0-9:.]+ to [0-9:.]+,\s*)?No dialogue;\s*(?:no people are in frame|no one is visible|no person is visible)\. (?:Full-frame close-up|Wide shot|Static shot|Close-up|Fixed shot) of [^<>\[\]]{3,900}\s*\[Shot 3\]\s*'+cut+r' back to the same (?:[\w-]+ ){0,4}camera position as Shot 1\.\s*'+camera+r'(?P=pos)\.'
start+=r'\s*(?:In (?:the |a |an )?(?P=room),\s*)?'+solo+r'\.\s*(?:The (?:woman|man|host|presenter|speaker)|She|He|Subject 1) (?:remains|is still) beside the same (?P=item), hands (?:still )?resting on the (?P=base), and looks (?:directly )?into the camera\.\s*<Subject 1>[^\r\n<]{0,130}?\bspeaks\b[^\r\n<]{0,145}?<d>[^<]{1,300}</d>\s*overall_soundscape:(?!.*\[Shot )'
start=r'(?is)\A(?=.*<Picture 1> (?:supplies|provides) (?:appearance|identity) only, never the scene or lighting\.)(?!.*(?:<Picture [2-9]|every shot|throughout|全程|首帧|尾帧))'+start[len(r'(?is)\A'):]
silent_return = re.compile(start)
start = common
start+=section+r'{0,300}?<Subject 1>[^\r\n<]{0,135}?\bspeaks\b[^\r\n<]{0,145}?<d>[^<]{1,300}</d>\s*\[Shot 2\]\s*'+cut+r' to a full-frame close-up\b'
start+=section+r'{1,1200}?(?:nobody on screen|no (?:other )?people|no person|no human|unattended)'+section+r'{0,900}?\[Shot 3\]\s*'+cut+r' back to the same (?:[\w-]+ ){0,4}camera position as Shot 1\.\s*'+camera+r'(?P=pos)\.'
start+=r'\s*(?:In (?:the |a |an )?(?P=room),\s*)?'+solo+r'\.\s*(?:The (?:woman|man|host|presenter|speaker)|She|He|Subject 1) (?:remains|is still) beside the same (?P=item), hands (?:still )?resting on the (?P=base), and looks (?:directly )?into the camera\.\s*<Subject 1>[^\r\n<]{0,130}?\bspeaks\b[^\r\n<]{0,145}?<d>[^<]{1,300}</d>\s*overall_soundscape:(?!.*\[Shot )'
spoken_return = re.compile(start)

marker = re.compile('\\[Shot (\\d+)\\]', re.I)
forbidden = ('last_frame_enabled', 'internal_split_origin', 'guide_enabled', 'continuation', 'carry_image', 'first_frame_enabled', 'boundary_image_inherit', 'submitted_authored_cut_group', 'authored_insert_windows', 'raw_passthrough')

def windows(text, plan):
    if not isinstance(text, str) or len(text) > 24000 or (not isinstance(plan, dict)):
        return {}
    if plan.get('schema') != 'rh-native-plan-v1' or plan.get('mode') != 'with_voice':
        return {}
    rows = plan.get('segments')
    if type(plan.get('count')) is not int or not isinstance(rows, list) or len(rows) != plan.get('count') or (len(rows) < 3) or (len(rows) > 512) or (not all((isinstance(s, dict) for s in rows))):
        return {}
    (head, delim, tail) = text.partition('overall_soundscape:')
    matches = list(marker.finditer(head))
    if marker.search(head.split('detailed_description:')[0]) or not delim or marker.search(tail) or (len(matches) != len(rows)) or any((m.group(1) != str(i + 1) for (i, m) in enumerate(matches))):
        return {}
    if any((r.get('segment_index') != i or r.get('shot') != i for (i, r) in enumerate(rows))):
        return {}
    pre = head[:matches[0].start()]
    if head.count('detailed_description:') != 1:
        return {}
    body = [head[m.end():matches[j + 1].start() if j + 1 < len(rows) else len(head)] for (j, m) in enumerate(matches)]
    out = {}
    for j in range(len(rows) - 2):
        if j in out or j + 1 in out:
            continue
        (a, b, c) = rows[j:j + 3]
        if any((r.get(k) for r in (a, b, c) for k in forbidden)):
            continue
        if not all((x.get('identity_subjects') == ['1'] and x.get('subject_roles') == {'1': 'person'} for x in (a, c))):
            continue
        if not a.get('bindings') or not a.get('original_slots') or a['original_slots'] != c.get('original_slots') or (a.get('bindings') != c.get('bindings')):
            continue
        if not all((x.get('visual_only') is False and x.get('text') for x in (a, c))):
            continue
        if not re.search('(?i)camera position as Shot ' + str(j + 1) + '\\.', body[j + 2]):
            continue
        last = re.sub('(?i)camera position as Shot ' + str(j + 1) + '\\.', 'camera position as Shot 1.', body[j + 2], count=1)
        probe = pre + '[Shot 1]' + body[j] + '[Shot 2]' + body[j + 1] + '[Shot 3]' + last + delim + tail
        muted = b.get('visual_only') is True
        if muted and (b.get('text') or b.get('speaker_units') or b.get('source_blocks') or (b.get('original_slots') != [1])):
            continue
        if not muted and (not re.search('(?i)off[- ]screen (?:voice|narrat)', body[j + 1]) or b.get('visual_only') is not False or (not b.get('text'))):
            continue
        if muted:
            intended = re.sub(r"^From [0-9:.]+ to [0-9:.]+,\s*", "", body[j + 1].strip())
            if " ".join(intended.split()) not in " ".join(b.get("prompt", "").split()):
                continue
        speakers = [a, c] if muted else [a, b, c]
        if any((len(r.get('source_blocks', [])) != 1 or not isinstance(r['source_blocks'][0], int) for r in speakers)):
            continue
        first = speakers[0]['source_blocks'][0]
        if not all((r['source_blocks'] == [first + i] and r.get('speaker_units') == [dict(source_block=first + i, subject='1', voice=1)] for (i, r) in enumerate(speakers))):
            continue

        def linked(r):
            k = r['shot']
            src = '[Shot ' + str(k + 1) + ']' + body[k]
            (action, _, speech) = src.partition('<d>')
            if not speech or src.count('<d>') != 1:
                return False
            line = re.sub('^\\[Chinese\\]', '', speech.partition('</d>')[0]).strip()
            evidence = r.get('action_provenance')
            if not isinstance(evidence, list) or len(evidence) != 1 or (not isinstance(evidence[0], dict)):
                return False
            return evidence[0].get('original_action', '').strip() == action.strip() and line == r['text'].strip() and (evidence[0].get('source_block') == r['source_blocks'][0])
        if not all((linked(x) for x in speakers)):
            continue
        if not muted and (b.get('identity_subjects') != ['1'] or b.get('subject_roles') != {'1': 'person'}):
            continue
        if not compatible(body[j], body[j + 1], body[j + 2], muted):
            continue
        if len(re.findall('(?i)hands rest(?:ing)? on ', body[j])) != 1:
            continue
        if not re.match(silent_return if muted else spoken_return, probe):
            continue
        for (offset, role) in enumerate(['save', 'hold', 'return']):
            out[j + offset] = (role, j, muted)
    return out

def route(text, plan):
    try:
        return windows(text, plan)
    except (TypeError, KeyError, ValueError, IndexError, AttributeError):
        return {}

def directions(text):
    return re.sub('<d>[^<>]*</d>', '', text, flags=re.I)

def words(s):
    return re.findall('\\w+', s.casefold())

def compatible(first, insert, last, muted):
    (a, b, c) = map(directions, (first, insert, last))
    room = re.search('\\b(?:appears(?: alone)?|is visible) in (?:a |an |the )?([^.]+)\\.', a, re.I)
    back = re.match('\\s*(?:(?:hard|direct) )?cut back to the same ((?:[\\w-]+ ){0,4})camera position as Shot \\d+\\.', c, re.I)
    if not back:
        return False
    if back[1]:
        if not room:
            return False
        initial = re.split('\\s+(?:with|beside|by|near|under|at)\\s+', room[1], 1, flags=re.I)[0]
        if words(initial) != words(back[1]):
            return False
    if re.search('\\b(?:subject\\s*(?!1\\b)\\d+|on (?:her|his|their) return|(?:after|when) (?:she|he|they) returns?|on return|upon return|(?:days?|minutes?|weeks?|months?|years?) (?:go by|pass|elapse)|gone|vanish\\w*|absent|outfit|wardrobe|costume|undress\\w*|dons?|wears?|redress\\w*|switche[sd]|reappear\\w*|off camera now)\\b|改穿|更衣|离场|消失|天后|小时后|不见了|回到另一', a + b + c, re.I):
        return False
    if re.search('\\b(?:cut back|cut to|return to|afterward\\w*|camera position|next scene|next shot|following shot|next day|new angle|back in|back at)\\b|切回|下个镜头|下一镜', re.sub('^\\s*(?:Hard |Direct )?cut to a full-frame close-up\\b', '', b, flags=re.I), re.I):
        return False
    if muted:
        visual = re.sub('^\\s*(?:From [0-9:.]+ to [0-9:.]+,\\s*)?No dialogue;\\s*(?:no people are in frame|no one is visible|no person is visible)\\.\\s*', '', b, flags=re.I)
        if re.search('\\b(?:people|person|hands?|fingers?|arms?|face[sd]?|humans?|men|man|wom[ae]n|boys?|girls?|guests?|children|child|actors?|hosts?|presenters?|speakers?|silhouettes?|passers?[- ]by|somebody|someone|subjects?|voices?|narrat\\w*|dialogue|speech|speak\\w*|talk\\w*|whisper\\w*)\\b|人物|人影|双手|说话|对白|旁白|人声', visual, re.I):
            return False
    return True

class PPCShotReturnPlan:
    """Only retain small routing decisions, never references or prompt text."""
    CATEGORY = "PPC/Video"
    RETURN_TYPES = ("PPC_SHOT_RETURNS",)
    RETURN_NAMES = ("returns",)
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "storyboard": ("STRING", {"forceInput": True}),
            "plan": ("STRING", {"forceInput": True}),
        }}

    def build(self, storyboard, plan):
        if not isinstance(plan, str) or len(plan) > 4000000:
            return ((),)
        try:
            parsed = json.loads(plan)
        except (ValueError, RecursionError):
            return ((),)
        hits = route(storyboard, parsed)
        if not hits:
            return ((),)
        result = [(False,) * 5] * len(parsed["segments"])
        for index, (role, _, muted) in hits.items():
            result[index] = (True, role == "save", role == "hold", role == "return", not muted)
        return (tuple(result),)


class PPCShotReturnStep:
    """Resolve one zero-based segment. Unknown segments keep the existing route."""
    CATEGORY = "PPC/Video"
    RETURN_TYPES = ("BOOLEAN",) * 5
    RETURN_NAMES = ("active", "save", "hold", "restore", "voiceover_window")
    FUNCTION = "select"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "returns": ("PPC_SHOT_RETURNS",),
            "step": ("STRING", {"forceInput": True}),
        }}

    def select(self, returns, step):
        if isinstance(returns, tuple) and isinstance(step, str) and re.fullmatch(r"0|[1-9][0-9]{0,2}", step):
            i = int(step)
            if i < len(returns):
                row = returns[i]
                if (isinstance(row, tuple) and len(row) == 5 and all(type(v) is bool for v in row)
                        and row[0] and sum(row[1:4]) == 1):
                    return row
        return (False,) * 5


NODE_CLASS_MAPPINGS = {
    "PPCShotReturnPlan": PPCShotReturnPlan,
    "PPCShotReturnStep": PPCShotReturnStep,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCShotReturnPlan": "PPC Fixed Camera Return Plan",
    "PPCShotReturnStep": "PPC Fixed Camera Return Step",
}
