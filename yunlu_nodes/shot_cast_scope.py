"""Scope clearly authored cast references without changing sound, timing, or shared scene routing."""
import re
from .shot_reference_scene_route import SCENE,ids

MARK=re.compile(r"(?im)^[ \t]*\[Shot[ \t]+(\d+)\]")
DEFINITION=re.compile(r"(?im)^\s*<?Subject\s+(\d+)>?\s*:?\s*(.+)$")
PIC=re.compile(r"<Picture\s+([1-9])>",re.I)
DIALOGUE=re.compile(r"(<d>.*?</d>)",re.I|re.S)
SOUND=re.compile(r"(?im)^overall_soundscape:|^non_diegetic_music:")
COLLECTIVE=re.compile(r"\bboth\b|\btogether\b|\beach other\b|\ball (?:of )?(?:them|the characters)\b|两人|二人|两者|一起|同框|彼此",re.I)


def authored_sections(source):
    marks=list(MARK.finditer(source))
    return (source[:marks[0].start()] if marks else source,
            [(int(m[1]),source[m.end():marks[i+1].start() if i+1<len(marks) else None]) for i,m in enumerate(marks)])


def names(header):
    definitions=re.split(r"(?im)^summary:|^retention_analysis:|^detailed_description:",header,maxsplit=1)[0]
    result={}
    for m in DEFINITION.finditer(definitions):
        slots=ids(m[2])
        if not slots:
            continue
        # Restrict implicit-name matching to a declared noun phrase attached to the picture.
        name=re.split(r"\b(?:shown in|from|as shown in|referenced by|in|wearing|with)\b|<Picture|，|,|。|（|\(",m[2],maxsplit=1,flags=re.I)[0]
        name=re.sub(r"^(?:(?:is|a|an|the|same)\s+)+","",name.strip(),flags=re.I).strip(" :")
        if not name or len(name.split())>6:
            continue
        noun=name.split()[-1].lower()
        if len(noun)<2 or noun in {"identity","shown","reference","speaker","source"}:
            continue
        result[int(m[1])]=(set(slots),re.compile(r"(?<!\w)"+re.escape(noun)+r"(?:s|es)?(?!\w)" if noun.isascii() else re.escape(noun),re.I))
    return result


def cast_scope(plan,source,meta):
    header,shots=authored_sections(source)
    i=meta.get("shot")
    if (len(shots)<2 or not isinstance(i,int) or not 0<=i<len(shots) or
            [n for n,_ in shots]!=list(range(1,len(shots)+1))):
        return plan
    visual=DIALOGUE.sub("",SOUND.split(shots[i][1],maxsplit=1)[0])
    cast=names(header)
    explicit=set(ids(visual))
    old=[plan.get(f"route_slot_{j}",0) for j in range(1,10)]
    if not explicit or not cast or COLLECTIVE.search(visual):
        return plan
    old=[n for n in old if n]
    if not explicit.issubset(old):
        return plan
    actors={sid for sid,(slots,alias) in cast.items() if explicit&slots or alias.search(visual)
            or re.search(r"<?Subject\s+"+str(sid)+r"\b",visual,re.I)}
    if not actors:
        return plan
    keep=set.union(*(cast[sid][0] for sid in actors))
    shared={s for line in re.split(r"[。；;\n]|(?<=[.!?])\s+",header) if SCENE.search(line) and not DEFINITION.match(line)
            for s in ids(line)}
    absent={sid for sid in cast if sid not in actors}
    if not absent:
        return plan
    excluded=set.union(*(cast[sid][0] for sid in absent))-keep-shared
    chosen=[s for s in old if s not in excluded]
    if not chosen:
        return plan
    aliases=[cast[sid][1] for sid in absent if cast[sid][0]&excluded]
    def unrelated(line):
        return (any(a.search(line) for a in aliases) or any(re.search(r"<?Subject\s+"+str(sid)+r"\b",line,re.I)
                for sid in absent if cast[sid][0]&excluded) or
                any(int(m[1])<=len(old) and old[int(m[1])-1] in excluded for m in PIC.finditer(line)))
    def renumber(m):
        n=int(m[1])
        if n<=len(old) and old[n-1] in chosen:
            return f"<Picture {chosen.index(old[n-1])+1}>"
        return m[0]
    text=plan.get("prompt","")
    detail=re.search(r"(?im)^(?:detailed_description|integrated_multimodal_description):",text)
    if not detail:
        return plan
    prefix=text[:detail.start()]
    if DIALOGUE.search(prefix):
        return plan
    cleaned=[]
    overview=False
    for line in prefix.splitlines(keepends=True):
        section=re.match(r"\s*([a-z_]+):\s*$",line,re.I)
        if section:
            overview=section[1].lower()=="summary"
        if not unrelated(line):
            cleaned.append(line); continue
        if re.search(r"<Audio\s+\d+>",line,re.I):
            return plan
        for clause in re.split(r"(?<=[.!?。！？])(?=\s|$)",line.strip()):
            if not unrelated(clause):
                if clause.strip():cleaned.append(clause.strip()+"\n")
                continue
            # Retain a shared location when it occupied the same overview sentence as the whole cast.
            label=re.search(r"\b((?:at|in|inside|outside)\s+(?:the|their|an?)\s+.+?)[.!?]?\s*$",clause,re.I)
            if overview and label and not unrelated(label[1]):
                cleaned.append("The shot takes place "+label[1].strip(" .")+ ".\n")
    remainder=text[detail.start():]
    sound=SOUND.search(remainder)
    body=remainder[:sound.start()] if sound else remainder
    tail=remainder[sound.start():] if sound else ""
    # If the compiled action still names a conflicting picture, its visual intent is ambiguous.
    if any(int(m[1])<=len(old) and old[int(m[1])-1] in excluded for m in PIC.finditer(DIALOGUE.sub("",body))):
        return plan
    parts=DIALOGUE.split("".join(cleaned)+body)
    for j in range(0,len(parts),2):
        parts[j]=PIC.sub(renumber,parts[j])
    revised=dict(plan,prompt="".join(parts)+tail)
    if DIALOGUE.findall(revised["prompt"])!=DIALOGUE.findall(text):
        return plan
    for j in range(1,10):
        slot=chosen[j-1] if j<=len(chosen) else 0
        revised[f"route_slot_{j}"]=slot
        revised[f"crop_{j}"]=bool(slot and plan.get(f"crop_{old.index(slot)+1}",False))
    return revised
