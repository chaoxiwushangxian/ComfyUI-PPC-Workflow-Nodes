"""Compile structured performance scripts into visual directions and ordered speaker turns."""
import json
import re
from collections import defaultdict
from dataclasses import dataclass

@dataclass
class Shot:
    visual: str
    beats: list
    seconds: float = 0

QUOTE = re.compile(r'^[“「"]([^”」"\n]+)[”」"]$')
NAME = r'[\u3400-\u9fff]{2,5}'
FIELDS = {'场景','画面','动作','时间','地点','收尾','导演','备注','音效','字幕','镜头','时长','说明','环境','旁白','背景','音乐','景别','道具','分镜','灯光','要求','角色','人物','台词','对白','对话','开场','结束','状态','起始','目的','受众','画幅','形象','场景设定','导演说明','动作说明'}
CLOCK = re.compile(r'^\s*(?:\[\s*)?\d{1,2}:\d{2}(?:\.\d+)?(?:\s*[-–至]\s*\d{1,2}:\d{2}(?:\.\d+)?)?\s*\]?\s+')
CUE = re.compile(r'^('+NAME+r')(?=语速|声音|看着|微微|深吸|轻声|低声|高声|回答|问道|说道|答道|说[：:]|[：:])')
def cells(line):
    return [x.strip() for x in re.split(r'(?<!\\)\|',line.strip().strip('|'))]
def clean(s):
    return s.replace('**','').strip()
def table(text):
    lines=text.splitlines(); shots=[]; i=0
    while i<len(lines):
        header=cells(lines[i]) if lines[i].lstrip().startswith('|') else []
        ai=next((n for n,x in enumerate(header) if re.search(r'台词|对白|dialogue',x,re.I)),None)
        si=next((n for n,x in enumerate(header) if re.search(r'时长|duration',x,re.I)),None)
        i+=1
        if ai is None or not any(re.search(r'镜号|分镜|shot',x,re.I) for x in header):continue
        while i<len(lines) and lines[i].strip().startswith('|'):
            row=cells(lines[i]);i+=1
            if all(re.fullmatch('[: -]+',s) for s in row):continue
            # Some exports merge shot size and visual. Anchor the speech column to the trailing duration field.
            col=ai if len(row)==len(header) else len(row)-2 if si==len(header)-1 and ai==si-1 and len(row)==len(header)-1 else -1
            if col<0 or col>=len(row):raise ValueError('分镜表列数无法对齐')
            speaker=None;beats=[]
            for bit in re.split(r'<br\s*/?>',row[col],flags=re.I):
                bit=clean(bit).strip('* ').strip()
                if not bit:continue
                cue=CUE.match(bit);inline=None
                if cue and cue[1] not in FIELDS and re.search('[：:]' ,bit):
                    speaker=cue[1];inline=re.split('[：:]',bit,maxsplit=1)[1].strip()
                    if not inline:beats.append((None,bit));continue
                quote=QUOTE.fullmatch(inline if inline is not None else bit)
                if quote:
                    if not speaker:raise ValueError('引语缺少可核对的发声人')
                    beats.append((speaker,quote[1]))
                elif inline:beats.append((speaker,inline))
                else:beats.append((None,bit))
            duration=re.search(r'(\d+(?:\.\d+)?)\s*(?:s|秒)',row[-1],re.I) if si==len(header)-1 else None
            shots.append(Shot(re.sub(r'<br\s*/?>',' ',clean(' '.join(row[:col])),flags=re.I),beats,float(duration[1]) if duration else 0))
    return shots
def compile_shots(text):
    shots=table(text)
    if shots:return shots
    s=text.strip()
    if s.startswith(('[','{')):
        try:obj=json.loads(s)
        except ValueError:obj=None
        if isinstance(obj,dict):obj=obj.get('dialogue',obj.get('turns'))
        if isinstance(obj,list) and all(isinstance(i,dict) and isinstance(i.get('speaker'),str) and isinstance(i.get('text'),str) and i['speaker'].strip() and i['text'].strip() for i in obj):
            return [Shot('',[(i['speaker'].strip(),i['text']) for i in obj])]
    if re.search(r'(?im)^\s*(?:人物|角色|说话人|演员|Speaker|Character)\s*[一二12１２]',s):return []
    beats=[]; names=[];explicit=False
    for raw in s.splitlines():
        line=CLOCK.sub('',raw);m=re.fullmatch('('+NAME+')[：:]\\s*(.+)',line.strip());explicit|=raw!=line
        if not m or m[1] in FIELDS:
            beats.append((None,raw));continue
        if re.search(r'[【】|<>]',raw):return []
        names.append(m[1]);beats.append((m[1],m[2]))
    if re.search(r'【(?:人物|角色|台词|对白)|(?:^|\n)[ABＡＢ]\s*[:：=＝]|画面资料·',s) or not names:return []
    if len(set(names))<2 and not explicit:return []
    return [Shot('',beats)]
def render(shots):
    names=list(dict.fromkeys(n for shot in shots for n,_ in shot.beats if n))
    if len(names)>26:raise ValueError('说话者超过可绑定范围')
    roles={n:n.upper() for n in names if re.fullmatch(r'[A-Za-z]',n)}
    slots=iter(c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if c not in roles.values())
    for n in names:
        if n not in roles:roles[n]=next(slots)
    result=[]
    for shot in shots:
        lines=['画面：'+shot.visual] if shot.visual else []
        for n,words in shot.beats:
            if n is None:
                if words.strip():lines.append('动作：'+words)
            elif roles[n] in 'AB':lines.append(roles[n]+'：'+words)
            else:lines.append(n+' speaks in their own natural voice: <d>[Chinese]'+words+'</d>.')
        result.append('\n'.join(lines))
    return roles,result

class PPCStructuredDramaDialogue:
    """Normalize authored dialogue while retaining visual and speaker instructions."""
    CATEGORY = "PPC/Drama"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("script",)
    FUNCTION = "normalize"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"script":("STRING",{"multiline":True,"forceInput":True})}}
    def normalize(self, script):
        shots=compile_shots(script)
        if not shots:return (script,)
        roles,parts=render(shots)
        if not roles:return (script,)
        mapping='人物对应：'+'，'.join(f'{slot}是{name}' for name,slot in roles.items())+'。'
        # Keep explicitly labelled scene/tail/audio directions in their own fields.
        text='\n'.join(parts)
        text=re.sub(r'(?m)^动作：((?:场景|环境|地点|画面|收尾|结尾|音效|音乐|时长)[：:])',r'\1',text)
        return (mapping+'\n'+text,)
NODE_CLASS_MAPPINGS={"PPCStructuredDramaDialogue":PPCStructuredDramaDialogue}
NODE_DISPLAY_NAME_MAPPINGS={"PPCStructuredDramaDialogue":"Structured drama dialogue"}
