import re

def anchored_actions(shot, cast):
    """Retain actor clauses beside camera cues and attribute trailing performance beats."""
    name_pattern = '|'.join(re.escape(name) for name in sorted(cast, key=len, reverse=True))
    actor_clause = re.compile('('+name_pattern+r')(?=身体|侧身|向前|拿起|的表情|抬|低|双手|看|走|伸|转|没有|微微|手指)')
    chunks = []
    subject = None
    for part in re.split(r'[。；]', shot['visual']):
        part = part.strip()
        if not part:
            continue
        match = actor_clause.search(part) if cast else None
        if match:
            subject = match[1]
            part = part[match.start():]
        elif re.search(r'镜头|构图|景深|景别|特写|背景虚化', part):
            continue
        elif subject and re.match(r'^[他她](?!们)', part):
            part = subject + part[1:]
        chunks.append(part)
    current = None
    for actor, beat in shot['beats']:
        if actor:
            current = actor
            continue
        action = re.fullmatch(r'[（(](?:补充)?动作[：:](.*)[)）]', beat.strip())
        if action:
            text = action[1].strip()
            if current and not any(text.startswith(name) for name in cast):
                text = current + text
            chunks.append(text)
    return '。'.join(chunks)
