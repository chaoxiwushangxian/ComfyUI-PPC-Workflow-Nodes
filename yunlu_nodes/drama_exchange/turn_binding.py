def bind_turns(shots, roles, visible, final=False, tail_seconds=.5):
    """Compile each utterance against a visually verified actor in the opening frame."""
    import re
    spans=[];clock=0.
    def syllables(s):return max(1,len(re.findall(r'[\u3400-\u9fff]|[A-Za-z0-9]+',s)))
    header='连续表演。以开场同框图为准，整段保持两位演员的脸、发型、衣物和所在位置。镜头移动时两位演员仍是同一人。'
    for name,slot in roles.items():header+=f' {name}是{visible[slot]}。'
    for shot in shots:
        spoken=[(name,words) for name,words in shot.beats if name]
        if not spoken:spans.append(shot.visual);clock+=shot.seconds;continue
        limit=clock+shot.seconds
        reserve=tail_seconds if final and shot is shots[-1] else .12
        pauses=[0. for _ in spoken];idx=-1
        for actor,action in shot.beats:
            if actor:idx+=1
            elif 0<=idx<len(pauses)-1:
                pause=re.search(r'停顿\s*(\d+(?:\.\d+)?)\s*秒',action)
                if pause:pauses[idx]=float(pause[1])
        gaps=[max(.10,p) for p in pauses[:-1]]+[0.]
        budget=shot.seconds-reserve-sum(gaps)-.10
        if budget<=0:raise ValueError('镜头时长不足以容纳停顿和对白')
        weights=[syllables(words) for _,words in spoken];cur=clock+.10
        spans.append('镜头动作：'+shot.visual)
        for (name,words),weight,gap in zip(spoken,weights,gaps):
            until=cur+budget*weight/sum(weights)
            listener='、'.join(desc for slot,desc in visible.items() if slot!=roles[name]) or 'other people in view'
            spans.append(f'{cur:.2f}–{until:.2f}秒，{visible[roles[name]]}用先前同一音色开口，逐字说 <d>[Chinese]{words}</d>。{listener}闭唇以眼神回应。')
            cur=until+gap
        clock=limit
    if final and any(actor for shot in shots for actor,_ in shot.beats):spans.append(f'末字自然收音后保留至少{tail_seconds:g}秒同机位安静表演，室内底噪。')
    return header+'\n'+'\n'.join(spans)

def continuous_exchange(shots, roles, visible, final=False, tail_seconds=.5):
    """Keep the reference two-shot for an exchange; render the authored acting beats in place."""
    import re, copy
    filtered=copy.deepcopy(shots)
    for shot in filtered:
        from .action_source import anchored_actions
        shot.visual = anchored_actions({'visual':shot.visual, 'beats':shot.beats}, roles)
    compiled=bind_turns(filtered,roles,visible,final,tail_seconds)
    lines=compiled.splitlines()[1:]
    lines=[line.replace('镜头动作：','画内动作：') for line in lines]
    opening='一镜到底，固定机位双人中景。画面完整保留首帧中的两个人和桌面；整段只有这一个构图。从上一人最后一个字到下一人第一句结束，维持同一视角、大小、空间和连续动作。'
    identities='。'.join(name+'是'+visible[slot] for name,slot in roles.items())+'。'
    return opening+identities+'\n'+'\n'.join(lines)

def native_exchange_windows(shots,roles,visible,final=False,tail_seconds=.5):
    import re
    source=continuous_exchange(shots,roles,visible,final,tail_seconds)
    pattern=re.compile(r'^(\d+\.\d+)–(\d+\.\d+)秒，(.+?)用先前同一音色开口，逐字说 (<d>.*?</d>)。(.+?)闭唇以眼神回应。$',re.M)
    def clock(s):
        v=float(s)
        return f'{int(v//60):02d}:{v%60:05.2f}'
    def substitute(match):
        a,b,who,words,listener=match.groups()
        return f'At {clock(a)}–{clock(b)}, {who} says in sync: {words}\nThe listener ({listener}) keeps lips closed in the same frame.'
    result,count=pattern.subn(substitute,source)
    expected=sum(bool(actor) for shot in shots for actor,_ in shot.beats)
    if count!=expected:raise ValueError('发声时窗与逐句原稿条数不一致')
    return result
