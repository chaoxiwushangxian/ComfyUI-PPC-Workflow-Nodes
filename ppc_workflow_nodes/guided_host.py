"""Scoped visual guidance for pre-bound single-host speech. No model or media access."""
import re
import math


def _sample(seconds):
    if type(seconds) not in (float, int) or not 0 <= seconds <= 120 or not math.isfinite(seconds):
        raise ValueError("Invalid speech clock")
    return int(seconds * 32000 + 0.5)


def _guided_view(plan, authored):
    if plan.get("caption_contract") != "audio_only_v1" or type(authored) is not str:
        return None
    if len(authored) > 11000 or authored.count('overall_soundscape:') != 1:
        return None
    head, sound = authored.split('overall_soundscape:')
    if not re.fullmatch(r'(?i)\s*(?:voice only|speech only|dialogue only|仅口播|仅人声)[.。]?(?:\s*(?:no (?:other (?:people[’\x27]s )?|additional |extra )?(?:off[- ]?screen voices?|voice[- ]?overs?|narration|voices)|(?:不要|禁止|不允许|不得|没有)(?:额外的?)?(?:画外音|旁白))[.。!]?)?\s*',sound):
        return None
    shots=re.split(r'(?m)^\[Shot ([1-9]|10)\]\n',head)
    segs=plan['segments']
    if not 2<=len(segs)<=10 or shots[1::2]!=[str(i+1) for i in range(len(segs))]:
        return None
    if re.search(r'(?i)<(?:Subject |Audio )(?!1>)|<Video |<Motion |off[- ]?screen|voice[- ]?over|narration|hands only|silent|wardrobe only|画外音|旁白|闭口|静音',head):
        return None
    timeline=plan["guided_host_clock_v1"]
    if type(timeline) is not list or not 1<=len(timeline)<=10:
        return None
    views=[]
    index=0
    frame=0
    for i,seg in enumerate(segs):
        p=seg['prompt']
        n=seg['model_frames']
        ids=seg['source_blocks']
        if (not ids or type(n) is not int or not 39<=n<=719 or n%17!=5
                or seg['keep_count']!=n or seg['keep_start']!=0 or seg['output_start']!=frame
                or seg['shot']!=i or seg['segment_index']!=i
                or any(seg.get(k) for k in ('continuation','visual_only','guide_enabled','raw_passthrough','first_frame_enabled'))
                or ids!=list(range(index,index+len(ids))) or any(type(k) is not int for k in ids)
                or seg['speaker_units']!=[dict(source_block=k,subject='1',voice=1) for k in ids]):
            return None
        scene=shots[2*i+2]
        spoken=re.findall(r'<d>\[Chinese\]([^<>]+)</d>',scene)
        # When two adjacent statements share an exact delivery cue, a single
        # measured clip may contain both. Reconstruct only the approved adjacency.
        if len(spoken)!=len(ids):
            lead=r'<Subject 1> \(S1\) speaks, (?:friendly|neutral|natural|calm): <d>\[Chinese\]'
            short=r'[\u3400-\u9fff，、]{3,19}。'
            expr=r'(?m)^((?P<style>'+lead+')'+short+r')</d>\n(?P=style)(?='+short+r'</d>$)'
            normalized=re.sub(expr,r'\g<1>',scene)
            spoken=re.findall(r'<d>\[Chinese\]([^<>]+)</d>',normalized)
        cue='matches the guided voice only while it sounds.'
        gap=r'Both lips meet and stay closed throughout the quiet interval of ([0-9.]+) seconds?\.'
        if (not re.match(r'(?i)(?:A |One )fixed (?:medium|medium close-up|wide) shot\.',scene)
                or p.count(cue)!=len(ids) or p.count('<Picture 1>: Object appearance only.')!=1
                or '<d>' in p or '</d>' in p or p.count('Filming location: ')!=1
                or p.count('One continuous locked camera view.')!=1
                or ''.join(spoken)!=seg['text'] or [timeline[k]['text']for k in ids]!=spoken):
            return None
        local=0
        intervals=[]
        gaps=[]
        for k in ids:
            row=timeline[k]
            left=_sample(row['pause_before'])
            voice=_sample(row['audio_seconds'])
            size=_sample(row['seconds'])
            if (row['source_block']!=k or row['shot']!=i or str(row['subject'])!='1' or row['voice']!=1
                    or row['gap']!=0 or row['pause_after']!=0 or not voice or abs(left+voice-size)>2):
                return None
            if left:
                gaps.append(left)
                intervals.append((True,local,local+left))
            intervals.append((False,local+left,local+left+voice))
            local+=left+voice
        duration=((frame+n)*32000+12)//24-(frame*32000+12)//24
        # 0014 appends 450 ms of quiet at the end. This is not phonation time.
        measured=_sample(seg['measured_seconds'])
        quiet=measured-local
        if (local>duration or measured>duration or
                (abs(quiet)>2 and (i!=len(segs)-1 or abs(quiet-14400)>2)) or
                [_sample(float(x)) for x in re.findall(gap,p)]!=gaps or
                [_sample(float(x)) for x in re.findall(r'Pause for ([0-9.]+) seconds?\.',scene)]!=gaps):
            return None
        def span(a,b):
            return f"from {a/32000:.3f} to {b/32000:.3f} seconds"
        cues=iter(intervals)
        def timing(match):
            quiet,a,b=next(cues)
            if quiet!=(match.group(1) is not None):
                raise ValueError("Unmatched visual interval")
            if quiet:
                return "Both lips rest together with the jaw still "+span(a,b)+"."
            return "follows the audio guide with precise mouth movement "+span(a,b)+"."
        p=re.sub(gap+'|'+re.escape(cue),timing,p)
        p=p.replace('If in view, match the item, its surface, container and existing markings exactly as pictured.', 'If visible, reproduce only the object and surfaces exactly as they appear in this photograph.')
        p=p.replace('Do not display subtitles.', 'Keep the entire camera frame unobstructed.')
        tail=" A relaxed closed mouth follows the last syllable at %.3f seconds."%(local/32000) if duration-local>=3200 else ""
        views.append(p.replace('Follow the supplied voice track.', 'Follow only the aligned guide.'+tail))
        index+=len(ids)
        frame+=n
    return views if index==len(timeline) else None


def guided_view(plan,authored):
    try:
        return _guided_view(plan,authored)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,StopIteration):
        return None
