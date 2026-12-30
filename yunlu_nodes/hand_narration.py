"""Offline, opt-in. No source edits. Remove only a proved actor sheet from a hands-only shot."""
import json,re
PIC=re.compile(r'<Picture ([1-9])>')
VOICE='Generate synchronized native voice and mouth motion using the same speaker identity and natural delivery as the uploaded voice reference.'
PRESERVE='Preserve the same person, facial proportions, age, hair, clothing and accessories. Compare all references assigned to each identity together.'
ONLY=re.compile(r'(?m)(?:(?<=\. )|^)(?:Only (?:her|his) (?:right hand enters|left hand enters|two hands enter) the frame and no face is shown\.)(?=\n|$)')
USE=re.compile(r"(?i)\b(?:flashback|montage|storyboard|poster|portrait|photograph|picture.in.picture|mirror|reflection|selfie|reflection|silhouette|overlay|reenactment|opening frame|closing frame|title card|split.screen|inset|return to|comes into view|turns? toward the camera|looks? at the camera|appears? on screen|all shots|every shot|throughout|always visible|visible throughout)\b|闪回|定格|首帧|尾帧|回场|反光|镜中|入画|露脸|相片|人像|全片|全程|画中画|剪影")
GENERATED=VOICE+' The reference supplies vocal identity, never source words to repeat. Treat every supplied dialogue block above as a verbatim script. Speak every word once, in order; preserve short words and particles. After each scripted line ends, continue its described physical action with natural breathing or the requested ambience until the next scripted line. Do not fill a pause with speech. Do not invent a sign-off, greeting, filler, repetition, or extra line. Background music must not introduce unscripted vocals or intelligible words.'
OFF='Use the uploaded reference for vocal identity and natural delivery only. The narrator is heard off screen only. Nobody on screen mouths the narration. Read the single dialogue block verbatim once, including short words and particles. Its final syllable ends the voice track naturally, even if the action continues. Continue the specified action and location sound through the remaining time. Preserve the requested effects and music without adding voices, repeated words or a sign-off.'
def eq(a,b):
 return json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)
def check(c):
 if not c:raise ValueError

# The soundscape is shared by all shots. Accept complete neutral descriptions
# only. Never infer compatibility by finding a familiar phrase in a longer cue.
AMBIENCE = re.compile(
 r'(?:[Rr]oom tone|(?:Quiet |Soft |Natural |Light )'
 r'(?:room tone|(?:indoor |outdoor |room |kitchen |studio |shop |garden |street |office )?ambience))\.'
 r'(?: No music, no extra speech\.)?')
def soundscape(tail):
 ambience, music = tail.strip(' \n').split('\nnon_diegetic_music:\n')
 check(AMBIENCE.fullmatch(ambience))
 check(music in ('N/A.', 'None.', 'No music.'))

def global_cues(raw,sections,sid,token,shot):
 head,body=raw.split('summary:')
 summary,notes=body.split('retention_analysis:')
 identity=head.splitlines()[1]
 gender,views=re.findall(r'a (man|woman) whose .+?, the (six|four|three)-view composite',identity)[0]
 possessive='his' if gender=='man' else 'her'
 check(f"{token}: the {gender}'s identity reference, a {views}-view composite" in head.replace('’',"'"))
 check(f'One {gender} only, {possessive} identity locked to {token},' in summary)
 check(f'only {possessive} hands enter the frame;' in head)
 check(all(m[0].startswith(f'Only {possessive} ') for section in sections for m in ONLY.finditer(section)))
 check(f'while {possessive} lips remain completely closed.' in sections[shot])
 check(re.fullmatch(rf"The {gender}['’]s identity, [a-z ,\-]{{5,300}} stay exactly as in {token} for the whole film\. The speaking voice is bound as S{sid}\.",notes.strip()))
 # Other shot descriptions can override the current one. Quoted dialogue is
 # never an instruction. Do not accept new voice bindings in visual metadata.
 fields=[x for x in head.splitlines()[2:] if x]
 check(all(x.startswith(('In Shots ','<Picture ')) for x in fields))
 declarations=[x for x in fields if x.startswith('<Picture ') and not x.startswith(token+':')]
 for x in declarations:
  check(re.fullmatch(r'<Picture [1-9]>: [A-Za-z ,\-]{1,200}\.',x))
 external='\n'.join(re.sub(r'<d>[^<>]*</d>','',s) for i,s in enumerate(sections) if i!=shot)
 external=external.replace(f'<Subject {sid}> (S{sid}) says in an off-screen voiceover, ', '')
 check(not re.search(r'(?i)\b(?:S[0-9]+|narrat\w*|silent|silence|sings?|singing|audio|dub\w*|speech|speaks?|voices?|voiceover|lip\w*)\b', '\n'.join(declarations)+notes.partition(' stay exactly')[0]))
 check(not re.search(r'(?i)\b(?:shot\s+\d+|first shot|previous shot|next shot|all scenes|entire film|all frames)\b',re.sub(r'(?m)^\[Shot \d+\]','',external)))
 check(not re.search(r'(?i)\b(?:narrat\w*|silen\w*|voice\w*|soundless|soundtrack|sing\w*|song|mute\w*|replace\w*|skip\w*|overrid\w*|forbid\w*|spoken|no sound|no audio|do not|performer|actor|cut back|on camera|in view|lip.sync\w*)\b|旁白|换声|无声|静音|换人|对口型|配音',external+'\n'+'\n'.join(declarations)))
def only_hands(source,meta,result,enabled=False,*,plan=None,inventory=None):
 if enabled is not True or not isinstance(source,str) or len(source)>100000 or "hands-only" not in source or not isinstance(meta,str) or len(meta)>500000 or not isinstance(plan,str) or len(plan)>250000 or not isinstance(result,str) or len(result)>250000:return result
 try:
  return prepare(source,json.loads(meta),json.loads(result),plan,inventory)
 except (KeyError,TypeError,ValueError,IndexError,AttributeError,RecursionError):
  return result
def unambiguous_light(text):
 # A possessive in a lighting-only sentence may describe a material finish.
 # Refuse reflections containing people or projected images.
 def lighting(match):
  clause=match[0]
  if re.search(r"(?i)\b(?:human|person|woman|man|child|face|portrait|model|reflection of|reflected|presenter|speaker|customer|figure|actor|herself|himself|his|her|she|he|they|them|their|image|picture|people|sellers?|host|guest|beside|behind|in front|shadow|outline|seen|visible)\b|[<>;:]",clause):
   return clause
  return re.sub(r"\bthe (?:metal|glass|ceramic|steel|silver|copper|brass|stainless steel) [a-z-]+['’]s reflection(?=\.$)",'the surface finish',clause)
 return re.sub(r"(?m)^(?:Warm |Soft |Natural |Bright |Diffuse |Cool )?light (?:from|above|behind|falls|strikes|passes) [a-zA-Z ,\-’']{1,240}\.(?= |$)",lighting,text)
def project(src,s,r,upstream):
 check(type(src)is str and len(src)<100000 and type(r['prompt']) is str and len(r['prompt'])<30000)
 check(s['c1_authored_cut_v1']is True and s['native_audio']is True and eq(s['keep_start'],0))
 check(all(s[x] is False for x in ('visual_only','continuation','guide_enabled','carry_image','boundary_image_inherit','first_frame_enabled')))
 check(not any(s.get(k) for k in ('reference_video','last_frame_enabled','first_frame_slot','last_frame_slot','authored_shot_windows','authored_insert_slot')))
 check(not any(r.get(k) for k in ('authored_insert_enabled','authored_insert_slot','scene_condition_slot','crop_used')))
 check(all(r[k+str(i)]is False for k in ('crop_','compose_scene_') for i in range(1,10)))
 a,=s['action_provenance'];unit,=s['speaker_units'];sid=unit['subject'];speaker=unit['voice']
 check(s['subject_roles']=={sid:'person'}and s['identity_subjects']==s['declared_subjects']==[sid])
 check(type(sid)is str and re.fullmatch('[1-9]',sid)and type(speaker)is int and 1<=speaker<=3)
 check(type(unit['source_block'])is int and eq([unit['source_block']],s['source_blocks'])and eq(a['source_block'],unit['source_block']))
 check(eq([r['route_audio_slot_'+str(i)]for i in (1,2,3)],[speaker,0,0]))
 check(not re.search(r'<(?:Video |Subject (?!'+sid+'>))',src))
 raw,body=src.split('detailed_description:')
 check(s['source_metadata']['header'].startswith(raw))
 parts=re.split(r'(?m)(?=^\[Shot \d+\])',body)
 shot=s['shot'];check(type(shot)is int and 0<=shot<len(parts)-1)
 check(all(p.startswith(f'[Shot {i}]')for i,p in enumerate(parts[1:],1)))
 action=a['original_action'];line=a['raw_dialogue']
 check(parts[shot+1].startswith(action+line) and src.count(action+line)==1 and re.fullmatch(r'<d>[^<>]+</d>',line))
 check(ONLY.search(action)and len(ONLY.findall(action))==1)
 check(re.search(r'\n<Subject '+sid+r'> \(S'+sid+r'\) (?:says|speaks) in an off-screen voiceover, [^<>\n]{1,330}: $',action))
 check(not re.search(r'(?i)\b(?:face|eyes?|mouth of the speaker|cheeks?|chin|hair|nose|lips?|person enters|on.camera|wearing|smiles?)\b|[\u3400-\u9fff].*(?:人脸|出镜)',ONLY.sub('',action)))
 head,summary=raw.split('summary:');summary,notes=summary.split('retention_analysis:')
 check(re.search(r'\bhands-only\b',summary)and not USE.search(summary+notes+parts[0]+unambiguous_light(action)))
 check(src.endswith(s['source_metadata']['tail']))
 conflict=r"(?i)\b(?:photographs?|collages?|mirrors?|reflections?|portraits?|posters?|cameos?|presenters?|hosts?|models?|on[- ]camera|screen|always|every frame|from start to finish|appear(?:s|ing)?|appearances|(?:bring|show|keep|display|include|insert|reveal|put|hold|place|print|use|retain|see) (?:her|his|the original|the speaker|the woman|the man|the actor)|both actors|cutaways?|must remain|face is shown|still photos?|head[- ]?shots?|inset)\b|回场|出镜|必须出现|同框|镜中|倒影|肖像|海报|闪回"
 check(not re.search(conflict,head+notes+re.sub(r'\balways held under the voice\.$','',s['source_metadata']['tail'])))
 check(re.fullmatch(r"subject_definitions:\n<Subject [1-9]> \(S[1-9]\), [^\n]+\n(?:(?:(?:Her|His) visible features, held for the whole film: |(?:Her|His) face is locked only to |The uploaded reference audio tied to |Not adopted from the original design: |In Shots |<Picture [1-9]>: )[^\n]+\n|\n)+",head))
 check(summary.count('appears on camera in one ')==1 and not re.search(conflict,summary.replace('appears on camera in one ','',1)))
 policy,=[x for x in head.splitlines() if x.startswith('In Shots ')]
 hand=re.fullmatch(r'In Shots ([1-9][0-9]?(?:, [1-9][0-9]?)*(?:,? and [1-9][0-9]?)?) only (?:her|his) hands enter the frame; hand skin tone and nail shape follow the visible hands of the corresponding pictures(?:, with no added [a-z ,\-]{1,75})?\.',policy)
 check(hand)
 indexes=list(map(int,re.findall('[0-9]+',hand[1])))
 check(indexes==sorted(set(indexes))and max(indexes)<len(parts)and shot+1 in indexes)
 check(len(indexes)==len(parts)-2)
 check(all(bool(ONLY.search(section))==(j in indexes)for j,section in enumerate(parts[1:],1)))
 check(not re.search(r"(?i)\b(?:still on screen|remains? (?:in frame|visible)|all frames|remains? in view|(?<!music runs continuously beneath the )entire (?:film|clip|video)|every frame|appears? (?:in|during) (?:the )?(?:last|final|each)|no hands|display (?:the|her|his)|printed (?:face|portrait)|portrait|show (?:the |her |his )?(?:model|speaker|host|presenter|face|head)|seen in (?!<Picture )|instead of|returns? to (?:the )?(?:frame|screen))\b|露面|全程|入画|露脸|镜中|同框|回场",re.sub(r'<d>.*?</d>','',src,flags=re.S)))
 check(not re.search(r'(?i)\b(?:screen|poster|portrait|framed|show as|also use as|print on|visible throughout|insert|inset|displayed on)\b|[\u3400-\u9fff]',head.splitlines()[1]))
 check(not re.search(r'(?i)\b(?:all shots|every shot|throughout|visible at all times|stay on screen|entire video|every frame|last shot|final shot)\b|全片|全程|每一镜|最后一镜',re.sub(r'<d>.*?</d>','',src,flags=re.S)))
 slots=[r[f'route_slot_{i}']for i in range(1,10)]
 check(all(type(x)is int and 0<=x<=9 for x in slots))
 live=[x for x in slots if x]
 check(2<=len(live)==len(set(live))and live==slots[:len(live)])
 stock=s['slot_indices']
 check(eq([n for n in stock if n],s['original_slots'])and eq(stock,[s[f'slot_{i}']for i in range(1,10)]))
 check(all(type(x)is int and 0<=x<=9 for x in stock)and len(set(x for x in stock if x))==sum(bool(x)for x in stock))
 check(len(s['bindings'])==sum(bool(x)for x in stock))
 for i,b in enumerate(s['bindings']):
  check(eq(b['original_slot'],stock[i])and eq(b['local_picture'],i+1))
  check(b['role']==('speaker_identity' if i==0 else 'declared_reference') and b['roles']==[b['role']])
  check(b['subject_ids']==([sid]if i==0 else [])and b['subject_roles']==(['person']if i==0 else []))
 who=stock[0];check(who==live[0])
 token=f'<Picture {who}>'
 check(token not in action and token not in parts[shot+1].split('overall_soundscape:')[0])
 check(len(set(PIC.findall(action)))>=1)
 pat=rf"<Subject {sid}> \(S{sid}\), the only person in the film, a (?:woman|man) whose identity and appearance are locked to {token}, the (?:six|four|three)-view composite of the same person, with voice identity referenced by <Audio {speaker}>\."
 check(len(re.findall('(?m)^'+pat+'$',head))==1)
 decl,=[l for l in head.splitlines()if l.startswith(token+': ')]
 check(re.fullmatch(token+r": the (?:woman|man)['’]s identity reference, a (?:six|four|three)-view composite of one and the same person, registered for [a-z ,\-]{4,165} only\.",decl))
 global_cues(raw,[v.split('overall_soundscape:')[0] for v in parts[1:]],sid,token,shot)
 p=r['prompt'];local='<Picture 1>';bind=f'<Subject {sid}>'
 check(p.count(local)==3 and p.count('<Audio ')==1 and p.count('[Shot ')==1)
 check(all(1<=int(k)<=len(live)and stock[int(k)-1]==live[int(k)-1]for k in PIC.findall(p)))
 check(len(PIC.findall(p))==len(re.findall(r'(?i)<\s*picture',p)))
 mapped=PIC.sub(lambda m:f'<Picture {stock.index(int(m[1]))+1}>',action.replace(f'[Shot {shot+1}]','[Shot 1]',1))
 lead='One continuous shot, already established from the first frame. '
 def match_summary(text,expected):
  before,after=text.split('\nsummary:\n')
  content=after.split('\nretention_analysis:\n')[0]
  check(content.strip()==lead+expected.split('\n',1)[1].strip())
 match_summary(s['prompt'],mapped)
 check(mapped==a['reference_mapped_action'] and mapped+line in s['prompt'])
 delivered=re.sub(r'(?m)^The current shot begins from (<Picture [1-9]>) as its physical scene and composition reference\.$',r'Scene/layout reference for this shot: \1 supplies physical scene and composition reference.',mapped)
 match_summary(p,delivered)
 check(delivered+line in p and p.count(line)==1 and p.count('<d>')==1)
 check(p.count('Only ')==s['prompt'].count('Only ') and len(ONLY.findall(p))==2)
 check(re.fullmatch(r'\s*while (?:her|his) lips remain completely closed\.\s*',p.partition('</d>')[2].partition('Perform each described action')[0]))
 check(s['source_metadata']['tail']in src and not re.search(r'(?i)\b(?:visible throughout|always visible|returns? to frame|physical portrait|extra person|people in view)\b|全程|露脸',p))
 prove(src,s,r,upstream)
 check(p.count(VOICE)==1 and p.count(PRESERVE)==1)
 title,summary_etc=p.split('\nsummary:\n')
 label,=[l for l in title.splitlines()if l.startswith(bind+' (S')]
 check(label.replace(local,token)in head.splitlines())
 details,=[l for l in title.splitlines()if l.startswith('Identity source for ')]
 check(details==f'Identity source for {bind}: '+decl[len(token)+2:]+f' Use only the identity attributes explicitly assigned to {local}, not the source photograph as a displayed frame.')
 hold=summary_etc.split('retention_analysis:\n')[1].split('\n')[0].lstrip().split('. ',1)[0]+'.'
 check(re.fullmatch(r"The (?:woman|man)['’]s identity, [a-z ,\-]{5,300} stay exactly as in <Picture 1> for the whole film\.",hold))
 check(hold.replace(local,token) in notes)
 check(not re.search(r'(?i)\b(?:show|appears?|visible|display|print|voice|sound|sing|speak|screen|photo|copy|insert)\b',hold))
 p=p.replace(label,f"{bind} (S{sid}), off-screen voice only, with voice identity referenced by <Audio {speaker}>.",1)
 p=p.replace(details+'\n','',1).replace(hold,'Keep only the specified hand appearance and visible clothing details in this shot.',1)
 p=p.replace(PRESERVE,'Follow the specified hands, props and movement. Do not introduce a face.',1)
 check(p.count("overall_soundscape:")==1 and GENERATED not in src and p.split('overall_soundscape:')[1].strip().split('\n\n')[1]==GENERATED)
 p=p.replace(GENERATED,OFF,1)
 check(local not in p)
 r['prompt']=PIC.sub(lambda m:f'<Picture {int(m[1])-1}>',p)
 for i,x in enumerate(slots[1:]+[0],1):r[f'route_slot_{i}']=x
 return json.dumps(r,ensure_ascii=False)


# Validate both sides of the route. A scene-only image may have been
# de-selected already. Never infer its old position from the largest index.
INTRO = ("All assigned spoken language is heard only, never rendered as new readable graphic text in the image. "
         "Retain only user-specified physical signs, package labels, garment prints, or store text in their original physical locations.")
TIMING = ("Perform each described action with its adjacent exact spoken line, preserving authored silent holds and emotional pauses. "
          "The complete natural dialogue determines timing; numeric speaking deadlines are advisory.")
PROTECT = ("Do not insert reference stills or detail cards as shots. The first frame already shows the current described location and physical state. "
           + PRESERVE + " Scene references supply scenery only. Maintain continuous motion within each authored take.")
STYLE = ("Spoken dialogue is audio only. Do not add subtitles, captions, dialogue text, or graphic text overlays. Preserve existing text on physical objects in the references. "
         "Clean live-action footage with audible speech only: the spoken words are heard, never written in the image. No added writing appears anywhere in the frame; retain lettering physically present on scene objects. "
         "The target video is in a realistic smartphone photography style, with natural skin texture and soft available light. No watermarks.")
OPENER = ("Opening reference contract: {} is the declared scene and composition reference of this shot; use its physical layout and camera composition (and any identity declared for it) without displaying the photograph itself as a frame. "
          "From the very first frame, render this shot's described framing with the described people already in place and in their opening positions; never open on the reference photograph, an empty or people-free view of the scene, or a different framing and then cut in.")
def norm(t):
 return ' '.join(t.split())
def check_action(a,words):
 # Accept a single camera description, explicit hand/prop interaction,
 # lighting and an attributed voice cue. Never expand a matched prefix to a whole line.
 lines=a.splitlines()[1:]
 if lines and re.fullmatch(r'The current shot begins from <Picture [1-9]> as its physical scene and composition reference\.',lines[0]):
  lines=lines[1:]
 check(3<=len(lines)<=6)
 framing,*work,voice=lines
 check(ONLY.search(framing) and re.match(r'(?i)^(?:(?:a|an|the) )?(?:(?:overhead|macro|product|medium|detail|wide|top-down|static|tight|side|extreme|close-up|close|locked|high-angle|low-angle) )*(?:close-up|shot|view|insert)\b',framing))
 check(re.fullmatch(r'<Subject [1-9]> \(S[1-9]\) (?:says|speaks) in an off-screen voiceover, (?:pace: )?[a-zA-Z ,\-]{1,280}: ',voice))
 check(not re.search(r'(?i)\b(?:mute\w*|instead|not|without (?!exaggeration)|no|lips?|visible|voice|mouth\w*|camera|dubb\w*|mov\w*|enter\w*|sing\w*|read\w*|audio|replac\w*|use\w*|only|silent\w*|record\w*|play\w*|repeat\w*|ignore\w*|speak\w*|say\w*|another)\b',voice.split('voiceover,')[1]))
 check(any(re.search(r'(?i)\b(?:hands?|fingers?|thumbs?|wrists?)\b',l) for l in work))
 for line in work:
  check(line.endswith('.') and re.match(r"(?i)^(?:<Picture [1-9]> supplies |(?:her|his|the|one|both) (?:left |right |two )?(?:hand|finger|wrist|thumb)s?\b|at the start (?:her|his|the) |(?:soft|warm|cool|natural|bright|diffuse|even|neutral)(?: soft| warm)? (?:light|tone|lighting|daylight)\b)",line))
 # Quoted words can be timing cues or physical printed labels only.
 def quoted(m):
  q=m[1];check(q and (q in words or re.search(r'(?i)\b(?:label|printed|brand|lettering|text|date lines)\b',m.string[:m.start()])))
  return 'label'
 body=re.sub(r'"([^"\n<>]{1,120})"',quoted,ONLY.sub('',unambiguous_light('\n'.join(lines[:-1]))))
 body=re.sub(r'(?i)\b(?:her|his) (?=(?:(?:left|right|forward|two|visible|raised|bare|gloved|open) )?(?:hand|wrist|fingertip|finger|thumb|palm)s?\b)','',body)
 body=re.sub(r'(?i)\b(?:no second person|their surfaces|readable text|(?:she|he) (?:says label|(?=keeps supporting|never (?:lets go|puts it down)))|(?:jar|bottle|container|cup|product) body|(?:mouth )?faces (?:the lens|front again))\b','',body)
 check(not re.search(r'(?i)\b(?:photos?\w*|imag\w*|picture(?! [1-9]>)|faces?|head\w*|arms?|body|torsos?|eyes?|lips?|noses?|hair|chin|shoulders?|clothing|wear\w*|person\w*|people|adults?|woman|women|men|man|girls?|boys?|child\w*|moth\w*|father\w*|narrat\w*|speaker\w*|artist\w*|customer\w*|cook|chef|seller\w*|host\w*|guest\w*|presenter\w*|actor\w*|figure\w*|he|she|they|we|her|him|his|their|you|somebody|someone|one another speaks|nobody|anyone|enters?|walk\w*|return\w*|voice\w*|vocal\w*|audio|hear\w*|heard|silent\w*|mut\w*|speech|spea\w*|talk\w*|says?|dubb\w*|playback|record\w*|soundtrack|read\w*|dialog\w*|dub|shout\w*|sings?|lip\w*|override\w*|alone|reference|video|screen|appears? on|on[- ]camera|reflection\w*|shadow\w*|poster\w*|portrait\w*|mirror\w*|sketch\w*|paint\w*|selfie\w*|frame within|extra shot|cut to|crossfade)\b|[^\x20-\x7e\n’°]',body))
 # Only permit sentences that belong to the supported visual instructions.
 for l in body.splitlines():
  for j,sentence in enumerate(re.split(r'(?<=\.)\s+',l.strip())):
   if not j:continue
   check(re.match(r"(?i)^(?:the hands?\b|(?:left |right )?(?:hand|thumb|wrist|finger)s?\b|(?:when|after|as) (?:left |right )?(?:hand|wrist|thumb|finger)s?\b|by the end of the shot |(?:no |exactly )|(?:through|the |keeps |never |does |and )?(?:supporting|the light background music|light background music|the camera|camera|through the end|go of|of the|down|lets go|put it)|,)",norm(sentence)))
def prove(src,s,r,upstream):
 stock=s['slot_indices'];raw,body=src.split('detailed_description:')
 header=s['source_metadata']['header'];tail=s['source_metadata']['tail']
 check(not re.search(r'[\x00-\x08\x0b-\x1f\u200b-\u200f\u202a-\u202e\ufeff]',src))
 pre=body.split('[Shot 1]')[0].strip();check(pre in ('',INTRO))
 check(src.count('overall_soundscape:')==1 and src.endswith('overall_soundscape:'+tail))
 soundscape(tail)
 check(not re.search(r'(?i)\b(?:photo\w*|show\w*|portrait\w*|depict\w*|must|override|instead|walks?|voice of|dub\w*|mute\w*|talk\w*|without (?:any )?(?:speech|dialogue)|do not|never (?:use|play|read)|no (?:one|dialogue|voice|speech)|on.camera|announc\w*|another|speaks?|appears?)\b|[<>]|[^\x20-\x7e\n’]',tail))
 check(not re.search(r'(?i)\b(?:photos?|photographs?|collage|paintings?|portraits?|cameos?|selfies?|enters?|walks?|returns?|speaks?|standing|voiced by|says|dub\w*|is heard|forbid\w*|instead|must|replace|on.screen|shown on|mute\w*|ignore|do not|no (?:one|dialogue|voice|speech)|never use)\b|照片|展示|出现|出镜|入画|相片|禁用|禁止|不得|静音',raw.replace('only her hands enter the frame','').replace('only his hands enter the frame','')))
 uploaded=header[len(raw):]
 check(re.fullmatch(r'Declared uploaded references, with their original user roles: <Picture [1-9]>(?:, <Picture [1-9]>)*\.\n?',uploaded))
 nums=list(map(int,PIC.findall(uploaded)))
 check(sorted(n for n in stock if n)==sorted(nums)==sorted(set(nums)))
 check(sorted(map(int,re.findall(r'(?m)^<Picture ([1-9])>:',raw)))==sorted(nums))
 a,=s['action_provenance'];line=a['raw_dialogue'];words=s['text']
 check(words and re.fullmatch(r'<d>(?:\[[a-zA-Z -]+\])?'+re.escape(words)+r'</d>',line))
 block=body.split('[Shot '+str(s['shot']+1)+']')[1].split('[Shot ')[0].split('overall_soundscape:')[0]
 check(block.count('</d>')==1 and re.fullmatch(r'while (?:her|his) lips remain completely closed\.',block.split('</d>')[1].strip()))
 check_action(a['original_action'],words)
 narrative(raw,len(re.findall(r'(?m)^\[Shot ',body)),a['original_action'])
 up=json.loads(upstream)
 check(eq(stock,[up['route_slot_'+str(i)]for i in range(1,10)]))
 check(all(up[k] is False for k in ['crop_used']+['crop_'+str(i) for i in range(1,10)]))
 check(all(eq(v,r[k]) for k,v in up.items() if k!='prompt'and not k.startswith('route_slot_')))
 before=s['prompt'];after=r['prompt']
 mapped=a['reference_mapped_action']
 opening=re.search(r'(?m)^The current shot begins from (<Picture [1-9]>) as its physical scene and composition reference\.$',mapped)
 refs=[x for x in stock if x]
 if opening:
  protected=set(map(int,PIC.findall(before)))
  check(protected==set(range(1,max(protected)+1)))
  other=[int(n) for n,line in re.findall(r'(?m)^<Picture ([1-9])>: (.+)$',raw)if re.search(r'(?i)\b(?:background|scene|setting) and composition only\b',line)]
  check(len(other)<=1)
  refs=[n for j,n in enumerate(refs,1) if n not in other or j in protected]
 check(eq(refs+[0]*(9-len(refs)),[r['route_slot_'+str(j)] for j in range(1,10)]))
 def original(t):
  return PIC.sub(lambda m:f'<Picture {stock[int(m[1])-1]}>',t)
 title,content=before.split('\nsummary:\n')
 names=title.splitlines()
 check(names[0]=='subject_definitions:' and names[1].startswith('<Subject '))
 check(original(names[1]) in raw.splitlines())
 known=[line for line in raw.splitlines() if line.startswith('<Picture ')]
 seen=[]
 for label in names[2:]:
  if label.startswith('Identity source for '):
   seen.append([i for i,k in enumerate(known)if k.startswith('<Picture '+str(stock[0])+'>: ')][0])
  else:
   check(label.startswith('<Picture ') and original(label) in known)
   seen.append(known.index(original(label)))
 check(seen==sorted(set(seen)))
 summary,rest=content.split('\nretention_analysis:\n')
 retention,rest=rest.split('\ndetailed_description:\n')
 reduced,guard=retention.strip().split('\n')
 check(guard==PROTECT)
 parts=re.split(r'(?<=\.) +',original(reduced.strip()))
 for line in parts:check(line in raw.split('retention_analysis:')[1])
 check(len(parts)==len(set(parts)))
 check(norm(rest)==norm(pre+' '+mapped+a['raw_dialogue']+' '+block.split('</d>')[1].strip()+' '+TIMING+' overall_soundscape: '+GENERATED+' '+tail))
 expected=before.replace('overall_soundscape:\n','overall_soundscape:\nAll dialogue blocks specify audible speech only, without on-screen transcription.\n')
 extra=''
 if opening:
  pic=opening[1];extra=OPENER.format(pic)
  expected=expected.replace(opening[0],'Scene/layout reference for this shot: '+pic+' supplies physical scene and composition reference.')
  expected=expected.replace(PROTECT,PROTECT+' '+extra)
 expected=expected.replace('detailed_description:\n','detailed_description:\n'+STYLE+' '+extra+' ')
 check(norm(expected)==norm(up['prompt']))
 if not opening and after==up['prompt']:return
 match,=re.findall(r'(?m)^Render this shot in the setting shown in <Picture [1-9]>\. Use the setting as environment reference\.$',after)
 check(norm(after)==norm(up['prompt'].replace('detailed_description:\n','detailed_description:\n'+match+' ')))


def prepare(source,meta,route,plan,inventory):
 # Optional face details carry no independent scene, gesture or product.
 # Inspect original, upstream and final bindings before discarding an
 # automatically generated crop. Never touch a caller-authored insert.
 slots=meta['original_slots']
 check(type(slots) is list and 2<=len(slots)<=9)
 check(eq(slots+[0]*(9-len(slots)),meta['slot_indices']))
 flags=inventory.split(',')
 check(len(flags)==9 and all(v in ('True','False') for v in flags))
 check(sorted(slots)==[i for i,v in enumerate(flags,1)if v=='False'])
 crop=meta.get('crop_source')
 upstream=json.loads(plan)
 keys=['crop_'+str(j)for j in range(1,10)]
 check(all(type(a[k])is bool for a in (route,upstream)for k in keys+['crop_used']))
 active=[i for i,k in enumerate(keys,1)if route[k]]
 check(eq([route[k]for k in keys+['crop_used']],[upstream[k]for k in keys+['crop_used']]))
 check(route['crop_used']==bool(active))
 if crop is not None and not eq(crop,0):
  check(eq(crop,slots[0]) and len(slots)<9 and meta['crop_is_suggestion_only']is True)
 if active:
  check(eq(crop,slots[0]) and active==[len(slots)+1])
  sid,=meta['identity_subjects']
  slot=active[0]
  token=f'<Picture {slot}>'
  generated=(f'Additional {token} is a literal face-detail crop of the same <Subject {sid}>. '
             'Compare it with the original identity images only to preserve facial features. '
             'It is not a shot, keyframe, scene, costume or camera target. '
             'Never display the reference still or face card in the video.')
  check('literal face-detail crop' not in source and token not in meta['prompt'])
  for target in (route,upstream):
   message=target['prompt']
   check(message.count(token)==1 and message.count(generated)==1)
   check(PROTECT+'\n'+generated+'\ndetailed_description:' in message)
   target['prompt']=message.replace(generated+'\n','')
   target['crop_used']=target['crop_'+str(slot)]=False
  plan=json.dumps(upstream,ensure_ascii=False)
 return project(source,meta,route,plan)

# This branch is opt-in and limited to a single presenter plus explicitly
# numbered insert shots. Unknown scene instructions keep the original route.
MOTION=frozenset("""
a an the his her she he at on of its their by with out still through already to as off
than this these those and onto toward from in when so also under above over not no until
or being are do does was were yet has have is without been never only again another
left right both index fingers hand hands thumb thumbs wrist wrists finger palm palms
fingertip fingertips side upper lower start end forward back downward down outward inward
between upright tilt tilts tilting turn turns turning rotate rotates rotating leans lifts
lift lifting lifted rests resting pinch pinched pinches raised lowers above around slightly
gently steadily carefully slowly lightly daylight soft warm light lighting steady clearly
releases comes pour them slides moves lifts touches taps pours points grips twist twists rubs holds
held hold sets brushes brush pulls spreads pushes taps tap lifts raises draws presses cuts
pinches adjusts slowly places folding folds opens uncovers covers extends retracts shakes
picks presents reveals small full slight fine thin little already barely continuing each
keep keeps keeping face faces facing front supports braces bracing puts put go curls
reaches reach curling bring takes lets above until toward against about degrees across
continuous falls fallen falling rising rises stream flows flow suspended aimed angle
start begin shot frame lens shows show display brings details detail texture surface shine
sheen edge lower upper middle top corner centre center heavy load rests then smooth
remains stays ends stops through end closes heap pile row says scene spoken sound
sounds ambient music friction tapping rustling clattering rustle knocking residual settles
clear crisp soft from down tapping tap lightly below near onto down dropped spills
""".split())
def words(text):
 return set(re.findall('[a-z]+',re.sub(r'"[^"\n]*"','',text.lower())))
def narrative(raw,shot_count,action):
 head,rest=raw.split('summary:')
 summary,notes=rest.split('retention_analysis:')
 decls=re.findall(r'(?m)^<Picture [1-9]>: (.+)$',head)
 material=words(' '.join(decls))
 # Disallow unassigned dialogue, image or appearance directions even when
 # duplicated in both inputs and the assembled prompt.
 nwords=['zero','one','two','three','four','five','six','seven','eight','nine','ten']
 def number(n):
  return '(?:'+str(n)+('|' + nwords[n] if n<len(nwords)else '')+')'
 check(shot_count>=3)
 match=re.fullmatch(
  r'(?is)((?:Vertical|Horizontal|Square|Wide)\b[^.;\n]{1,300}\. )?'
  r'One (?:woman|man) only, (?:her|his) identity locked to <Picture ([1-9])>, appears on camera in one '
  r'(?:[a-z-]+ ){0,4}shot; the other '+number(shot_count-1)+r' shots are hands-only ([a-zA-Z ,\-]{2,230})\. '
  +number(shot_count)+r' shots are joined by (?:hard |straight )?cuts\.',summary.strip())
 check(match)
 framing,layout,end=match.groups()
 check(len(re.findall(r'(?m)^<Subject ',head))==1)
 check(layout and end)
 check('<Picture '+layout+'>' in head.splitlines()[1])
 check(not re.search(r'(?i)\b(?:show\w*|reveal\w*|appear\w*|print\w*|human\w*|actor\w*|cast|subject\w*|speak\w*|person\w*|men|man|woman|women|no one|boy|girl|girl\w*|kid\w*|child\w*|her|his|he|she|they|silent\w*|voice\w*|image\w*|logo\w*|display\w*|face\w*|identity|drawing\w*|speech|audio|mouth\w*|head\w*|walk\w*|enter\w*)\b',str(framing)+' '+end))
 check(words(end)<=material|{'and','the','a','an','of','with','shot','shots','detail','details','top','down','table','product','insert','inserts','overhead','macro','medium','close','up','ups','wide','angle','high','view','views','on'})
 check(not re.search(r"(?i)\b(?:images?|portraits?|photos?|paintings?|drawings?|figures?|selfies?|posters?|representations?|depictions?|puppets?|illustrations?|avatars?|mannequins?|statues?|faces?|lookalikes?)\b|头像|画像|照片|插画|人物|相片|肖像|头像|露脸|相框|展示|印有|印着|投影|人像|背影",head.replace('Her face is locked only to','').replace('His face is locked only to','')+notes))
 for line in action.splitlines():
  if line.startswith('<Subject '):continue
  if not ONLY.search(line):
   check(not re.search(r'(?i)\b(?:camera|cut to|pans? to|racks? focus|tracks? to|zooms? out|tilts? up|pulls? back|cuts? back|switches? to|steps? in|joins? (?:him|her)|another person|visitor|worker|operator|performer|talent)\b',line))
  if re.match(r'(?i)^(?:(?:her|his|the|one|both) (?:left |right |two )?(?:hand|finger|wrist|thumb)s?\b|at the start (?:her|his|the) )',line):
   check('camera' not in words(line))
   check(words(line)<=material|MOTION)
