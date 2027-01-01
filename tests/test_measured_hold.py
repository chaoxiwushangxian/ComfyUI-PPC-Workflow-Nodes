"""Artificial signal and landmark grid, no product assets, prompts or user media."""
import numpy as np
import torch
import json, unittest
from yunlu_nodes.single_speaker_pause import PPCSingleSpeakerPauseContact
from yunlu_nodes.spoken_blocks import PPCSpokenBlocksV1
def exercise(node,spoken):
    n=56
    f=24
    count=(n*32000+12)//24
    begin=20000
    end=52000
    lines=['甲。','乙。','丙。']
    dialog=['<Subject 1> (S1) speaks, calm: <d>[Chinese]'+x+'</d>' for x in lines]
    authored=('<Subject 1> voice <Audio 1>\n[Shot 1]\n'+dialog[0]+'\nPause for 1.0 seconds.\n'+dialog[1]+'\n[Shot 2]\n'+dialog[2]+'\noverall_soundscape: Voice only.')
    queue=dict(attempts=3,queue=[],splits=0,timeline=[])
    plan=dict(count=2,segments=[])
    for i,line in enumerate(lines):
        queue['timeline'].append(dict(source_block=i,shot=int(i==2),subject='1',voice=1,text=line,audio_seconds=.625,pause_before=int(i==1),pause_after=0,gap=0,seconds=.625+int(i==1)))
    for i,ids in enumerate([[0,1],[2]]):
        size=[n,39][i]
        plan['segments'].append(dict(segment_index=i,shot=i,source_blocks=ids,model_frames=size,keep_count=size,keep_start=0,output_start=i*n,visual_only=False,text=''.join(lines[k] for k in ids)))
    pts=[]
    y,x=np.mgrid[:128,:128]
    # A textured colour chart with an aperture whose position stays fixed.
    grid=120+(x%3)*8+((y*x)%13)
    frames=[]
    for j in range(n):
        q=np.zeros((468,2),np.float32)
        q[33]=[28,27];q[263]=[100,27]
        q[1]=[64,55];q[2]=[63,56];q[61]=[46,65];q[291]=[82,65]
        opening=[0,2,4,6,8,5,3,1][j%8]
        q[13]=[64,65];q[14]=[64,65+opening]
        frame=grid.copy()
        frame[(abs(x-64)<15)&(y>=65)&(y<65+opening)]=55
        frames.append(np.repeat(frame[...,None],3,axis=-1))
        pts.append([dict(landmarks_xy=q)])
    source=torch.tensor(np.stack(frames),dtype=torch.float32)/255
    wave=torch.full((1,2,count),.20);wave[:,:,begin:end]=0
    face=dict(image_size=(128,128),frames=pts)
    audio=dict(waveform=wave,sample_rate=32000)
    kw=dict(images=source,audio=audio,face_landmarks=face,window=0,plan=json.dumps(plan),queue=json.dumps(queue),authored=authored,fps=24.,measured_hold_v1=True)
    l=16;r=38
    def test(**args):return node.apply(**dict(kw,**args))
    assert spoken()._prepare(True,0,n,kw['plan'],kw['queue'],authored)[0][1]==[(0,0,20000),(1,52000,20000)]
    orig=source.clone();before=wave.clone()
    a,k=test()
    assert k>0 and not torch.equal(a,orig)
    assert torch.equal(a[:l],orig[:l]) and torch.equal(a[r:],orig[r:])
    assert torch.equal(source,orig) and torch.equal(wave,before)
    z,y0,x0=(a!=source).any(dim=-1).nonzero(as_tuple=True)
    assert torch.all(abs(x0-64)<30) and torch.all(abs(y0-65)<22)
    intrude=wave.clone();intrude[0,1,30000]=.001
    tests=[dict(audio=dict(audio,waveform=intrude)),dict(audio=dict(audio,sample_rate=24000)),dict(fps=30),dict(pause_only=True),dict(face_landmarks=dict(face,frames=pts[:20]+[pts[20]*2]+pts[21:])),dict(face_landmarks=dict(face,frames=pts[:25]+[[]]+pts[26:])),dict(face_landmarks=dict(face,image_size=(127,128))),dict(window=None),dict(authored='No requested hold.')]
    denied=['She eats.','He takes a bite.','They are drinking tea.','He is chewing.','She yawns.','She smiles.','Her hand covers her mouth.','She opens her mouth.','She is laughing.','她在喝茶。','她轻轻吹气。','他正在进食。','她抿了一口水。','她微笑。','She is wearing a mask.']
    for j in (begin,begin+1,end-2,end-1):
        edge=wave.clone();edge[0,0,j]=.005
        tests.append(dict(audio=dict(audio,waveform=edge)))
    tests.extend(dict(authored=kw['authored'].replace('Pause for',t+' Pause for'))for t in denied)
    failures=[]
    for index,over in enumerate(tests):
        out,k0=test(**over)
        if k0!=0 or out is not source:failures.append((index,over.get('authored','')))
    return dict(edited=k,cases=len(tests),failures=failures)



class TestMeasuredHold(unittest.TestCase):
    def test_actual_clock_and_motion(self):
        node=PPCSingleSpeakerPauseContact()
        self.assertFalse(node.INPUT_TYPES()['optional']['measured_hold_v1'][1]['default'])
        report=exercise(node,PPCSpokenBlocksV1)
        self.assertEqual(report['failures'],[])
        self.assertGreater(report['edited'],0)
        self.assertEqual(report['cases'],28)

def exercise_terminal(node,spoken):
    n=56
    count=(2*n*32000+12)//24-(n*32000+12)//24
    lines=['甲。','乙。']
    dialog=['<Subject 1> (S1) speaks, calm: <d>[Chinese]'+x+'</d>' for x in lines]
    pose="A fixed medium shot. The host faces the camera in the studio of <Picture 2>."
    authored=('<Subject 1> voice <Audio 1>\n[Shot 1]\n'+pose+'\n'+dialog[0]+'\n[Shot 2]\n'+pose+'\n'+dialog[1]+'\noverall_soundscape: Voice only. No other off-screen voices.')
    queue=dict(attempts=2,queue=[],splits=0,timeline=[])
    plan=dict(count=2,segments=[],output_frames=n*2)
    for i,line in enumerate(lines):
        queue['timeline'].append(dict(source_block=i,shot=i,subject='1',voice=1,text=line,audio_seconds=1.125,pause_before=0,pause_after=0,gap=0,seconds=1.125))
        plan['segments'].append(dict(segment_index=i,shot=i,source_blocks=[i],model_frames=n,keep_count=n,keep_start=0,output_start=i*n,visual_only=False,text=line,measured_seconds=1.125+.45*i))
    pts=[]
    y,x=np.mgrid[:128,:128]
    # A textured colour chart with an aperture whose position stays fixed.
    grid=120+(x%3)*8+((y*x)%13)
    frames=[]
    for j in range(n):
        q=np.zeros((468,2),np.float32)
        q[33]=[28,27];q[263]=[100,27]
        q[1]=[64,55];q[2]=[63,56];q[61]=[46,65];q[291]=[82,65]
        opening=[0,2,4,6,8,5,3,1][j%8]
        q[13]=[64,65];q[14]=[64,65+opening]
        frame=grid.copy()
        frame[(abs(x-64)<15)&(y>=65)&(y<65+opening)]=55
        frames.append(np.repeat(frame[...,None],3,axis=-1))
        pts.append([dict(landmarks_xy=q)])
    source=torch.tensor(np.stack(frames),dtype=torch.float32)/255
    wave=torch.full((1,2,count),.20);wave[:,:,36000:]=0
    face=dict(image_size=(128,128),frames=pts)
    audio=dict(waveform=wave,sample_rate=32000)
    kw=dict(images=source,audio=audio,face_landmarks=face,window=1,plan=json.dumps(plan),queue=json.dumps(queue),authored=authored,fps=24.,measured_hold_v1=True)

    a,k=node.apply(**kw)
    assert k>0 and torch.equal(a[:28],source[:28]) and not torch.equal(a[28:],source[28:])
    tests=[dict(authored=authored.replace(' No other off-screen voices.','')),dict(authored=authored.replace("Voice only.","Voice only. Background music.")),
           dict(authored=authored.replace("fixed","moving")),
           dict(authored=authored.replace("speaks, calm","whispers, calm")),
           dict(authored=authored.replace("studio","studio with a smile")),
           dict(authored=authored.replace("studio","studio where he eats")),
           dict(window=0),dict(fps=25),
           dict(plan=json.dumps(dict(plan,output_frames=2*n-1))),
           dict(face_landmarks=dict(face,frames=pts[:43]+[pts[43]*2]+pts[44:])),
           dict(face_landmarks=dict(face,frames=pts[:49]+[[]]+pts[50:])),
           dict(face_landmarks=dict(face,frames=[pts[0]]*n)),
           dict(queue=json.dumps(dict(queue,splits=1)))]
    tests.append(dict(audio=dict(audio,waveform=torch.cat([wave,wave[:,:,:1]],dim=-1))))
    for x in (36000,40000,count-1):
        changed=wave.clone()
        changed[0,1,x]=.0001
        tests.append(dict(audio=dict(audio,waveform=changed)))
    for i,v in enumerate(tests):
        out,edited=node.apply(**dict(kw,**v))
        assert out is source and edited==0, i

class TestMeasuredTerminal(unittest.TestCase):
    def test_unauthored_motion_after_last_voice(self):
        exercise_terminal(PPCSingleSpeakerPauseContact(),PPCSpokenBlocksV1)
