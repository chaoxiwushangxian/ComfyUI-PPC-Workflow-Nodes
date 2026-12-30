"""Only synthetic spectra, timings and invented content. No task data or model required."""
import unittest,json,copy
from types import SimpleNamespace
import numpy as np
from yunlu_nodes.quiet_insert_balance import HOP,context,propose,PPCQuietInsertBalanceV1
def synthetics():
 rng=np.random.default_rng(588)
 result={}
 frames=(141,265,423)
 def sound(gap,end):
  a=rng.normal(size=(round(423*32000/24),2)).astype(np.float32)*0.029
  for i,j in [(567,612),(789,789+gap),(1052,1052+end)]:
   a[i*320:j*320]=0
  return a
 count=0
 for gap in [25,30,35,40,45]:
  for end in [68,78,87,94]:
   w=sound(gap,end)
   out,record=propose(w,frames)
   assert record['changed']
   A,B,X=[record[k]for k in ('transferTo','transferFrom','offsetSamples')]
   assert out.tobytes()!=w.tobytes()
   assert np.concatenate((out[:A],out[A+X:B+X],out[A:A+X],out[B+X:])).tobytes()==w.tobytes()
   assert (out[round(frames[1]*32000/24):]==w[round(frames[1]*32000/24):]).all()
   count+=1
 result['stereoPositive']=count
 count=0
 w=sound(33,78)
 rejects=[w[:1000],w[:,0],w.astype(np.float64),w[:,:1],np.zeros_like(w),w*0+0.1,sound(19,78),sound(33,38),sound(51,76),sound(32,108)]
 for ix,val in [(100,np.nan),(100,1.01),(1066*320,0.004),(1066*320,0.05),(1066*320,0.2)]:
  x=w.copy();x[ix,0]=val;rejects.append(x)
 x=w.copy();x[930*320:960*320]=0;rejects.append(x)
 for ex in rejects:
  out,info=propose(ex,frames)
  assert not info['changed'] and out is ex,(count,info)
  count+=1
 result['stereoReject']=count
 return result

def synthetic_contract():
    entries=[]
    clips=[]
    two=['这个杯子是蓝色的。','杯边有浅色纹路。']
    header=('A close-up product detail. No person appears and no one is on camera. '
            '<Picture 3> supplies only the blue ceramic cup. A tight uninterrupted macro view fills the frame with '
            'blue ceramic from the first instant to the last.\n<Subject 1> (S1) says in an off-screen voiceover, neutral: ')
    text='detailed_description:\n[Shot 1]\nA medium shot.\n'
    for ix,word in enumerate(two,2):
        text+='[Shot %d]\n'%ix+header+'<d>[Chinese]'+word+'</d>\n'
    text+='[Shot 4]\nA medium shot.\noverall_soundscape:\nQuiet indoor ambience. No music, no extra speech.'
    for i,(n,start,line) in enumerate(zip([141,124,158],[0,141,265],['开始展示。',''.join(two),'介绍结束。'])):
        who=dict(source_block=i,subject='1',voice=1)
        clips.append(dict(keep_count=n,model_frames=n,output_start=start,segment_index=i,shot=i,source_blocks=[i],keep_start=0,native_audio=True,visual_only=False,continuation=False,speaker_units=[who],prompt=header if i==1 else '',text=line))
        entries.append(dict(**who,shot=i,auto=True,text=line,rate=1,pause_before=0,pause_after=0,start=0,end=None,action=header if i==1 else '',language='Chinese'))
    return dict(caption_contract='audio_only_v1',count=3,segments=clips),dict(queue=entries),text

class TensorFixture:
    # A plain array fixture only, not a torch runtime.
    device=SimpleNamespace(type='cpu')
    def __init__(self,x):
        self.arr=x;self.shape=x.shape;self.ndim=x.ndim
    def detach(self):return self
    def numpy(self):return self.arr
    def new_tensor(self,x):return TensorFixture(x)
    def unsqueeze(self,dim):return TensorFixture(np.expand_dims(self.arr,dim))
    def __getitem__(self,i):return TensorFixture(self.arr[i])

class TestQuietInsert(unittest.TestCase):
    def test_quiet_blocks(self):
        self.assertEqual(synthetics(),dict(stereoPositive=20,stereoReject=16))
    def test_protected(self):
        p,q,a=synthetic_contract()
        self.assertEqual(context(p,q,a),(141,265,423))
        for tok in ['pause','卡点','延迟','music cue','<Video 1>','sfx','配乐','sync']:
            self.assertIsNone(context(p,q,tok+' '+a))
        for delta in [dict(voice=3),dict(auto=False),dict(rate=1.1),dict(pause_before=.3)]:
            other=copy.deepcopy(q);other['queue'][1].update(delta)
            self.assertIsNone(context(p,other,a))
        self.assertIsNone(context(p,q,a.replace('No person appears','A face appears')))
        self.assertIsNone(context(p,q,a.replace('ceramic cup','moving hand')))
    def test_enabled(self):
        p,q,a=synthetic_contract()
        w=np.random.default_rng(735).normal(0,.04,(1,2,564000)).astype('float32')
        for i,j in [(560,610),(775,807),(1052,1130)]:
            w[:,:,320*i:320*j]=0
        saved=w.copy()
        node=PPCQuietInsertBalanceV1()
        audio=dict(waveform=TensorFixture(w),sample_rate=32000)
        args=audio,True,json.dumps(p),json.dumps(q),a
        self.assertIs(node.apply(*args)[0],audio)
        self.assertIs(node.apply(audio,False,'{}','{}',a,True)[0],audio)
        self.assertIs(node.apply(audio,True,'{}','{}',a,True)[0],audio)
        self.assertIs(node.apply(dict(audio,sample_rate=22050),*args[1:],True)[0]['waveform'],audio['waveform'])
        out,info=node.apply(*args,True)
        self.assertEqual(json.loads(info)['offsetSamples'],6400)
        self.assertEqual(out['waveform'].shape,w.shape)
        self.assertTrue(np.array_equal(saved,w))
        self.assertFalse(np.array_equal(w,out['waveform'].numpy()))
        self.assertTrue(np.array_equal(w[:,:,354000:],out['waveform'].numpy()[:,:,354000:]))

class TestEvidence(unittest.TestCase):
    def test_conflicts_preserve_audio(self):
        w = np.random.default_rng(735).normal(0, .04, (1, 2, 564000)).astype('float32')
        for lo, hi in [(560,610),(775,807),(1052,1130)]:
            w[:,:,320*lo:320*hi] = 0
        saved = w.copy()
        audio = dict(waveform=TensorFixture(w), sample_rate=32000)
        node = PPCQuietInsertBalanceV1()
        p,q,a = synthetic_contract()
        def check(name,plan=p,queue=q,script=a):
            with self.subTest(case=name):
                self.assertIsNone(context(plan,queue,script))
                out,info = node.apply(audio,True,json.dumps(plan),json.dumps(queue),script,True)
                self.assertIs(out,audio)
                self.assertIn(info,('invalid','protected'))
                self.assertTrue(np.array_equal(saved,w))
        conflict = ' Show the speaker facing the camera and lip sync both lines.'
        for key,fn in [
            ('prompt',lambda p,q:p['segments'][1].update(prompt=p['segments'][1]['prompt']+conflict)),
            ('action',lambda p,q:q['queue'][1].update(action=conflict+q['queue'][1]['action'])),
            ('block',lambda p,q:q['queue'][1].update(source_block=0)),
            ('missing block',lambda p,q:q['queue'][1].pop('source_block')),
            ('bool block',lambda p,q:q['queue'][1].update(source_block=True)),
            ('raw',lambda p,q:q['queue'][1].update(raw_dialogue='<d>[Chinese]多说一句。</d>')),
            ('fps',lambda p,q:p.update(fps=30)),
            ('segment fps',lambda p,q:p['segments'][1].update(fps=30)),
            ('queue fps',lambda p,q:q.update(frame_rate=30)),
            ('missing prompt',lambda p,q:p['segments'][1].pop('prompt')),
            ('missing action',lambda p,q:q['queue'][1].pop('action')),
            ('missing language',lambda p,q:q['queue'][1].pop('language'))]:
            plan,queue=copy.deepcopy((p,q))
            fn(plan,queue)
            check(key,plan,queue)
        for marker in ('Keep exact timing between both sentences.',
                       'The presenter must remain visible in every shot.',
                       '所有镜头均须露脸。','<d>[Chinese]多说一句。</d>'):
            check(marker,script=marker+'\n'+a)
        for old,new in [('[Shot 3]','[Shot 7]'),('[Shot 3]','[Shot 2]'),
                        ('[Shot 1]','[Shot 0]'),('[Shot 4]','[Shot 5]'),
                        ('<d>','<d>[Chinese]多说一句。</d><d>'),
                        ('[Chinese]','[Chinese]多说一句。'),('</d>','多说一句。</d>'),
                        ('A medium shot.','A medium shot. <d>[Chinese]多说一句。</d>')]:
            check(new,script=a.replace(old,new,1))
        for fps in (24,24.0):
            out,info=node.apply(audio,True,json.dumps(dict(p,fps=fps)),json.dumps(q),a,True)
            self.assertEqual(json.loads(info)['offsetSamples'],6400)
            self.assertEqual(out['waveform'].shape,w.shape)
            self.assertTrue(np.array_equal(saved,w))


    def test_order_and_duration_are_not_coerced(self):
        for row, key, value in (
            ('plan', 'count', 3.0), ('seg', 'model_frames', 124.0),
            ('seg', 'keep_start', False), ('seg', 'output_start', 141.0),
            ('seg', 'source_blocks', [True]), ('speaker', 'source_block', True),
            ('speaker', 'voice', True), ('line', 'voice', True),
            ('line', 'rate', True), ('line', 'pause_before', False),
            ('line', 'pause_after', False), ('line', 'start', False)):
            p, q, a = synthetic_contract()
            seg = p['segments'][1]
            target = {'plan': p, 'seg': seg, 'speaker': seg['speaker_units'][0],
                      'line': q['queue'][1]}[row]
            target[key] = value
            with self.subTest(row=row, key=key):
                self.assertIsNone(context(p, q, a))
        for i in (0, 2):
            p, q, a = synthetic_contract()
            p['segments'][i]['text'] = q['queue'][i]['text'] = ' '
            self.assertIsNone(context(p, q, a))

    def test_coordinated_edits_do_not_override_delivery(self):
        w = np.random.default_rng(735).normal(0, .04, (1, 2, 564000)).astype('float32')
        for lo, hi in [(560,610),(775,807),(1052,1130)]:
            w[:,:,320*lo:320*hi] = 0
        audio = dict(waveform=TensorFixture(w), sample_rate=32000)
        for old, replacements in (
                ('neutral', ('no gap between phrases', 'one second apart', 'with a two second gap',
                             'without a break', 'muted', 'as a duet', 'no interval', 'no gaps')),
                ('blue ceramic', ('a host in view', 'no gap', 'a talking host', 'lip reading')),
                ('Quiet indoor', ('Quiet with no gap', 'Quiet with bells'))):
            for new in replacements:
                p, q, a = synthetic_contract()
                action = q['queue'][1]['action'].replace(old, new)
                q['queue'][1]['action'] = p['segments'][1]['prompt'] = action
                with self.subTest(value=new):
                    out, info = PPCQuietInsertBalanceV1().apply(
                        audio, True, json.dumps(p), json.dumps(q), a.replace(old, new), True)
                    self.assertIs(out, audio)
                    self.assertEqual(info, 'protected')
        p, q, a = synthetic_contract()
        plan = json.dumps(p)
        args = (audio, True, '{"count":1,' + plan[1:], json.dumps(q), a, True)
        self.assertIs(PPCQuietInsertBalanceV1().apply(*args)[0], audio)
        action = q['queue'][1]['action'].replace('neutral', 'calm').replace('blue ceramic', 'red glass')
        q['queue'][1]['action'] = p['segments'][1]['prompt'] = action
        self.assertEqual(context(p, q, a.replace('neutral', 'calm').replace('blue ceramic', 'red glass')),
                         (141, 265, 423))

if __name__=='__main__':unittest.main()
