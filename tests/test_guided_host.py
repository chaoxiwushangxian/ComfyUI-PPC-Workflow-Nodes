"""Generated fixtures only, no model, personal data, private graph or network required."""
import copy
import importlib.util
from pathlib import Path
import unittest

src=Path(__file__).resolve().parents[1]/'ppc_workflow_nodes'/'guided_host.py'
spec=importlib.util.spec_from_file_location("checked_guidance",src)
helper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def make_fixture():
    lines=['先看颜色。','再看纹理。','我们下次见。']
    def say(i):
        return '<Subject 1> (S1) speaks, calm: <d>[Chinese]'+lines[i]+'</d>'
    direction="A fixed medium shot. The host faces the camera in the room of <Picture 2>.\n"
    written='[Shot 1]\n'+direction+say(0)+'\nPause for 1.0 seconds.\n'+say(1)+'\n[Shot 2]\n'+direction+say(2)+'\noverall_soundscape:\nVoice only.'
    speech="The same host, calm, matches the guided voice only while it sounds."
    gap="Both lips meet and stay closed throughout the quiet interval of 1.0 seconds."
    lead="<Picture 1>: Object appearance only.\nFilming location: room.\nOne continuous locked camera view.\n"
    plan=dict(count=2,caption_contract="audio_only_v1",segments=[],guided_host_clock_v1=[])
    for i in range(3):
        plan['guided_host_clock_v1'].append(dict(source_block=i,shot=int(i==2),subject='1',voice=1,
            text=lines[i],gap=0,pause_before=int(i==1),pause_after=0,seconds=1+int(i==1),audio_seconds=1))
    for i,ids in enumerate(([0,1],[2])):
        n=[90,39][i]
        plan['segments'].append(dict(model_frames=n,keep_count=n,keep_start=0,output_start=i*90,source_blocks=ids,
            speaker_units=[dict(source_block=k,subject='1',voice=1)for k in ids],shot=i,segment_index=i,
            prompt=lead+('\n'.join((speech,gap,speech)) if not i else speech)+'\nFollow the supplied voice track.',
            measured_seconds=[3,1.45][i],text=''.join(lines[k]for k in ids)))
    return plan,written


class TestGuidedView(unittest.TestCase):
    def test_pause_and_tail(self):
        plan,script=make_fixture()
        before=copy.deepcopy(plan)
        result=helper.guided_view(plan,script)
        self.assertIn("jaw still from 1.000 to 2.000 seconds",result[0])
        self.assertIn("last syllable at 1.000 seconds",result[1])
        self.assertEqual(plan,before)

    def test_wrong_clocks_or_modes(self):
        plan,script=make_fixture()
        for key,val in [('text','别的句子'),('voice',2),('pause_before',0),('seconds',0),('source_block',0)]:
            case=copy.deepcopy(plan)
            case['guided_host_clock_v1'][1][key]=val
            self.assertIsNone(helper.guided_view(case,script))
        for key,val in [('continuation',True),('guide_enabled',True),('output_start',5),('keep_count',8),('measured_seconds',1.2)]:
            case=copy.deepcopy(plan)
            case['segments'][1][key]=val
            self.assertIsNone(helper.guided_view(case,script))
        self.assertIsNone(helper.guided_view(plan,script.replace('Voice only.','Sound effects.')))
        self.assertIsNone(helper.guided_view(plan,script.replace('1.0 seconds','2.0 seconds')))
        self.assertIsNone(helper.guided_view(plan,script.replace('calm','off-screen narration')))
        self.assertIsNone(helper.guided_view(dict(plan,caption_contract='captions'),script))
        plan.pop('guided_host_clock_v1')
        self.assertIsNone(helper.guided_view(plan,script))


if __name__=='__main__':
    unittest.main()
