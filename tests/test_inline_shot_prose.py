import json
import unittest
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute, sections


class InlineShotRegression(unittest.TestCase):
    def test_node_routes_inline_reference_lists_without_crossing_voice(self):
        lines=['[Shot 1] At 00:00.000, shot references: <Picture 1>', '[Shot 2] shot references: <Picture 2>']
        source='detailed_description:\n'+'\n'.join(lines)
        for index in [0,1]:
            payload=dict(prompt='detailed_description:\nLook. <d>12:34</d>',route_slot_1=1,route_slot_2=2,route_audio_slot_1=2)
            node=PPCShotReferenceSceneRoute()
            args=(json.dumps(payload),source,json.dumps(dict(shot=index)),'false,false,true,true,true,true,true,true,true')
            result=json.loads(node.apply(*args)[0])
            self.assertEqual((result['route_slot_1'],result['route_slot_2']),(1+index,0))
            self.assertEqual(result['route_audio_slot_1'],2)
            self.assertIn('<d>12:34</d>',result['prompt'])

    def test_same_line_action_and_embedded_clock(self):
        s='[Shot 1] At 00:00.000, the silent cat in <Picture 1> looks outside at 00:05.\r\n[Shot 2] The woman answers.'
        _,shots=sections(s)
        self.assertEqual(shots[0][1].strip(),'the silent cat in <Picture 1> looks outside at 00:05.')
        self.assertEqual(shots[1][1].strip(),'The woman answers.')
    def test_native_parser_preserves_body_voice_and_image(self):
        from ppc_workflow_nodes.parser import build_parser_result
        source="""subject_definitions:
<Subject 1> (S1) is the cat in <Picture 1> and uses <Audio 1>.
<Subject 2> (S2) is the woman in <Picture 2> and uses <Audio 2>.
detailed_description:
[Shot 1] At 00:00.000, the silent cat in <Picture 1> moves at 00:02.
[Shot 2] The woman in <Picture 2> speaks. <Subject 2> (S2) says: <d>[Chinese]现在是12:34。</d>
"""
        result=build_parser_result(json.dumps(dict(prompt=source,images=[1,2],audios=[1,2],videos=[])))
        first,second=result['shots']
        self.assertTrue(first['visual_only'])
        self.assertIn('the silent cat in <Picture 1> moves at 00:02.',first['body'])
        self.assertEqual(second['text'],'现在是12:34。')
        self.assertIn('<Picture 2>',second['body'])
        self.assertEqual(result['rows'][0]['voice'],2)
