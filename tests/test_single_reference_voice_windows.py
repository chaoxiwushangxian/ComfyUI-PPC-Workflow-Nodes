import unittest
from types import SimpleNamespace

import torch
import test_native_speaker_windows as old_tests
from yunlu_nodes.native_speaker_windows import PPCNativeSpeakerWindows


def one_prompt(owner):
    a='A alone speaks '+('with <Audio 1>' if owner=='A' else 'without a voice reference')+' from 0:00.025, finishes by 0:00.05: <d>Alpha.</d>'
    b='B alone speaks '+('with <Audio 1>' if owner=='B' else 'without a voice reference')+' from 0:00.075, finishes by 0:00.10: <d>Beta.</d>'
    return a+'\n'+b
class OneReferenceTest(unittest.TestCase):
    def test_only_owner_audio_tokens_see_the_single_reference(self):
        for owner,only in [('A',1),('B',3)]:
            with self.subTest(owner=owner):
                model=old_tests.Model()
                clone,=PPCNativeSpeakerWindows().apply(model,one_prompt(owner),single_reference_role=owner)
                self.assertIsNot(clone,model)
                layout=SimpleNamespace(signature=(1,1,2,2,5),seq_len=14,
                   segments=((0,1,'text'),(1,3,'ref_audio'),(3,13,'audio'),(13,14,'video')))
                z=torch.zeros((1,5,14,2))
                v=torch.arange(14,dtype=torch.float32).reshape(1,1,14,1).expand_as(z)
                def native_block(params):
                    callback=params['transformer_options']['optimized_attention_override']
                    return callback(None,z,z,v,5,skip_reshape=True)
                output=clone.patches['double_block',0](
                   {'layout':layout,'transformer_options':{'cond_or_uncond':[0]}},{'original_block':native_block})
                expected=[]
                for row in range(14):
                    keys=set(range(14))
                    if 3<=row<13 and (row-3)%5!=only: keys.difference_update((1,2))
                    expected.append(sum(keys)/len(keys))
                torch.testing.assert_close(output,torch.tensor(expected).reshape(1,14,1).expand(1,14,10))
    def test_ambiguous_source_and_wrong_reference_count_bypass(self):
        direct=PPCNativeSpeakerWindows()
        for prompt in (one_prompt('B'),one_prompt('A')+'\n<d>Unbound</d>',old_tests.PROMPT):
            orig=old_tests.Model()
            self.assertIs(direct.apply(orig,prompt,single_reference_role='A')[0],orig)
        clone,=direct.apply(old_tests.Model(),one_prompt('A'),single_reference_role='A')
        for refs in ([],[(1,2,'ref_audio'),(2,3,'ref_audio')]):
            args={'layout':SimpleNamespace(segments=refs),'transformer_options':{'cond_or_uncond':[0]}}
            self.assertIs(clone.patches['double_block',0](args,{'original_block':lambda args:args}),args)


class SingleReferencePlannerTest(unittest.TestCase):
    def test_preserves_dialogue_and_requested_pause(self):
        from yunlu_nodes.native_speaker_windows import parse_single_reference_turns
        from yunlu_nodes.native_speaker_windows.timed_speaker_plan import prepare_single_reference_prompt
        prompt = "B：请等一等。\n动作：A闭唇，静默约1秒。\nA：<d>好，我站稳了。</d>\n收尾：最后半秒无人说话。"
        for owner in ("A", "B"):
            result = prepare_single_reference_prompt(prompt, 6, True, .5, owner)
            turns = parse_single_reference_turns(result, owner)
            self.assertEqual([turn[2] for turn in turns], ["B", "A"])
            self.assertEqual(turns[1][0] - turns[0][1], 1)
            self.assertIn("<d>请等一等。</d>", result)
            self.assertIn("<d>好，我站稳了。</d>", result)
            self.assertIn("最后半秒无人说话", result)
            self.assertEqual(prepare_single_reference_prompt(prompt, 3, True, .5, owner), prompt)

    def test_keeps_authored_timing_and_unresolved_lines_intact(self):
        from yunlu_nodes.native_speaker_windows.timed_speaker_plan import prepare_single_reference_prompt
        for prompt in ("A: <d>甲。</d>\n旁白：乙。\nB：丙。", "0.0–2.0 秒:\nA：甲。\nB：乙。"):
            self.assertEqual(prepare_single_reference_prompt(prompt, 8, True, .5, "A"), prompt)

    def test_single_reference_and_dual_reference_share_safe_pause_parsing(self):
        from fractions import Fraction
        from yunlu_nodes.native_speaker_windows import parse_single_reference_turns
        from yunlu_nodes.native_speaker_windows.timed_speaker_plan import prepare_single_reference_prompt
        directions = (
            ("动作：两人停顿大约一秒；听者抬眼。", Fraction(1)),
            ("动作：闭唇，双方沉默至少半秒。", Fraction(1, 2)),
            ("动作：默读“静默约1秒”的卡片。", Fraction(12, 100)),
            ("动作：无需停顿1秒。", Fraction(12, 100)),
            ("动作：静默约1秒，停顿2秒。", None),
        )
        for direction, expected_gap in directions:
            prompt = f"B：请等一等。\n{direction}\nA：好，我站稳了。"
            with self.subTest(direction=direction):
                result = prepare_single_reference_prompt(prompt, 6, True, .5, "B")
                if expected_gap is None:
                    self.assertEqual(result, prompt)
                else:
                    first, second = parse_single_reference_turns(result, "B")
                    self.assertEqual(second[0] - first[1], expected_gap)
                    self.assertIn(direction, result)
