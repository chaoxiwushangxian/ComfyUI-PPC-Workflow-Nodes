import unittest
from fractions import Fraction

from yunlu_nodes.native_speaker_windows import NODE_CLASS_MAPPINGS, parse_turns


BINDINGS = "A=<Audio 1>\nB=<Audio 2>"
NODE = NODE_CLASS_MAPPINGS["PPCH3TimedSpeakerPlan"]()


class H3TimedSpeakerPlanTest(unittest.TestCase):
    def prepare(self, prompt, seconds=12, final=True, tail=1, bindings=BINDINGS):
        output, = NODE.prepare(prompt, seconds, final, tail, bindings)
        return output

    def test_roles_order_visual_and_dialogue_survive_without_stretching(self):
        for roles in ("BA", "AB", "BAB"):
            prompt = "画面：保持中景，听者闭嘴。\r\n" + "\r\n".join(
                f"{name}：第{index + 1}句。" for index, name in enumerate(roles))
            with self.subTest(roles=roles):
                output = self.prepare(prompt)
                turns = parse_turns(output)
                self.assertEqual([role for _, _, role in turns], list(roles))
                self.assertEqual(turns, parse_turns(self.prepare(prompt, 18)))
                self.assertLess(turns[-1][1], 5)
                self.assertIn("画面：保持中景，听者闭嘴。\r\n", output)
                self.assertNotIn("\n", output.replace("\r\n", ""))
                for index, name in enumerate(roles):
                    self.assertEqual(output.count(f"{name}：<d>第{index + 1}句。</d>"), 1)

    def test_compiled_lines_keep_authored_pause_listener_and_inner_voice(self):
        first = "Within this shot, Mina is the speaker for this exact line: <d>Ready?</d>. Listeners stay silent."
        last = "Jo (inner monologue): <d>Take a breath.</d>"
        prompt = f"{first}\nPause for 0.7 seconds.\n{last}"
        result = self.prepare(prompt, bindings="Mina=<Audio 2>\nJo=<Audio 1>")
        turns = parse_turns(result)
        self.assertEqual([role for _, _, role in turns], ["B", "A"])
        self.assertEqual(turns[1][0] - turns[0][1], Fraction(7, 10))
        self.assertEqual(result.count(first), 1)
        self.assertEqual(result.count(last), 1)

    def test_authored_clocks_conflicts_unknown_speakers_and_overbudget_passthrough(self):
        short = "B：好。\nA：嗯。"
        for prompt, seconds, final, tail, bindings in (
            ("0–1 秒：\nB：好。\nA：嗯。", 5, True, 1, BINDINGS),
            ("[Shot 1] At 0:00.000, cut here.\n" + short, 5, True, 1, BINDINGS),
            (short, 5, True, 1, ""),
            (short + "\n旁白：没绑定。", 5, True, 1, BINDINGS),
            (short + "\n<d>漏窗。</d>", 5, True, 1, BINDINGS),
            ("B：好；A：嗯。\n" + short, 5, True, 1, BINDINGS),
            (short, 1, False, 0, BINDINGS),
            (short, 2, True, 1, BINDINGS),
            (short.replace("好。", "请慢慢讲完这句非常非常长的话。"), 2, False, 0, BINDINGS),
            ("A=<Audio 2>\n" + short, 5, True, 1, BINDINGS),
        ):
            with self.subTest(prompt=prompt, seconds=seconds, final=final):
                self.assertEqual(self.prepare(prompt, seconds, final, tail, bindings), prompt)
        self.assertIsNotNone(parse_turns(self.prepare(short, 2, False, 1)))
        authored = "B=<Audio 2>\nA=<Audio 1>\n0–1 秒：\nB：<d>好。</d>\n1–2 秒：\nA：<d>嗯。</d>"
        self.assertEqual(self.prepare(authored, 6), authored)
