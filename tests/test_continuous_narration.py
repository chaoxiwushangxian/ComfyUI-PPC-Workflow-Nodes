"""Synthetic fixtures only. No assets, network, external model or credentials."""

import json
import unittest

from yunlu_nodes.continuous_narration import (
    NODE_CLASS_MAPPINGS,
    PPCContinuousNarrationV1,
    PPCNarrationBedV1,
    partition,
)


def synthetic(count=4):
    text = "蓝色方块落下来。" * count
    tag = "<d>[Chinese]" + text + "</d>"
    row = {
        "source_block": 0,
        "shot": 0,
        "subject": "3",
        "voice": None,
        "text": text,
        "language": "Chinese",
        "raw_dialogue": tag,
        "action": "[Shot 1]\nThe narrator delivers one continuous off-screen narration across Shots 1–"
        + str(count)
        + ": The narrator (S3) says in an off-screen voiceover: ",
    }
    shots = []
    for i in range(count):
        suffix = (
            " while nobody on screen is speaking.\n"
            if not i
            else f"[Shot {i + 1}]\nA square falls.\n"
        )
        shots.append(
            {
                "shot": i,
                "authored_start": 2 * i,
                "authored_end": 2 * i + 2,
                "parts": [] if i else [row],
                "body": suffix if i else row["action"] + tag + suffix,
                "text": "" if i else text,
                "visual_only": bool(i),
                "tail": suffix,
                "source_blocks": [] if i else [0],
            }
        )
    return {
        "schema": "rh-native-source-v1",
        "mode": "without_voice",
        "rows": [row],
        "inventory": {"audios": []},
        "shots": shots,
        "source": "".join(s["body"] for s in shots),
    }


class NarrationTests(unittest.TestCase):
    def test_opt_in(self):
        for name, cls in NODE_CLASS_MAPPINGS.items():
            self.assertFalse(cls.INPUT_TYPES()["required"]["enabled"][1]["default"])
            self.assertTrue(hasattr(cls, cls.FUNCTION))
            self.assertEqual(name, cls.__name__)

    def test_windows(self):
        for n in range(2, 17):
            src = synthetic(n)
            raw = json.dumps(src)
            node = PPCContinuousNarrationV1()
            self.assertEqual((raw, False), node.apply(raw, "自定义时长", n * 2))
            fixed, ok = node.apply(raw, "自定义时长", n * 2, True)
            self.assertTrue(ok)
            d = json.loads(fixed)
            self.assertEqual(src["source"], d["source"])
            self.assertEqual(
                [s["body"] for s in src["shots"]], [s["body"] for s in d["shots"]]
            )
            self.assertEqual(
                src["rows"][0]["text"], "".join(s["text"] for s in d["rows"])
            )
            self.assertEqual(list(range(n)), [r["source_block"] for r in d["rows"]])
            self.assertTrue(all(r["subject"] == "3" for r in d["rows"]))
            self.assertEqual(
                (fixed, False), node.apply(fixed, "自定义时长", n * 2, True)
            )

    def test_bad_input(self):
        raw = json.dumps(synthetic(), ensure_ascii=False)
        for s in (
            "{}",
            "bad",
            raw.replace("1–4", "1–5"),
            raw.replace("without_voice", "with_voice"),
            raw.replace("A square falls.", "<Audio 1>"),
            raw.replace("A square falls.", "Pause for a second."),
        ):
            self.assertEqual(
                (s, False), PPCContinuousNarrationV1().apply(s, "自定义时长", 8.0, True)
            )
        self.assertIsNone(partition("“蓝色，绿色”方块。", [1.0, 1.0]))
        self.assertIsNone(partition("蓝色圆形。" * 6, [1.0, 1.0]))
        self.assertEqual(
            ["蓝色方块。", "白色圆形。黄色圆形。"],
            partition("蓝色方块。白色圆形。黄色圆形。", [1.0, 2.0]),
        )

    def test_background(self):
        import torch

        tag = "<d>[Chinese]蓝色方块。</d>"
        src = (
            "[Shot 1]\n"
            + tag
            + "\n[Shot 2]\nA square falls.\n[Shot 3]\n"
            + tag
            + "\noverall_soundscape:\nLow nonverbal room ambience with no background voices.\nnon_diegetic_music:\nN/A."
        )
        rows = [
            {
                "shot": i,
                "segment_index": i,
                "keep_count": 24,
                "output_start": i * 24,
                "native_audio": True,
                "visual_only": i == 1,
                "source_blocks": [] if i == 1 else [i],
                "text": "" if i == 1 else "蓝色方块。",
                "prompt": "" if i == 1 else tag,
                "continuation": False,
                "guide_enabled": False,
            }
            for i in range(3)
        ]
        plan = json.dumps(
            {
                "segments": rows,
                "count": 3,
                "mode": "without_voice",
                "output_frames": 72,
                "schema": "rh-native-plan-v1",
            }
        )
        a = {"sample_rate": 32000, "waveform": torch.full((1, 2, 96000), 0.2)}
        b = {"sample_rate": 32000, "waveform": torch.full((1, 2, 96000), 0.03)}
        g = PPCNarrationBedV1()
        self.assertEqual(["plan"], g.check_lazy_status(True, src, a))
        self.assertEqual([], g.check_lazy_status(False, src, a))
        self.assertEqual([], g.check_lazy_status(True, src, a, plan, False))
        self.assertEqual(["background"], g.check_lazy_status(True, src, a, plan, True))
        for x in (
            src + "<Audio 1>",
            src.replace("A square falls.", "A man speaks."),
            src.replace("N/A.", "A song."),
        ):
            self.assertIs(g.apply(True, x, a, plan, True, b)[0], a)
        unrendered = json.loads(plan)
        for seg in unrendered["segments"]:
            seg["prompt"] = ""
        self.assertTrue(g.apply(True, src, a, json.dumps(unrendered), True, b)[1])
        unrendered["segments"][0]["source_blocks"] = []
        self.assertFalse(g.apply(True, src, a, json.dumps(unrendered), True, b)[1])
        out, ok = g.apply(True, src, a, plan, True, b)
        self.assertTrue(ok)
        for i, ref in enumerate((a, b, a)):
            self.assertTrue(
                torch.equal(
                    out["waveform"][..., 32000 * i : 32000 * (i + 1)],
                    ref["waveform"][..., 32000 * i : 32000 * (i + 1)],
                )
            )


if __name__ == "__main__":
    unittest.main()
