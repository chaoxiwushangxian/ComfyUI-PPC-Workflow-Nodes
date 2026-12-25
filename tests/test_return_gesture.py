"""Synthetic terminal motion trials; previous visual and speech plans stay available."""

import json
import unittest

from ppc_workflow_nodes.measured_clock import PPCDurationPlan


class ReturnGestureTests(unittest.TestCase):
    def sample(
        self,
        action="raises her arm and returns it to her side",
        seconds=2.25,
        prefix=(56,),
    ):
        line = "这里展示下一步的操作。"
        text = f"<Subject 1> {action}. <Subject 1> speaks in Mandarin, pace: natural: "
        pos = len(prefix)
        row = dict(
            shot=pos,
            subject="1",
            voice="1",
            source_block=0,
            language="Chinese",
            text=line,
            raw_dialogue=f"<d>[Chinese]{line}</d>",
            action=text,
            pause_before=0,
            pause_after=0,
        )
        shots = [
            dict(
                shot=j,
                body="A room.",
                visual_only=True,
                hold_seconds=f / 24,
                source_blocks=[],
            )
            for j, f in enumerate(prefix)
        ]
        shots.append(
            dict(
                shot=pos,
                body=text + row["raw_dialogue"],
                visual_only=False,
                text=line,
                source_blocks=[0],
                parts=[dict(row)],
            )
        )
        windows = [
            dict(shot=j, seconds=f / 24, source_blocks=[]) for j, f in enumerate(prefix)
        ]
        windows.append(dict(shot=pos, seconds=seconds, source_blocks=[0]))
        return dict(
            schema="rh-native-source-v1",
            mode="with_voice",
            header="",
            tail="",
            inventory=dict(videos=[]),
            shots=shots,
            rows=[row],
        ), dict(measured_windows=windows)

    def apply(self, pair, **kw):
        payload, _, err = PPCDurationPlan().run(*(json.dumps(x) for x in pair), **kw)
        self.assertFalse(err, payload[:60])
        return json.loads(payload)

    def same(self, pair):
        self.assertEqual(
            self.apply(pair), self.apply(pair, reserve_return_gesture=True)
        )

    def test_switch(self):
        ports = PPCDurationPlan.INPUT_TYPES()["optional"]
        self.assertEqual(tuple(ports), ("exact_visual_holds", "reserve_return_gesture"))
        self.assertIs(ports["reserve_return_gesture"][1]["default"], False)
        pair = self.sample()
        for flag in (False, None, 1, "true", {}, 0):
            self.assertEqual(
                self.apply(pair), self.apply(pair, reserve_return_gesture=flag)
            )
        self.assertEqual(
            self.apply(pair, exact_visual_holds=True),
            self.apply(pair, exact_visual_holds=True, reserve_return_gesture=True),
        )

    def test_only_final_count_and_totals(self):
        for action in (
            "raises his forearm then lowers it",
            "waves her hand then brings it back to her side",
            "points with his finger and withdraws his hand",
            "伸出手臂再收回原位",
            "抬起手再放下",
        ):
            pair = self.sample(action)
            old = self.apply(pair)
            new = self.apply(pair, reserve_return_gesture=True)
            last = old["segments"][-1]
            last.update(
                keep_count=last["keep_count"] + 17,
                model_frames=last["model_frames"] + 17,
            )
            old["output_frames"] += 17
            old["requested_seconds"] = old["actual_seconds"] = old["output_frames"] / 24
            self.assertEqual(new, old, action)

    def test_contradictory_motion(self):
        for action in (
            "smiles",
            "raises her hand",
            "lowers her hand",
            "raises a hand and lowers a flag at her side",
            "raises her hand and lowers her gaze to the side",
            "raises her hand then lowers the volume by her side",
            "raises her hand then returns to speaking with her hands visible",
            "waves a hand, then <Subject 2> lowers it",
            "raises a hand but never lowers it",
            "No gestures. She raises her hand and lowers it",
            "raises her hand and then pauses before lowering it",
            "旁白。抬手再放下",
            "不要抬手放下",
        ):
            with self.subTest(action=action):
                self.same(self.sample(action))

    def test_cues_and_participant(self):
        for key, text in (
            ("header", "Keep the original audio."),
            ("tail", "Immediate cut."),
            ("tail", "保持原节奏"),
            ("header", "No dialogue."),
            ("tail", "Synchronize to the music."),
        ):
            pair = self.sample()
            pair[0][key] = text
            self.same(pair)
        for key, value in (
            ("pause_before", 0.1),
            ("pause_after", 0.1),
            ("participants", [1, 2]),
            ("language", "French"),
            ("action", "A replacement"),
        ):
            pair = self.sample()
            pair[0]["rows"][0][key] = value
            self.same(pair)
        pair = self.sample()
        pair[0]["inventory"]["videos"] = [1]
        self.same(pair)

    def test_boundaries(self):
        for seconds in (1.2, 1.8, 2.34, 2.6, 3.03, 4.1):
            self.same(self.sample(seconds=seconds))
        self.same(self.sample(prefix=(719, 719, 719, 651)))
        pair = self.sample()
        pair[0]["shots"][-1].update(authored_start=2, authored_end=4.5)
        self.same(pair)
        pair = self.sample(seconds=56 / 24)
        self.assertEqual(
            self.apply(pair, reserve_return_gesture=True)["segments"][-1][
                "model_frames"
            ],
            73,
        )

    def test_invalid_plan_is_not_repaired(self):
        pair = self.sample()
        pair[1]["measured_windows"][-1]["source_blocks"] = [10]
        values = [json.dumps(x) for x in pair]
        node = PPCDurationPlan()
        native = node.run(*values)
        self.assertTrue(native[-1])
        self.assertEqual(node.run(*values, reserve_return_gesture=True), native)

    def test_ambiguous_ownership_and_limits(self):
        for action in (
            "抬起右手再放下左手",
            "举起左手再收回右手",
            "raises a flag with her hand then lowers it",
            "raises her hand while a child waves his hand and lowers it",
            "points at the child who raises his hand then lowers it",
            "raises her hand then lowers his arm",
            "raises her hand and lowers it. A child enters",
            "raises her hand and lowers it. Maximum length 2.4 sec",
            "raises her right hand and lowers her left hand",
            "raises her hand and lowers his hand",
            "raises her hand and lowers it to his side",
            "raises her hand and lowers it. End at the next cue",
            "raises her hand then lowers a cup",
            "does not raise her hand and lowers it",
        ):
            with self.subTest(action=action):
                self.same(self.sample(action))
        for cue in (
            "Maximum length 2.4 sec",
            "End by 2s",
            "Duration 2500 ms",
            "時長 2.4 秒",
            "片长上限",
            "Never add a frame",
            "A child appears",
        ):
            for location in ("header", "tail"):
                pair = self.sample()
                pair[0][location] = cue
                self.same(pair)

    def test_same_side(self):
        for action in (
            "抬起右手再放下右手",
            "举起左手再收回左手",
            "raises her right hand and lowers her right hand",
        ):
            pair = self.sample(action)
            self.assertEqual(
                self.apply(pair, reserve_return_gesture=True)["segments"][-1][
                    "model_frames"
                ],
                73,
            )

    def with_clock(self, heading, times=None):
        pair = self.sample()
        src = pair[0]
        last = src["shots"][-1]
        for record in (last["parts"][0], src["rows"][0]):
            record["action"] = heading + " " + record["action"]
        last["body"] = heading + " " + last["body"]
        if times:
            last.update(authored_start=times[0], authored_end=times[1])
        return pair

    def test_shot_header_scope(self):
        for header in (
            "[Shot 2] From 0:02.333 to 0:04.733,",
            "[Shot 2] From 0:04 to 0:02,",
            "[Shot 99] From 0:02 to 0:03,",
            "[Shot 1]",
            "[Shot 2] From 0:00 to 0:06,",
        ):
            self.same(self.with_clock(header))
        for header, times in (
            ("[Shot 2] From 0:02.333 to 0:04.733,", (2.333, 4.733)),
            ("[Shot 2] From 0:02.333 to 0:04.733,", (2.333, 8.733)),
            ("[Shot 2] From 0:04 to 0:02,", (4, 2)),
            ("[Shot 8] From 0:02 to 0:07,", (2, 7)),
            ("[Shot 2] From 0:01 to 0:05,", (2, 6)),
            ("[Shot 2] From 0:58 to 0:63,", (58, 63)),
            ("[Shot 2] From 0:02 to 0:06,", (2, None)),
        ):
            self.same(self.with_clock(header, times))
        pair = self.with_clock("[Shot 2] From 0:58 to 1:02,", (58, 62))
        self.assertEqual(
            self.apply(pair, reserve_return_gesture=True)["segments"][-1][
                "model_frames"
            ],
            73,
        )

    def test_multi_actor_and_unknown_header(self):
        for note in (
            "Two adults are in the final shot.",
            "两人同框。",
            "A man and a woman stand together in every shot.",
            "全片双人同框。",
            "<Subject 2> waves.",
            "A friend joins.",
            "3 people.",
            "母女一起。",
        ):
            for pos in ("header", "tail"):
                for prefix in (
                    "",
                    "subject_definitions:\n<Subject 1> is the speaker.\n",
                ):
                    pair = self.sample()
                    pair[0][pos] = prefix + note
                    self.same(pair)

    def test_position_and_gesture_objects(self):
        for name in (
            "man",
            "woman",
            "audience",
            "tourist",
            "guest",
            "stranger",
            "unknown",
            "passer-by",
            "daughter",
        ):
            self.same(
                self.sample(f"stands by the {name}, raises her hand then lowers it")
            )
            self.same(
                self.sample(f"sits near the {name}, raises his hand and lowers it")
            )
            self.same(self.sample(f"waves her hand toward the {name} then lowers it"))
        pair = self.sample("stands by the desk, raises her hand then lowers it")
        self.assertEqual(
            self.apply(pair, reserve_return_gesture=True)["output_frames"], 129
        )

    def test_unattributed_header_clauses(self):
        header = "subject_definitions:\n<Subject 1> is the speaker."
        for item in (
            "A man stands next to her in every shot.",
            "Her daughter is visible next to her.",
            "一名男子站在她身边。",
            "A stranger waves.",
            "A nurse watches.",
            "A dog runs past.",
            "Unknown direction.",
            "<Subject 1> is a host.",
        ):
            for where in ("\n", " ", "\nsummary:\n"):
                pair = self.sample()
                pair[0]["header"] = header + where + item
                self.same(pair)
        for definition in (
            "a woman with her daughter",
            "a man with a nurse",
            "a speaker and an assistant",
        ):
            pair = self.sample()
            pair[0]["header"] = (
                "subject_definitions:\n<Subject 1> is " + definition + "."
            )
            self.same(pair)
        pair = self.sample()
        pair[0]["header"] = header + "\nsummary:\nA studio recording."
        self.assertEqual(
            self.apply(pair, reserve_return_gesture=True)["output_frames"], 129
        )
