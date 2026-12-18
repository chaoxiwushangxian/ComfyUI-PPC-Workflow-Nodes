import json
import unittest
from yunlu_nodes.shot_return_window import PPCShotReturnPlan, PPCShotReturnStep


def sample(count=2):
    text = "<Picture 1> supplies identity only, never the scene or lighting.\ndetailed_description:\n"
    rows = []
    for i in range(3 * count):
        action = [
            "Fixed camera at table level. Only Subject 1 appears in a studio. Hands rest on the desk beside a vase.",
            "No dialogue; no person is visible. Close-up of rain.",
            f"Cut back to the same studio camera position as Shot {i-1}. Static camera at table level. Only Subject 1 appears. He remains beside the same vase, hands resting on the desk, and looks into the camera.",
        ][i % 3]
        quiet = i % 3 == 1
        block = 2 * (i // 3) + int(i % 3 == 2)
        prefix = f"[Shot {i+1}] {action}" + ("" if quiet else " <Subject 1> speaks:")
        text += prefix + ("\n" if quiet else " <d>Hello.</d>\n")
        rows.append(dict(segment_index=i, shot=i, prompt=action, visual_only=quiet,
                         identity_subjects=["1"], subject_roles={"1": "person"},
                         bindings=[{"original_slot": 1}], original_slots=[1],
                         text="" if quiet else "Hello.", source_blocks=[] if quiet else [block],
                         speaker_units=[] if quiet else [dict(source_block=block, subject="1", voice=1)],
                         action_provenance=[] if quiet else [dict(source_block=block, original_action=prefix)]))
    return text + "overall_soundscape: rain", dict(schema="rh-native-plan-v1", mode="with_voice",
                                                 count=len(rows), segments=rows)


class Returns(unittest.TestCase):
    def active(self, text, data):
        plan, = PPCShotReturnPlan().build(text, json.dumps(data))
        step = PPCShotReturnStep()
        return [i for i in range(data["count"]) if step.select(plan, str(i))[0]]

    def test_roles(self):
        t, p = sample(16)
        result, = PPCShotReturnPlan().build(t, json.dumps(p))
        self.assertEqual(len(result), 48)
        for i in range(48):
            self.assertEqual(PPCShotReturnStep().select(result, str(i)),
                             (True, i%3 == 0, i%3 == 1, i%3 == 2, False))
        for bad in ("-1", "48", "02", "0.0", "1\n", "9999", 1, None):
            self.assertFalse(any(PPCShotReturnStep().select(result, bad)))

    def test_conflicts_are_local(self):
        for key, value in [("last_frame_enabled", True), ("guide_enabled", True),
                           ("internal_split_origin", "a"), ("original_slots", [2]),
                           ("identity_subjects", ["2"]), ("bindings", []),
                           ("speaker_units", []), ("continuation", True)]:
            t, p = sample()
            p["segments"][-1][key] = value
            self.assertEqual(self.active(t, p), [0, 1, 2], key)
        for replacement in ("a hand", "Subject 2", "a woman and a guest", "rain. Two days pass"):
            t, p = sample()
            p["segments"][1]["prompt"] = p["segments"][1]["prompt"].replace("rain", replacement)
            self.assertEqual(self.active(t.replace("rain", replacement, 1), p), [3, 4, 5])

    def test_reject_stale_or_invalid(self):
        t, p = sample()
        self.assertEqual(self.active(t.replace("rain", "snow", 1), p), [3, 4, 5])
        self.assertEqual(self.active(t.replace("[Shot 4]", "[Shot 5]"), p), [])
        for bad in ("{", "[]", None, "null", "[" * 3000):
            self.assertEqual(PPCShotReturnPlan().build(t, bad), ((),))
    def test_spoken_insert_needs_verified_speaker(self):
        t, p = sample(1)
        insert = "[Shot 2] Cut to a full-frame close-up of a vase, no people. <Subject 1> says in an off-screen voiceover:"
        t = t.replace("[Shot 2] No dialogue; no person is visible. Close-up of rain.", insert + " <d>Blue.</d>")
        for i in (1, 2):
            row = p["segments"][i]
            row.update(visual_only=False, source_blocks=[i], speaker_units=[dict(source_block=i, subject="1", voice=1)])
            if i == 1:
                row.update(text="Blue.", prompt=insert, action_provenance=[dict(original_action=insert)])
            row["action_provenance"][0]["source_block"] = i
        plan, = PPCShotReturnPlan().build(storyboard=t, plan=json.dumps(p))
        self.assertEqual(PPCShotReturnStep().select(plan, "1"), (True, False, True, False, True))
        p["segments"][1]["speaker_units"][0]["voice"] = 2
        self.assertEqual(self.active(t, p), [])
