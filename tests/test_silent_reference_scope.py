"""Synthetic reference inventories only."""

import json
import unittest

from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute
from yunlu_nodes.silent_reference_scope import SET, apply_scope, clean_ratio, slots

ITEM = "<Subject 1> The ceramic vase referenced by <Picture 1>, with a matte surface."
CAST = (
    "<Subject 2> The woman referenced by <Picture 2>, with consistent facial identity."
)
INVENTORY = "false,false," + "true," * 6 + "true"


def plan(prompt, *ids):
    return json.dumps(
        dict(
            prompt=prompt,
            **{
                f"route_slot_{n + 1}": v
                for n, v in enumerate([*ids] + [0] * (9 - len(ids)))
            },
        )
    )


def sample(body="Macro tracking as the vase rotates."):
    p = (
        "subject_definitions:\n"
        + ITEM
        + "\n"
        + CAST
        + "\nsummary:\n"
        + body
        + "\nretention_analysis:\nMaintain facial identity from <Picture 2>.\ndetailed_description:\n[Shot 1] "
        + body
    )
    return [
        plan(p, 1, 2),
        p,
        json.dumps(
            {
                "shot": 0,
                "segment_index": 0,
                "prompt": p,
                "visual_only": True,
                "slot_indices": [1, 2] + [0] * 7,
            }
        ),
        INVENTORY,
        plan(p, 1, 2),
    ]


def late(noun="vase", opening=None):
    item = ITEM.replace("vase", noun)
    action = (
        (opening or f"The {noun} fills the frame.")
        + f" Fade to black. After the blackout a woman from <Picture 2> holds the same {noun} with a softly blurred background."
    )
    text = action.replace("<Picture 2>", "<Picture 1>")
    source = (
        "subject_definitions:\n"
        + item
        + "\n"
        + CAST
        + "\nsummary:\nTest.\n[Shot 1] From 00:00.000 to 00:04.000,\n"
        + action
    )
    head = "subject_definitions:\n" + CAST.replace("Picture 2", "Picture 1") + "\n"
    shared = (
        "summary:\n"
        + text
        + "\nretention_analysis:\nKeep scale.\ndetailed_description:\n"
    )
    tail = "\n[Shot 1] " + text
    return [
        plan(
            head + item.replace("Picture 1", "Picture 2") + "\n" + shared + tail, 2, 1
        ),
        source,
        json.dumps({"visual_only": True, "shot": 0, "segment_index": 0}),
        INVENTORY,
        plan(head + shared + SET + tail, 2),
    ]


class TestScope(unittest.TestCase):
    def test_compatible(self):
        opts = PPCShotReferenceSceneRoute.INPUT_TYPES()["optional"]
        self.assertEqual(list(opts)[-10:], ["scope_silent_references", "restore_visible_identity", "separate_speaker_scene", "preserve_separate_detail", "scope_spoken_hands", "scope_continued_presenter", "scope_outfit_slots", "label_active_sheet", "separate_overhead_cast", "isolate_hands_voiceover"])
        self.assertIs(opts["separate_speaker_scene"][1]["default"], False)
        self.assertIs(opts["scope_silent_references"][1]["default"], False)
        for inputs in [sample(), late()]:
            self.assertIs(apply_scope(*inputs), inputs[-1])

    def test_product(self):
        obj = json.loads(apply_scope(*sample(), enabled=True))
        self.assertEqual(slots(obj), [1] + [0] * 8)
        self.assertNotIn("facial identity", obj["prompt"])
        self.assertIn(ITEM, obj["prompt"])

    def test_delayed(self):
        for noun in ("vase", "kettle", "notebook"):
            inp = late(noun)
            r = json.loads(apply_scope(*inp, enabled=True))
            self.assertEqual(slots(r), [1, 2] + [0] * 7)
            self.assertIn("woman from <Picture 2>", r["prompt"])
            self.assertIn("same " + noun, r["prompt"])
            self.assertNotIn(SET, r["prompt"])

    def test_boundaries(self):
        for fixture in [sample, late]:
            for flag in (
                "first_frame_enabled",
                "last_frame_enabled",
                "guide_enabled",
                "text",
                "authored_shot_windows",
                "speaker_units",
                "continuation",
                "raw_passthrough",
                "carry_image",
            ):
                a = fixture()
                a[2] = json.dumps(dict(json.loads(a[2]), **{flag: True}))
                self.assertIs(apply_scope(*a, enabled=True), a[-1])
            for flag in (
                "crop_1",
                "compose_scene_1",
                "route_audio_slot_2",
                "authored_insert_enabled",
            ):
                a = fixture()
                a[4] = json.dumps(dict(json.loads(a[4]), **{flag: True}))
                self.assertIs(apply_scope(*a, enabled=True), a[-1])
            for index in (0, 2, 3, 4):
                a = fixture()
                a[index] = "invalid"
                self.assertIs(apply_scope(*a, enabled=True), a[-1])

    def test_authored(self):
        for a in [
            sample("A hand passes the vase in macro."),
            sample("Tracking a vase and a portrait."),
            late(opening="A woman watches as the vase fills the frame."),
            late(opening="A certificate appears. The vase fills the frame."),
        ]:
            self.assertIs(apply_scope(*a, enabled=True), a[-1])

    def test_scale(self):
        p = "retention_analysis:\nThe vase's size relative to the left hand and the tray remains consistent.\ndetailed_description:\n"
        self.assertEqual(clean_ratio(p), p)
