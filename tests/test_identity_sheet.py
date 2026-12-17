"""Generated grids and fictional metadata only."""

import json
import unittest
import numpy as np
from yunlu_nodes.identity_sheet import PPCIdentitySheetBox


class Grid:
    def __init__(self):
        self.rgb = np.zeros((800, 600, 3), dtype=np.float32)
        self.rgb[:, 198:202] = 1
        self.rgb[:, 398:402] = 1
        self.rgb[310:314] = 1
        self.shape = (1,) + self.rgb.shape

    def __getitem__(self, i):
        assert i == 0
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.rgb


class TestSheet(unittest.TestCase):
    def setUp(self):
        self.node = PPCIdentitySheetBox()
        self.image = Grid()
        self.front = [45, 52, 156, 175]
        self.boxes = [[[436, 54, 565, 194], self.front, [77, 380, 120, 446]]]
        self.policy = dict(source=5, request=True, dominant_allowed=False)
        self.meta = dict(
            crop_source=5,
            identity_subjects=["2"],
            declared_subjects=["2"],
            subject_roles={"2": "person"},
            source_blocks=[7],
            speaker_units=[dict(subject="2", source_block=7)],
            bindings=[
                dict(original_slot=5, role="speaker_identity", subject_ids=["2"])
            ],
            source_metadata=dict(
                header="<Subject 2> from <Picture 5> is the only on-screen actor.\n"
                "<Picture 5>: a single actor's multi-view portrait sheet for identity only."
            ),
            prompt="[Shot 8]\nFrontal view in a library. <d>Hello.</d>",
        )

    def choose(self, **updates):
        return self.node.choose(
            self.image,
            self.boxes,
            json.dumps({**self.meta, **updates}),
            json.dumps(self.policy),
            True,
        )[0]

    def test_opt_in(self):
        self.assertIs(
            self.node.choose(
                self.image, self.boxes, json.dumps(self.meta), json.dumps(self.policy)
            )[0],
            self.boxes,
        )
        self.assertEqual(self.choose(), [[self.front]])
        self.boxes[0].reverse()
        self.assertEqual(self.choose(), [[self.front]])
        self.assertEqual(len(self.boxes[0]), 3)

    def test_ambiguous(self):
        for patch in [
            dict(authored_shot_indices=[7, 8]),
            dict(carry_image=True),
            dict(declared_subjects=["1", "2"]),
            dict(visual_only=True),
            dict(crop_source=6),
            dict(bindings=[]),
            dict(source_metadata={}),
        ]:
            self.assertIs(self.choose(**patch), self.boxes)
        for term in [
            "profile",
            "not frontal",
            "frontal top right",
            "frontal two people",
            "frontal side view",
            "<d>frontal</d>",
        ]:
            self.assertIs(self.choose(prompt="[Shot 8]\n" + term), self.boxes)
        self.policy["dominant_allowed"] = True
        self.assertIs(self.choose(), self.boxes)

    def test_malformed(self):
        self.image.rgb[:] = 0
        self.assertIs(self.choose(), self.boxes)
        self.image = Grid()
        for b in [
            [],
            [[]],
            [[self.front]],
            [[self.front, self.front]],
            [[self.front, [0, 0, 599, 600]]],
            None,
        ]:
            self.boxes = b
            self.assertIs(self.choose(), b)
