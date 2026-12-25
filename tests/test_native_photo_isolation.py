import unittest
import json
from ppc_workflow_nodes.shot_visibility import _isolated_photo


class NativePhotoIsolation(unittest.TestCase):
    def simulate(self, visual='Only <Picture 2> supplies the display environment.', header='', tail='', slot=None, **kwargs):
        head = ("subject_definitions:\n<Subject 1> (S1): Calm Mandarin voice.\n"
                "<Picture 1>: a room.\n<Picture 2>: product detail.\n"+header+"\nsummary:\nInterior.\n")
        body = ("Product close-up. No person appears. "+visual+
                "\n<Subject 1> says in an off-screen voiceover: <d>Check.</d>")
        script = head+"detailed_description:\n[Shot 1]\n"+body+"\noverall_soundscape:\nRoom tone."+tail
        rec = dict(shot=0,visual_only=False,guide_enabled=False,text="Check.",original_slots=[2,1],
                   subject_roles={"1":"person"},identity_subjects=["1"],declared_subjects=["1"],
                   prompt=script,speaker_units=[{"subject":"1","voice":None}])
        rec.update(kwargs)
        raw = dict(use_character=True, generation_prompt=script,image_1="room.png",image_2="detail.png",
                   input_bindings_json=json.dumps({"image_1":{"filename":"room.png"},"image_2":{"filename":"detail.png"}}))
        return raw,_isolated_photo(raw,script,rec,slot)

    def test_narrated_photo(self):
        raw,new = self.simulate()
        self.assertFalse(new["use_character"])
        self.assertTrue(raw["use_character"])
        self.assertEqual(new["image_1"],"detail.png")
        self.assertEqual(set(json.loads(new["input_bindings_json"])),{"image_1"})
        self.assertNotIn("room.png",str(new))
        self.assertIn("Calm Mandarin voice",new["generation_prompt"])
        self.assertEqual(new["generation_prompt"].count("<d>Check.</d>"),1)

    def test_unknown_references_preserved(self):
        for row in [dict(visual="<Picture 2> appears in the room."),dict(header="<Audio 1>"),
                    dict(visual="Only <Picture 2> supplies the setting. Hands enter."),
                    dict(tail=" <Picture 1>"), dict(slot=1),dict(transition=True),dict(last_frame_enabled=True),
                    dict(guide_enabled=True),dict(original_slots=[1,2,2]),dict(original_slots=[2]),
                    dict(header="<Picture 1>: a second room."),dict(header="flashback"),
                    dict(visual="Only <Picture 2> supplies the background. Add <Picture 1>.")]:
            raw,new=self.simulate(**row)
            self.assertIs(raw,new,row)
