import unittest
from ppc_workflow_nodes.shot_visibility import _product_scene


class NativeProduct(unittest.TestCase):
    def evaluate(self, voice="Calm Mandarin voice.", action="No person appears.", extra="", native=True, **updates):
        header = "subject_definitions:\n<Subject 1> (S1): A presenter in a jacket. "+voice+"\nsummary:\nKitchen.\n"
        body = "Product close-up. "+action+" Off-screen voiceover: <d>Check.</d>"
        raw = header+extra+"\n[Shot 1]\n"+body
        text = ("{{person_ref}} {{product_ref}}\nMouth logic: visible mouth\n"+header+
                "MULTI-WINDOW SYSTEM CONSTRAINTS test\n[Shot 1]\n"+body+"\noverall_soundscape:\nRoom tone.")
        seg = dict(shot=0, visual_only=False, guide_enabled=False, text="Check.",
                   speaker_units=[{"subject":"1","voice":None}], identity_subjects=["1"],
                   declared_subjects=["1"], subject_roles={"1":"person"})
        seg.update(updates)
        return text, _product_scene(text,raw,seg,None,native_voice=native)

    def test_isolation(self):
        for voice in ["Calm Mandarin voice.", "自然温和的声线。"]:
            old, new = self.evaluate(voice)
            for t in ["visible mouth","{{person_ref}}","jacket","<Audio "]:
                self.assertNotIn(t,new)
            for t in ["{{product_ref}}",voice[:-1],"Room tone.","<d>Check.</d>"]:
                self.assertIn(t,new)
            self.assertEqual(new.count("<d>"),1)

    def test_passthrough(self):
        for row in [dict(native=False),dict(voice="A visible face and soft voice."),
                    dict(extra="<Audio 2>"),dict(extra="flashback"),dict(extra="原声直通"),
                    dict(extra="<Picture 2>"),dict(extra="<Video 1>"),dict(continuation=True),
                    dict(last_frame_enabled=True),dict(guide_enabled=True),
                    dict(action="Hands only."),dict(action="Face visible."),
                    dict(action="No person appears. Fingers enter."),dict(declared_subjects=["1","2"]),
                    dict(speaker_units=[{"subject":"1","voice":1}])]:
            old,new=self.evaluate(**row)
            self.assertEqual(old,new,row)
