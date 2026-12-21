import unittest
from yunlu_nodes.spoken_hand_scope import _surface_front


class SurfaceFrontTest(unittest.TestCase):
    def setUp(self):
        self.header = "subject_definitions:\n<Picture 6>: the front face of the single Alder mint carton.\n"
        self.body = "On the counter stands the same single carton of Alder, front face toward camera."

    def run_case(self, text, header=None, screen=None, slots=(4,6)):
        source = (header or self.header) + "\nsummary:\nDemo.\n[Shot 1]\n" + text
        prompt = "Header\nsummary:\nDemo.\n[Shot 1]\n" + (screen or text)
        return _surface_front(source, text, prompt, slots)

    def test_visibility_in_both_descriptions(self):
        for exclusion in ("It is fully occluded.", "A cloth completely hides the carton.",
                          "The carton is entirely blocked from view.", "商品被完全遮挡。",
                          "纸盒完全不可见。", "The object disappears behind a bag.",
                          "It is completely covered.", "Nothing of it is visible.",
                          "A towel obscures it.", "盒子移出画面。"):
            for raw, compiled in ((self.body+" "+exclusion, self.body),
                                  (self.body, self.body+" "+exclusion)):
                with self.subTest(raw=raw, compiled=compiled):
                    self.assertIsNone(self.run_case(raw, screen=compiled))
        for neutral in ("The carton remains fully visible.", "<d>It is fully occluded.</d>",
                        "The carton is lit by a lamp.", "Off-screen voice only.",
                        "The presenter is out of frame.", "The speaker is fully occluded.",
                        "人物不入镜。", "A cloth completely hides the chair."):
            self.assertEqual(self.run_case(self.body+" "+neutral), 6)

    def test_match(self):
        for kind in ("jar","bottle","case","tube","carton"):
            for name in ("Alder mint "+kind,kind+" of Alder"):
                text = self.body.replace("carton of Alder",name)
                self.assertEqual(self.run_case(text, self.header.replace("carton",kind)),6)

    def test_negative_and_dialogue(self):
        for text in ("<d>"+self.body+"</d>", "Never show this carton. "+self.body,
                     "Do not use the sixth picture. "+self.body, self.body+" Product hidden.",
                     self.body.replace("front","back"),self.body.replace("Alder","Rose"),
                     self.body.replace("carton","cup"), self.body+" "+self.body):
            self.assertIsNone(self.run_case(text),text)

    def test_ambiguity(self):
        for extra in ("<Picture 2>: another Alder carton.", "<Picture 6>: another item.",
                      "<Picture 7>: the front face of the single Elm jar."):
            self.assertIsNone(self.run_case(self.body,self.header+extra+"\n"))
        self.assertIsNone(self.run_case(self.body,screen="Empty desk."))
        self.assertIsNone(self.run_case(self.body,slots=(4,7)))

    def test_image_qualifiers_and_visibility(self):
        for q in ("with an actor", "including subtitles", "plus three people", "with a watermark",
                  "with a different item", "background only", "do not use", "with a face",
                  "showing a hand", "with a price sticker", "only in shot 1", "with two products"):
            self.assertIsNone(self.run_case(self.body, self.header.replace("carton.", "carton, "+q+".")), q)
        for q in ("net content 2kg", "net content 500 ml", "net content 1.5 L"):
            self.assertEqual(self.run_case(self.body, self.header.replace("carton.", "carton, "+q+".")), 6)
        for x in ("behind the camera", "completely out of frame", "fully occluded", "off-screen", "covered"):
            self.assertIsNone(self.run_case(self.body+" The carton is "+x+"."), x)
        self.assertIsNone(self.run_case(self.body, self.header+"  <Picture 5>: another Alder carton."))
        self.assertIsNone(self.run_case(self.body, self.header+"  <Picture 5>: the front face of the single Rose jar."))
