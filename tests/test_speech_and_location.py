"""Standalone synthetic check of pre-encode text. No live worker or private inputs."""
import hashlib
import re
import unittest
from unittest.mock import patch
from ppc_workflow_nodes import refmod_consumer as mod


class SpeechIsolation(unittest.TestCase):
    @staticmethod
    def capture(line,flag=None,held=False):
        values=dict(use_character=True,use_product=False,character_transport="base64",
                    character_file="",character_base64="YQ==",character_bytes=1,
                    character_sha256=hashlib.sha256(b"a").hexdigest(),
                    generation_prompt=line,width=512,height=512,length=39,
                    clip=None,vae=None,audio_vae=None)
        if flag is not None:
            values["separate_spoken_text"]=flag
        with patch("ppc_workflow_nodes.rejection.host_execution_blocker", return_value=object), patch.object(mod, "_maxapi_safe_bundle", side_effect=lambda **kw:kw):
            if held:
                from types import FunctionType
                def call():
                    return _vip_entry(authored_hold=True)
                return mod.invoke(FunctionType(call.__code__,mod.__dict__),values)["generation_prompt"]
            return mod.PPCRefModSingle().run(**values)[0]["generation_prompt"]

    def test_default_and_isolation(self):
        for node in (mod.PPCRefModSingle,mod.PPCRefModMultiWindow,mod.PPCRefModShotScopeV1):
            self.assertIs(node.INPUT_TYPES()["optional"]["separate_spoken_text"][1]["default"],False)
        for line in ["<d>[Chinese]圆形。</d>", "<d>[Chinese]圆。</d> <d>[Chinese]方。</d>"]:
            for held in [False,True]:
                old=self.capture(line,held=held)
                self.assertEqual(self.capture(line,False,held),old)
                self.assertIn("只说出提示词里",old)
                new=self.capture(line,True,held)
                self.assertNotIn("只说出提示词里",new)
                self.assertTrue(new.endswith(line))
                self.assertIn("specified objects" if held else "hands empty",new)
                self.assertEqual(re.findall(r"<d>.*?</d>",old),re.findall(r"<d>.*?</d>",new))
                self.assertEqual(old,self.capture(line,held=held))

    def test_other_audio(self):
        for line in ["Silent.", "<d>[English]Circle.</d>", "<d>[Chinese]</d>"]:
            self.assertEqual(self.capture(line,True),self.capture(line))

    def test_fixed_location(self):
        from copy import deepcopy
        s = "[Shot 1]\nFixed medium shot in <Picture 2>. A square.\n[Shot 2]\nSame medium shot in <Picture 2>. A square."
        windows=[dict(prompt="[Shot 1]\n"+row.split("\n")[1],original_slots=[2,1]) for row in s.split("[Shot ")[1:]]
        f=mod._fixed_location_from_pictures
        self.assertEqual(f(s, windows, {1:1,2:2}),2)
        for a in ("zoom","new angle","pan","切镜","换景","detail insert"):
            self.assertIsNone(f(s+"\n"+a,windows,{1:1,2:2}))
        for m in [{1:1},{1:2,2:1},{}]:
            self.assertIsNone(f(s,windows,m))
        for key,value in (("prompt","[Shot 2]\nFixed medium shot in <Picture 1>. A square."),("visual_only",True),
                          ("raw_passthrough",True),("original_slots",[1])):
            other=deepcopy(windows)
            other[1][key]=value
            self.assertIsNone(f(s,other,{1:1,2:2}))
        self.assertIs(mod.PPCRefModMultiWindow.INPUT_TYPES()["optional"]["respect_fixed_location"][1]["default"],False)
        self.assertNotIn("respect_fixed_location",mod.PPCRefModSingle.INPUT_TYPES()["optional"])

if __name__ == "__main__":
    unittest.main()
