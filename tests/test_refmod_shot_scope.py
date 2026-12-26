import base64
import hashlib
import json
import re
import unittest
from unittest.mock import patch

from ppc_workflow_nodes import NODE_CLASS_MAPPINGS as nodes
from ppc_workflow_nodes import refmod_consumer as mod

try:
    import torch
except ImportError:
    torch = None

OLD = nodes["PPCRefModPersonReuseV1"]
NEW = nodes["PPCRefModShotScopeV1"]


def fixture():
    labels = ["<Picture 1>: scene reference for [Shot 1, Shot 3]",
              "<Picture 2>: scene reference for [Shot 2, Shot 4]",
              "<Picture 3>: object reference for [Shot 2]"]
    authored = list(labels)
    segs = []
    for i in range(4):
        body = f"Setting: outdoor view <Picture {1+i%2}>.\n"
        if i == 1:
            body += "She holds a blue box from <Picture 3>. Lower it at the end.\n"
        body += f"<Subject 1> <d>Line {i}</d>"
        segs.append(dict(shot=i, prompt=body, source_blocks=[i],
                         declared_subjects=["1"], model_frames=65))
        authored.append(f"[Shot {i+1}]\n{body}")
    args = dict(unique_id="1", idenode_loop_guard="3.1", use_character=True, use_product=False,
                width=672, height=1216, window_count=4, clip=None, audio_vae=None, vae=object(),
                character_transport="base64", character_file="", authored_prompt="\n".join(authored))
    for role in ("character", "product"):
        data = role.encode() + b"fixture"
        args[role + "_bytes"] = len(data)
        args[role + "_base64"] = base64.b64encode(data).decode()
        args[role + "_sha256"] = hashlib.sha256(data).hexdigest()
    for k in range(1, 4):
        img = torch.full((1, 128, 128, 3), k / 4)
        args[f"user_image_{k}"] = img
        if k <= 2:
            args[f"scene_image_{k}"] = img.clone()
    return args, segs


def capture(node, args, segs):
    result = []

    def sink(**kw):
        names = json.loads(kw["input_bindings_json"])
        pictures = [names[k]["sha256"] for k in sorted(names) if k.startswith("image_")]
        result.append((kw["generation_prompt"], pictures))
        return {"positive": [("test", {})]}

    with torch.no_grad(), patch.object(mod, "_maxapi_safe_bundle", sink), \
            patch.object(mod, "_dual_safe_bundle", sink), \
            patch("ppc_workflow_nodes.rejection.host_execution_blocker", return_value=object):
        out, edges = node().run(plan_json=json.dumps(dict(count=len(segs), segments=segs)), **args)
        assert len(result) == len(segs), out.get("error")
    return result, edges


class TestShotScope(unittest.TestCase):
    def test_ports(self):
        self.assertEqual(OLD.INPUT_TYPES(), NEW.INPUT_TYPES())
        for attr in ("RETURN_NAMES", "RETURN_TYPES", "FUNCTION"):
            self.assertEqual(getattr(OLD, attr), getattr(NEW, attr))

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_preserves_source_images_dialogue_and_timing(self):
        args, segs = fixture()
        old, a = capture(OLD, args, segs)
        new, b = capture(NEW, args, segs)
        self.assertEqual(a, b)
        for i, (prompt, refs) in enumerate(new):
            self.assertEqual(refs, ([old[i][1][2]] if i == 1 else []) + [old[i][1][-1]])
            self.assertEqual(re.findall(r"<d>.*?</d>", prompt), [f"<d>Line {i}</d>"])
            self.assertEqual("双手保持空着" in prompt, i != 1)
            self.assertIn(f"Setting: outdoor view <Picture {len(refs)}>.", prompt)
        self.assertIn("holds a blue box from <Picture 1>. Lower it at the end.", new[1][0])

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_fallback_is_atomic(self):
        for mode in ("wrong_image", "no_action", "multiple", "only_said", "dual", "compare",
                     "all_shots", "same", "negated", "raw", "merged", "near", "duplicate",
                     "conflict", "new_actor", "spoken_ref", "unknown", "setting", "no_body"):
            with self.subTest(mode=mode):
                args, segs = fixture()
                if mode == "wrong_image":
                    args["scene_image_2"] = args["user_image_3"]
                elif mode == "near":
                    args["scene_image_1"][0, 0, 0, 0] += 1e-6
                elif mode == "duplicate":
                    args["user_image_3"] = args["user_image_2"]
                elif mode == "dual":
                    args["use_product"] = True
                elif mode == "multiple":
                    segs[1]["declared_subjects"].append("2")
                elif mode == "raw":
                    segs[2]["raw_passthrough"] = True
                elif mode == "merged":
                    segs[2]["source_blocks"] = [1, 2]
                elif mode == "only_said":
                    segs[1]["prompt"] = "Setting: view <Picture 2>.\n<d>Holds <Picture 3>.</d>"
                elif mode in ("all_shots", "same", "unknown", "conflict", "no_body"):
                    args["authored_prompt"] += dict(all_shots=" all shots", same=" same room",
                        unknown=" <Picture 4>", conflict="\n<Picture 2>: scene reference for [Shot 1]",
                        no_body="\n[Shot 5]")[mode]
                elif mode in ("no_action", "negated"):
                    segs[1]["prompt"] = segs[1]["prompt"].replace("holds",
                        "never holds" if mode == "negated" else "sees")
                else:
                    segs[2]["prompt"] += dict(compare=" and <Picture 2>", new_actor=" <Subject 2>",
                        spoken_ref=" <d><Picture 1></d>", setting="\nSetting: again.")[mode]
                self.assertEqual(capture(NEW, args, segs), capture(OLD, args, segs))
