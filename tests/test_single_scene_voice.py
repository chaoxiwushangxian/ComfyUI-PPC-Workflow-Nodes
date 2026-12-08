import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from ppc_workflow_nodes.single_scene_voice import PPCSingleSceneVoiceRoute


class Node:
    def out(self, index):
        return ["fake-node", index]


class Graph:
    def __init__(self):
        self.nodes = []

    def node(self, kind, **inputs):
        self.nodes.append((kind, inputs))
        return Node()

    def finalize(self):
        return self.nodes


class SingleSceneVoiceTest(unittest.TestCase):
    def setUp(self):
        module = ModuleType("comfy_execution.graph_utils")
        module.GraphBuilder = Graph
        module.is_link = lambda value: isinstance(value, list) and len(value) == 2
        patcher = patch.dict(sys.modules, {module.__name__: module})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.node = PPCSingleSceneVoiceRoute()

    def test_all_public_choices_select_only_the_expected_speaker(self):
        expected = {
            "小何（女声）": "zh_female_xiaohe_uranus_bigtts",
            "Vivi（女声）": "zh_female_vv_uranus_bigtts",
            "云舟（男声）": "zh_male_m191_uranus_bigtts",
            "小天（男声）": "zh_male_taocheng_uranus_bigtts",
        }
        self.assertEqual(self.node.INPUT_TYPES()["optional"]["preset_voice"][0], list(expected))
        for label, speaker in expected.items():
            with self.subTest(voice=label):
                (kind, inputs), = self.node.route("原台词", True, preset_voice=label)["expand"]
                self.assertEqual(kind, "RH_BytedanceDoubaoSeedTts20")
                self.assertEqual(inputs["text"], "原台词")
                self.assertEqual(inputs["speaker"], speaker)

    def test_existing_graphs_keep_default_and_reference_branches(self):
        (_, inputs), = self.node.route("原台词", True)["expand"]
        self.assertEqual(inputs["speaker"], "zh_female_xiaohe_uranus_bigtts")
        nodes = self.node.route("原台词", False, ["upload", 0], "云舟（男声）")["expand"]
        self.assertIn("IndexTTS2BaseNode", [kind for kind, _ in nodes])
        self.assertNotIn("RH_BytedanceDoubaoSeedTts20", [kind for kind, _ in nodes])

    def test_rejects_unknown_preset_or_missing_requested_reference(self):
        with self.assertRaisesRegex(ValueError, "配音音色"):
            self.node.route("原台词", True, preset_voice="unknown")
        with self.assertRaisesRegex(ValueError, "参考录音"):
            self.node.route("原台词", False)
