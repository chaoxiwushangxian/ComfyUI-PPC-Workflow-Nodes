import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ppc_workflow_nodes.single_scene_segments import (
    PPCSingleSceneAudioPlan,
    PPCSingleSceneFragment,
    PPCSingleSceneSegment,
)


class SingleSceneSegmentsTest(unittest.TestCase):
    def test_short_audio_keeps_prompt_and_original_samples(self):
        source = torch.full((1, 1, 24001), .1)
        timeline, count, complete = PPCSingleSceneAudioPlan().prepare({
            "sample_rate": 24000, "waveform": source,
        })
        segment, prompt, _ = PPCSingleSceneSegment().select(timeline, complete, 0, "原动作")
        self.assertEqual(count, 1)
        self.assertEqual(prompt, "原动作")
        self.assertEqual(segment["waveform"].shape[-1], 25000)
        self.assertTrue(torch.equal(segment["waveform"][..., :24001], source))
        self.assertEqual(torch.count_nonzero(segment["waveform"][..., 24001:]).item(), 0)

    def test_real_pause_aligns_both_segments_and_keeps_shared_scope(self):
        source = torch.full((1, 1, 22 * 24000), .1)
        source[..., 264000:282000] = 0
        timeline, count, complete = PPCSingleSceneAudioPlan().prepare({
            "sample_rate": 24000, "waveform": source,
        })
        first, opening, prefix1 = PPCSingleSceneSegment().select(timeline, complete, 0, "原动作")
        second, closing, prefix2 = PPCSingleSceneSegment().select(timeline, complete, 1, "原动作")
        self.assertEqual(count, 2)
        self.assertEqual(json.loads(timeline)["segments"][0]["end_frame"], 273)
        self.assertTrue(torch.equal(torch.cat([first["waveform"], second["waveform"]], dim=-1), source))
        self.assertIn("气口前", opening)
        self.assertIn("气口后的第一帧", closing)
        self.assertEqual(prefix1, prefix2)

    def test_no_safe_pause_gives_user_an_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "句号或停顿"):
            PPCSingleSceneAudioPlan().prepare({
                "sample_rate": 24000,
                "waveform": torch.full((1, 1, 20 * 24000), .1),
            })

    def test_fragment_inputs_are_exclusive_and_direct_frames_use_the_current_scope(self):
        scope_id = "1" * 32
        plan = json.dumps({"scope": scope_id, "count": 1, "segments": [
            {"index": 0, "start_frame": 0, "end_frame": 24},
        ]})
        images = object()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            scope = root / "vip_single_internal" / scope_id
            output = scope / "segment_00001.mp4"
            module = SimpleNamespace(get_temp_directory=lambda: str(root))
            with patch.dict(sys.modules, {"folder_paths": module}), patch(
                "ppc_workflow_nodes.single_scene_segments.write_scoped_video", return_value=output,
            ) as writer:
                node = PPCSingleSceneFragment()
                result, = node.append(plan, "[]", 0, images=images)
                writer.assert_called_once_with(scope, 0, images, 24)
                self.assertEqual(json.loads(result)[0]["path"], str(output))
                with self.assertRaisesRegex(ValueError, "画面帧或临时片段"):
                    node.append(plan, "[]", 0, filename=str(output), images=images)
                outside = root / "segment_00002.mp4"
                outside.touch()
                with self.assertRaisesRegex(ValueError, "临时目录"):
                    node.append(plan, "[]", 0, filename=str(outside))
