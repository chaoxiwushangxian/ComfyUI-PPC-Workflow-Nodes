import json
import unittest

from ppc_workflow_nodes.measured_clock import build_clock_windows


class MeasuredWindowSpeakerTests(unittest.TestCase):
    def test_joint_participant_changes_preserve_the_window_boundary(self):
        host = {"subject": "1", "voice": 1}
        guest = {"subject": "2", "voice": None}
        other_guest = {"subject": "3", "voice": None}
        participants = (None, [], [host, guest], [host, guest], [host, other_guest], None)
        rows = []
        for index, group in enumerate(participants):
            row = dict(host, source_block=index, shot=0, text=f"Line {index}.")
            if group is not None:
                row["participants"] = group
            rows.append(row)

        source = {"mode": "with_voice", "rows": rows,
                  "shots": [{"shot": 0, "visual_only": False, "source_blocks": list(range(len(rows)))}]}
        # The measurement timeline records the lead voice, not the full participant group.
        timeline = [{key: row[key] for key in ("source_block", "shot", "subject", "voice", "text")}
                    | {"seconds": 1.0} for row in rows]
        windows = build_clock_windows(json.dumps(timeline), json.dumps(source))["measured_windows"]
        self.assertEqual([window["source_blocks"] for window in windows], [[0, 1], [2, 3], [4], [5]])
