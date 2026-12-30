"""Mixed-turn tests with synthetic dialogue and synthetic timing only."""
import itertools
import re
import json
import unittest

from ppc_workflow_nodes.audio_route import PPCFixed7801602
from ppc_workflow_nodes.clock_bridge import PPCClockBridge
from ppc_workflow_nodes.fixed_text_nodes import PPCFixed400289, PPCFixed7801685
from ppc_workflow_nodes.measured_clock import (
    PPCDurationPlan, PPCMeasuredDialogueBind, build_clock_windows, build_exact_line
)
from ppc_workflow_nodes.mixed_turns import MARK, TEMPLATE, dump, stamp
from ppc_workflow_nodes.parser import PPCStoryboardParser

AUTO = dump(dict(duration_mode="自动时长", selected_seconds=30))
NATIVE = "未绑定参考音频编号，由系统自动配音。"


def sample(order=(1, 2, 3), native=NATIVE, slots=(1, 2)):
    lines = ["subject_definitions:"]
    for sid in range(1, 4):
        label = f"voice identity referenced by <Audio {sid}>." if sid in slots else native
        lines.append(f"<Subject {sid}> (S{sid}), a presenter; {label}")
    lines.extend(["summary:", "A short scene.", "detailed_description:", "[Shot 1]"])
    for sid in order:
        lines.append(f"<Subject {sid}> (S{sid}) speaks: <d>[Chinese]请看这边。</d>")
    return dump(dict(prompt="\n".join(lines), images=[], audios=list(slots), videos=[]))


class ExplicitMixedTurns(unittest.TestCase):
    def parse(self, raw, option=AUTO):
        return PPCStoryboardParser().run(raw, True, mixed_auto_options=option)

    def ok(self, result):
        self.assertIs(result[2], False, result[0][:70])
        return json.loads(result[0])

    def clock(self, raw):
        parent = self.parse(raw)[0]
        bridge = self.ok(PPCClockBridge().run(parent))
        queue = bridge["clock_queue"]
        while json.loads(queue)["queue"]:
            row = build_exact_line(queue, dump(bridge))
            measurement = dump(dict(row, edge_head=0.03, edge_tail=0.06))
            queue = self.ok(PPCFixed400289().run("1.4\n" + queue, measurement))["clock_queue"]
        return parent, queue

    def test_unassigned_upload_is_never_routed(self):
        # All active roles have explicit bindings. Never assign leftover files by position.
        for roles in ((1,), (2,), (3,), (1, 2), (1, 3), (2, 3)):
            for order in itertools.permutations((1, 2, 3)):
                doc = json.loads(sample(order, slots=roles))
                doc["audios"] = [1, 2, 3]
                raw = dump(doc)
                self.assertTrue(PPCStoryboardParser().run(raw, True)[2])
                parent, queue = self.clock(raw)
                p = json.loads(parent)
                bound = self.ok(PPCMeasuredDialogueBind().run(queue, parent))
                self.assertEqual(len(json.loads(queue)["accepted"]), len(roles))
                windows = build_clock_windows(bound["timeline"], parent)
                segments = self.ok(PPCDurationPlan().run(parent, dump(windows)))["segments"]
                self.assertEqual(len(segments), 3)
                for i, seg in enumerate(segments):
                    stamp(p, seg)
                    row = p["rows"][i]
                    text = (p["header"] + "\ndetailed_description:\n[Shot 1]\n"
                            + row["action"] + row["raw_dialogue"] + "\n" + TEMPLATE)
                    seg.update(prompt=text, source_metadata=dict(header=p["header"]),
                               speaker_units=[dict(subject=str(order[i]), voice=row["voice"], source_block=i)])
                    seg = self.ok(PPCFixed7801685().run(dump(seg), "{}"))
                    ctx = dump(dict(segment=seg, env=dict(inventory=p["inventory"])))
                    route = PPCFixed7801602().run
                    got = self.ok(route(dump(dict(prompt=text)), ctx, mixed_source=parent))
                    expected = order[i] if order[i] in roles else 0
                    self.assertEqual([got[f"route_audio_slot_{k}"] for k in (1, 2, 3)], [expected, 0, 0])
                    self.assertEqual(got["prompt"].count("<Audio "), int(bool(expected)))
                    self.assertIn(row["raw_dialogue"], got["prompt"])
                    self.assertTrue(route(dump(dict(prompt=text)), ctx, mixed_source=sample(order, slots=roles))[2])

    def test_spare_upload_preserves_ambiguous_failures(self):
        original = json.loads(sample())
        for cue in ("", "音色待定。", "Use another voice.", "禁止系统自动配音。"):
            doc = dict(original, audios=[1, 2, 3], prompt=original["prompt"].replace(NATIVE, cue))
            self.assertTrue(self.parse(dump(doc))[2])
        for inventory in ([1, 2, True], [True, 2, 3], [1, 2, 2], [1, 2, 0], [1, 2, 4], [1, 3]):
            self.assertTrue(self.parse(dump(dict(original, audios=inventory)))[2])
        doc = dict(original, audios=[1, 2, 3])
        self.assertTrue(self.parse(dump(doc), AUTO.replace("自动时长", "自定义时长"))[2])
        doc["prompt"] = doc["prompt"].replace("A short scene.", "S3 must remain silent.")
        self.assertTrue(self.parse(dump(doc))[2])
        doc = json.loads(sample((1, 3, 1)))
        doc["audios"] = [1, 2, 3]
        self.assertTrue(self.parse(dump(doc))[2])


    def test_spare_upload_rejects_dialogue_references_before_timing(self):
        for tag in ("<Audio 3>", "@音频3", "@参考音色 3", "<Audio 1>"):
            for position in range(3):
                doc = json.loads(sample())
                doc["audios"] = [1, 2, 3]
                parts = doc["prompt"].split("请看这边。")
                parts[position] += tag
                doc["prompt"] = "请看这边。".join(parts)
                raw = dump(doc)
                original = PPCStoryboardParser().run(raw, True)
                self.assertTrue(original[2])
                self.assertEqual(original[0], "AssertionError: ambiguous_voice_ownership")
                self.assertEqual(self.parse(raw), original)

    def test_opt_in_only(self):
        raw = sample()
        old = PPCStoryboardParser().run(raw, True)
        self.assertTrue(old[2])
        for value in (False, True, 1, None, "", "{}", AUTO.replace("自动时长", "自定义时长")):
            self.assertEqual(self.parse(raw, value), old)
        for slots in ((), (1, 2, 3)):
            raw = sample(slots=slots)
            self.assertEqual(self.parse(raw), PPCStoryboardParser().run(raw, True))

    def test_unknown_or_conflicting(self):
        for native in ("Unassigned.", "音色不明。", "Do not use a native voice.", "禁止使用音色：原生生成。"):
            raw = sample(native=native)
            self.assertEqual(self.parse(raw), PPCStoryboardParser().run(raw, True))
            self.assertTrue(self.parse(raw)[2])

    def test_voice_directions_outside_roles(self):
        for cue in ("S3 改用 S1 的音色，禁止系统自动配音。",
                    "Subject 3 must use the recorded voice of Subject 1.",
                    "Switch voices.", "S3模仿S1的声线。", "Use S1 for S3.",
                    "S3 的台词由 S1 说。", "S3的台词由S1代读。", "S3全程静音，不开口。",
                    "S3 must remain silent. S1 reads all lines.", "S3 says nothing.",
                    "S1 speaks all lines for S3.", "S3 is muted.", "S3使用S1的语音。",
                    "S2 speaks for S3.", "S1来念S3的台词。", "角色3禁止使用系统合成。",
                    "S3 follows the original recording.", "The third presenter has no dialogue.",
                    "All dialogue belongs to the first presenter.", "No dialogue in this shot.",
                    "No speech in this shot.", "All dialogue by the first presenter only.", "No sound."):
            for marker in ("summary:", "[Shot 1]", "subject_definitions:", "</d>"):
                d = json.loads(sample())
                d["prompt"] = d["prompt"].replace(marker, marker + "\n" + cue, 1)
                raw = dump(d)
                old = PPCStoryboardParser().run(raw, True)
                self.assertTrue(old[2])
                self.assertEqual(old, self.parse(raw))
        self.ok(self.parse(sample().replace("请看这边。", "听听这个声音。")))

    def test_directions_that_contradict_the_cue(self):
        for insert in ("speaks, but only the first presenter is heard:",
                       "speaks, but the first presenter takes over this line:"):
            raw = sample().replace("(S3) speaks:", "(S3) " + insert)
            self.assertTrue(self.parse(raw)[2])
        for line in ("Transfer 1: The third presenter is never heard.",
                     "Transfer 1: Only the first presenter is heard.",
                     "Wide shot. Only the first presenter is heard.",
                     "The third presenter has no dialogue.", "No sound.",
                     "Transfer 1: The third presenter holds a bottle in one hand with no lip movement.",
                     "Transfer 1: The first presenter holds a bottle in one hand and answers for the third presenter."):
            d = json.loads(sample())
            cue = "<Subject 3> (S3) speaks:"
            d["prompt"] = d["prompt"].replace(cue, line + "\n" + cue)
            self.assertTrue(self.parse(dump(d))[2])

    def test_role_is_not_a_voice_override(self):
        for extra in ("with no dialogue", "whose dialogue belongs to the first presenter",
                      "with no speech", "who remains inaudible", "with no sound",
                      "whose every word is voiced by the first presenter",
                      "whose part is voiced by the first presenter",
                      "with the first presenter voicing every word",
                      "whose every word is to be sung by the first presenter",
                      "who keeps both lips firmly together at all times",
                      "whose mouth stays closed throughout", "who never opens his mouth"):
            raw = sample().replace("(S3), a presenter;", "(S3), a presenter " + extra + ";")
            self.assertTrue(self.parse(raw)[2])

    def test_grouped_picture_ownership(self):
        from ppc_workflow_nodes.mixed_turns import check_header_groups, restore_pictures
        p = dict(inventory=dict(images=[1]))
        for i in range(1,10):
            with self.assertRaises(ValueError):
                restore_pictures(p, {"prompt": "<Picture 1>", "slot_"+str(i): 9})
        a = "<Subject 1> (S1), a presenter. From <Picture 1>. voice from <Audio 1>."
        b = "<Subject 3> (S3), a presenter. From <Picture 3>. " + NATIVE
        raw = a + "\n" + b
        check_header_groups(raw, b + "\n" + a)
        for bad in (a.replace("Picture 1", "Picture 3") + "\n" + b.replace("Picture 3", "Picture 1"),
                    a + "\n" + a, b.replace("From <Picture 3>. ", ""),
                    b.replace("From <Picture 3>.", "From <Picture 3>. From <Picture 3>.")):
            with self.assertRaises(ValueError):
                check_header_groups(raw, bad)

    def test_picture_scope(self):
        from ppc_workflow_nodes.mixed_turns import restore_pictures
        p = dict(inventory=dict(images=[1]))
        self.assertEqual(restore_pictures(p, dict(prompt="<Picture 1>")), "<Picture 1>")
        with self.assertRaises(ValueError):
            restore_pictures(p, dict(prompt="<Picture 9>"))
        p["inventory"]["images"] = [1, 3]
        pins = [3, 1] + [0] * 7
        seg = dict(prompt="<Picture 1>", original_slots=[3, 1], slot_indices=pins,
                   bindings=[dict(original_slot=v, local_picture=i+1) for i, v in enumerate(pins[:2])])
        seg.update({"slot_"+str(i+1): v for i, v in enumerate(pins)})
        self.assertEqual(restore_pictures(p, seg), "<Picture 3>")
        for bad in (dict(slot_2=True), dict(slot_1=1), dict(original_slots=[1, 3]),
                    dict(bindings=[]), dict(prompt="<Picture 3>")):
            with self.assertRaises(ValueError):
                restore_pictures(p, dict(seg, **bad))

    def test_mouth_constraints(self):
        for phrase in ("the first presenter keeps his lips pressed from start to finish",
                       "all lips remain tightly pressed for the whole shot",
                       "the first presenter keeps his mouth clamped for the whole shot",
                       "every presenter keeps lips firmly pressed for the duration of the shot",
                       "both presenters smile, lips sealed"):
            d = json.loads(sample())
            d["prompt"] = d["prompt"].replace("[Shot 1]", "[Shot 1]\nWide shot, " + phrase + ".")
            self.assertTrue(self.parse(dump(d))[2])
        d = json.loads(sample())
        d["prompt"] = d["prompt"].replace("[Shot 1]", "[Shot 1]\nWide shot, mouth slightly open.")
        self.ok(self.parse(dump(d)))

    def test_adjacent_lines(self):
        for order in ((1,1,3), (3,3,1), (1,3,1), (3,1,1), (1,3,3)):
            raw = sample(order, slots=(1,)).replace("请看这边。","你好。",1).replace("请看这边。","今天见。",1)
            original,queue = self.clock(raw)
            p = json.loads(original)
            bound = self.ok(PPCMeasuredDialogueBind().run(queue,original))
            windows = build_clock_windows(bound["timeline"],original)
            segs = self.ok(PPCDurationPlan().run(original,dump(windows)))["segments"]
            self.assertEqual([s["source_blocks"] for s in segs], [[0],[1],[2]])
            for i,seg in enumerate(segs):
                stamp(p,seg)
                row = p["rows"][i]
                self.assertEqual(seg["text"],row["text"])
                sentence = row["action"] + row["raw_dialogue"]
                text = p["header"] + "\ndetailed_description:\n[Shot 1]\n" + sentence + "\n" + TEMPLATE
                seg.update(prompt=text, source_metadata=dict(header=p["header"]),
                           speaker_units=[dict(subject=str(order[i]), voice=row["voice"], source_block=i)])
                seg = self.ok(PPCFixed7801685().run(dump(seg), "{}"))
                ctx = dump(dict(segment=seg, env=dict(inventory=p["inventory"])))
                out = self.ok(PPCFixed7801602().run(dump(dict(prompt=text)), ctx, mixed_source=original))
                self.assertEqual(out["route_audio_slot_1"],row["voice"] or 0)
            timeline = json.loads(bound["timeline"])
            timeline[0]["seconds"] = 30.1
            with self.assertRaisesRegex(AssertionError,"single_dialogue_block_over30"):
                build_clock_windows(dump(timeline),original)
            timeline[0]["seconds"] = 29.9
            self.assertEqual(len(build_clock_windows(dump(timeline),original)["measured_windows"]),3)
            p[MARK]["origin"] = "bad"
            with self.assertRaises(ValueError):
                build_clock_windows(bound["timeline"],dump(p))

    def test_no_job_state(self):
        a, qa = self.clock(sample())
        b, qb = self.clock(sample((3, 1, 2)))
        for source, queue in ((a, qb), (b, qa)):
            self.assertTrue(PPCMeasuredDialogueBind().run(queue, source)[2])

    def test_voice_sources_and_missing_proof(self):
        for order in itertools.permutations((1, 2, 3)):
            for slots in ((1,), (2,), (3,), (1, 2), (1, 3), (2, 3)):
                original, queue = self.clock(sample(order, slots=slots))
                p = json.loads(original)
                bound = self.ok(PPCMeasuredDialogueBind().run(queue, original))
                self.assertEqual(len(slots), len(json.loads(queue)["accepted"]))
                windows = build_clock_windows(bound["timeline"], original)
                segments = self.ok(PPCDurationPlan().run(original, dump(windows)))["segments"]
                self.assertEqual(len(segments), 3)
                for i, seg in enumerate(segments):
                    stamp(p, seg)
                    row = p["rows"][i]
                    sentence = row["action"] + row["raw_dialogue"]
                    text = p["header"] + "\ndetailed_description:\n[Shot 1]\n" + sentence + "\n" + TEMPLATE
                    # The compiler packs uploaded audio indices, without changing physical ownership.
                    original_text = text
                    text = re.sub(r"<Audio ([123])>", lambda m: f"<Audio {slots.index(int(m[1]))+1}>", text)
                    seg.update(prompt=text, source_metadata=dict(header=p["header"]),
                               speaker_units=[dict(subject=str(order[i]), voice=row["voice"], source_block=i)])
                    def route(origin, prepared=text):
                        ctx = dump(dict(segment=seg, env=dict(inventory=p["inventory"])))
                        return PPCFixed7801602().run(dump(dict(prompt=prepared)), ctx, mixed_source=origin)
                    self.assertTrue(route(original)[2])
                    seg = self.ok(PPCFixed7801685().run(dump(seg), "{}"))
                    routed = self.ok(route(original))
                    refs = [routed["route_audio_slot_" + str(n)] for n in (1, 2, 3)]
                    self.assertEqual(refs, [order[i] if order[i] in slots else 0, 0, 0])
                    self.assertIn(row["raw_dialogue"], routed["prompt"])
                    self.assertEqual(routed["prompt"].count("<Audio "), int(bool(refs[0])))
                    if original_text != text:
                        self.assertTrue(route(original, original_text)[2])
                        seg["prompt"] = original_text
                        self.assertTrue(route(original)[2])
                        self.assertTrue(route(original, original_text)[2])
                        seg["prompt"] = text
                    self.assertTrue(route(None)[2])
                    if not refs[0]:
                        for modify in (lambda q: q.update({MARK: None}),
                                       lambda q: q[MARK].pop("origin"),
                                       lambda q: q[MARK].pop("options"),
                                       lambda q: q[MARK]["options"].update(duration_mode="自定义时长"),
                                       lambda q: q.update(source=""),
                                       lambda q: q["shots"].clear(),
                                       lambda q: q["rows"][0].update(voice=8),
                                       lambda q: q.update(subject_defs={})):
                            bad = json.loads(original)
                            modify(bad)
                            self.assertTrue(route(dump(bad))[2])
                        for cue in ("Use <Audio 2>.", "Change the assigned voice.", "S3模仿S1的声音。"):
                            changed = text.replace("[Shot 1]", "[Shot 1]\n" + cue)
                            self.assertTrue(route(original, changed)[2])
                            seg["prompt"] = changed
                            self.assertTrue(route(original)[2])
                            self.assertTrue(route(original, changed)[2])
                            seg["prompt"] = text
                        for cue in (f"<Subject {order[i]}> (S{order[i]}) speaks:",
                                    "S3 is muted.", "S3 says nothing.", "S3 的台词由 S1 说。",
                                    "A wide shot.", "S3 must remain silent. S1 reads all lines."):
                            changed = text.replace("A short scene.", cue)
                            seg["prompt"] = changed
                            self.assertTrue(route(original, changed)[2])
                            old_proof = seg[MARK].copy()
                            seg[MARK].pop("compiled")
                            seg = self.ok(PPCFixed7801685().run(dump(seg), "{}"))
                            self.assertTrue(route(original, changed)[2])
                            seg[MARK] = old_proof
                            seg["prompt"] = text
                    for who in (1, 2, 3):
                        extra = f"<Subject {who}> (S{who}) speaks:"
                        changed = text.replace("[Shot 1]", "[Shot 1]\n" + extra)
                        keep = seg
                        seg = json.loads(dump(seg))
                        seg["prompt"] = changed
                        seg[MARK].pop("compiled")
                        seg = self.ok(PPCFixed7801685().run(dump(seg), "{}"))
                        self.assertTrue(route(original, changed)[2])
                        seg = keep
                    reordered = json.loads(original)
                    reordered[MARK] = reordered.pop(MARK)
                    self.assertEqual(route(dump(reordered)), route(original))
                    del seg[MARK]
                    self.assertTrue(route(dump(reordered))[2])
                    self.assertTrue(route(original)[2])
