import json
import unittest
from ppc_workflow_nodes.adapter import build_adapter_result
from ppc_workflow_nodes.parser import build_parser_result
from ppc_workflow_nodes.measured_clock import build_duration_plan
from ppc_workflow_nodes.minimum_delivery import PPCTerminalMinimumDelivery
from ppc_workflow_nodes.fixed_text_nodes import _fixed_409612, _fixed_414013, _fixed_414017, _fixed_500042, _fixed_500044, _fixed_762001
from yunlu_nodes.submitted_take_plan import PPCSubmittedTakePlan, stamp


def request(slot,actions,seconds,environment,direction='One continuous take.', *, planner=build_duration_plan):
    source=("subject_definitions:\nsummary:\n"+direction+" "+environment+
            f" with <Picture {slot}> as the single setting.\ndetailed_description:\n"+
            "\n".join(f"[Shot {i}] {action}" for i,action in enumerate(actions,1))+
            "\noverall_soundscape:\nOnly the natural room ambience.\nnon_diegetic_music:\nNone.")
    flags=",".join(str(n!=slot).lower() for n in range(1,10))+"|true,true,true|true,true,true|"+str(seconds)
    env=build_adapter_result(source,flags)
    parsed=build_parser_result(env["parser_input"])
    native=planner(json.dumps(parsed),json.dumps(dict(selected_seconds=seconds)))
    for native_node in (_fixed_500042,_fixed_500044):
        payload=native_node(json.dumps(native),json.dumps(parsed))
        native=json.loads(payload[0])
        assert 'segments' in native, payload
    return native,env


class RuntimeCases(unittest.TestCase):
    def test_native_silent_shot_projects_only_confirmed_hold_directive(self):
        from ppc_workflow_nodes.auto_duration_plan import build_without_voice_plan
        for separator in (" ", "\n"):
            with self.subTest(separator=separator):
                actions = ["Show the table.", "本镜无对白，停留 2 秒。" + separator + "Keep the room empty."]
                _, env = request(3, actions, 4, "Room.")
                parsed = json.dumps(build_parser_result(env["parser_input"]))
                for hold_frames in (48, 56):
                    options = {"selected_seconds": 4, "estimated_frames": [56, 56], "estimated_windows": [
                        {"shot": 0, "source_blocks": [], "frames": 56},
                        {"shot": 1, "source_blocks": [], "frames": 56,
                         "authored_visual_delivery_frames": hold_frames},
                    ]}
                    native = build_without_voice_plan(parsed, json.dumps(options))
                    for runner in (_fixed_500042, _fixed_500044):
                        payload, _, failed = runner(json.dumps(native), parsed)
                        self.assertFalse(failed, payload)
                        native = json.loads(payload)
                    shot = native["segments"][1]
                    self.assertEqual((shot["model_frames"], shot["keep_count"]), (56, hold_frames))
                    self.assertIn("Keep the room empty.", shot["prompt"])
                    self.assertEqual("本镜无对白" in shot["prompt"], hold_frames != 48)
                    self.assertEqual("Hold the described action without speech." in shot["prompt"], hold_frames == 48)

    def test_inline_silent_hold_before_action_in_grouped_prompt(self):
        for timing in ("At 00:02.000, ", "From 00:02.000 to 00:04.000, "):
            for separator in (" ", "\n"):
                first = "At 00:00.000, " if timing.startswith("At") else "From 00:00.000 to 00:02.000, "
                actions = [first + "Show the table.",
                           timing + "本镜无对白，停留 2 秒。" + separator + "Keep the room empty."]
                native, env = request(3, actions, 4, "Room.", "Hard cuts.")
                native["segments"][1]["authored_visual_delivery_frames"] = 48
                raw, active = PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(env),
                    True, True, "自定义时长", True, True, 4)
                self.assertTrue(active)
                take, = json.loads(raw)["segments"]
                self.assertNotIn("本镜无对白", take["prompt"])
                self.assertIn("Keep the room empty.", take["prompt"])
                self.assertEqual(take["local_cut_frames"], [0,48])

    def test_unsplittable_ranges_report_native_fallback_cut_shifts(self):
        bounds = [0, 3, 6, 9, 21]
        actions = [f"From 00:{a:06.3f} to 00:{b:06.3f}, Show the table."
                   for a, b in zip(bounds, bounds[1:])]
        native, env = request(3, actions, 21, "Restaurant.", "Hard cuts.")
        for mode in ("自动时长", "自定义时长"):
            with self.subTest(mode=mode):
                packed, grouped = PPCSubmittedTakePlan().apply(
                    json.dumps(native), json.dumps(env), True, True, mode, True)
                self.assertFalse(grouped)
                fallback = json.loads(packed)
                diagnostic = fallback.pop("submitted_cut_diagnostic")
                self.assertEqual(fallback, native)
                self.assertEqual(diagnostic["fps"], 24)
                self.assertEqual(diagnostic["reason"], "no_safe_duration_cut")
                self.assertEqual(diagnostic["suggested_cut"], {
                    "before_shot": 4, "from_frame": 216, "to_frame": 240, "take_frames": [240, 264]})
                self.assertIn("第4镜", diagnostic["message"])
                self.assertIn("第4镜计划在第15.5秒开始，原稿是第9秒", diagnostic["message"])
                self.assertEqual(diagnostic["fallback_cut_shifts"], [
                    {"shot": 2, "authored_frame": 72, "fallback_frame": 124, "delta_frames": 52},
                    {"shot": 3, "authored_frame": 144, "fallback_frame": 248, "delta_frames": 104},
                    {"shot": 4, "authored_frame": 216, "fallback_frame": 372, "delta_frames": 156},
                ])

    def test_silent_cut_edit_avoids_shortening_the_briefest_shot(self):
        from yunlu_nodes.submitted_cut_plan import silent_cut_edit
        self.assertIsNone(silent_cut_edit([0, 230, 250, 481]))
        self.assertIsNone(silent_cut_edit([0, 40, 90, 980]))

    def test_unsplittable_long_silent_clock_suggests_a_single_boundary_edit(self):
        bounds = [0, 18, 27, 42]
        actions = [f"From 00:{a:06.3f} to 00:{b:06.3f}, Show the table."
                   for a, b in zip(bounds, bounds[1:])]
        native, env = request(3, actions, 30, "Restaurant.", "Hard cuts.")
        packed, grouped = PPCSubmittedTakePlan().apply(
            json.dumps(native), json.dumps(env), True, True, "自动时长", True)
        self.assertFalse(grouped)
        fallback = json.loads(packed)
        diagnostic = fallback.pop("submitted_cut_diagnostic")
        self.assertEqual(fallback, native)
        self.assertEqual(diagnostic["suggested_cut"], {
            "before_shot": 2, "from_frame": 432, "to_frame": 408, "take_frames": [408, 240, 360]})
        self.assertIn("3个10至20秒", diagnostic["message"])

        actions[0] = actions[0].replace("00:18.000", "00:17.000")
        actions[1] = actions[1].replace("00:18.000", "00:17.000")
        corrected, corrected_env = request(3, actions, 30, "Restaurant.", "Hard cuts.")
        packed, grouped = PPCSubmittedTakePlan().apply(
            json.dumps(corrected), json.dumps(corrected_env), True, True, "自动时长", True)
        self.assertTrue(grouped)
        self.assertEqual([segment["keep_count"] for segment in json.loads(packed)["segments"]],
                         [408, 240, 360])

    def test_cut_suggestion_keeps_global_sound_clock_locked(self):
        actions = ["From 00:00.000 to 00:18.000, Show the door.",
                   "From 00:18.000 to 00:27.000, Show the table.",
                   "From 00:27.000 to 00:42.000, Show the window."]
        native, env = request(3, actions, 30, "At 00:18.000, ring the doorbell.", "Hard cuts.")
        packed, grouped = PPCSubmittedTakePlan().apply(
            json.dumps(native), json.dumps(env), True, True, "自动时长", True)
        self.assertFalse(grouped)
        self.assertNotIn("suggested_cut", json.loads(packed)["submitted_cut_diagnostic"])

    def test_authored_hold_checks_decoded_and_merged_frame_counts(self):
        segment = dict(segment_index=0, native_audio=True, model_frames=56, delivered_frames=48,
                       source_blocks=[], original_slots=[3], text="", output_start=0)
        plan = dict(count=1, mode="with_voice", max_seconds=20, segments=[segment])
        for count in (47, 48, 49, 56):
            with self.subTest(count=count):
                measured = json.dumps([count, count / 24, 32000])
                segment["authored_visual_delivery_frames"] = 48
                record, _, failed = _fixed_414013(measured, json.dumps(segment))
                self.assertEqual(failed, count != 48)
                if failed:
                    self.assertIn("authored_visual_frame_mismatch", record)
                retained = dict(segment_index=0, output_start=0, source_blocks=[], original_slots=[3],
                                text="", retained_count=count, decoded_count=count, keep_count=count, keep_start=0)
                state = dict(paths=["output/selflift_auto_segment_hold.mp4"], records=[retained])
                result, _, failed = _fixed_414017(json.dumps(state), json.dumps(plan))
                self.assertEqual(failed, count != 48)
                if failed:
                    self.assertIn("authored_visual_frame_mismatch", result)
                del segment["authored_visual_delivery_frames"]
                self.assertEqual(_fixed_414013(measured, json.dumps(segment))[2], count == 56)

    def test_two_explicit_ranges_keep_clock_one_frame_past_twenty_seconds(self):
        actions = ["From 00:00.000 to 00:10.000, Show the table.",
                   "From 00:10.000 to 00:20.042, Show the window."]
        native, envelope = request(2, actions, 20.042, "Restaurant.", "Hard cuts.")
        for mode in ("自动时长", "自定义时长"):
            with self.subTest(mode=mode):
                packed, active = PPCSubmittedTakePlan().apply(
                    json.dumps(native), json.dumps(envelope), True, True, mode, True)
                self.assertTrue(active)
                plan = json.loads(packed)
                self.assertEqual(plan["output_frames"], 481)
                self.assertEqual([s["keep_count"] for s in plan["segments"]], [240, 241])
                self.assertEqual([s["slot_1"] for s in plan["segments"]], [2, 2])
                self.assertEqual([s["output_start"] for s in plan["segments"]], [0, 240])

    def test_short_explicit_ranges_keep_their_clock_before_padding(self):
        actions = ["From 00:00.000 to 00:02.000, Show the table.",
                   "From 00:02.000 to 00:04.000, Show the window."]
        native, env = request(1, actions, 5, "Indoor room.", direction="Hard cuts.")
        for mode in ("自动时长", "自定义时长"):
            with self.subTest(mode=mode):
                packed, grouped = PPCSubmittedTakePlan().apply(
                    json.dumps(native), json.dumps(env), enabled=True,
                    group_authored_cuts=True, duration_mode=mode,
                    emit_authored_windows=True, unclamped_custom_seconds=4)
                self.assertTrue(grouped)
                content, = json.loads(packed)["segments"]
                self.assertEqual(content["local_cut_frames"], [0, 48])
                self.assertEqual(content["keep_count"], 96)
                padded, = PPCTerminalMinimumDelivery().run(packed)
                final, = json.loads(padded)["segments"]
                self.assertEqual(final["keep_count"], 120)
                self.assertEqual(final["authored_shot_windows"][-1]["end"], 120)
                self.assertIn("From 4.000s", final["prompt"])
                self.assertIn("closed. Add no speech.", final["prompt"])

    def probe(self,native,env):
        return PPCSubmittedTakePlan().apply(json.dumps(native),json.dumps(env),True)

    def test_sub_five_custom_group_keeps_content_clock_until_tail_is_added(self):
        native, env = request(4, ["A kite lifts.", "It passes the tree."], 5, "Park", "A film.")
        group = PPCSubmittedTakePlan().apply
        grouped, active = group(
            json.dumps(native), json.dumps(env), True, True, "自定义时长", True, True, 4)
        self.assertTrue(active)
        content, = json.loads(grouped)["segments"]
        self.assertEqual(content["keep_count"], 96)
        self.assertEqual(content["authored_shot_windows"][-1]["end"], 96)
        padded, = PPCTerminalMinimumDelivery().run(grouped)
        segment, = json.loads(padded)["segments"]
        self.assertEqual(segment["local_cut_frames"], content["local_cut_frames"])
        self.assertEqual(segment["original_slots"], content["original_slots"])
        self.assertEqual((segment["keep_count"],segment["delivered_frames"]), (120,120))
        self.assertEqual(segment["measured_seconds"], 5.0)
        self.assertEqual(segment["authored_shot_windows"][-1]["end"], 120)
        self.assertIn("From 4.000s", segment["prompt"])
        self.assertIn("closed. Add no speech.", segment["prompt"])
    def test_new_writing_and_sparse_images(self):
        for slot,actions,seconds,setting in [
            (4,["The copper kettle begins to fog.","Beads of steam roll down its lid."],10,"Rainy kitchen"),
            (7,["A red blossom opens.","A bee lands.","Pollen drops.","The bee lifts off."],18,"Sunlit conservatory")]:
            native,env=request(slot,actions,seconds,setting)
            text,active=self.probe(native,env)
            self.assertTrue(active)
            p=json.loads(text)
            self.assertEqual(p['count'],1)
            self.assertEqual(sum(s['keep_count'] for s in p['segments']),native['output_frames'])
            found=[]
            for i,s in enumerate(p['segments']):
                self.assertIn(setting,s['prompt'])
                self.assertIn('<Picture 1>',s['prompt'])
                self.assertIn('natural room ambience',s['prompt'])
                self.assertEqual(s['slot_1'],slot)
                self.assertEqual(s['delivered_frames'],s['keep_count'])
                count=s['keep_count']
                receipt,_,error=_fixed_414013(json.dumps([count,count/24,32000]),json.dumps(s))
                self.assertFalse(error,receipt)
                self.assertEqual(json.loads(receipt)["model_frames"],s["model_frames"])
                self.assertFalse(s.get('raw_passthrough'))
                self.assertTrue(s['visual_only'])
                found.extend(s['authored_shot_indices'])
                # Pass through the actual loop's segment extractor.
                actual=_fixed_409612(str(i),text)
                result=json.loads(actual[0]) if isinstance(actual,tuple) else json.loads(actual)
                self.assertEqual(result['prompt'],s['prompt'])
                for j in s['authored_shot_indices']:self.assertIn(actions[j],s['prompt'])
            self.assertEqual(found,list(range(len(actions))))

    def test_long_uninterrupted_take_keeps_native_continuity_path(self):
        for duration in (26,30):
            plan,env=request(7,["A flower opens.","A bee lands.","Pollen drops.","The bee lifts off."],
                             duration,"Sunlit conservatory")
            payload=json.dumps(plan)
            for authored_cuts in (False, True):
                with self.subTest(duration=duration, authored_cuts=authored_cuts):
                    result = PPCSubmittedTakePlan().apply(
                        payload, json.dumps(env), True, authored_cuts, "自定义时长", True)
                    self.assertEqual(result, (payload, False))

    def test_twenty_second_continuous_take_can_use_one_render(self):
        plan, envelope = request(7, ["A flower opens.", "A bee lands."], 20, "Garden")
        result, active = self.probe(plan, envelope)
        self.assertTrue(active)
        grouped = json.loads(result)
        self.assertEqual(grouped["count"], 1)
        self.assertEqual(grouped["segments"][0]["keep_count"], plan["output_frames"])

    def test_custom_continuous_take_uses_requested_delivery_frames(self):
        node = PPCSubmittedTakePlan()
        for seconds, target in ((13, 312), (20, 480), (20.02, 480), (20.021, 481)):
            with self.subTest(seconds=seconds):
                native, envelope = request(
                    7, ["A flower opens.", "A bee lands."], seconds, "Garden")
                raw = json.dumps(native)
                result, grouped = node.apply(raw, json.dumps(envelope), True, True, "自定义时长")
                if target > 480:
                    self.assertEqual((result, grouped), (raw, False))
                    continue
                self.assertTrue(grouped)
                plan = json.loads(result)
                take, = plan["segments"]
                self.assertEqual((plan["output_frames"], take["keep_count"], take["delivered_frames"]),
                                 (target, target, target))
                self.assertEqual(plan["actual_seconds"], target / 24)
                original_cut = native["segments"][1]["output_start"]
                self.assertIn(f"[Shot 2] At {stamp(original_cut)},", take["prompt"])
                self.assertIn("A bee lands.", take["prompt"])
                self.assertEqual(take["original_slots"], [7])

    def test_automatic_continuous_take_uses_delivery_clock_not_custom_widget(self):
        plan, envelope = request(7, ["A flower opens.", "A bee lands."], 20, "Garden")
        # Set the conformed delivery clock independently of the native sample grid.
        last = plan["segments"][-1]
        last["keep_count"] = 480 - last["output_start"]
        plan["output_frames"] = 480
        native = json.dumps(plan)
        request_with_old_custom_value = json.dumps(dict(envelope, selected_seconds=30))
        node = PPCSubmittedTakePlan()
        grouped, active = node.apply(native, request_with_old_custom_value, True, True, "自动时长")
        self.assertTrue(active)
        only_take, = json.loads(grouped)["segments"]
        self.assertEqual(only_take["keep_count"], 480)
        self.assertEqual(node.apply(native, request_with_old_custom_value, True, True, "自定义时长"),
                         (native, False))

        last["keep_count"] += 1
        plan["output_frames"] += 1
        native = json.dumps(plan)
        inherited_widget = json.dumps(dict(envelope, selected_seconds=5))
        self.assertEqual(node.apply(native, inherited_widget, True, True, "自动时长"), (native, False))

    def test_continuous_shot_wording_keeps_one_take_contract(self):
        for wording in ("one continuous shot", "a single uninterrupted shot", "一镜到底"):
            plan,env=request(4,["A leaf falls.","The camera follows it."],26,"Garden",wording)
            raw=json.dumps(plan)
            self.assertEqual(PPCSubmittedTakePlan().apply(raw,json.dumps(env),True,True,"自定义时长"),(raw,False))
    def test_accounting_accepts_cropped_delivery_without_changing_sampling_grid(self):
        plan, envelope = request(4, ["A kite lifts.", "It passes the tree."], 13, "Park", "A film.")
        result, active = PPCSubmittedTakePlan().apply(
            json.dumps(plan), json.dumps(envelope), True, True, "自定义时长")
        self.assertTrue(active)
        segment, = json.loads(result)["segments"]
        self.assertEqual(segment["delivered_frames"], 312)
        self.assertEqual(segment["model_frames"], 328)
        measured = json.dumps([312, 13, 32000])
        receipt, _, error = _fixed_414013(measured, json.dumps(segment))
        self.assertFalse(error, receipt)
        self.assertEqual(json.loads(receipt)["retained_count"], 312)
        self.assertEqual(json.loads(receipt)["model_frames"], 328)
        del segment["delivered_frames"]
        receipt, _, error = _fixed_414013(measured, json.dumps(segment))
        self.assertTrue(error)
        self.assertIn("S42_DECODED_FRAME_COUNT", receipt)

    def test_unsafe_or_unresolved_returns_original_bytes(self):
        plan,env=request(3,['Water rises.','A leaf drifts.'],10,'Riverside')
        src=json.dumps(plan)
        self.assertEqual(PPCSubmittedTakePlan().apply(src,json.dumps(env)),(src,False))
        for flag in ('audios','videos'):
            data=json.loads(json.dumps(env));data['inventory'][flag]=[2]
            self.assertEqual(self.probe(plan,data),(src,False))
        for key in ('first_frame_enabled','guide_enabled','continuation','carry_image','authored_still'):
            p=json.loads(src);p['segments'][1][key]=True
            self.assertEqual(self.probe(p,env),(json.dumps(p),False))
        for changed in ('cut to the street','use original still as an insert','<d>[Chinese]好的</d>','首帧用原图'):
            data={**env,'source':env['source'].replace('A leaf drifts.',changed)}
            self.assertEqual(self.probe(plan,data),(src,False))
        self.assertEqual(self.probe(plan,{**env,'source':env['source'].replace('One continuous take.','')}),(src,False))
    def test_mismatched_current_source_and_different_compiled_scene_fail_closed(self):
        plan,env=request(6,['The cloth ripples.','A raindrop falls.'],12,'Lakeside')
        text=json.dumps(plan)
        self.assertEqual(self.probe(plan,{**env,'source':env['source'].replace('raindrop','snowflake')}),(text,False))
        plan['segments'][1]['prompt']=plan['segments'][1]['prompt'].replace('Lakeside','Cavern')
        self.assertEqual(self.probe(plan,env),(json.dumps(plan),False))

    def test_new_chinese_actions_keep_native_reference_and_sound_guards(self):
        plan,env=request(8,['热气贴着玻璃升起。','水珠滑过木桌边缘。'],14,'茶室')
        text,active=self.probe(plan,env)
        self.assertTrue(active)
        prompt=json.loads(text)['segments'][0]['prompt']
        for fragment in ['热气贴着玻璃升起。','水珠滑过木桌边缘。','Do not insert reference stills',
                         'Preserve requested ambience without inventing speech','Only the natural room ambience.']:
            self.assertIn(fragment,prompt)

class SameShotVoiceTurns(unittest.TestCase):
    def test_two_turns_keep_one_camera_and_separate_voice_bindings(self):
        source = """subject_definitions:
<Subject 1> (S1): The clerk from <Picture 1>. The voice timbre is from <Audio 1>.
<Subject 2> (S2): The guest from <Picture 2>. The voice timbre is from <Audio 2>.
summary:
A fixed two-shot at a counter.
detailed_description:
[Shot 1] The clerk looks at the guest.
<Subject 1> (S1) says: <d>[Chinese]请签收。</d>
The guest nods.
<Subject 2> (S2) says: <d>[Chinese]收到了。</d>
overall_soundscape:
Quiet room tone.
non_diegetic_music:
None."""
        env = build_adapter_result(source, "false,false,true,true,true,true,true,true,true|false,false,true|true,true,true|4")
        rows = [("请签收。", 1), ("收到了。", 2)]
        segments = [dict(shot=0, segment_index=i, original_slots=[1, 2], native_audio=True,
                         text=text, prompt="<d>[Chinese]"+text+"</d>", output_start=36*i,
                         keep_start=0, keep_count=36, model_frames=39, measured_seconds=1.2,
                         source_blocks=[i], speaker_units=[dict(source_block=i, subject=str(owner), voice=owner)])
                    for i, (text, owner) in enumerate(rows)]
        native = dict(schema="rh-native-plan-v1", mode="with_voice", count=2, output_frames=72, segments=segments)
        def plan(enabled=True):
            return PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(env), True, True, "自动时长",
                                                True, True, group_reference_voices=enabled)
        raw, active = plan()
        self.assertTrue(active)
        result = json.loads(PPCTerminalMinimumDelivery().run(raw, minimum_seconds=4)[0])
        group, = result["segments"]
        self.assertEqual(group["keep_count"], 96)
        self.assertEqual(group["source_blocks"], [0, 1])
        self.assertEqual(group["confirmed_group_voice_slots"], [1, 2])
        self.assertTrue(group["terminal_silent_tail_crop"])
        self.assertIn("The guest nods.", group["prompt"])
        self.assertNotIn("local_cut_frames", group)
        def custom(seconds):
            selected = dict(env, selected_seconds=seconds)
            return PPCSubmittedTakePlan().apply(json.dumps(native), json.dumps(selected), True, True,
                                                "自定义时长", True, True, group_reference_voices=True)
        fixed, active = custom(4)
        self.assertTrue(active)
        packed = json.loads(fixed)
        turn, = packed["segments"]
        self.assertEqual((packed["output_frames"], turn["keep_count"], turn["delivered_frames"]), (96, 96, 96))
        self.assertEqual(turn["terminal_voice_content_end_frame"], 72)
        self.assertEqual(turn["confirmed_group_voice_slots"], [1, 2])
        self.assertTrue(turn["protect_group_audio_crop"])
        self.assertTrue(turn["terminal_silent_tail_crop"])
        crop_text, _, crop_failed = _fixed_762001(json.dumps(turn), "{}")
        self.assertFalse(crop_failed, crop_text)
        crop = json.loads(crop_text)
        self.assertTrue(crop["crop_enabled"])
        self.assertEqual((crop["crop_start_frames"], crop["delivered_frames"], crop["delivered_seconds"]),
                         (0, 96, 4.0))
        self.assertFalse(_fixed_414013("[96,4.0,32000]", json.dumps(turn), "0.2-1.0,2.5-3.8")[2])
        rejected, _, failed = _fixed_414013("[96,4.0,32000]", json.dumps(turn), "0.2-1.0,2.5-4.1")
        self.assertTrue(failed)
        self.assertIn("grouped_speech_near_cut", rejected)
        self.assertIn("After the final assigned syllable", turn["prompt"])
        self.assertEqual(PPCTerminalMinimumDelivery().run(fixed, minimum_seconds=4)[0], fixed)
        self.assertFalse(custom(5)[1])
        self.assertFalse(plan(False)[1])
        segments[1]["continuation"] = True
        self.assertFalse(plan()[1])
        self.assertFalse(custom(4)[1])
