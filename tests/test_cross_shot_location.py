"""Public synthetic fixtures only."""
import json
import unittest

from ppc_workflow_nodes.parser import build_parser_result, identity_picture_ids
from ppc_workflow_nodes.fixed_text_nodes import _fixed_500042
from yunlu_nodes.shot_reference_scene_route import PPCShotReferenceSceneRoute


class CrossShotLocation(unittest.TestCase):
    def test_verified_action_and_audio_protect_against_conflicting_or_ambiguous_scope(self):
        from yunlu_nodes.shot_scene_conditions import narrow_explicit_shot
        source="[Shot 1] Cut to the spindle from <Picture 4>. Off-screen voiceover."
        body=source.split("]",1)[1]
        text=("subject_definitions:\nThe speaker uses <Picture 1>. Voice uses <Audio 1>.\n"
              "summary:\nA spindle from <Picture 2>.\n"
              "detailed_description:\nA spindle from <Picture 2>. <d>[Chinese]转。</d>\n"
              "overall_soundscape:\nQuiet motor sound.")
        visual={"prompt":text,"route_slot_1":2,"route_slot_2":4,"route_audio_slot_1":3}
        meta={"bindings":[{"original_slot":2,"roles":["speaker_identity"],"subject_ids":["1"]}],
              "speaker_units":[{"subject":"1"}]}
        accepted=narrow_explicit_shot(visual,source,body,meta)
        self.assertEqual([accepted["route_slot_1"],accepted["route_slot_2"],accepted["route_audio_slot_1"]],[4,0,3])
        self.assertIn("Voice uses <Audio 1>.",accepted["prompt"])
        self.assertIn("<d>[Chinese]转。</d>",accepted["prompt"])
        self.assertIn("Quiet motor sound.",accepted["prompt"])
        disputed=dict(visual,prompt=text.replace("A spindle from <Picture 2>.","Use <Picture 1> and <Picture 2>."))
        self.assertEqual(narrow_explicit_shot(disputed,source,body,meta),disputed)
        mixed=dict(visual,prompt=text.replace("The speaker uses <Picture 1>. Voice uses <Audio 1>.",
                                               "Use <Picture 1> together with <Audio 1>."))
        self.assertEqual(narrow_explicit_shot(mixed,source,body,meta),mixed)

    def test_exclusive_prop_role_is_occurrence_scoped(self):
        self.assertEqual(identity_picture_ids("<Subject 2> uses <Picture 3> and <Picture 4> for hands; <Picture 1> is registered only as the packaging."), [3,4])
        self.assertEqual(identity_picture_ids("<Subject 4> uses <Picture 5>. <Picture 2> is only for the character's outfit."),[5,2])
        self.assertEqual(identity_picture_ids("<Subject 3> uses <Picture 4>; <Picture 1> 仅作为道具。 Her face uses <Picture 1>."),[4,1])

    def test_same_presenter_returns_after_insert_then_changes_room(self):
        script="""subject_definitions:
<Subject 3> is the actor from <Picture 6>; <Picture 1> is registered only as the product packaging.
<Picture 2> is the studio interior reference.
<Picture 4> is the courtyard exterior reference.
detailed_description:
[Shot 1] <Picture 6> defines Subject 3 next to a desk in <Picture 2>.
[Shot 2] Close view of the product from <Picture 1>.
[Shot 3] Show <Picture 5> as the sole image source. Display the original image.
[Shot 4] <Picture 6> defines Subject 3 at the desk.
[Shot 5] <Picture 6> defines Subject 3 in <Picture 4>.
[Shot 6] Subject 3 from <Picture 6> smiles."""
        source=build_parser_result(json.dumps(dict(prompt=script,images=list(range(1,7)),audios=[],videos=[])), True)
        self.assertEqual(source["identity_banks"],{"3":[6]})
        plan={"schema":"rh-native-plan-v1","segments":[{"shot":i,"source_blocks":[]} for i in range(6)]}
        raw,_,err=_fixed_500042(json.dumps(plan),json.dumps(source),True)
        self.assertFalse(err,raw)
        scenes=[]
        for i,segment in enumerate(json.loads(raw)["segments"]):
            slots=[[6,2],[1],[5],[6],[6,4],[6]][i]
            visual=dict(prompt="detailed_description:\n[Shot 1]\nA quiet action.",route_audio_slot_1=0)
            visual.update({f"route_slot_{k}":v for k,v in enumerate(slots,1)})
            segment.update(visual_only=True,segment_index=i)
            bound=json.loads(PPCShotReferenceSceneRoute().apply(json.dumps(visual),script,json.dumps(segment),"false,false,false,false,false,false,true,true,true",True)[0])
            if i==2: self.assertEqual(bound["authored_insert_slot"],5)
            scenes.append(bound["scene_condition_slot"])
        self.assertEqual(scenes,[2,0,0,2,4,4])

        # The native planner can provide all images even though its prompt uses
        # only one foreground image at this cut. Keep its original local numbering.
        segment=json.loads(raw)["segments"][3]
        segment.update(visual_only=True,segment_index=3)
        pool=segment["original_slots"]
        def apply(pool_prompt):
            visual={"prompt":"detailed_description:\n[Shot 1]\n"+pool_prompt}
            visual.update({f"route_slot_{j}":v for j,v in enumerate(pool,1)})
            return json.loads(PPCShotReferenceSceneRoute().apply(json.dumps(visual),script,json.dumps(segment),
                              "false,false,false,false,false,false,true,true,true",True)[0])
        actor=pool.index(6)+1
        # Include an unused rival location, matching the full-inventory behavior.
        if 4 not in pool:
            pool.append(4)
            segment["bindings"].append({"original_slot":4,"roles":["declared_reference"]})
        self.assertEqual(apply(f"The presenter from <Picture {actor}> sits.")["scene_condition_slot"],2)
        rival=pool.index(4)+1
        self.assertEqual(apply(f"The presenter uses <Picture {rival}> as an unspecified reference.")["scene_condition_slot"],0)
