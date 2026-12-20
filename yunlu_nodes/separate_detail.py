"""Recover only an automatic same-speaker detail dropped while scoping a setting."""
import json
import re

from .speaker_scene import keep_separate, _single_identity_line
from .shot_group_metadata import has_grouped_shots


def restore(original, scoped, result, source, metadata, inventory):
    try:
        out = json.loads(result)
        if out.get("crop_used") is not True or out.get("compose_scene_1") is not True:
            return result
        before, mid, meta = map(json.loads, (original, scoped, metadata))
        if (has_grouped_shots(meta) or meta.get("crop_is_suggestion_only") is not True
                or out.get("authored_insert_enabled") is not False
                or before.get("crop_used") is not True or mid.get("crop_used") is not True):
            return result
        actor, scene = meta["original_slots"]
        flags = inventory.lower().split(",")
        if (any(type(i) is not int or not 1 <= i <= 9 for i in (actor, scene, meta["crop_source"]))
                or actor == scene or actor != meta["crop_source"] or len(flags) != 9
                or any(flags[i - 1] not in ("false", "0") for i in (actor, scene))
                or out["scene_condition_slot"] != scene):
            return result
        subject, = meta["identity_subjects"]
        speaker, = meta["speaker_units"]
        block, = meta["source_blocks"]
        if speaker["source_block"] != block or len(meta["bindings"]) != 2:
            return result
        for j, slot in enumerate([actor, scene] + [0] * 7, 1):
            key = f"route_slot_{j}"
            crop = f"crop_{j}"
            if (type(before[key]) is not int or before[key] != slot
                    or before[crop] is not (j == 3) or mid[crop] is not False
                    or out[key] != (actor if j == 1 else 0)
                    or out[crop] is not False or out[f"compose_scene_{j}"] is not (j == 1)):
                return result
        if {k for k in before.keys() | mid.keys() if before.get(k) != mid.get(k)} != {"crop_3", "prompt"}:
            return result
        if any(before[k] != out.get(k) for k in before if k.startswith("route_audio_slot_")):
            return result
        line = (f"Additional <Picture 3> is a literal face-detail crop of the same <Subject {subject}>. "
                "Compare it with the original identity images only to preserve facial features. "
                "It is not a shot, keyframe, scene, costume or camera target. "
                "Never display the reference still or face card in the video.")
        broken = line.replace("<Picture 3>", "an unbound reference")
        text = mid["prompt"]
        if (before["prompt"].splitlines().count(line) != 1 or before["prompt"].count("<Picture 3>") != 1
                or text.splitlines().count(broken) != 1 or text.count("an unbound reference") != 1
                or broken not in re.sub(r"<d>.*?</d>", "", text, flags=re.S)):
            return result
        # Evaluate the existing actor/scene rules on the two unmodified inputs.
        # The delivered plan retains the original crop marker and the third image.
        if not keep_separate(source, meta, dict(mid, crop_used=False), (scene, [actor], None)):
            return result
        rebuilt = _single_identity_line(dict(mid, crop_3=True, prompt=text.replace(broken, line)), source, meta)
        dialogue = re.compile(r"<d>.*?</d>", re.S)
        if dialogue.findall(rebuilt["prompt"]) != dialogue.findall(before["prompt"]):
            return result
        final = dict(out, prompt=rebuilt["prompt"], crop_3=True, route_slot_2=scene,
                     compose_scene_1=False, scene_condition_slot=0)
        return json.dumps(final, ensure_ascii=False)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return result
