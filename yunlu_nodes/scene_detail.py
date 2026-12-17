"""Keep a verified single-speaker detail reference when composing a backdrop."""
import json
import re

from .shot_group_metadata import has_grouped_shots


def restore_detail(original, routed, metadata, inventory):
    """Preserve the existing routing decision unless all ownership checks agree."""
    try:
        before, out, meta = map(json.loads, (original, routed, metadata))
        if before.get("crop_used") is not True or out.get("crop_used") is not True:
            return routed
        if has_grouped_shots(meta) or any(meta.get(k) for k in (
            "visual_only", "continuation", "guide_enabled", "carry_image",
            "first_frame_enabled", "last_frame_enabled", "raw_passthrough",
            "internal_split_origin", "authored_insert_windows", "boundary_image_inherit",
        )):
            return routed
        if out.get("authored_insert_enabled") or out.get("compose_scene_1") is not True:
            return routed
        actor = out["route_slot_1"]
        scene = out["scene_condition_slot"]
        flags = inventory.lower().split(",")
        if (type(actor) is not int or type(scene) is not int or actor == scene
                or len(flags) != 9 or meta["crop_source"] != actor
                or any(i not in range(1, 10) or flags[i-1] not in ("false", "0")
                       for i in (actor, scene))):
            return routed
        subject, = meta["identity_subjects"]
        speaker, = meta["speaker_units"]
        block, = meta["source_blocks"]
        if (not re.fullmatch("[1-9]", subject) or speaker["subject"] != subject
                or speaker["source_block"] != block or meta["subject_roles"][subject] != "person"):
            return routed
        binding, = [v for v in meta["bindings"] if v["original_slot"] == actor]
        if binding["role"] != "speaker_identity" or binding["subject_ids"] != [subject]:
            return routed
        slots = meta["original_slots"]
        slot = len(slots) + 1
        if (not 3 <= slot <= 9 or len(set(slots)) != len(slots)
                or actor not in slots or scene not in slots
                or binding["local_picture"] != slots.index(actor) + 1):
            return routed
        # A second foreground image can survive background composition.
        # Move only the authored detail tag and its flag into a verified gap.
        retained = [out[f"route_slot_{i}"] for i in range(1, 10) if out[f"route_slot_{i}"]]
        target = len(retained) + 1
        if 2 < target < slot and out.get(f"crop_{slot}") is True:
            if retained != [v for v in slots if v != scene] or retained[0] != actor:
                return routed
            for i in range(1, 10):
                if (before[f"crop_{i}"] is not (i == slot)
                        or out[f"crop_{i}"] is not (i == slot)
                        or before[f"route_slot_{i}"] != (slots[i-1] if i < slot else 0)
                        or out[f"route_slot_{i}"] != (retained[i-1] if i < target else 0)
                        or (i > 1 and out.get(f"compose_scene_{i}"))
                        or (i < target and flags[retained[i-1]-1] not in ("false", "0"))):
                    return routed
            if any(before.get(k) != out.get(k) for k in set(before) | set(out)
                   if k.startswith(("route_audio_slot_", "reference_audio_"))):
                return routed
            token = f"<Picture {slot}>"
            tag = f"Additional {token} is a literal face-detail crop of the same <Subject {subject}>."
            text = out["prompt"]
            refs = re.findall(r"<Picture\s+(\d+)>", text, re.I)
            if (text.count(tag) != 1 or before["prompt"].count(tag) != 1
                    or refs.count(str(slot)) != 1
                    or any(not (0 < int(v) < target or int(v) == slot) for v in refs)):
                return routed
            edited = text.replace(token, f"<Picture {target}>")
            lines = lambda x: re.findall(r"<d>.*?</d>", x, re.S | re.I)
            if (len(lines(edited)) != 1 or lines(edited) != lines(text)
                    or lines(edited) != lines(before["prompt"])):
                return routed
            out[f"crop_{slot}"] = False
            out[f"crop_{target}"] = True
            out["prompt"] = edited
            return json.dumps(out, ensure_ascii=False)
        for i in range(1, 10):
            if (before[f"crop_{i}"] is not (i == slot)
                    or before[f"route_slot_{i}"] != (slots[i-1] if i < slot else 0)
                    or out[f"crop_{i}"] is not False
                    or (i > 1 and (out[f"route_slot_{i}"] or out.get(f"compose_scene_{i}")))):
                return routed
        if any(before.get(k) != out.get(k) for k in set(before) | set(out)
               if k.startswith(("route_audio_slot_", "reference_audio_"))):
            return routed
        intro = f"Additional <Picture {slot}> is a literal face-detail crop of the same <Subject {subject}>."
        rest = (" Compare it with the original identity images only to preserve facial features."
                " It is not a shot, keyframe, scene, costume or camera target."
                " Never display the reference still or face card in the video.")
        marker = "\ndetailed_description:"
        old, text = before["prompt"], out["prompt"]
        if (old.count(intro + rest + marker) != 1 or text.count(rest + marker) != 1
                or text.count(marker) != 1 or text.count(rest) != 1):
            return routed
        lines = lambda s: re.findall(r"<d>.*?</d>", s, re.S)
        words = lines(old)
        if len(words) != 1 or words != lines(text) or rest in words[0]:
            return routed
        visible = text.replace(words[0], "")
        if set(re.findall(r"<Picture\s+(\d+)>", visible, re.I)) != {"1"}:
            return routed
        # The scene compositor may have removed just the first sentence or
        # retained a remapped one. Do not overwrite an unfamiliar instruction.
        head, tail = text.split(rest + marker)
        prefix = head.rsplit("\n", 1)[-1]
        unbound = intro.replace(f"<Picture {slot}>", "an unbound reference")
        if prefix not in ("", intro, unbound):
            return routed
        fixed = head.removesuffix(prefix) + intro.replace(f"<Picture {slot}>", "<Picture 2>")
        out["prompt"] = fixed + rest + marker + tail
        out["crop_2"] = True
        if lines(out["prompt"]) != words:
            return routed
        return json.dumps(out, ensure_ascii=False)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return routed
