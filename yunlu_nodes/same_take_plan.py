"""Preserve an explicitly authored three-window take in the native shot plan.

Run after native plan construction. Keep authored shot numbers and block IDs for
later source guards. Continuity may use the generated same_take_group alongside
the existing slot, binding, and identity equality checks.
"""
from copy import deepcopy
import re

SHOT = re.compile(r"(?mi)^\s*\[Shot\s+(\d+)\]([^\n]*)")
DIALOGUE = re.compile(r"<d>.*?</d>", re.S)
PICTURE = re.compile(r"<Picture\s+(\d+)>")
BOUNDARY = re.compile(
    r"same uninterrupted take|same camera take|"
    r"(?:maintain|preserve|keep) the preced(?:ing|ent) shot's final framing and distance",
    re.I,
)
HOLD = re.compile(r"silent visual action|no one speaks|无对白|静默", re.I)
CUT = re.compile(r"\b(?:hard cut|new camera angle|change (?:the )?camera|cut to)\b|切换机位|转场", re.I)
PACING = "Perform each described action with its adjacent exact spoken line"
SCOPE_KEYS = ("original_slots", "bindings", "identity_subjects", "declared_subjects",
              "subject_roles", "slot_indices", *(f"slot_{i}" for i in range(1, 10)))


def preview(plan, authored_prompt):
    """Return the original plan object when the explicit structure does not match."""
    if plan.get("mode") != "with_voice" or plan.get("count") != 4:
        return plan
    source_body = authored_prompt.partition("detailed_description:")[2].partition("overall_soundscape:")[0]
    source_body = DIALOGUE.sub("", source_body)
    markers = list(SHOT.finditer(source_body))
    if [m[1] for m in markers] != ["1", "2", "3"]:
        return plan
    authored = [
        source_body[m.start():markers[i + 1].start() if i + 1 < len(markers) else len(source_body)]
        for i, m in enumerate(markers)
    ]
    if not (HOLD.search(authored[1]) and all(BOUNDARY.search(s) for s in authored[1:])) or CUT.search(source_body):
        return plan

    windows = plan.get("segments", [])
    if len(windows) != 4 or [w.get("shot") for w in windows] != [0, 1, 2, 2]:
        return plan
    if any(w.get(k) for w in windows for k in ("raw_passthrough", "guide_enabled", "continuation", "internal_split_origin")):
        return plan
    first, quiet, left, right = windows
    if [bool(w.get("visual_only")) for w in windows] != [False, True, False, False]:
        return plan
    if [len(w.get("speaker_units", [])) for w in windows] != [1, 0, 1, 1]:
        return plan
    units = [w["speaker_units"][0] for w in (first, left, right)]
    if any(
        not {"subject", "voice", "source_block"} <= u.keys() for u in units
    ):
        return plan
    owners = {u["subject"]: u["voice"] for u in units}
    if len(owners) != 2 or len(set(owners.values())) != 2 or any(owners[u["subject"]] != u["voice"] for u in units):
        return plan
    if left["speaker_units"][0]["subject"] == right["speaker_units"][0]["subject"]:
        return plan
    if any(left.get(k) != right.get(k) for k in SCOPE_KEYS):
        return plan
    if set(left.get("identity_subjects", [])) != owners.keys():
        return plan

    canonical = left["bindings"]
    canonical_by_slot = {b["original_slot"]: b for b in canonical}
    for w in (first, quiet):
        if set(w["original_slots"]) != set(left["original_slots"]):
            return plan
        for b in w["bindings"]:
            dst = canonical_by_slot.get(b["original_slot"])
            if not dst or not set(b["subject_ids"]) <= set(dst["subject_ids"]):
                return plan
            if set(b["roles"]) - {"declared_reference"} - set(dst["roles"]):
                return plan

    seconds = sum(w["model_frames"] for w in (left, right))
    frames = seconds + (5 - seconds % 17) % 17
    total = first["keep_count"] + quiet["keep_count"] + frames
    if frames > 360 or min(w["model_frames"] for w in windows) <= 0 or total > 24 * plan.get("max_seconds", 120):
        return plan

    result = deepcopy(plan)
    first, quiet, left, right = result["segments"]
    old_lines = [line for w in result["segments"] for line in DIALOGUE.findall(w["prompt"])]
    # Enrich the reference scope of the first and silent windows only after the
    # original asset set and identity assignments match the closing frame scope.
    for w in (first, quiet):
        mapping = {b["local_picture"]: canonical_by_slot[b["original_slot"]]["local_picture"] for b in w["bindings"]}
        parts = DIALOGUE.split(w["prompt"])
        speech = DIALOGUE.findall(w["prompt"])
        try:
            remapped = [PICTURE.sub(lambda m: "<Picture %d>" % mapping[int(m[1])], s) for s in parts]
        except KeyError:
            return plan
        w["prompt"] = "".join(v for s, line in zip(remapped, speech) for v in (s, line)) + remapped[-1]
        for k in SCOPE_KEYS:
            w[k] = deepcopy(left[k])

    start, marker, rest = left["prompt"].partition("detailed_description:")
    detail, sound, tail = rest.partition("overall_soundscape:")
    _, right_marker, right_body = right["prompt"].partition("detailed_description:")
    right_detail, right_sound, _ = right_body.partition("overall_soundscape:")
    if not all((marker, sound, right_marker, right_sound)):
        return plan
    left["prompt"] = start + marker + "\n" + detail.split(PACING)[0].strip() + "\n" + right_detail.strip() + "\n\n" + sound + tail
    left["model_frames"] = left["keep_count"] = left["delivered_frames"] = frames
    left["measured_seconds"] += right["measured_seconds"]
    for k in ("source_blocks", "speaker_units", "action_provenance", "text"):
        left[k] += right[k]
    result["segments"] = [first, quiet, left]
    cursor = 0
    for i, w in enumerate(result["segments"]):
        w.update(segment_index=i, output_start=cursor, same_take_group="authored-same-take:0-2")
        cursor += w["keep_count"]
    quiet["hard_speech_free_hold"] = True
    left["same_take_action"] = True
    if [line for w in result["segments"] for line in DIALOGUE.findall(w["prompt"])] != old_lines:
        return plan
    result.update(count=3, output_frames=cursor, actual_seconds=cursor / 24)
    return result


def same_take_boundary(previous, current):
    """The explicit take group can preserve continuity across authored shot IDs."""
    a, b = previous.get("same_take_group"), current.get("same_take_group")
    same_origin = previous["shot"] == current["shot"] or (isinstance(a, str) and a and a == b)
    return bool(same_origin and all(previous[k] == current[k]
                                   for k in ("original_slots", "bindings", "identity_subjects")))


class PPCSameTakePlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plan_json": ("STRING",), "authored_prompt": ("STRING",)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "apply"
    CATEGORY = "PPC/Planning"

    def apply(self, plan_json, authored_prompt):
        import json

        plan = json.loads(plan_json)
        amended = preview(plan, authored_prompt)
        return (plan_json if amended is plan else json.dumps(amended, ensure_ascii=False, separators=(",", ":")),)


NODE_CLASS_MAPPINGS = {"PPCSameTakePlan": PPCSameTakePlan}
