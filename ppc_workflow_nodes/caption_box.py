"""Select a unique, isolated footer matching an explicitly supplied caption."""

import json
import re
import unicodedata


def _words(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


class PPCClosingReferenceSlot:
    """Return an exclusive physical slot from the final, already remapped prompt."""

    CATEGORY = "PPC/Workflow"
    FUNCTION = "select"
    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("slot_or_zero",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"enabled": ("BOOLEAN", {"default": False}),
                             "prompt": ("STRING", {"forceInput": True})}}

    def select(self, enabled, prompt):
        if not enabled:
            return (0,)
        text = re.sub(r"<d>.*?</d>", "", prompt, flags=re.S)
        parts = re.split(r"(?m)^detailed_description:[ \t]*\r?$", text)
        if len(parts) != 2:
            return (0,)
        sections = re.split(r"(?m)^overall_soundscape:[ \t]*\r?$", parts[1])
        if len(sections) != 2:
            return (0,)
        shots = re.split(r"(?m)^\[Shot (\d+)\]", sections[0])
        numbers = [int(i) for i in shots[1::2]]
        if not numbers or numbers != list(range(1, len(numbers) + 1)):
            return (0,)
        refs = [set(re.findall(r"<Picture (\d+)>", s)) for s in shots[2::2]]
        if not all(refs) or len(refs[-1]) != 1:
            return (0,)
        slot = next(iter(refs[-1]))
        if not re.fullmatch(r"[1-9]", slot) or any(slot in row for row in refs[:-1]):
            return (0,)
        return (int(slot),)


class PPCReferenceCaptionBox:
    CATEGORY = "PPC/Workflow"
    FUNCTION = "select"
    RETURN_TYPES = ("BOOLEAN", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("matched", "x", "y", "width", "height")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "enabled": ("BOOLEAN", {"default": False}),
            "caption": ("STRING", {"forceInput": True}),
            "ocr_json": ("STRING", {"forceInput": True}),
            "width": ("INT", {"min": 1, "default": 1}),
            "height": ("INT", {"min": 1, "default": 1}),
        }}

    def select(self, enabled, caption, ocr_json, width, height):
        skip = (False, 0, 0, 1, 1)
        target = _words(caption)
        if not enabled or len(target) < 6:
            return skip
        try:
            parsed = json.loads(ocr_json)
        except (ValueError, TypeError):
            return skip
        if not isinstance(parsed, dict):
            return skip
        boxes = []
        for row in parsed.values():
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                return skip
            box = row.get("bbox")
            if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
                return skip
            x, y, r, b = box
            if not (0 <= x < r <= width and 0 <= y < b <= height):
                return skip
            boxes.append((x, y, r, b, row["text"]))
        # Consider the entire lowest line, never a substring of a packaging label.
        if not boxes:
            return skip
        bottom = max(boxes, key=lambda box: box[3])
        mid = (bottom[1] + bottom[3]) / 2
        line = sorted(box for box in boxes if box[1] <= mid <= box[3])
        text = "".join(box[4] for box in line)
        # Chinese OCR can read a pair of decorative em dashes as two horizontal ones.
        if _words(text) != target and not (text.startswith("一一") and _words(text[2:]) == target):
            return skip
        left, top = min(b[0] for b in line), min(b[1] for b in line)
        right, end = max(b[2] for b in line), max(b[3] for b in line)
        if top < .78 * height or right - left < .5 * width or end - top > .10 * height:
            return skip
        if any(not 0 <= following[0] - previous[2] <= end - top
               for previous, following in zip(line, line[1:])):
            return skip
        gap = max(2, (end - top) // 3)
        if any(box not in line and box[3] > top - gap for box in boxes):
            return skip
        return True, left, top, right - left, end - top
