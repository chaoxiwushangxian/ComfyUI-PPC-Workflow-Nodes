import re
from decimal import Decimal, InvalidOperation

H3_SHOT = re.compile(r"(?m)^\[Shot (\d+)\][ \t\r\n]*At[ \t]+(\d+:\d+(?:\.\d+)?)(?:[ \t]*[–—~-][ \t]*(\d+:\d+(?:\.\d+)?))?[:,]?[ \t]*\r?$")

ZH_TIME = r"(?:\d+[:：])?\d+(?:\.\d+)?"
ZH_SHOT = re.compile(
    rf"(?m)^[ \t]*(?:#{{1,6}}[ \t]*)?(?:\*\*)?镜头[ \t]*\d+[ \t]*[|｜：:][ \t]*"
    rf"(?:(?P<start>{ZH_TIME})[ \t]*秒?[ \t]*[–—-至~～][ \t]*(?P<end>{ZH_TIME})[ \t]*秒?"
    rf"|(?P<duration>\d+(?:\.\d+)?)[ \t]*秒)(?:\*\*)?[ \t]*\r?$"
)

TIMESTAMP = r"(?:\d{1,3}[:：])?\d{1,3}(?:\.\d+)?"

MARKDOWN_SHOT_TIMING = re.compile(
    rf"(?m)^[ \t]*(?:[-*][ \t]+)?\*\*(?:时长|镜头时长|时间码)\*\*[：:][ \t]*"
    rf"(?P<start>{TIMESTAMP})[ \t]*(?:[–—-]|至|~|～)[ \t]*(?P<end>{TIMESTAMP})(?![\d.:：])",
)


def amount(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("时长必须是有效秒数") from exc
    if not result.is_finite() or result <= 0:
        raise ValueError("时长必须是大于零的有限秒数")
    return result


def clock(value):
    parts = value.replace("：", ":").split(":")
    if len(parts) == 1:
        return Decimal(parts[0])
    return Decimal(parts[0]) * 60 + Decimal(parts[1])


def authored_end(source):
    # Read explicitly authored clocks ahead of frame rounding so 20.01 cannot
    # slip through as 480 frames.
    cursor = Decimal(0)
    for shot in ZH_SHOT.finditer(source):
        if shot["duration"] is not None:
            cursor += amount(shot["duration"])
        else:
            cursor = clock(shot["end"])
    english = list(H3_SHOT.finditer(source))
    ranges = [clock(shot[3]) for shot in english if shot[3]]
    if ranges and clock(english[-1][2]) >= ranges[-1]:
        raise ValueError("原稿镜头开始时间不能达到或超过总时长")
    explicit = [(clock(row["start"]), clock(row["end"])) for row in MARKDOWN_SHOT_TIMING.finditer(source)]
    if any(start >= stop for start, stop in explicit):
        raise ValueError("原稿镜头结束时间必须晚于开始时间")
    return max([cursor, *ranges, *(stop for _,stop in explicit)])


class WenxiAuthoredTimelineGuard:
    """Preserve the original prompt, and reject an explicitly overlong script before enqueue."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"default": "", "multiline": True})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "read"
    CATEGORY = "Wenxi/prompt"

    @classmethod
    def VALIDATE_INPUTS(cls, value):
        try:
            end = authored_end(value)
        except ValueError as error:
            return str(error)
        if end > 20:
            excess = end - 20
            return (
                f"原稿镜头排到 {end.normalize():f} 秒，超过 20 秒上限 {excess.normalize():f} 秒。"
                "请缩短或合并镜头，给对白和收尾留够时间，再重新提交。"
            )
        return True

    def read(self, value):
        return (value,)


NODE_CLASS_MAPPINGS = {"WenxiAuthoredTimelineGuard": WenxiAuthoredTimelineGuard}
