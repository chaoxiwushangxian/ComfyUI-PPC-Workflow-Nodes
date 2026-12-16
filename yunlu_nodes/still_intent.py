"""Keep the scope of sole-source identity instructions separate from still inserts."""
import re
REF_ONLY=re.compile(
 r"\b(?:sole|only) (?:image )?source (?:only )?for (?:the |her |his |their |this |a |an )?(?:(?:speaker|character|person|presenter|product|face|visual|facial|subject|model|actor|woman['’]s|man['’]s|host['’]s)[ -])?(?:identity|appearance|features|likeness|wardrobe|clothing|hair|outfit|design)\b"
 r"|\b(?:identity|appearance|likeness|wardrobe|clothing|face|facial features) (?:reference )?only\b"
 r"|(?:人物|角色|模特|主播|商品|产品)(?:的)?(?:身份|外观|相貌|五官|穿着|造型)?(?:的)?唯一(?:的)?(?:图像|图片|画面)?来源"
 r"|(?:仅|只)(?:用作|作为|用于|作|供)(?:锁定|参考|保持)?(?:人物|角色|主播|商品|产品|身份|外观|五官|服装)",re.I)
NO_DISPLAY=re.compile(
 r"(?:原图|原照|整张照片|整幅图片)(?:本身)?(?:不得|不能|禁止|不要|不可|不)(?:直接|整张|单独|完整)?(?:入画|展示|出现|显示|插入|出镜|上屏)"
 r"|(?:不得|不能|禁止|不要|不可|避免)(?:将|把)?(?:直接|完整)?(?:整张照片|原照|整幅图片|原图)(?:直接)?(?:入画|展示|出现|显示|插入|出镜|上屏)"
 r"|\b(?:original|source|reference) (?:photo|image|picture)(?: itself)? (?:must |should |shall |is |may |does |can )?(?:never|not|cannot)(?: be)?(?: directly| ever| actually| itself)? (?:appear|shown|displayed|inserted|visible|enter|fill|become)\b"
 r"|\b(?:never|do not|must not|don['’]t|avoid) (?:directly )?(?:show|display|insert|showing|displaying|inserting) (?:the |a )?(?:full |entire )?(?:source|reference|original) (?:photo|image|picture)\b",re.I)

EXPLICIT = re.compile(
    r"(?:原样展示|原图展示|展示整页|展示整张|完整展示|原图插镜)"
    r"|\b(?:show|display|present|insert|shown as|displayed as) (?:the |a )?"
    r"(?:(?:complete|entire|full) )?(?:original (?:certificate )?(?:image|photo|page|picture)"
    r"|same-source local enlargement)\b", re.I)


def suppress_plate(visual):
    """A sole identity source does not by itself authorize showing the still."""
    if NO_DISPLAY.search(visual):
        return True
    return bool(REF_ONLY.search(visual) and not EXPLICIT.search(visual))


def voice_only(body, dialogue, ids):
    """Split only a separate voice sentence following a picture instruction."""
    lines = []
    for line in body.splitlines():
        if dialogue.search(line) and ids(dialogue.sub("", line)):
            boundary = re.search(
                r"(?i)(?<=[.。!！?？])\s*(?=(?:off[- ]screen|voice[- ]?over|画外音|旁白))", line)
            if not boundary:
                return None
            prefix, line = line[:boundary.end()], line[boundary.end():]
            if dialogue.search(prefix) or re.search(
                    r"(?i)<(?:audio|subject)\s*\d+>|音频\s*\d+|音色|\b(?:voice|timbre|speaker|music|foley|sfx)\b",
                    prefix):
                return None
        lines.append(line)
    result = "\n".join(lines)
    return result if dialogue.findall(result) == dialogue.findall(body) else None
