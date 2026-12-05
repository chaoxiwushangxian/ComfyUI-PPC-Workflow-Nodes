"""Frame an explicitly authorized source still from the current shot's visual instructions."""
import json
import math
import re

LOCAL=re.compile(r"local enlargement|localized enlargement|close[- ]up|zoom in on|局部(?:放大|特写)|放大.{0,12}区域|局部取景",re.I)
PUSH=re.compile(r"push[- ]in|slow(?:ly)? zoom in|渐渐推近|缓慢推近|轻推(?:近)?|微推|慢推",re.I)
NO_PUSH=re.compile(r"(?:do not|don't|never|no|without) (?:a |the )?(?:camera )?(?:push|zoom)|不要推近|不推近|禁止推近",re.I)
NO_LOCAL=re.compile(r"(?:do not|don't|never) (?:crop|zoom in on)|不要裁切|不得裁切|禁止局部放大",re.I)
WHOLE=re.compile(r"complete original|entire (?:page|image)|full (?:page|image)|完整展示|整页|整张",re.I)
NEGATED_WHOLE=re.compile(r"(?:do not|don't|never) (?:show|display) (?:the )?(?:full|entire) (?:page|image)|"
                         r"(?:不要|不得|禁止|不)(?:显示|展示|呈现)?整(?:页|张)",re.I)
FIELD_ALIASES=(("sample description","样品描述"),("color","colour","颜色"),("number","编号"),("date","日期"),("conclusion","结论"))
ROI=re.compile(r"(?:\bROI|取景框|裁切框)\s*[:：=（(\[]\s*(\d+(?:\.\d+)?)%\s*[,，]\s*(\d+(?:\.\d+)?)%\s*[,，]\s*(\d+(?:\.\d+)?)%\s*[,，]\s*(\d+(?:\.\d+)?)%",re.I)


def visual_text(source,metadata):
    from .shot_cast_scope import authored_sections as sections
    _,shots=sections(source)
    shot=metadata.get("shot")
    if not isinstance(shot,int) or not 0<=shot<len(shots) or shots[shot][0]!=shot+1:
        return ""
    body=re.split(r"(?im)^overall_soundscape:|^non_diegetic_music:",shots[shot][1],maxsplit=1)[0]
    return re.sub(r"<d>.*?</d>","",body,flags=re.S|re.I)


def fields(visual):
    names=[group for group in FIELD_ALIASES if any(re.search(r"\b"+x+r"\b",visual,re.I) if x.isascii()
           else x in visual for x in group)]
    names.extend((name,) for name in re.findall(r"[“「『\"]([^”」』\"\n]{1,40})[”」』\"]",visual))
    return names


def needs_labels(visual):
    return bool(LOCAL.search(visual) and not WHOLE.search(NEGATED_WHOLE.sub("",visual)) and not NO_LOCAL.search(visual)
                and not ROI.search(visual) and fields(visual))


def viewport(visual,width,height,ocr_json=""):
    full=(0,0,width,height)
    normalized=ROI.search(visual)
    if WHOLE.search(NEGATED_WHOLE.sub("",visual)) or NO_LOCAL.search(visual):
        return full,"whole"
    if normalized:
        a,b,c,d=[float(v)/100 for v in normalized.groups()]
        if 0<=a<c<=1 and 0<=b<d<=1:
            return (int(a*width),int(b*height),math.ceil(c*width),math.ceil(d*height)),"explicit bounds"
        return full,"invalid bounds"
    if LOCAL.search(visual) and not fields(visual):
        top=bool(re.search(r"(?:top|upper)[- ](?:half|left|right)|上半|左上|右上",visual,re.I))
        bottom=bool(re.search(r"(?:bottom|lower)[- ](?:half|left|right)|下半|左下|右下",visual,re.I))
        left=bool(re.search(r"left[- ]half|(?:top|upper|bottom|lower)[- ]left|左半|左上|左下",visual,re.I))
        right=bool(re.search(r"right[- ]half|(?:top|upper|bottom|lower)[- ]right|右半|右上|右下",visual,re.I))
        if any((top,bottom,left,right)) and not (top and bottom or left and right):
            return (width//2 if right else 0,height//2 if bottom else 0,
                    math.ceil(width/2) if left else width,math.ceil(height/2) if top else height),"named region"
    if not needs_labels(visual):
        return full,"whole"
    try:
        raw=json.loads(ocr_json)
    except (ValueError,TypeError):
        return full,"no field coordinates"
    rows=list(raw.values()) if isinstance(raw,dict) else []
    rows=[r for r in rows if isinstance(r,dict) and isinstance(r.get("text"),str) and isinstance(r.get("bbox"),list)
          and len(r["bbox"])==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in r["bbox"])
          and 0<=r["bbox"][0]<r["bbox"][2]<=width and 0<=r["bbox"][1]<r["bbox"][3]<=height]
    hits=[]
    for group in fields(visual):
        found=[r["bbox"] for r in rows if any(alias.casefold() in r["text"].casefold() for alias in group)]
        if not found:
            return full,"required field unlocated"
        hits+=found
    top=min(b[1] for b in hits)
    bottom=max(b[3] for b in hits)
    # Include complete adjacent table values and wrapped text on either side of a matched field.
    pad=max(max(b[3]-b[1] for b in hits)*1.5,0.08*(bottom-top))
    top=max(0,math.floor(top-pad))
    bottom=min(height,math.ceil(bottom+pad))
    boxes=[r["bbox"] for r in rows if r["bbox"][3]>=top and r["bbox"][1]<=bottom]
    left=min(b[0] for b in boxes);right=max(b[2] for b in boxes)
    margin=max(2,0.025*width)
    left=max(0,math.floor(left-margin));right=min(width,math.ceil(right+margin))
    # Retain context around a wide table row instead of reducing a portrait report to a thin strip.
    extent=min(height,max(bottom-top,right-left))
    top=max(0,min(height-extent,math.floor((top+bottom-extent)/2)))
    return (left,top,right,top+extent),"matched fields"


def layout(visual,rect,width,height,count):
    rw,rh=rect[2]-rect[0],rect[3]-rect[1]
    fit=min(width/rw,height/rh)
    push=bool(PUSH.search(visual) and not NO_PUSH.search(visual) and count>1)
    for i in range(count):
        # Let the full source grow within its output canvas; the final frame still fits in full.
        scale=fit*((.97+.03*i/(count-1)) if push else 1)
        w=min(width,max(1,round(rw*scale)));h=min(height,max(1,round(rh*scale)))
        yield (w,h,(width-w)//2,(height-h)//2)


def grouped_insert_windows(source, metadata):
    """Confirm each still against the exact window and original shot in the grouped clock."""
    from .shot_scene_conditions import insert_source

    indices = metadata.get("authored_shot_indices", [])
    cuts = metadata.get("local_cut_frames", []) + [metadata.get("keep_count")]
    authored = metadata.get("authored_insert_windows", [])
    if (not authored or len(cuts) != len(indices) + 1 or not indices or cuts[0] != 0
            or any(type(cut) is not int for cut in cuts)
            or any(left >= right for left, right in zip(cuts, cuts[1:]))):
        return []
    windows = dict(zip(indices, zip(cuts, cuts[1:])))
    verified = []
    previous_end = 0
    for window in authored:
        shot, slot = window["shot"], window["slot"]
        start, end = window["start"], window["end"]
        visual = visual_text(source, {"shot": shot})
        if (not slot or insert_source(visual) != slot or windows.get(shot) != (start, end)
                or start < previous_end or needs_labels(visual) != window["needs_labels"]):
            return []
        verified.append((start, end, slot, visual))
        previous_end = end
    return verified


def render_photo(photo, template, visual, field_boxes, *, require_fields=False):
    import numpy as np
    import torch
    from PIL import Image

    rect, reason = viewport(visual, *photo.size, field_boxes)
    if require_fields and reason != "matched fields":
        raise ValueError("原图局部放大未识别到指定字段，请补充清晰原图或指定裁切框")
    crop = photo.crop(rect)
    count, h, w = template.shape[:3]
    if not count:
        return template
    previous = None
    frames = None
    for i, key in enumerate(layout(visual, rect, w, h, count)):
        if previous != key:
            width, height, x, y = key
            canvas = Image.new("RGB", (w, h), "white")
            canvas.paste(crop.resize((width, height), Image.Resampling.LANCZOS), (x, y))
            current = torch.from_numpy(np.array(canvas)).float().div_(255.)
            if i == 0:
                frames = current[None].expand(count, -1, -1, -1)
            elif frames.stride(0) == 0:
                frames = frames.clone()
            previous = key
        if frames.stride(0) != 0:
            frames[i] = current
    return frames


class PPCAuthoredStillPresentation:
    CATEGORY="PPC/Shot isolation"
    FUNCTION="render"
    RETURN_TYPES=("IMAGE",)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),"template":("IMAGE",),
                            "source":("STRING",{"forceInput":True}),"metadata":("STRING",{"forceInput":True}),
                            "authorization":("STRING",{"forceInput":True}),"field_boxes":("STRING",{"forceInput":True})}}
    def render(self,image,template,source,metadata,authorization,field_boxes):
        from PIL import Image
        from .shot_scene_conditions import insert_source,protected

        meta = json.loads(metadata)
        plan = json.loads(authorization)
        if not plan.get("authored_insert_enabled"):
            return (template,)
        slot = plan.get("authored_insert_slot")
        if meta.get("authored_insert_windows"):
            windows = grouped_insert_windows(source, meta)
            if (not windows or any(window_slot != slot or end > len(template)
                                   for _, end, window_slot, _ in windows)):
                raise ValueError("原图插镜的图号或逐镜时窗与当前片段不一致")
            photo = Image.fromarray((image[0, :, :, :3].detach().cpu().numpy()
                                     .clip(0, 1) * 255).round().astype("uint8"))
            fixed = template.clone()
            for start, end, _, visual in windows:
                fixed[start:end] = render_photo(
                    photo, template[start:end], visual, field_boxes, require_fields=needs_labels(visual))
            return (fixed,)

        visual = visual_text(source, meta)
        standalone_silence = (meta.get("visual_only") is True and meta.get("source_blocks") == []
                              and type(meta.get("shot")) is int and meta["shot"] == meta.get("segment_index"))
        protection_metadata = {**meta, "source_blocks": [meta["shot"]]} if standalone_silence else meta
        if protected(protection_metadata) or not slot or insert_source(visual) != slot:
            return (template,)
        photo=Image.fromarray((image[0,:,:,:3].detach().cpu().numpy().clip(0,1)*255).round().astype("uint8"))
        return (render_photo(photo, template, visual, field_boxes),)
