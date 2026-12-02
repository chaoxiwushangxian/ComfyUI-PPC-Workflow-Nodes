"""Remove a confirmed gallery pagination row from a scene conditioning image."""
from collections import deque
from statistics import median


def dot_boxes(frame):
    from PIL import Image, ImageChops, ImageFilter

    width, height = frame.size
    scale = 435 / width
    h = round(height * scale)
    if min(width, height) < 120 or not 180 <= h <= 1200:
        return []
    plane = frame.convert("L").resize((435, h), Image.Resampling.LANCZOS)
    top = round(h * .91)
    band = plane.crop((0, top, 435, h))
    opened = band.filter(ImageFilter.MinFilter(11)).filter(ImageFilter.MaxFilter(11))
    contrast = ImageChops.subtract(band, opened)
    points = {(i % 435, i // 435) for i, v in enumerate(contrast.getdata())
              if v > 9 and 87 <= i % 435 < 348}
    dots = []
    while points:
        seed = points.pop()
        queue = deque([seed])
        blob = [seed]
        while queue:
            x, y = queue.popleft()
            for pt in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                if pt in points:
                    points.remove(pt)
                    queue.append(pt)
                    blob.append(pt)
        xs, ys = zip(*blob)
        x0,x1,y0,y1 = min(xs),max(xs),min(ys),max(ys)
        w,bh = x1-x0+1,y1-y0+1
        if 3 <= w <= 11 and 4 <= bh <= 11 and .5 <= w/bh <= 1.6 and len(blob) >= .45*w*bh:
            dots.append(((x0+x1)/2, (y0+y1)/2, x0,x1,y0+top,y1+top))
    rows = set()
    for _, y, *_ in dots:
        line = sorted(dot for dot in dots if abs(dot[1]-y)<=1.5)
        for start in range(len(line)-4):
            for end in range(start+5,min(len(line),start+12)+1):
                run=line[start:end]
                gaps=[b[0]-a[0] for a,b in zip(run,run[1:])]
                if (9<=median(gaps)<=22 and max(abs(g-median(gaps)) for g in gaps)<=2.5
                        and abs((run[0][0]+run[-1][0])/2-217.5)<14):
                    rows.add(tuple(run))
    maximal=[r for r in rows if not any(set(r)<set(other) for other in rows)]
    if len(maximal)!=1:
        return []
    return [(max(0, int((a-2)/scale)),max(0,int((c-2)/scale)),
             min(width,round((b+3)/scale)),min(height,round((d+3)/scale)))
            for _,_,a,b,c,d in maximal[0]]


class PPCScenePaginationCleanup:
    CATEGORY = "PPC/Reference"
    FUNCTION = "clean"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("image", "dots_removed")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"image":("IMAGE",),
                "reference_use":(["ordinary_scene","authored_insert","first_frame","subject","product"],),
                "has_gallery_pagination":("BOOLEAN",{"default":False})}}

    def clean(self,image,reference_use,has_gallery_pagination):
        if reference_use!="ordinary_scene" or not has_gallery_pagination or image.shape[0]!=1:
            return image,0
        from PIL import Image
        import torch
        pixels=image[0]
        preview=Image.fromarray(pixels[:,:,:3].detach().clamp(0,1).mul(255).round().byte().cpu().numpy())
        boxes=dot_boxes(preview)
        if not boxes:
            return image,0
        result=image.clone()
        for x,y,r,b in boxes:
            if y<1 or b>=pixels.shape[0]:
                return image,0
            alpha=torch.arange(1,b-y+1,device=image.device,dtype=image.dtype)[:,None,None]/(b-y+1)
            result[0,y:b,x:r,:3]=torch.lerp(pixels[y-1,x:r,:3],pixels[b,x:r,:3],alpha)
        return result,len(boxes)


NODE_CLASS_MAPPINGS={"PPCScenePaginationCleanup":PPCScenePaginationCleanup}
NODE_DISPLAY_NAME_MAPPINGS={"PPCScenePaginationCleanup":"PPC Scene Pagination Cleanup"}
