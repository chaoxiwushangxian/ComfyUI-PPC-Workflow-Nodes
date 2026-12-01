import json
import math
from ..structured_drama import PPCStructuredDramaDialogue, compile_shots, render
from .turn_binding import native_exchange_windows

class PPCContinuousDramaExchange:
    """Bind a continuous dialogue segment to established visual identities."""
    CATEGORY="PPC/Drama"
    FUNCTION="compile"
    RETURN_TYPES=("STRING",)
    RETURN_NAMES=("script",)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"script":("STRING",{"forceInput":True}),
                            "actors":("STRING",{"multiline":True,"default":""}),
                            "first_shot":("INT",{"default":1,"min":1}),
                            "last_shot":("INT",{"default":1,"min":1}),
                            "is_final":("BOOLEAN",{"default":True}),
                            "tail_seconds":("FLOAT",{"default":0.5,"min":0.0})}}
    def compile(self,script,actors,first_shot,last_shot,is_final,tail_seconds):
        if not actors.strip():
            return PPCStructuredDramaDialogue().normalize(script)
        shots=compile_shots(script)
        if not shots or not 1<=first_shot<=last_shot<=len(shots): raise ValueError("分镜范围与已解析稿不一致")
        roles,_=render(shots)
        visible=json.loads(actors)
        if not isinstance(visible,dict) or any(not isinstance(visible.get(v),str) or not visible[v].strip() for v in roles.values()):
            raise ValueError("角色与画面人物描述未对齐")
        if len(set(visible.values()))!=len(visible):raise ValueError("需要可区分的画面人物描述")
        if not math.isfinite(tail_seconds) or tail_seconds<0:raise ValueError("收尾时长无效")
        selected=shots[first_shot-1:last_shot]
        if any(s.seconds<=0 for s in selected):raise ValueError("此分支需要逐镜时长")
        return (native_exchange_windows(selected,roles,visible,is_final,tail_seconds),)
NODE_CLASS_MAPPINGS={"PPCContinuousDramaExchange":PPCContinuousDramaExchange}
