"""Opt-in H3 speech-only pause control. No postprocessing of decoded sound."""
import json
import math
import re

from .turn_isolation import compile_events, require


def weights(events, fps, length, protected, torch):
    require(fps == 24 and abs(length-events[-1]["end_frame_exclusive"]*40/fps) <= 3,
            "AV clock mismatch")
    w = torch.zeros(length)
    safe = torch.zeros(length, dtype=torch.bool)
    for start, end in protected:
        require(0 <= start < end <= length/40 + .1, "invalid protected interval")
        safe[math.floor(start*40):math.ceil(end*40)] = True
    for e in events:
        line = e["local_prompt"]
        if "<d>" in line or not re.search(r"^(?:silence[.!]|silence until the end[.!]|silent (?:hold|eye contact)[.!])|\bin silence[.!]?$", line.strip(), re.I):
            continue
        a = math.ceil(e["start_frame"]*40/fps)
        b = math.floor(e["end_frame_exclusive"]*40/fps)
        tail = e is events[-1]
        # Keep room for delayed consonants and early onsets. Skip short gaps.
        lo = a + (1 if protected else 5) if a else 0
        hi = length if tail else b - min(28, math.ceil((b-a)*.30))
        if hi-lo < 8:
            continue
        w[lo:hi] = 1
    w[safe] = 0
    # Fade inward at each edge, including any protected subinterval.
    i = 0
    while i < length:
        if not w[i]:
            i += 1
            continue
        j = i + 1
        while j < length and w[j]:
            j += 1
        if j-i < 8:
            w[i:j] = 0
        i = j
    raw = w.clone()
    for k in (1,2,3):
        w[k:] = torch.minimum(w[k:],raw[:-k]+k/4)
        w[:-k] = torch.minimum(w[:-k],raw[k:]+k/4)
    return w


class PPCNativePauseAnchor:
    CATEGORY = "PPC/H3"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL","MODEL","PPC_PAUSE_TRACE")
    RETURN_NAMES = ("low","high","trace")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "low":("MODEL",),"high":("MODEL",),"plan":("H3_T8_PROMPT_RELAY_PLAN",),
            "latent":("LATENT",),"audio_vae":("VAE",),
            "transition_step":("INT",{"default":9,"min":1,"max":1000}),
            "mode":(["observe","both","low","high"],),
            "protected_seconds":("STRING",{"default":"[]"})},
            "optional":{"feedback_mode":(["off","dual_gaps_v1","solo_end_v1"],),
                        "feedback_text":("STRING",{"default":""}),
                        "plan_padding_seconds":("STRING",{"default":"[]"})}}

    def apply(self, low, high, plan, latent, audio_vae, mode, protected_seconds, transition_step=9,
              feedback_mode="off", feedback_text="", plan_padding_seconds="[]"):
        import torch
        att = low.get_attachment("t8_prompt_relay_v1")
        require(low is not high and att and att["binding_hash"] == att["binding"]["binding_hash"],
                "separate models and bound relay required")
        spec = compile_events(plan,att["binding"])
        require(mode in ("observe","low","high","both"),"invalid stage")
        samples = latent["samples"]
        require(samples.is_nested and len(samples.unbind()) == 2,"need native AV")
        shape = tuple(samples.unbind()[1].shape)
        require(len(shape)==4 and shape[0]==1 and shape[2]==2,"single stereo AV only")
        n = shape[-1]
        # Explicit user protection always wins. Estimated timing padding
        # affects the static mask only, and can be refined with feedback.
        protected = json.loads(protected_seconds)
        padding = json.loads(plan_padding_seconds)
        mask = weights(plan["events"],plan["fps"],n,protected + padding,torch)
        require(bool(mask.any()),"no explicit usable pauses")
        trace = dict(version="pause-v1",transition=transition_step,plan=plan["plan_hash"],mode=mode,low=0,high=0,
                     mask40Hz=mask.tolist(),snapshots={})
        silence = None
        if mode != "observe":
            rate = int(audio_vae.audio_sample_rate)
            require(rate > 0 and rate%40==0,"unknown audio clock")
            with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_initialized() else []):
                silence = audio_vae.encode(torch.zeros((1,(n+8)*(rate//40),2)))
                require(silence.shape[:-1]==shape[:-1] and n<=silence.shape[-1]<=n+12,
                        "audio VAE mismatch")
                off = (silence.shape[-1]-n)//2
                silence = silence[...,off:off+n].detach().clone()
                require(bool(torch.isfinite(silence).all()),"invalid silence")
        active = {"low":mask, "high":mask}
        def install(model, stage):
            clone = model.clone()
            cached = {}
            def hook(args):
                x, net = args["denoised"],args["model"]
                shapes = net.latent_shapes
                require(len(shapes)==2 and tuple(shapes[1])==shape and
                        x.shape==(1,1,math.prod(shapes[0][1:])+math.prod(shape)),"packed AV mismatch")
                y = x[..., -math.prod(shape):].reshape(shape)
                trace[stage] += 1
                trace["snapshots"][stage] = y.detach().clone()
                if stage == "low" and trace[stage] == transition_step:
                    # Capture the pre-hook x0 prediction, not the still noisy Euler state.
                    raw = net.process_latent_out(x.clone())
                    trace["preview"] = {"samples":raw[..., -math.prod(shape):].reshape(shape).detach().clone()}
                if mode not in ("both",stage):
                    return x
                if not cached:
                    z = torch.zeros_like(x)
                    z[..., -math.prod(shape):].reshape(shape).copy_(silence)
                    target = net.process_latent_in(z)[..., -math.prod(shape):].reshape(shape)
                    cached.update(target=target.to(x).clone(),w=active[stage].to(x))
                out = x.clone()
                out[..., -math.prod(shape):].reshape(shape).copy_(torch.lerp(y,cached["target"],cached["w"]))
                return out
            clone.set_model_sampler_post_cfg_function(hook)
            return clone
        low_model, high_model = install(low,"low"), install(high,"high")
        if feedback_mode != "off":
            from .pause_feedback import register
            register(high_model, trace, spec, plan, audio_vae, feedback_mode,
                     protected, active, feedback_text)
        return low_model, high_model, trace


class PPCNativePauseReport:
    CATEGORY = "PPC/H3"
    FUNCTION = "report"
    RETURN_TYPES = ("STRING","LATENT")
    RETURN_NAMES = ("json","low_prediction_audio")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"trace":("PPC_PAUSE_TRACE",),"sampled_latent":("LATENT",)}}

    def report(self, trace, sampled_latent):
        require(trace["low"]==trace["transition"] and trace["high"] and "preview" in trace,"missing stage")
        if "feedback" in trace:
            require(trace["feedback"]["probes"] == 1 and trace["high"] == 3
                    and trace["feedback"]["state"] in ("applied", "unchanged"),
                    "feedback not executed")
        doc = {k:v for k,v in trace.items() if k not in ("snapshots","preview")}
        # Diagnostic magnitudes only. Never interpret latent norms as speech.
        for stage,x in trace["snapshots"].items():
            doc[stage+"_last_pre_rms"] = x.float().square().mean((0,1,2)).sqrt().tolist()
        return (json.dumps(doc,allow_nan=False),trace["preview"])
