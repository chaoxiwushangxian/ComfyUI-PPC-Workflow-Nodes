"""Fill a missing quiet location bed in an isolated closing shot before concatenation."""

import json
import re

import numpy as np
import torch


_SOUND = re.compile(
    r"(?:low|soft|quiet),?\s+non-?verbal\s+(?:location\s+|room\s+)?ambience"
    r"(?:\s+only|,?\s+(?:kept\s+)?beneath\s+(?:the\s+)?(?:assigned\s+)?dialogue)?"
    r"(?:[.,]?\s+(?:with\s+)?no\s+(?:intelligible\s+or\s+)?(?:speech-like\s+)?"
    r"background voices)?\.?\s+non_diegetic_music:\s*(?:none|n/a)\.?",
    re.I,
)
_BLOCK = re.compile(
    r"(?i)<(?:audio|video)\b|[\u4e00-\u9fff]|\b(?:mute\w*|silently|silent|silence|"
    r"volume|soundtrack|hiss\w*|decibels?|level zero|zero level|no background|"
    r"tick\w*|chime\w*|tock\w*|drum\w*|tap(?:s|ping)?|ringtones?|engines?|"
    r"percussion|rumble\w*|rumbles?|echo\w*|breathing|muffled|pings?|tunes?|"
    r"noises?|quiet\w*|zero[- ]level|deafening|no\s+(?:bed|track|atmosphere)|"
    r"whoosh\w*|waves?|honks?|horns?|siren\w*|rattle\w*|whistl\w*|beep\w*|"
    r"voice note|ding\w*|bark\w*|tweet\w*|chatter\w*|murmur\w*|drips?|"
    r"unvoiced|gasp\w*|cough\w*|clatter\w*|slam\w*|crash\w*|thud\w*|"
    r"no\s+(?:ambience|ambient)|noiseless|soundless|sfx|music\w*|score|"
    r"record\w*|foley|audio|sounds?|room tone|fade out|without sound|no (?:extra|added|background) (?:tracks?|layers?|beds?|noise|atmosphere)|ambien\w*|"
    r"voice[- ]?over|narrat\w*|off[- ]?screen voice|whisper\w*|"
    r"knock\w*|clink\w*|bell\w*|rain|thunder|wind|chirp\w*|footsteps?|"
    r"hum(?:s|ming)?|breath\w*|sigh\w*|clap\w*|applause|chant\w*|"
    r"singing|shout\w*|click\w*|buzz\w*|splash\w*|rustl\w*|audible|hear)\b"
)


# A visual keyword does not license an arbitrary sentence. Accept a closed
# vocabulary of composition, appearance and spatial relations. Unknown nouns,
# instructions, scripts or punctuation leave the existing mix untouched.
_VISUAL = frozenset("""
a an the all and or as at by this of on under in from for with inside within so
is are has have be keeps stays stay remains remain shown appears appear looks
only exactly clearly fully entirely partly slightly gently directly same original
view camera shot lens angle wide medium close up detail still static composition
frame framed framing fixed stable steady locked frontal front side back full
complete whole eye level high low overhead top bottom upper lower left right
environment foreground background center centered middle above below behind between near
far across along edge corner depth focus soft sharp vertical horizontal portrait
landscape macro long closeup straight natural subtle shallow visible seen
light lights lighting daylight daytime night evening sky sun sunlight shade
shadows shadow lit warm cool bright dark pale neutral red yellow orange
green blue black purple gold silver brown grey gray white pink beige cream
color colours colors colour reflected reflection reflections surface texture
illuminated darkened washed powered off existing installed three dimensional
picture reference referenced identity physical real image photo detail details
person people human woman man presenter actor subject host owner boss worker
hands hand face head body action expression clothing eyes hair standing seated
floor ceiling wall walls room desk table shelf window door path park tree trees
leaf leaves flower flowers field garden hedge grass rock rocks river mountain
hills lake water ground horizon clouds cloud pavement road lane street building
outdoor plaza bridge canopy skyline landscape facade storefront entrance shop
sign signs poster board banner panel side strip base glass roller shutter metal
wood stone plastic paper counter fabric tile chair air conditioner unit plant
parking area neighboring bicycle car scooter streetlight display screen label
letter letters lettering characters text logo read readable printed subtitle
advertisement advertising graphic design product package packaging jar container
item bottle box bowl cup handle bag pouch object objects food fruit plate book
small large narrow round square shape thin solid clear transparent smooth line
lines size height position placement alignment shadowed colored detailed shape
presented visible aligned focus blurred arranged kept stands rests sits visible
""".split())
_NEGATIVE = re.compile(
    r"(?:no (?:push|pull|pan|tilt|zoom|camera movement)"
    r"|(?:push|pull|pan|tilt|zoom|or tilt|or zoom)"
    r"|no (?:new |other )?(?:people|persons|characters|objects|signs?|"
    r"(?:(?:shop|storefront|product|outdoor|printed) )?advertisements?)(?: (?:is|are) (?:introduced|shown|visible))?"
    r"|no human (?:action|movement)(?: or expression)? (?:is|are) (?:staged|shown)"
    r"|(?:the )?(?:person|presenter|host|actor|subject|boss|woman|man) is not in frame"
    r"|are not presented as advertising)"
)
_TIMING = re.compile(r"(?:(?:this |the )?shot has )?no dialogue")
_HOLD = re.compile(r"hold for (?:\d{1,2}(?:\.\d{1,3})?) seconds?")


def _visual_tail(text, slot):
    text = text.replace("<Picture " + slot + ">", "picture").lower()
    if re.search(r"[^a-z0-9\s,;.\-]", text):
        return False
    parts = re.split(r"[,;\r\n]+|(?<!\d)\.|\.(?!\d)", text)
    timing = 0
    visual = False
    no_pan = False
    for part in parts:
        part = " ".join(part.replace("-", " ").split()).removeprefix("and ")
        if not part:
            continue
        if _TIMING.fullmatch(part):
            timing += 1
            continue
        if _HOLD.fullmatch(part) and timing == 1:
            continue
        # Treat conjunctions as clause boundaries too. A negative camera
        # direction cannot license a trailing sound or relocation request.
        for phrase in re.split(r"\s+(?:and|with(?=\s+no\b))\s+", part):
            if _NEGATIVE.fullmatch(phrase):
                if phrase.startswith("no "):
                    no_pan = phrase in ("no pan", "no push", "no tilt", "no pull", "no zoom")
                elif re.fullmatch(r"(?:or )?(?:push|pull|pan|tilt|zoom)", phrase) and not no_pan:
                    return False
                continue
            no_pan = False
            if phrase.startswith(("only ", "just ", "without ", "no ")):
                return False
            if not set(phrase.split()).issubset(_VISUAL):
                return False
            if "picture" in phrase.split():
                visual = True
    return timing == 1 and visual


def _eligible(source, segment):
    if not isinstance(source, str) or not 1 <= len(source) <= 65536:
        return False
    if not isinstance(segment, str) or not 1 <= len(segment) <= 500000:
        return False
    try:
        q = json.loads(segment)
    except (ValueError, RecursionError):
        return False
    if not isinstance(q, dict) or q.get("visual_only") is not True or q.get("native_audio") is not True:
        return False
    if q.get("text") != "" or q.get("speaker_units") != [] or q.get("source_blocks") != []:
        return False
    if any(q.get(k) for k in (
        "guide_enabled", "continuation", "raw_passthrough", "action_provenance",
        "internal_split_origin", "local_cut_frames", "first_frame_enabled", "last_frame_enabled",
    )):
        return False
    if source.count("overall_soundscape:") != 1 or source.count("non_diegetic_music:") != 1:
        return False
    script, _, sound = source.partition("overall_soundscape:")
    meta = q.get("source_metadata")
    if not _SOUND.fullmatch(sound.strip()) or not isinstance(meta, dict) or meta.get("tail") != sound:
        return False
    shots = re.split(r"(?im)^\[shot (\d{1,3})\]", script)
    count = len(shots) // 2
    if len(re.findall(r"(?i)\[shot\b", script)) != count or count < 2 or shots[1::2] != list(map(str, range(1, count + 1))):
        return False
    if any(type(q.get(k)) is not int or q[k] != count - 1 for k in ("shot", "segment_index")):
        return False
    previous, tail = shots[-3], shots[-1]
    if not re.search(r"(?i)<d>[^<>]+</d>", previous) or not re.search(r"(?i)\bno dialogue\b", tail):
        return False
    if re.search(r"(?i)<(?:d|subject)\b|\b(?:except|until|unless|speaks?|talk\w*|voices?|vocal\w*|says?|speech|laugh\w*|dialogue)\b", re.sub(r"(?i)\bno dialogue\b", "", tail)):
        return False
    slots = set(re.findall(r"<Picture ([1-9])>", tail))
    if len(slots) != 1 or not slots.issubset(re.findall(r"<Picture ([1-9])>", previous)):
        return False
    if re.search(r"(?i)\b(?:aside|however|later|only for|only at|yet|at first|initially|followed by|murmur\w*|gasp\w*|exclaim\w*|giggl\w*)\b", tail):
        return False
    if not re.search(r"(?i)\bno dialogue(?:[.,;!\r\n]|\s*$)", tail):
        return False
    # A reused picture is not proof of a continuous location. A relocation
    # instruction or competing sound request takes precedence over metadata.
    if re.search(
        r"(?i)\b(?:different|another|elsewhere|other (?:room|location|site|scene)|"
        r"(?:new|next|second|other|unrelated|separate|alternate)\s+(?:\w+\s+){0,2}"
        r"(?:room|city|site|location|setting|scene|background|street|building|environment|place|space)|"
        r"switch\w*|relocat\w*|transition\w*|move[sd]? to|(?:walk|drive|go|travel)\w* (?:to|into)|"
        r"cut(?:s)? (?:away |back )?to|changes?|time jump|indoors?|outdoors?|"
        r"interior|exterior|meanwhile|away from|no more|leave out|exclude|"
        r"without any|completely empty|nothing audible|dead air|no track)\b", tail,
    ):
        return False
    if not _visual_tail(tail, next(iter(slots))):
        return False
    instructions = re.sub(r"(?i)<d>[^<>]+</d>", "", script)
    instructions = re.sub(
        r"(?i)\bno (?:uploaded |reference )?audio(?: recording)? is (?:used|included)"
        r"(?: or interpreted)?(?: for (?:voice|ambience|source sound)"
        r"(?:(?:,? (?:or )?)(?:voice|ambience|source sound)){0,3})?\.",
        "", instructions,
    )
    return not _BLOCK.search(instructions)


def _wave(audio):
    if not isinstance(audio, dict) or type(audio.get("sample_rate")) is not int:
        return None
    x = audio.get("waveform")
    if not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.dtype != torch.float32:
        return None
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] not in (1, 2) or x.device.type == "meta":
        return None
    return x


def _noise(context, n, rate):
    # Reduce quiet windows to broad-band statistics. No source samples, phases,
    # word order or level contours are carried into the generated background.
    block = rate // 25
    z = context[:len(context) // block * block].reshape(-1, block)
    rms = np.sqrt(np.mean(z.astype(np.float64) ** 2, axis=1))
    valid = np.flatnonzero((rms >= 0.0001) & (rms <= 0.012))
    if len(valid) < 6:
        return None
    pick = valid[np.argsort(rms[valid])[:max(6, len(valid) // 3)]]
    spectrum = np.median(abs(np.fft.rfft(z[pick] * np.hanning(block), axis=1)), axis=0)
    freqs = np.fft.rfftfreq(block, 1 / rate)
    bands = np.array([60, 100, 200, 400, 800, 1600, 3200, 4000])
    gains = np.array([np.median(spectrum[(freqs >= lo) & (freqs < hi)])
                      for lo, hi in zip(bands, bands[1:])])
    if gains.max() <= 1e-9 or spectrum.max() > 60 * gains.max():
        return None
    f = np.fft.rfftfreq(n, 1 / rate)
    envelope = np.interp(f, np.r_[55, np.sqrt(bands[:-1] * bands[1:]), 4100],
                         np.r_[0, np.maximum(gains, 0.035 * gains.max()), 0])
    rng = np.random.default_rng(193)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * envelope, n=n)
    y *= np.clip(np.median(rms[pick]), 0.0006, 0.003) / max(1e-12, np.sqrt(np.mean(y**2)))
    ramp = np.sin(np.linspace(0, np.pi / 2, rate // 20)) ** 2
    y[:len(ramp)] *= ramp
    y[-len(ramp):] *= ramp[::-1]
    return y.astype(np.float32)


class PPCMissingAmbienceBed:
    CATEGORY = "PPC/audio"
    FUNCTION = "fill"
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "applied")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",), "context": ("AUDIO",),
            "source": ("STRING", {"forceInput": True}),
            "segment": ("STRING", {"forceInput": True}),
            "enabled": ("BOOLEAN", {"default": False}),
        }}

    def fill(self, audio, context, source, segment, enabled):
        skip = audio, False
        if enabled is not True or not _eligible(source, segment):
            return skip
        x, prev = _wave(audio), _wave(context)
        if x is None or prev is None or x.shape[:2] != prev.shape[:2]:
            return skip
        rate, n = audio["sample_rate"], x.shape[-1]
        if rate not in (24000, 32000, 44100, 48000) or context["sample_rate"] != rate:
            return skip
        if not rate * 0.4 <= n <= rate * 30 or prev.shape[-1] < rate:
            return skip
        if not torch.isfinite(x).all() or x.abs().max().item() > 1e-4:
            return skip
        prev = prev[0, :, -12 * rate:].detach().cpu().numpy()
        if not np.isfinite(prev).all() or np.max(abs(prev)) > 4:
            return skip
        y = _noise(prev.mean(axis=0), n, rate)
        if y is None or not np.isfinite(y).all() or np.max(abs(y)) > 0.025:
            return skip
        bed = torch.from_numpy(y).to(x.device).view(1, 1, -1)
        return {**audio, "waveform": x + bed}, True


NODE_CLASS_MAPPINGS = {"PPCMissingAmbienceBed": PPCMissingAmbienceBed}
NODE_DISPLAY_NAME_MAPPINGS = {"PPCMissingAmbienceBed": "PPC Missing Ambience Bed"}
