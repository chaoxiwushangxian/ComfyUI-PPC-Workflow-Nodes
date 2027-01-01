"""Optional speech feedback at the native low/high boundary. No final media edits."""
import hashlib
import math
import re
import time
from difflib import SequenceMatcher
from pathlib import Path


def _runs(db, threshold, gap=22):
    rows = []
    for i, value in enumerate(db):
        if value <= threshold:
            continue
        if not rows or i - rows[-1][1] >= gap:
            rows.append([i, i + 1, 1])
        else:
            rows[-1][1] = i + 1
            rows[-1][2] += 1
    return [(a, b) for a, b, count in rows if count >= 4]


def _valid_owners(owners, dual):
    # compile_events already binds each reference in first-speaker order.
    if any(type(v) is not int or v not in (0, 1, 2) for v in owners):
        return False
    turns = [v for v in owners if v]
    return bool(turns) and turns[0] == 1 and set(turns) == ({1, 2} if dual else {1})


def _explicit_pause(event):
    return bool(re.search(r'^(?:silence[.!]|silence until the end[.!]|silent (?:hold|eye contact)[.!])|\bin silence[.!]?$',
                          event["local_prompt"].strip(), re.I))


def _gaps(db, owners, edges):
    if (len(db) != 800 or not all(map(math.isfinite, db)) or len(edges) != len(owners) + 1
            or edges[0] != 0 or not 800 <= edges[-1] <= 803
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        return None
    speech = [i for i, owner in enumerate(owners) if owner]
    if not _valid_owners(owners, True):
        return None
    observed = [_runs(db, threshold) for threshold in (-40, -37, -34)]
    if any(len(rows) != len(speech) for rows in observed):
        return None
    spans = []
    for j, i in enumerate(speech):
        a = min(rows[j][0] for rows in observed)
        b = max(rows[j][1] for rows in observed)
        if any(y - x < 18 or x - a > 6 or b - y > 6 for x, y in (r[j] for r in observed)):
            return None
        if min(b, edges[i + 1]) - max(a, edges[i]) < .65 * (b - a):
            return None
        spans.append((a, b))
    intervals = []
    for j, (_, b) in enumerate(spans):
        # Never infer a pause between adjacent authored speech events.
        gap = speech[j] + 1
        if gap >= len(owners) or owners[gap]:
            continue
        # 40 Hz. Retain 300 ms after activity and 250 ms before the next onset.
        # Do not infer that the first loud sample is the first phoneme.
        start = max(b + 12, edges[gap] - 5)
        stop = spans[j + 1][0] - 10 if j + 1 < len(spans) else edges[-1]
        if stop - start >= 10:
            intervals.append((start, stop))
    return intervals, spans


def _adaptive_gaps(db, owners, edges):
    original = _gaps(db, owners, edges)
    if original or len(db) != 800 or not all(map(math.isfinite, db)):
        return original, 0.
    levels = sorted(db)
    # Bound the recovery to clearly separated speech and quiet background.
    peak = levels[719]
    if not -21. <= peak < -12. or peak - levels[199] < 30.:
        return None, 0.
    offset = -12. - peak
    candidate = _gaps([v + offset for v in db], owners, edges)
    if candidate is None:
        return None, 0.
    # All previously identified sounds must be contained in a detected turn.
    for a, b in _runs(db, -40):
        if not any(x <= a and b <= y for x, y in candidate[1]):
            return None, 0.
    return candidate, offset


def _normal(text):
    return ''.join(re.findall(r'[\u3400-\u9fffA-Za-z0-9]', text))


def _aligned(script, text):
    # A timing decision only. Never accept a transcript or pronunciation here.
    if not 16 <= len(script) <= 96 or not .87 <= len(text) / len(script) <= 1.05:
        return False
    def sim(a, b):
        return SequenceMatcher(None, a, b, autojunk=False).ratio()
    return (script[-2:] == text[-2:] and sim(script, text) >= .88
            and sim(script[-7:], text[-7:]) >= .80)


def _complete_ending(script, text):
    """A full reading must be more plausible than an earlier ending with the same suffix."""
    if not _aligned(script, text):
        return False
    if text == script:
        return True
    # Short ASR deletions can hide a deliberately repeated final phrase.
    # A tie means uncertainty. Leave the existing mask alone and try a later pause.
    full = SequenceMatcher(None, script, text, autojunk=False).ratio()
    for t in range(max(2, math.floor(.87 * len(script))), len(script)):
        if script[t-2:t] != script[-2:]:
            continue
        if SequenceMatcher(None, script[:t], text, autojunk=False).ratio() >= full:
            return False
    return True


def _reference(value, words):
    # Optional second line is a position-aligned rendering in the other
    # Chinese script, supplied by the caller. Never passed to the recognizers.
    rows = [_normal(line) for line in value.splitlines()] if value else [words]
    if len(rows) not in (1, 2) or not _aligned(rows[0], words):
        raise ValueError('invalid reference text')
    variants = {}
    if len(rows) == 2:
        if len(rows[0]) != len(rows[1]):
            raise ValueError('unaligned script variants')
        for a, b in zip(*rows):
            if a == b:
                continue
            if (not all('\u3400' <= c <= '\u9fff' for c in (a, b))
                    or b in rows[0] or variants.setdefault(b, a) != a):
                raise ValueError('ambiguous script conversion')
    return rows[0], str.maketrans(variants)


def _paths():
    # Host-provisioned files only, no download, no network, no retained reference audio.
    import folder_paths
    roots = [Path(folder_paths.models_dir) / 'whisper']
    for key in ('whisper', 'stt_whisper', 'stt'):
        try:
            roots += [Path(p) / 'whisper' if key == 'stt' else Path(p)
                      for p in folder_paths.get_folder_paths(key)]
        except KeyError:
            continue
    paths = []
    for key in ('base', 'small'):
        path = next((r / (key + '.pt') for r in roots if (r / (key + '.pt')).is_file()), None)
        if not path:
            raise FileNotFoundError(key)
        paths.append(path)
    return paths


def _verified_paths():
    import whisper
    paths = _paths()
    for key, path in zip(('base', 'small'), paths):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for data in iter(lambda: stream.read(1 << 20), b''):
                digest.update(data)
        if digest.hexdigest() != whisper._MODELS[key].split('/')[-2]:
            raise ValueError('invalid checkpoint')
    return paths


def _readers():
    import whisper
    return [whisper.load_model(str(p), device='cpu') for p in _verified_paths()]


def _preflight(solo):
    # A dialogue worker can report availability without loading a recognizer.
    # This cannot certify another worker. Solo rechecks before any sampling.
    from importlib.util import find_spec
    try:
        if solo:
            import whisper
            from scipy.signal import resample_poly
            if not callable(whisper.load_model) or not callable(resample_poly):
                raise ImportError
            _verified_paths()
            return 'files_verified'
        if not all(find_spec(module) is not None for module in ('scipy', 'whisper')):
            return 'module_unavailable'
        _paths()
        return 'files_present_unverified'
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        if solo:
            raise ValueError('solo feedback requires local verified ASR dependencies') from None
        return 'unconfirmed_' + type(exc).__name__


def _solo(db, mono, reference, ticks, reader_factory):
    from scipy.signal import resample_poly
    script, mapping = reference
    ends = [b for a, b in _runs(db, -37, gap=16) if b - a >= 6 and 380 <= b <= 740]
    if not ends or not 16 <= len(script) <= 96:
        return None
    readers = reader_factory()
    if len(readers) != 2 or readers[0] is readers[1]:
        return None
    samples = resample_poly(mono.detach().cpu().numpy(), 1, 2)
    for b in ends[:5]:
        # Give both readers identical predictions. No hints from the input script.
        wave = samples[:b * 400 + 3840]
        checks = []
        for model in readers:
            result = model.transcribe(wave.copy(), language='zh', initial_prompt=None,
                                      temperature=0, fp16=False, verbose=None,
                                      condition_on_previous_text=False)
            if not _complete_ending(script, _normal(result['text']).translate(mapping)):
                break
            checks.append(True)
        if len(checks) == 2:
            return [(b + 10, ticks)], [(0, b)]
    return None


def _mask(old, proposal, protected):
    if proposal is None:
        return list(old), []
    intervals, spans = proposal
    output = list(old)
    blocked = set()
    for start, end in protected:
        blocked.update(range(math.floor(start * 40), math.ceil(end * 40)))
    for start, stop in intervals:
        stop = min(stop, len(old))
        for t in range(max(0, start), stop):
            if t in blocked:
                continue
            ramp = min(1., (t - start + 1) / 4., (stop - t) / 4. if stop < len(old) else 1.)
            output[t] = max(output[t], ramp)
    # Also fade inwards from explicit protection edges.
    for i in blocked:
        for offset in (-3, -2, -1, 1, 2, 3):
            t = i + offset
            if 0 <= t < len(old):
                output[t] = max(old[t], min(output[t], abs(offset) / 4.))
    if any(output[a:b] != old[a:b] for a, b in spans):
        raise ValueError('speech overlap')
    return output, spans


def _decode(vae, prediction, *, return_stereo=False):
    import torch
    if int(getattr(vae, 'audio_sample_rate_output', vae.audio_sample_rate)) != 32000:
        raise ValueError('requires 32 kHz audio VAE')
    stereo = vae.decode(prediction.detach().clone())
    if (stereo.ndim != 3 or stereo.shape[0] != 1 or stereo.shape[2] != 2 or
            not 640000 <= stereo.shape[1] <= 642400 or not torch.isfinite(stereo).all()):
        raise ValueError('invalid audio prediction')
    stereo = stereo.float()
    # Match the equal-power stereo downmix used for the reference thresholds.
    mono = stereo[0, :640000].sum(1) / (math.sqrt(2.) * (stereo.std() * 5.).clamp_min(1.))
    return (mono.cpu(),stereo) if return_stereo else mono.cpu()


def register(high, trace, spec, plan, vae, mode, protected, active, reference):
    from comfy.patcher_extension import WrappersMP
    import torch
    owners = [row[-1] for row in spec[0]]
    edges = [0] + [round(e['end_frame_exclusive'] * 40 / 24) for e in plan['events']]
    if (trace['mode'] != 'both' or trace['transition'] != 9 or plan['fps'] != 24
            or plan['frame_count'] != 481 or len(trace['mask40Hz']) not in (801, 802, 803)):
        raise ValueError('feedback requires a 20s 9+3 native AV plan')
    prosody = mode == 'solo_prosody_v2'
    if mode == 'dual_gaps_v1':
        if not _valid_owners(owners, True) or reference:
            raise ValueError('requires two bound speakers')
    elif mode == 'solo_end_v1' or prosody:
        if not _valid_owners(owners, False):
            raise ValueError('requires one speaker')
        words = ''.join(re.findall(r'<d>\[Chinese\]([^<>]+)</d>', e['local_prompt'])[0]
                        for owner, e in zip(owners, plan['events']) if owner)
        if prosody:
            from . import solo_prosody
            if not reference or protected:
                raise ValueError('automatic unprotected solo plan only')
            raw_text = reference.splitlines()[0]
            parts = solo_prosody.parse(plan['events'], owners, _normal(raw_text))
        reference = _reference(reference, _normal(words))
    else:
        raise ValueError('unknown feedback policy')
    # Protect action-only intervals and any authored non-speech sound.
    protected = list(protected) + [
        (event['start_frame'] / plan['fps'], event['end_frame_exclusive'] / plan['fps'])
        for owner, event in zip(owners, plan['events'])
        if not owner and not _explicit_pause(event)
    ]
    detail = dict(version='feedback-v1', mode=mode, state='pending', probes=0)
    started_at = time.monotonic()
    detail['solo_preflight'] = _preflight(mode == 'solo_end_v1' or prosody)
    detail['preflight_ms'] = round((time.monotonic() - started_at) * 1000)
    trace['feedback'] = detail

    def outer(executor, *args, **kwargs):
        if (trace['low'] != 9 or trace['high'] != 0 or detail['probes'] or
                trace['plan'] != plan['plan_hash'] or 'preview' not in trace):
            raise RuntimeError('feedback stage order mismatch')
        detail['probes'] += 1
        started = time.monotonic()
        old = trace['mask40Hz']
        with torch.inference_mode(), torch.random.fork_rng(
                devices=[torch.cuda.current_device()] if torch.cuda.is_initialized() else []):
            if prosody:
                wave, stereo = _decode(vae, trace['preview']['samples'], return_stereo=True)
            else:
                wave = _decode(vae, trace['preview']['samples'])
            db = (10 * torch.log10(wave.reshape(800, 800).square().mean(1) + 1.e-12)).tolist()
            if mode == 'dual_gaps_v1':
                proposal, offset = _adaptive_gaps(db, owners, edges)
                detail['detection_offset_db'] = round(offset, 3)
            else:
                try:
                    if prosody:
                        readers = _readers()
                        proposal = _solo(db, wave, reference, len(old), lambda: readers)
                        detail.update(guide_passes=0, confirmation='full' if proposal else 'none')
                        if not proposal:
                            proposal = solo_prosody.recover(db, wave, reference, raw_text, parts, readers, len(old))
                            if proposal:
                                detail['confirmation'] = 'paired'
                        del readers
                    else:
                        proposal = _solo(db, wave, reference, len(old), _readers)
                except (ImportError, AttributeError, KeyError, ValueError, OSError):
                    raise RuntimeError('solo feedback unavailable during sampling') from None
            new, spans = _mask(old, proposal, protected)
            if prosody:
                detail['guidance'] = dict(state='unconfirmed', edits=[])
                if proposal and spans and new != old:
                    detail['guidance'] = solo_prosody.install_guide(
                        vae, stereo, trace['preview']['samples'], parts, db, spans[-1][1], new, active)
            active['high'] = torch.tensor(new)
            changes = sum(a != b for a, b in zip(old, new))
            detail.update(state='applied' if changes else 'unchanged', changes=changes,
                          high_mask40Hz=new, detected=spans,
                          elapsed_ms=round((time.monotonic() - started) * 1000))
        return executor(*args, **kwargs)

    high.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, 'ppc_native_pause_feedback_v1', outer)
