"""Verify an exported shot against the source utterance and its native timestamps."""
import math
import numpy as np
from .verified_tail import spoken_text


def verify_export(source, delivered, rate, expected_source, source_asr, expected_film,
                  film_asr, actual_video_end, required_hold=0.5):
    def reject(reason):
        return {"ready": False, "reason": reason}
    if (not math.isfinite(required_hold) or required_hold < 0 or
            not math.isfinite(actual_video_end) or actual_video_end <= 0 or rate <= 0):
        return reject("invalid timing")
    if not all(isinstance(v, dict) and isinstance(v.get("text"), str)
               for v in (source_asr, film_asr)):
        return reject("missing recognition evidence")
    if not spoken_text(expected_source) or not spoken_text(expected_film):
        return reject("missing expected speech")
    if not spoken_text(expected_film).endswith(spoken_text(expected_source)):
        return reject("source shot is not the final scripted speech")
    if spoken_text(source_asr["text"]) != spoken_text(expected_source):
        return reject("source line incomplete or extra words")
    if spoken_text(film_asr["text"]) != spoken_text(expected_film):
        return reject("export incomplete or extra words")
    stamps = source_asr.get("timestamp")
    if not isinstance(stamps, list) or not stamps:
        return reject("source word timing unavailable")
    units = [word for word in source_asr["text"].split() if spoken_text(word)]
    if len(stamps) != len(units) and len(stamps) != len(spoken_text(source_asr["text"])):
        return reject("word alignment count mismatch")
    last = 0
    for pair in stamps:
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(v) not in (int,float) or not math.isfinite(v) for v in pair) or
                not last <= pair[0] < pair[1]):
            return reject("invalid source word timing")
        last = pair[1]
    source = np.asarray(source, dtype=np.float64)
    delivered = np.asarray(delivered, dtype=np.float64)
    if (source.ndim != 1 or delivered.ndim != 1 or
            not np.isfinite(source).all() or not np.isfinite(delivered).all()):
        return reject("invalid waveform")
    if last / 1000 > len(source) / rate:
        return reject("source word timing outside audio")
    stop = round(last * rate / 1000)
    first = max(0,stop - 2 * rate)
    template = source[first:stop]
    if stop > len(source) or len(template) < rate / 3 or len(delivered) < len(template):
        return reject("insufficient audio for matching")
    template = template - template.mean()
    width = len(template)
    sums = np.r_[0., np.cumsum(delivered)]
    squares = np.r_[0., np.cumsum(delivered**2)]
    power = (squares[width:] - squares[:-width]) - (sums[width:] - sums[:-width])**2/width
    from scipy.signal import correlate

    scores = correlate(delivered, template, mode="valid", method="fft") / (
        np.linalg.norm(template) * np.sqrt(np.maximum(0.,power)) + 1e-12)
    match = int(np.argmax(scores))
    score = scores[match]
    rivals = np.r_[scores[:max(0,match-rate//5)],scores[match+rate//5:]]
    if score < .98 or (len(rivals) and score-rivals.max() < .05):
        return reject("utterance match ambiguous")
    offset = match-first
    start_word = round(stamps[-1][0] * rate / 1000)
    a,b = source[start_word:stop],delivered[start_word+offset:stop+offset]
    if len(a) != len(b) or len(a) < 2 or min(np.std(a),np.std(b)) < 1e-5:
        return reject("final word unavailable")
    final_corr = float(np.corrcoef(a,b)[0,1])
    if final_corr < .97:
        return reject("final word differs from source")
    end = stop/rate+offset/rate
    hold = min(len(delivered)/rate,actual_video_end)-end
    return {"ready":hold+1e-9>=required_hold,"word_end":end,"hold":hold,
            "match":float(score),"last_word_match":final_corr}
