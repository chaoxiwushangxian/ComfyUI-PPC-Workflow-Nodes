"""Conservative crop selector for an already eligible, centered studio insert.
Only returns choices. The caller retains both source crops and the original.
"""
import cv2
import numpy as np
import torch


def _fine_contour(strip, seam):
    # Paired edges in a single channel also catch faint slanted accessories
    # whose luminance matches the background. Test both gradient directions.
    mask = np.zeros(strip.shape[:2], dtype=np.uint8)
    kernel = np.ones((97, 1), dtype=np.uint8)
    for horizontal in (False, True):
        band = strip.transpose(1, 0, 2) if horizontal else strip
        step = cv2.subtract(band[1:], band[:-1], dtype=cv2.CV_16S)
        if not horizontal and seam is not None:
            step[seam] = 0
        rise = cv2.dilate(step, kernel)
        fall = cv2.erode(step, kernel)
        pair = ((step >= 3) & (fall <= -3)) | ((step <= -3) & (rise >= 3))
        if horizontal:
            mask[:, :-1] |= pair.any(axis=2).T
        else:
            mask[:-1] |= pair.any(axis=2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    # Do not count isolated transform-block flecks as continuous contours.
    return n > 1 and int(stats[1:, 2:4].max()) > 34


def _crossing_accessory(frame):
    # A softened narrow feature crossing the cut may have no individually
    # strong pixel steps. Look for a connected line with flanks returning
    # to a similar tone. Test the whole cut rather than selected points.
    # Equal-luminance colors can vanish entirely after conversion to gray.
    return any(_channel_crossing(frame[..., k]) for k in range(3))


def _channel_crossing(gray):
    for side, border in ((gray, 80), (gray[:, ::-1], 80),
                         (gray.T, 144), (gray[::-1].T, 144)):
        strip = side[:, border - 48:border + 49].astype(np.float32)
        profile = cv2.blur(strip, (7, 3))
        for radius, limit, length in ((6, 3.5, 16), (10, 4, 24), (12, 5.5, 24)):
            a = profile[:-2 * radius]
            b = profile[2 * radius:]
            mid = profile[radius:-radius]
            crest = np.maximum(np.minimum(a - mid, b - mid),
                               np.minimum(mid - a, mid - b))
            strong = (np.abs(a - b) <= 3) & (crest >= limit)
            if not strong[:, 48].any():
                continue
            _, _, components, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8))
            for x, _, width, _, _ in components[1:]:
                if x <= 43 and x + width >= 54 and width >= length:
                    return True
        # A feature nearly parallel to the cut needs a normal profile.
        normal = cv2.blur(strip, (3, 5))
        for radius in (12, 16, 20):
            a = normal[:, :-2 * radius]
            b = normal[:, 2 * radius:]
            mid = normal[:, radius:-radius]
            crest = np.maximum(np.minimum(a - mid, b - mid),
                               np.minimum(mid - a, mid - b))
            strong = (np.abs(a - b) <= 4) & (crest >= 4.2)
            if not strong[:, 43 - radius:54 - radius].any():
                continue
            _, _, components, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8))
            for x, _, width, height, _ in components[1:]:
                if x + radius <= 53 and x + radius + width > 43 and height >= 20:
                    return True
    return False


def _soft_margin(frame):
    # Blur can distribute a contour over many pixels. Compare multiple
    # distances normal to each cut, averaging tangentially to reduce noise.
    smooth = cv2.GaussianBlur(frame, (13, 13), 3.0)
    for surface, trim in ((smooth, 80), (smooth.transpose(1, 0, 2), 144)):
        for edge in (surface, surface[:, ::-1]):
            band = np.ascontiguousarray(edge[:, :trim + 72])
            for distance, threshold in ((14, 7), (30, 9), (56, 13)):
                delta = cv2.absdiff(band[:, distance:], band[:, :-distance])
                if cv2.blur(delta.max(axis=2), (3, 17)).max() >= threshold:
                    return True
    return False


def _same_seam(side, row):
    # Compare the transition at the crop to both a strip further out and
    # the opposite edge. Allow a small slope and different lighting offsets.
    # A narrow component can end at the seam and look like vertical
    # resampling. Check for a lateral endpoint before aligning the profiles.
    margin = side[row - 36:row + 37, :96].astype(np.float32)
    around = np.concatenate((margin[:12], margin[-12:]), axis=0)
    texture = float(np.std(around, axis=1).mean())
    # Cancel column-wise illumination before looking for an endpoint.
    # A blurred attachment can be weaker than the edge and local texture.
    # Pool adjacent samples, then compare each channel against its own
    # background variation. Keep uncertain details in the wider framing.
    illumination = (margin[:12].mean(0) + margin[-12:].mean(0)) * .5
    relief = margin[20:-20] - illumination
    change = cv2.blur(relief[:, 12:] - relief[:, :-12], (12, 5))
    peaks = np.abs(change[:, 6:-6]).max(axis=1)
    noise = np.median(peaks, axis=0)
    if np.any(peaks.max(axis=0) > np.maximum(2., 3 * noise + 1.5)):
        return False
    center = margin[18:-18]
    delta = np.abs(center[:, 8:] - center[:, :-8]).mean(2)
    if cv2.blur(delta, (6, 1)).max() >= min(6.5, 1.5 + texture * 6):
        return False
    # Keep color-only differences in uniformly lit backgrounds.
    spread = np.ptp(cv2.blur(center, (8, 1)), axis=1).max()
    if spread > min(14, 2 + texture * 14):
        return False
    inside = side[row - 18:row + 19, 68:84].mean(1, dtype=np.float32)
    floor = inside[:6].mean(0)
    span = inside[-6:].mean(0) - floor
    if np.max(np.abs(span)) < 5:
        return False
    alpha = np.divide(inside - floor, span, out=np.zeros_like(inside),
                      where=np.abs(span) >= 3).clip(0, 1)
    for band in (side[:, 8:24], side[:, -84:-68]):
        outside = band[row - 24:row + 25].mean(1, dtype=np.float32)
        # Natural sloped edges can sit between two sampled rows. Permit
        # subpixel alignment only on softened references; never synthesize
        # intermediate colors at a discrete, single-step transition.
        hard = np.max(np.abs(np.diff(outside, axis=0))) >= .75 * np.max(np.ptp(outside, axis=0))
        for shift in range(13 if hard else 25):
            start = shift if hard else shift // 2
            ref = outside[start:start + len(inside)]
            if not hard and shift % 2:
                ref = (ref + outside[start + 1:start + len(inside) + 1]) * .5
            baseline = ref[:6].mean(0)
            extent = ref[-6:].mean(0) - baseline
            if np.max(np.abs(extent - span)) > 8:
                continue
            # A sharp edge carries no uncertainty from resampling.
            crisp = np.max(np.abs(np.diff(ref, axis=0))) >= .9 * np.max(np.abs(extent))
            expected = inside + (baseline - floor) + alpha * (extent - span)
            if np.max(np.abs(expected - ref)) <= (1 if crisp else 7):
                break
        else:
            return False
    return True


def _edge_spread(strip):
    # Estimate the width of a step without assuming a particular colour.
    # Measure both shoulders separately so symmetric details cannot cancel.
    p = strip.mean(axis=1, dtype=np.float32)
    delta = np.abs(p[8:] - p[:-8])
    row, channel = np.unravel_index(delta.argmax(), delta.shape)
    if row < 20 or row + 29 > len(p):
        return None
    # Estimate shared lighting slope from quiet flanks on both sides.
    # The central step and its shoulders are excluded from this fit.
    t = np.arange(-5, 6, dtype=np.float32)
    y = p[:, channel]
    baseline = (y[row-14:row-3] + y[row+12:row+23]) * .5
    slope = np.dot(baseline, t) / np.dot(t, t)
    if abs(slope) > .04:
        y = y - slope * (np.arange(len(y), dtype=np.float32) - row)
    widths = []
    for split in range(row + 2, row + 7):
        a = y[split-8:split]
        b = y[split:split+8][::-1]
        step = abs(a[0] - b[0])
        if step >= 10:
            error = np.abs(a - a[0]).sum() + np.abs(b - b[0]).sum()
            widths.append(float(error / step))
    # A single centred edge can be compared to a lateral transition.
    # Textured regions cannot calibrate a step response.
    window = y[row-8:row+17]
    low, high = window[:4].mean(), window[-4:].mean()
    step = float(high - low)
    curve = None
    if abs(step) >= 10:
        shape = (window - low) / step
        if np.abs(np.diff(shape)).sum() <= 1.4:
            noise = max(np.ptp(shape[:4]), np.ptp(shape[-4:]))
            curve = shape, float(noise)
    return min(widths, default=None), curve


def _excursion(strip, neutral):
    p = strip.mean(axis=1, dtype=np.float32)
    i = int(np.abs(p[8:] - p[:-8]).max(axis=1).argmax())
    if i < 10 or i + 19 > len(p):
        return True
    band = strip[i-10:i+19].astype(np.float32)
    upper = band[:4].mean(0)
    step = band[-4:].mean(0) - upper
    norm = (step * step).sum(1)
    if np.any(norm < 25):
        return True
    delta = band - upper
    scale = (delta * step).sum(2) / norm
    if neutral:
        # Relative brightness can cross the background level along one
        # attachment. Look for a pair of opposite lobes in the same column.
        # A perspective change shifts the whole transition in one direction.
        relative = (scale - np.median(scale, axis=1, keepdims=True)) * np.sqrt(norm / 3)
        # Suppress isolated column noise without combining opposite
        # deviations over the whole margin.
        relative = cv2.blur(relative, (3, 1))
        pulse = np.minimum(relative.max(0), -relative.min(0))
        noise = max(np.ptp(relative[:4]), np.ptp(relative[-4:]))
        # A spatial trend shared by quiet flank rows is not stochastic
        # noise. Exclude it from the allowance for hiding narrow details.
        variation = np.ptp(step, axis=0).max()
        flank_noise = max(np.ptp(band[:4], axis=0).max(), np.ptp(band[-4:], axis=0).max())
        variation = min(variation, 4*flank_noise)
        # Codec texture changes both the measured step and its quiet flanks.
        limit = min(3.75, .85 + .75*noise + .5*variation)
        # Same-sign features do not have opposite lobes. Also test the
        # absolute excursion, allowing for measured flank and step noise.
        # Ward off a subpixel slope entering just beyond the crop guard.
        peak = np.abs(relative[:, :104]).max()
        return bool(np.any(pulse > limit) or
                    peak > min(9., 1.5 + noise + variation))
    residual = delta - scale[:, :, None] * step
    # Bound tolerance by observed variation on the two stable flanks.
    # An achromatic backdrop provides little chromatic uncertainty.
    chroma = band - np.roll(band, 1, axis=2)
    noise = max(np.ptp(chroma[:4], axis=(0, 1)).max(),
                np.ptp(chroma[-4:], axis=(0, 1)).max())
    pair = residual - np.roll(residual, 1, axis=2)
    double = np.minimum(pair.max(0), -pair.min(0))
    return bool(np.any(double > min(2.5, .75 + noise)) or
                np.abs(pair).max() > min(6., 1.5 + 2*noise))


def _excess_spread(frame):
    mid = frame.shape[1] // 2
    ref = _edge_spread(frame[:, mid-36:mid+36])
    if ref is None or ref[0] is None:
        return True
    # When both plateaus are byte-identical over the full frame width,
    # their single sharp jump has the same width everywhere. Do not
    # extrapolate illumination from outside these plateaus into the step.
    column = frame[:, 0].astype(np.int16)
    row = int(np.abs(np.diff(column, axis=0)).max(axis=1).argmax()) + 1
    uniform_step = (8 <= row <= len(frame) - 8
                    and np.abs(column[row] - column[row-1]).max() >= 10
                    and np.all(frame[row-8:row] == column[row-1])
                    and np.all(frame[row:row+8] == column[row]))
    for side in (frame, frame[:, ::-1]):
        if _excursion(side[:, :96], False) or _excursion(side[:, :112], True):
            return True
        if uniform_step:
            continue
        # Check the trim line independently. Neutral details can be invisible
        # to the colour residual and diluted in the wider background strip.
        for strip in (side[:, 8:72], side[:, 72:96]):
            edge = _edge_spread(strip)
            if edge is None or edge[0] is None or edge[0] > ref[0] + 1/16:
                return True
            # Width alone is insufficient when the two focal planes differ.
            # Compare the full transition in both directions, allowing only
            # translation and quantization/lighting uncertainty at the flanks.
            if ref[1] is not None and edge[1] is not None:
                a, noise_a = ref[1]
                b, noise_b = edge[1]
                error = min(np.max(np.abs(a[5:20] - b[i:i+15])) for i in range(11))
                if error > .02 + min(.025, noise_a + noise_b):
                    return True
    return False


def _unclear_boundary(frame):
    # A soft seam can hide an attachment of the same polarity. Preserve
    # the wide view if the transition lacks a localized step on either side.
    seams = []
    for side, edge in ((frame, 80), (frame[:, ::-1], 80),
                       (frame.transpose(1, 0, 2), 144),
                       (frame[::-1].transpose(1, 0, 2), 144)):
        profile = side[:, edge - 12:edge + 13].mean(1, dtype=np.float32)
        # Apart from a single, sharp, level seam on BOTH sides, require
        # quiet cut lines. A weak blurred step is not proof of clear space.
        delta = profile[8:] - profile[:-8]
        contrast = np.abs(delta).max(axis=1)
        pos = int(contrast.argmax())
        if contrast[pos] >= 5:
            if edge != 80 or not 396 <= pos <= 966:
                return True
            change = np.abs(np.diff(profile[pos:pos + 9], axis=0)).max()
            if change < 6 or change < contrast[pos] * .18:
                return True
            # In flat surroundings, an uninterrupted, blurred horizontal
            # edge has complementary shoulders. An accessory may span the
            # entire border, with no endpoint and no left/right mismatch.
            # Test the absolute edge profile before allowing alignment.
            area = side[pos - 30:pos + 39]
            band = area[:, :96].mean(1, dtype=np.float32)
            opposite = area[:, -96:].mean(1, dtype=np.float32)
            # The two ends of the same tabletop can differ in height.
            # Search within the existing perspective allowance, comparing
            # derivatives so offsets in brightness do not shift the result.
            left = area[18:51, :72].mean(1, dtype=np.float32)
            right = area[:, -72:].mean(1, dtype=np.float32)
            match = min(np.abs(np.diff(left - right[i:i+33], axis=0)).max()
                        for i in range(12, 25))

            def centered(profile):
                return any(np.ptp(profile[i-9:i] + profile[i:i+9][::-1],
                                  axis=0).max() <= 2 for i in range(30, 39))

            # Check each side at its own height. Averaging across a slope
            # broadens the response: also inspect an outer vertical strip.
            # Do not let a tilted far edge mask a near-side attachment.
            outer = area[:, :16].mean(1, dtype=np.float32)
            # Compare neighbouring parts of this margin, even if the
            # opposite margin cannot be aligned. A local row of uniform
            # contrast is not evidence of perspective. A single outer
            # attachment can itself make the opposite edge look different.
            tiles = area[27:42, :64].reshape(15, 4, 16, 3).mean(2, dtype=np.float32)
            spread = np.ptp(np.diff(tiles, axis=0), axis=1)
            level = np.all(spread <= 2)
            if (level or match <= 3) and not centered(outer):
                return True
            if np.abs(np.diff(band - opposite, axis=0)).max() <= 5 and not centered(band):
                return True
            if not _same_seam(side, pos + 4):
                return True
            seams.append((pos, delta[pos]))
        jump = np.abs(profile[32:] - profile[:-32])
        short = np.abs(profile[4:] - profile[:-4])
        peak = cv2.dilate(short, np.ones((41, 1), np.uint8))[14:-14]
        # Only the dominant transition can be treated as a tabletop.
        # A second discrete step within the seam is ambiguous as well.
        step = np.abs(np.diff(profile, axis=0))
        if any(np.any(np.minimum(step[gap:], step[:-gap]) >= 6)
               for gap in range(5, 17)):
            return True
        if np.any((jump >= np.maximum(14, jump.max(0) * .8)) & (peak < jump * .55)):
            return True
    if seams:
        if len(seams) != 2 or _excess_spread(frame):
            return True
        (left, a), (right, b) = seams
        if abs(left - right) > 6 or np.dot(a, b) <= 0:
            return True
        # When the background on both sides is stable, check the
        # unshifted transitions too. An attachment reaching the edge
        # may leave no lateral endpoint anywhere inside the picture.
        row = (left + right) // 2 + 4
        strip = frame[row - 36:row + 37]
        diff = (strip[:, 64:96].mean(1, dtype=np.float32) -
                strip[:, -96:-64].mean(1, dtype=np.float32))
        flank = np.concatenate((diff[:20], diff[-20:]), axis=0)
        variation = np.ptp(flank, axis=0)
        residual = np.abs(diff[20:-20] - np.median(flank, axis=0))
        if variation.max() <= 2.5 and np.any(residual.max(axis=0) > 2 + variation.max()):
            return True
    return False


def _common_light(frame):
    # Estimate only on a uniform foreground surface that crosses a single
    # tabletop. Its change in exposure must agree with both distant margins.
    # Never fit the potential attachment itself, or edit delivery pixels.
    side = np.stack([frame[:, x:x+48].mean(1) for x in (0, 624)], axis=1)
    step = np.abs(side[8:] - side[:-8]).min(axis=(1, 2))
    pos = int(step.argmax())
    if not 396 <= pos <= 966 or step[pos] < 25:
        return None
    y = pos + 4
    start, end = y - 64, y + 64
    core = frame[start:end, 288:384].reshape(128, 3, 32, 3).mean(2)
    if np.ptp(core, axis=2).min() < 8:
        return None
    shifts = core - core.mean(0)
    profile = shifts.mean((1, 2))
    if np.abs(shifts - profile[:, None, None]).max() > 1:
        return None
    if not 5 <= np.ptp(profile) <= 28 or np.abs(np.diff(profile)).max() > 1.7:
        return None
    if np.max(np.abs(profile[6:] - profile[:-6])) > 4:
        return None
    # At most one broad change in direction, with quantization noise.
    if np.abs(np.diff(profile[::4])).sum() > 2*np.ptp(profile) + 3:
        return None
    light = np.zeros(len(frame), dtype=np.float32)
    light[start:end] = profile
    for block, anchor in ((slice(0, start), start), (slice(end, None), end-1)):
        light[block] = profile[anchor-start] + (side[block]-side[anchor]).mean((1,2))
    if np.ptp(light) > 32 or np.abs(np.diff(light)).max() > 1.7:
        return None
    if np.max(np.abs(light[6:] - light[:-6])) > 4:
        return None
    remainder = side - light[:, None, None]
    for background in (remainder[:y-10], remainder[y+10:]):
        if np.ptp(background, axis=0).max() > 1.8:
            return None
    # At the top and bottom the foreground cannot explain a variation.
    # Require independent agreement in the full width of each cropped band.
    for section in (slice(0, 180), slice(-180, None)):
        band = frame[section].reshape(180, 14, 48, 3).mean(2)
        if np.ptp(band - light[section, None, None], axis=0).max() > 1.8:
            return None
    # Recover integer offsets without accumulating drift at quantization
    # boundaries. Use a common offset for all three channels and columns.
    diff = light - np.median(light)
    offset = np.rint(diff - np.median(diff - np.rint(diff))).astype(np.int16)
    corrected = frame.astype(np.int16) - offset[:, None, None]
    if corrected.min() < 0 or corrected.max() > 255:
        return None
    return corrected.astype(np.uint8)


def _table_shadow(panel, width):
    # A local return on just one side is not evidence of table lighting.
    # A diffuse shadow spans both margins and continues well inside the cut.
    depth = 144
    if len(panel) < depth:
        return False
    sides = []
    profiles = []
    kernel = np.ones((depth + 1, 1), np.uint8)
    for side in (panel[:2*depth, :2*width], panel[:2*depth, :-2*width-1:-1]):
        shade = -cv2.blur(side.astype(np.float32), (11, 15))
        prev = cv2.erode(shade, kernel, anchor=(0, depth))
        nxt = cv2.erode(shade, kernel, anchor=(0, 0))
        rise = shade[:depth] - np.maximum(prev[:depth], nxt[:depth])
        profiles.append(rise.reshape(depth, 8, -1, 3).mean(axis=2))
        sides.append(np.count_nonzero(rise.min(axis=2) >= 6, axis=1) >= width + 24)
    if np.count_nonzero(sides[0] & sides[1]) < 24:
        return False
    # Estimate the light field over both margins, in image coordinates.
    # A linear gradient may have very different levels at opposite edges.
    left, right = profiles
    bands = np.concatenate((left, right[:, ::-1]), axis=1)
    offsets = (np.arange(8, dtype=np.float32) + .5) * (width / 4) - panel.shape[1] / 2
    x = np.concatenate((offsets, -offsets[::-1]))
    slope = np.einsum("ijk,j->ik", bands, x) / np.dot(x, x)
    fitted = bands.mean(axis=1, keepdims=True) + slope[:, None, :] * x[None, :, None]
    if np.max(np.abs(bands - fitted)) <= 1.25:
        return True
    # A shadow cast by the central object can deepen toward the centre
    # from both sides. Neither a local peak on one side nor a mismatched
    # colour channel should authorize cropping away the outer edge.
    # Check the whole shadow, not just the peak: a loop superimposed
    # on one side can leave the peak nearly unchanged. Compare equal
    # distances from each edge, allowing different lighting strengths.
    if np.max(np.abs(left.mean(axis=0) - right.mean(axis=0))) >= 6:
        return False
    normalized = []
    for profile in profiles:
        peaks = profile.max(axis=0)
        normalized.append(profile / np.maximum(1, peaks))
        energy = profile.mean(axis=0)
        rim, inner = energy[:2].mean(axis=0), energy[-3:].mean(axis=0)
        if np.any(4*rim < inner) or np.any(3*rim > 2*inner):
            return False
        if np.any(peaks[-3:].mean(axis=0) - peaks[:2].mean(axis=0) < 6):
            return False
        if np.any(np.maximum.accumulate(peaks, axis=0) - peaks > 4):
            return False
    return bool(np.max(np.abs(normalized[0] - normalized[1]).mean(axis=0)) <= .2)


def _soft_return(strip, limit=None):
    # Broad, soft handles may not have a strong gradient along the cut.
    # Test whether a band brightens or darkens and returns toward the same
    # level along its length. A single level step is not such a feature.
    smooth = cv2.blur(strip.astype(np.float32), (11, 15))
    kernel = np.ones((145, 1), np.uint8)
    for signed in (smooth, -smooth):
        before = cv2.erode(signed, kernel, anchor=(0, 144))
        after = cv2.erode(signed, kernel, anchor=(0, 0))
        prominence = signed - np.maximum(before, after)
        if limit is not None:
            right = cv2.erode(signed, kernel.T, anchor=(0, 0))
            left = cv2.erode(signed, kernel.T, anchor=(144, 0))
            # Only the first vertical support window below the table edge
            # can be part of its shadow. Never relax the distant margins.
            prominence = prominence[:, :limit]
            np.minimum(prominence[:144], (signed-np.maximum(left, right))[:144, :limit],
                       out=prominence[:144])
        # Use the strongest channel at each point. This includes every
        # formerly accepted mean response and preserves chromatic contours
        # even when their strongest channel changes along an edge.
        supported = prominence.max(axis=2) >= 6
        # Wide loops can exceed the local search radius in either
        # orientation. Test both returns in this panel only. A table
        # separates panels, so it cannot supply the opposite endpoint.
        section = signed if limit is None else signed[144:, :limit]
        if len(section):
            earlier = np.minimum.accumulate(section, axis=0)
            later = np.minimum.accumulate(section[::-1], axis=0)[::-1]
            span = section - np.maximum(earlier, later)
            # Broad drift needs greater contrast than a local edge.
            supported[-len(section):] |= span.max(axis=2) >= 8
        area = supported.astype(np.uint8)
        # Require spatial support. Thin contours are checked separately.
        if cv2.boxFilter(area, cv2.CV_32S, (24, 24), normalize=False, borderType=cv2.BORDER_CONSTANT).max() >= 320:
            return True
    return False


def _spans_table(frame, seam, width, shadow):
    # On either side of a recognized tabletop, compare the shoulder
    # to its own background. Only combine deviations of the same sign.
    j = seam.stop
    rails = (frame[:, :width], frame[:, :-width-1:-1])
    scores = []
    for rail in rails:
        values = cv2.blur(rail.astype(np.float32), (17, 11))
        def drift(side):
            near = side[:32].mean(0)
            return np.stack((side.max(0) - near, near - side.min(0)))
        common = np.minimum(drift(values[:j-10][::-1]), drift(values[j+6:]))
        scores.append(float(np.quantile(common, .75, axis=1).max()))
    low, high = sorted(scores)
    # A wide object may occupy even the inner comparison strip.
    # A strong return on both surfaces is a veto by default. Only
    # consider lighting if the independent shadow profile agrees.
    if high >= 8 and (not shadow or low < high * .5):
        return True
    # Independent light below a table cannot explain the shape above
    # it. Check for an upper edge or broad attachment in vertical bands,
    # even when both strips are covered to their innermost pixel.
    # Remove a smooth lighting ramp only in the diagnostic, per channel.
    # Exclude the step itself and retain the full spatial sign change.
    block = 16
    count = min(24, seam.start // block)
    if count < 3:
        return True
    coord = np.arange(count, dtype=np.float32) - (count - 1) / 2
    t = coord[:, None, None]
    for rail in rails:
        samples = rail[seam.start-count*block:seam.start]
        profile = samples.reshape(count, block, 4, width//4, 3).mean(axis=(1, 3))
        slope = np.sum(t * profile, axis=0) / np.sum(t*t)
        if np.ptp(profile - t * slope, axis=0).max() > 6:
            return True
    # Keep the near-field linear fit. For taller regions check all rows
    # against smooth broad illumination, allowing gradual curvature.
    # Resampling by area includes both endpoints for odd heights.
    def curved_residual(strip):
        n = (len(strip) + block - 1) // block
        if n < 4:
            return True
        u = np.linspace(-1, 1, n, dtype=np.float32)
        basis = np.stack((np.ones_like(u), u, u * u), axis=1)
        profile = cv2.resize(strip.astype(np.float32), (4, n),
                             interpolation=cv2.INTER_AREA).reshape(n, -1)
        predicted = basis @ (np.linalg.pinv(basis) @ profile)
        return np.ptp(profile - predicted, axis=0).max() > 6

    def common_exposure():
        # A frame-wide light ramp changes the centre of the product and
        # both margins together. Verify it on disjoint interior bands.
        # A return on the sides alone is insufficient evidence.
        surface = frame[j:]
        if len(surface) < 256:
            return False
        bands = 12
        samples = surface[:240].reshape(15, 16, bands, frame.shape[1]//bands, 3)
        values = samples.mean(axis=(1, 3))
        # Use the near surface before the central object ends. The
        # remainder of each side must already have reached a plateau.
        if np.ptp(values[6:, [0, 1, -2, -1]], axis=0).max() > 3:
            return False
        changes = values[:7] - values[6:7]
        x = np.linspace(-1, 1, bands)[:, None]
        basis = np.concatenate((x, np.ones_like(x)), axis=1)
        predicted = (basis @ np.linalg.pinv(basis[3:-3])) @ changes[:, 3:-3]
        if np.abs(predicted - changes).max() > 2:
            return False
        return all(not curved_residual(rail[j+144:]) for rail in rails)

    coherent = None
    for rail in rails:
        if seam.start > count * block and curved_residual(rail[:seam.start]):
            return True
        lower = rail[j:]
        if not shadow:
            if curved_residual(lower):
                if coherent is None:
                    coherent = common_exposure()
                if not coherent:
                    return True
        else:
            # A short diffuse shadow near the table does not rule out an
            # attachment extending through it. Check both shoulders, and
            # check for a separate contour beyond the shadow's footprint.
            if len(lower) < 240:
                return True
            near = lower[:12].reshape(12, 4, width//4, 3).mean(axis=(0, 2))
            far = lower[208:240].reshape(32, 4, width//4, 3).mean(axis=(0, 2))
            # A partial-width attachment may have a moderate mean
            # contrast. Check change in lateral shape as well as level.
            level = near - far
            if (np.ptp(level, axis=0).max() > 5 or np.abs(level).max() > 11
                    or curved_residual(lower[144:])):
                return True
    # A defocused outside shoulder can look like a light ramp.
    # Look for a sustained return toward the background at the inner
    # edge, moving inward from each end and stopping before the seam.
    for view in (frame, frame[:, ::-1]):
        for section in (view[:seam.start], view[seam.stop:][::-1]):
            panel = section[:, :width * 3].astype(np.float32)
            n = len(panel) // 16
            strips = cv2.resize(panel, (24, n), interpolation=cv2.INTER_AREA)
            outer = strips[:, :8].mean(axis=1)
            origin = outer[:2].mean(axis=0)
            departure = np.abs(outer - origin)
            returned = departure[:, None, :] - np.abs(strips[:, 8:] - origin)
            # Require a run at the same position in one channel.
            change = (returned > 7).reshape(n, -1).astype(np.uint8)
            if cv2.erode(change, np.ones((8, 1), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).any():
                return True
    # Contrast can vanish or invert across materials. A weak response
    # below the tabletop must never bypass the upper-margin checks.
    if high < 8:
        return False
    # A common shadow can occupy both margins. Require an additional
    # spatial return toward the interior to flag a symmetric loop.
    waves = []
    for view in (frame, frame[:, ::-1]):
        delta = view[:, :width].mean(1) - view[:, width+104:width+144].mean(1)
        panels = (delta[:j-10][::-1], delta[j+6:])
        if min(map(len, panels)) >= 256:
            a, b = (v[:32].mean(0) - np.median(v[240:320], axis=0) for v in panels)
            if np.any((np.sign(a) == np.sign(b)) & (np.minimum(np.abs(a), np.abs(b)) >= 6)):
                return True
        # The opening can lie off center. Compare the outer and inner
        # bands on the same row, cancelling the common table step.
        trace = cv2.blur(delta, (1, 33))
        top = np.median(trace[j-340:j-260], axis=0)
        bottom = np.median(trace[j+260:j+340], axis=0)
        waves.append(trace[j-205:j+205] - (top + bottom) * .5)
    # Require sustained bilateral support, rather than a shadow peak.
    left, right = waves
    window = np.ones((70, 1), np.uint8)
    for polarity in (-1, 1):
        common = np.minimum(polarity * left, polarity * right)
        if cv2.erode(common, window).max() >= 6:
            return True
    return False


def _room_for_detail(frame):
    if frame.dtype != np.uint8 or frame.shape != (1216, 672, 3):
        return False
    blur = cv2.GaussianBlur(frame, (5, 5), 1).astype(np.float32)
    dx = np.abs(cv2.Sobel(blur, -1, 1, 0) / 4).max(axis=2)
    dy = np.abs(cv2.Sobel(blur, -1, 0, 1) / 4).max(axis=2)
    boundary = np.maximum(dx, dy) > 7
    seam = None
    # A long level tabletop can span both margins. Keep vertical edges,
    # and ignore only a single coherent step, never parallel stripes.
    high = dy > 6
    rows = np.flatnonzero(np.minimum(high[:, :80].mean(1), high[:, -80:].mean(1)) > .3)
    if len(rows):
        if np.ptp(rows) >= 14 or not 400 <= rows[0] <= 970:
            return False
        lo, hi = int(rows[0]) - 6, int(rows[-1]) + 7
        delta = blur[hi, :, :] - blur[lo, :, :]
        sides = np.concatenate((delta[:80], delta[-80:])).mean(axis=1)
        if max((sides > 12).mean(), (sides < -12).mean()) < .9:
            return False
        seam = slice(int(rows[0]) - 3, int(rows[-1]) + 3)
        boundary[lo:hi] &= dx[lo:hi] > 5
    # The existing tight crop trims 80 px horizontally and 144 vertically.
    # Require an extra 14 px clear on all sides and substantial central detail.
    y, x = np.where(boundary)
    if len(x) < 240 or min(np.ptp(x), np.ptp(y)) < 64:
        return False
    if not (x.min() < 336 < x.max() and y.min() < 912 and y.max() > 304):
        return False
    if x.min() < 94 or x.max() >= 578 or y.min() < 158 or y.max() >= 1058:
        return False
    if _unclear_boundary(frame) or _soft_margin(frame) or _crossing_accessory(frame):
        return False
    for panel, width in ((frame, 80), (frame.transpose(1, 0, 2), 144)):
        table = width == 80 and seam is not None
        shadow = table and _table_shadow(panel[seam.stop:], width)
        if table and _spans_table(frame, seam, width, shadow):
            return False
        for rail in (panel[:, :width+144], panel[:, :-width-145:-1]):
            if table and _soft_return(rail[:seam.start, :width]):
                return False
            lower = rail[seam.stop:] if table else rail
            if _soft_return(lower if shadow else lower[:, :width], width if shadow else None):
                return False
    for strip in (frame[:176], frame[-176:]):
        if _fine_contour(strip, None):
            return False
    for strip in (frame[:, :112], frame[:, -112:]):
        if _fine_contour(strip, seam):
            return False
    return True


def _clear_outer_trim(frame):
    # A 608 x 1100 guide still drops 32 columns and 58 rows per side.
    # If close framing was already rejected, require plain outer bands
    # before using even this milder crop. Include a buffer inside each cut.
    for strip in (frame[:70], frame[-70:], frame[:, :44], frame[:, -44:]):
        if np.ptp(strip, axis=(0, 1)).max() > 2:
            return False
    return bool(np.ptp(frame[70:-70, 44:-44], axis=(0, 1)).max() >= 16)


def _source_room(reference):
    # The source and the decoded shot are not registered. The source
    # can veto a crop, never grant it. Inspect at native resolution.
    if not isinstance(reference, torch.Tensor) or reference.ndim != 4:
        return False
    n, h, w, c = reference.shape
    if (n != 1 or c != 3 or min(w, h) < 128 or h*w > 4096*4096 or
            reference.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return False
    image = reference[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        return False
    # No resizing or averaging away narrow details. A studio backdrop
    # may have a gradual vertical falloff and one clear table boundary.
    x, y = (w + 5) // 6, (h + 5) // 6
    if np.ptp(image[y:-y, x:-x], axis=(0, 1)).max() < 16/255:
        return False
    for band in (image[:y], image[-y:]):
        if np.ptp(band, axis=1).max() > 2/255:
            return False
    rails = np.concatenate((image[:, :x], image[:, -x:]), axis=1)
    if np.ptp(rails, axis=1).max() > 2/255:
        return False
    # Compare all pixels on the border strips before allowing a step.
    profile = rails.mean(axis=1)
    jumps = np.flatnonzero(np.abs(np.diff(profile, axis=0)).max(axis=1) > 1.5/255)
    if not len(jumps):
        return True
    if len(jumps) != 1 or not y <= jumps[0] < h-y-1:
        return False
    j = int(jumps[0])
    diff = rails[j+1] - rails[j]
    return bool(np.ptp(diff, axis=0).max() <= 1.5/255 and np.abs(diff.mean(0)).max() >= 6/255)


class PPCStillDetailMargin:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"eligible": ("BOOLEAN", {"default": False}),
                             "guide": ("IMAGE", {"lazy": True})},
                "optional": {"inspect_margin": ("BOOLEAN", {"default": False}),
                             "reference": ("IMAGE", {"lazy": True})}}

    RETURN_TYPES = ("BOOLEAN", "BOOLEAN")
    RETURN_NAMES = ("keep_wide", "keep_full")
    CATEGORY = "PPC/video"
    FUNCTION = "choose"

    def check_lazy_status(self, eligible, guide=None, inspect_margin=False, reference=...):
        if eligible is True and inspect_margin is True:
            return [k for k, v in (("guide", guide), ("reference", reference)) if v is None]
        return []

    def choose(self, eligible, guide=None, inspect_margin=False, reference=...):
        # Disabled reproduces the previous eligibility bit without loading pixels.
        if eligible is not True or inspect_margin is not True:
            return (eligible is True, False)
        if not isinstance(guide, torch.Tensor) or tuple(guide.shape) != (1, 1216, 672, 3):
            return (True, True)
        if guide.dtype not in (torch.float16, torch.float32, torch.bfloat16):
            return (True, True)
        try:
            image = guide[0].detach().to(device="cpu", dtype=torch.float32).numpy()
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                return (True, True)
            frame = np.rint(image * 255).astype(np.uint8)
            if reference is not ... and not _source_room(reference):
                return (True, True)
            if _room_for_detail(frame):
                return (False, False)
            corrected = _common_light(frame)
            if corrected is not None and _room_for_detail(corrected):
                return (False, False)
            return (True, not _clear_outer_trim(frame))
        except (RuntimeError, TypeError, ValueError, cv2.error, MemoryError):
            return (True, True)


NODE_CLASS_MAPPINGS = {"PPCStillDetailMargin": PPCStillDetailMargin}
