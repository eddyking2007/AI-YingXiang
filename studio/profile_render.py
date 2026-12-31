"""Current-frame rendering helpers for turning faces."""

from functools import lru_cache

import cv2
import numpy as np


def _smoothstep(x):
    # Keep NumPy's scalar precision without allocating a clipped array
    # for every landmark threshold.
    if type(x) is float:
        x = np.float64(x)
    if isinstance(x, np.floating):
        if x <= 0:
            return type(x)(0)
        if x >= 1:
            return type(x)(1)
        return x * x * (3 - 2 * x)
    if type(x) is np.ndarray and x.ndim and x.dtype.kind == "f":
        # clip creates a fresh array. Reuse only that storage.
        t = x.clip(0, 1)
        curve = 3 - 2 * t
        t *= t
        t *= curve
        return t
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _skin_sample(image, x, y, scale=1, *, balance=None):
    point = ((float(x) + .5) * scale - .5, (float(y) + .5) * scale - .5)
    patch = cv2.getRectSubPix(image, (6 * scale + 1,) * 2, point)
    blue, green, red, _ = cv2.mean(patch)
    warmth = red - green if balance is None else red * balance[2] - green * balance[1]
    return warmth, .114 * blue + .587 * green + .299 * red


def _eye_colour(image, anchor, side, scale=1):
    """Yellow-blue contrast across the temple. Sample at subpixel locations."""
    x, y = anchor
    def sample(dx, dy):
        at = ((float(x + side * dx) + .5) * scale - .5, (float(y + dy) + .5) * scale - .5)
        area = cv2.getRectSubPix(image, (13 * scale, 9 * scale), at)
        b, g, r, _ = cv2.mean(area)
        light = .114 * b + .587 * g + .299 * r
        return light - b, light
    warm, a = sample(7, 0)
    cool, b = sample(2, -15)
    return warm, cool, min(a, b), max(a, b)


def _photo_eye_colour(crop, anchors):
    if not (30 < anchors[1, 0] - anchors[0, 0] < 44
            and abs(anchors[2, 0] - anchors[:2, 0].mean()) < 6):
        return None
    values = []
    for i, side in enumerate((-1, 1)):
        eye, brow, dark, light = _eye_colour(crop, anchors[i], side)
        # Cool lighting or blue brow makeup on the reference is intentional.
        if not (54 < dark <= light < 239 and eye > -10 and brow >= -1 and max(eye, brow) < 48):
            return None
        values.append(eye - brow)
    if abs(values[0] - values[1]) > 14:
        return None
    return max(0., *values)


def _socket(image, eye, direction, cheek, scale):
    """Measure the local yellow cast below the lid relative to the cheek."""
    def sample(x, y):
        at = ((float(x) + .5) * scale - .5, (float(y) + .5) * scale - .5)
        area = cv2.getRectSubPix(image, (9 * scale, 5 * scale), at)
        b, g, r, _ = cv2.mean(area)
        light = .114 * b + .587 * g + .299 * r
        return light - b, light
    patch, low = sample(eye[0] + 6 * direction, eye[1] + 7)
    skin, high = sample(*cheek)
    return patch - skin, skin, min(low, high), max(low, high)


def _photo_socket(crop, anchors):
    if not (30 < anchors[1, 0] - anchors[0, 0] < 44
            and abs(anchors[2, 0] - anchors[:2, 0].mean()) < 6):
        return None
    values = []
    for eye, direction in zip(anchors[:2], (-1, 1)):
        cast, skin, lo, hi = _socket(crop, eye, direction, eye + (0, 20), 1)
        if not (52 < lo <= hi < 235 and 2 < skin < 48 and abs(cast) < 25):
            return None
        # A bright reference can have twice the colour contrast of the
        # same skin in a dim room. Save a ratio and bound near-neutral skin.
        values.append(cast / max(10., skin))
    return max(0., *values)


def _under_eye(face, crop, anchors, photo):
    """Cool a spurious yellow patch without recolouring the iris or lashes."""
    if photo is None:
        return face
    span = anchors[1, 0] - anchors[0, 0]
    yaw = anchors[2, 0] - anchors[:2, 0].mean()
    if not (6 < span < 26 and abs(yaw) > 8):
        return face
    direction = 1 if yaw < 0 else -1
    eye = anchors[int(yaw < 0)]
    x, y = eye
    cheek = anchors[2] + (24 * direction, 3)
    if not (32 < x < 96 and 34 < y < 66 and 15 < cheek[0] < 112 and 16 < cheek[1]-y < 32):
        return face
    scale = len(face) // 128
    cast, base, lo, hi = _socket(face, eye, direction, cheek, scale)
    live, skin, a, b = _socket(crop, eye, direction, cheek, 1)
    normal = max(photo * base, live, 0.)
    extra = cast - normal
    if extra <= 3 or min(skin, base) <= 1:
        return face
    strength = _smoothstep((26-span)/9) * _smoothstep((abs(yaw)-8)/5) * _smoothstep((span-6)/5)
    strength *= _smoothstep((min(a, lo)-46)/34) * _smoothstep((240-max(b, hi))/18)
    strength *= _smoothstep((min(base, skin)-1)/6) * _smoothstep((extra-3)/6)
    if strength < .02:
        return face
    left, top = round(x)-24, round(y)
    box = np.s_[top*scale:(top+20)*scale, left*scale:(left+48)*scale]
    tile = face[box]
    u = ((np.arange(48*scale, dtype='f') + .5)/scale + left - .5 - float(x)) * direction
    v = (np.arange(20*scale, dtype='f')[:, None] + .5)/scale + top - .5 - float(y)
    weight = _smoothstep((15-abs(u-6))/9) * _smoothstep((v-3)/3) * _smoothstep((17-v)/6)
    blue, green, red = cv2.split(tile.astype(np.float32))
    light = .114*blue + .587*green + .299*red
    surplus = light - blue - np.float32(base+normal+1)
    weight *= _smoothstep((light-38)/28) * _smoothstep((230-light)/30)
    weight *= _smoothstep((red-green-3)/10) * _smoothstep((42-surplus)/19)
    gain = weight * np.float32(strength) * np.clip(surplus, 0, min(15., extra))
    if gain.max() < .5:
        return face
    # Keep red minus green and BT.601 luminance fixed.
    out = face.copy()
    out[box] = cv2.add(tile, cv2.merge((.886*gain, -.114*gain, -.114*gain)), dtype=cv2.CV_8U)
    return out


def _corner_depth(image, x, y):
    # A real, thin mouth seam can be darker than a generated wide shadow.
    # Compare the width of the dark band as well as its centre. Let the
    # central five rows slide slightly to tolerate a tilted mouth.
    scale = len(image) // 128
    center = ((float(x) + .5) * scale - .5, (float(y) + .5) * scale - .5)
    strip = cv2.getRectSubPix(image, (5 * scale, 15 * scale), center)
    if scale != 1:
        strip = cv2.resize(strip, (5, 15), interpolation=cv2.INTER_AREA)
    line = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).mean(axis=1, dtype=np.float32)
    cheek = .5 * (line[:3].mean() + line[-3:].mean())
    return cheek, np.sort(line[4:11])[:5].mean()


def _closed_wing(face, crop, anchors, live):
    """Taper a generated crease extending onto the visible cheek during a turn."""
    if live is None or live.shape != (478, 2) or not np.isfinite(live).all():
        return face
    yaw = anchors[2, 0] - anchors[:2, 0].mean()
    span = anchors[1, 0] - anchors[0, 0]
    if not (2 < abs(yaw) < 16 and span > 24):
        return face
    side = 1 if yaw > 0 else -1
    x, y = live[61 if side == 1 else 291]
    offset = side * (x - anchors[3 if side == 1 else 4, 0])
    gap = live[14, 1] - live[13, 1]
    if not (38 < x < 90 and 80 < y < 103 and -1.4 < gap < 2 and -2.75 < offset < 6):
        return face
    # Use the current camera image only for a local contrast bound. A crease
    # already present on the cheek must not trigger a correction.
    cheek, shadow = _corner_depth(crop, x - 2.5 * side, y)
    skin, dip = _corner_depth(face, x - 2.5 * side, y)
    excess = skin * min(1., shadow / max(1., cheek)) - dip - 1.25
    if excess <= 0 or skin <= 55 or cheek <= 45:
        return face
    # expression.visibility stops measuring the mesh at span 24 or offset
    # 16. Fade before either boundary instead of dropping a full correction.
    confidence = _smoothstep((abs(yaw) - 2) / 4.5)
    confidence *= min(_smoothstep(span - 24), (16 - abs(yaw)) / 4)
    confidence *= _smoothstep((offset + 2.75) / 3.4) * _smoothstep((6 - offset) / 2)
    confidence *= _smoothstep((2 - gap) / .55) * _smoothstep((gap + 1.4) / .8)
    confidence *= _smoothstep((skin - 55) / 38) * _smoothstep((cheek - 45) / 30)
    confidence *= _smoothstep((dip / skin - .42) / .23)
    if confidence * min(16., excess) < .5:
        return face
    scale = len(face) // 128
    cx, cy = round(float(x)), round(float(y))
    box = np.s_[(cy - 6)*scale:(cy + 7)*scale, (cx - 8)*scale:(cx + 9)*scale]
    patch = face[box]
    u = ((np.arange(patch.shape[1], dtype=np.float32) + .5) / scale + (cx - x) - 8.5) * side
    v = (np.arange(patch.shape[0], dtype=np.float32)[:, None] + .5) / scale + (cy - y) - 6.5
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    red = cv2.subtract(patch[:, :, 2], patch[:, :, 1], dtype=cv2.CV_32F)
    edge = _smoothstep((u + 7) / 3) * _smoothstep((1.35 - u) / 2.35)
    edge = edge * _smoothstep((5 - abs(v)) / 2.6) * _smoothstep((gray / skin - .38) / .25)
    edge *= _smoothstep((red - 11) / 10) * _smoothstep((48 - red) / 12)
    # Protect narrow lines against their vertical neighbourhood. A broad
    # flat shadow has no such edge. The blurred pixels never enter output.
    local = cv2.blur(gray, (1, 4 * scale + 1))
    edge *= 1 - .84 * _smoothstep((local - gray - 7) / 12)
    amount = np.minimum(np.clip((skin - gray - 2) * .65, 0, 16), excess)
    lift = confidence * edge * amount
    if lift.max() < .5:
        return face
    out = face.copy()
    out[box] = cv2.add(patch, cv2.merge((lift, lift, lift)), dtype=cv2.CV_8U)
    return out


def _profile_eye_colour(face, crop, anchors, photo):
    """Correct an orange eye socket paired with a blue brow, preserving luma."""
    if photo is None:
        return face
    span = anchors[1, 0] - anchors[0, 0]
    yaw = anchors[2, 0] - anchors[:2, 0].mean()
    if not (0 < span < 26 and abs(yaw) > 8):
        return face
    side = 1 if yaw < 0 else -1
    near = anchors[int(yaw < 0)]
    x, y = near
    if not (32 < x < 96 and 34 < y < 66):
        return face
    scale = len(face) // 128
    eye, brow, a, b = _eye_colour(face, near, side, scale)
    live, upper, c, d = _eye_colour(crop, near, side)
    excess = eye - brow - max(photo, live - upper)
    if excess <= 3:
        return face
    weight = _smoothstep((26 - span) / 10) * _smoothstep((abs(yaw) - 8) / 5)
    weight *= _smoothstep((min(a, c) - 45) / 46) * _smoothstep((248 - max(b, d)) / 23)
    weight *= _smoothstep((eye - live - 4) / 8) * _smoothstep((upper - brow + 3) / 7)
    amount = np.float32(min(15, .90 * (excess - 2)) * weight)
    if amount < .5:
        return face
    ix, iy = round(x), round(y)
    box = np.s_[(iy-28)*scale:(iy+16)*scale, (ix-28)*scale:(ix+28)*scale]
    patch = face[box]
    blue, green, red = cv2.split(patch)
    u = ((np.arange(patch.shape[1], dtype=np.float32) + .5) / scale + ix - 28.5 - x) * side
    v = (np.arange(patch.shape[0], dtype=np.float32)[:, None] + .5) / scale + iy - 28.5 - y
    lower = _smoothstep((v+9)/8) * _smoothstep((14-v)/10) * _smoothstep((20-abs(u-6))/11)
    higher = _smoothstep((v+26)/10) * _smoothstep((-v-6)/8) * _smoothstep((19-abs(u-2))/10)
    light = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    yellow = light - blue
    lower *= _smoothstep((yellow - live - 2)/11)
    higher *= _smoothstep((upper - yellow - 1)/9)
    mask = _smoothstep((light-49)/48) * _smoothstep((245-cv2.max(blue,red).astype(np.float32))/20)
    mask *= _smoothstep((red.astype(np.float32) - green + 3)/13) * _smoothstep((66 - abs(yellow))/20)
    delta = amount * mask * (lower - .20 * higher)
    # A blue-grey streak can have almost equal red and green, so the skin
    # mask above misses its centre. Require warm light in the live brow
    # and a matching socket error. Taper to zero before the eyelid.
    strength = _smoothstep((amount - .5) / 5) * _smoothstep((upper - brow - 4) / 6)
    strength *= _smoothstep((upper - 5) / 6)
    if strength > .01:
        band = _smoothstep((v + 23) / 6) * _smoothstep((-v - 7) / 4)
        band = band * _smoothstep((15 - abs(u)) / 7)
        band *= _smoothstep((light - 55) / 38) * _smoothstep((233 - light) / 32)
        band *= _smoothstep((red.astype(np.float32) - green + 9) / 8)
        band *= _smoothstep((yellow + 24) / 10)
        # Aim just above neutral and subtract only what the first pass missed.
        repair = strength * band * np.clip(3 - yellow, 0, 16)
        delta -= np.maximum(repair - amount * mask * .20 * higher, 0)
    diff = cv2.merge((delta, delta * .09, delta * -.55))
    fixed = face.copy()
    fixed[box] = cv2.add(patch, diff, dtype=cv2.CV_8U)
    return fixed


def _cheek_bands(image, points, scale):
    """Measure local dips relative to the gradient between cheekbone and jaw."""
    strip = cv2.remap(image, (points + .5) * scale - .5, None, cv2.INTER_LINEAR)
    top, dark, cast, jaw = [cv2.mean(strip[start:stop])[:3] for start, stop in
                            ((0, 9), (11, 18), (16, 23), (26, 35))]
    def levels(bgr):
        b, g, r = bgr
        return .114*b + .587*g + .299*r, r - g, g - (b + r) / 2

    a, b, c, d = map(levels, (top, dark, cast, jaw))
    # Strip centres lie at 15, 25, 30 and 41 in eye-to-mouth coordinates.
    shade = a[0] + (d[0] - a[0]) * (10/26) - b[0]
    red = a[1] + (d[1] - a[1]) * (15/26) - c[1]
    green = c[2] - a[2] - (d[2] - a[2]) * (15/26)
    return shade, red, green, min(a[0], b[0], d[0]), max(a[0], b[0], d[0])


def _cheek_spot(face, crop, anchors):
    """Attenuate a dark magenta island appearing only on the generated cheek."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if not (0 < span < 25 and abs(shift) > 8):
        return face
    side = 1 if shift > 0 else -1
    eye, lip = anchors[[0, 3] if side > 0 else [1, 4]]
    dx, dy = lip - eye
    if not (25 < dy < 57 and abs(dx) < 23 and 40 < eye[0] < 88):
        return face

    # Compare a small core with its surround in the 128px alignment.
    # Keep the sampling grid fixed as landmarks pass a half-pixel boundary.
    left = 6 if side > 0 else 50
    scale = len(face) // 128
    box = np.s_[42*scale:104*scale, left*scale:(left+72)*scale]
    patch = face[box]
    small = cv2.resize(patch, (72, 62), interpolation=cv2.INTER_AREA).astype(np.float32)

    def contrast(image):
        ring = (441*cv2.blur(image, (21, 21)) - 169*cv2.blur(image, (13, 13))) / 272
        b, g, r = cv2.split(cv2.blur(image, (7, 7)) - ring)
        return (b+r)*.5-g, -.114*b-.587*g-.299*r, r-g

    generated = contrast(small)
    if generated[0].max() <= 3.5:
        return face
    camera = contrast(crop[42:104, left:left+72].astype(np.float32))
    purple, shade, red = (a - np.maximum(b, 0) for a, b in zip(generated, camera))
    evidence = _smoothstep((purple-3.5)/3.5) * _smoothstep((shade-7)/9) * _smoothstep((red-2)/6)
    if not evidence.any():
        return face
    y, x = np.indices(evidence.shape, dtype=np.float32)
    v = (y + 42 - eye[1]) / dy
    u = (eye[0] + dx*v - x - left) * side
    evidence *= _smoothstep((u-5)/5) * _smoothstep((30-u)/6)
    evidence *= _smoothstep((v-.20)/.18) * _smoothstep((.81-v)/.15)
    # Require support across an area. A single dark pore or lip edge
    # must not switch on a whole cheek correction.
    area = _smoothstep((cv2.blur(evidence, (7, 7))-.06)/.28)
    if not area.any():
        return face
    area = cv2.dilate(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    weight = cv2.GaussianBlur(area, (13, 13), 1.7)
    weight *= _smoothstep((25-span)/7) * _smoothstep((abs(shift)-8)/5)
    weight *= _smoothstep((u+1)/6) * _smoothstep((36-u)/9)
    weight *= _smoothstep((v-.12)/.16) * _smoothstep((.92-v)/.14)
    # Exclude the entire spot from the colour estimate. A moving annulus
    # would sample the opposite edge and leave a dark ring. Subtract at
    # output resolution so the original fine detail survives enhancement.
    valid = 1 - cv2.GaussianBlur(area, (9, 9), 1.5)
    total = cv2.GaussianBlur(valid, (31, 31), 6.)
    predicted = cv2.GaussianBlur(small*valid[..., None], (31, 31), 6.)
    predicted /= np.maximum(total[..., None], .01)
    _, green, red = cv2.split(small)
    weight *= _smoothstep((red-green+1)/10) * _smoothstep((green-15)/32)
    weight *= _smoothstep((total-.01)/.06)
    if scale > 1:
        predicted = cv2.resize(predicted, None, fx=scale, fy=scale)
        weight = cv2.resize(weight, None, fx=scale, fy=scale)
    blur = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), .32*scale)
    correction = np.clip(predicted-blur, -4, 37) * (.96*weight[..., None])
    result = face.copy()
    result[box] = cv2.add(patch, correction, dtype=cv2.CV_8U)
    return result


def _profile_cheek(face, crop, anchors):
    """Reduce an extra grey-green stripe below the visible cheekbone on turns."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if not (0 < span < 40 and abs(shift) > 1):
        return face
    side = 1 if shift > 0 else -1
    eye, lip = anchors[[0, 3] if side > 0 else [1, 4]]
    dx, dy = lip - eye
    if not (24 < dy < 61 and abs(dx) < 24):
        return face
    scale = len(face) // 128
    u, t = np.meshgrid(np.arange(4, 19, 2, dtype='f'), np.arange(11, 46, dtype='f'))
    v = (t - .3 * (u - 10)) / 42
    points = np.float32(eye + (lip - eye) * v[..., None])
    points[:, :, 0] -= side * u
    if not (points.min() >= 1 and points.max() <= 126):
        return face
    shade, red, green, lo, hi = _cheek_bands(face, points, scale)
    if shade <= 2 or red <= 1 or green <= .5:
        return face
    # Respect real side lighting. The camera contributes only aggregate
    # contrasts, never colour samples or pixels to paste into the output.
    a, b, c, low, high = _cheek_bands(crop, points, 1)
    shade -= max(0., a)
    red -= max(0., b)
    green -= max(0., c)
    weight = _smoothstep((40-span)/9) * _smoothstep((abs(shift)-1)/6)
    weight *= _smoothstep((min(low, lo)-40)/36) * _smoothstep((246-max(high, hi))/24)
    weight *= _smoothstep((shade-2)/4) * _smoothstep((red-1)/3) * _smoothstep((green-.5)/1.5)
    if weight < .03:
        return face

    left, top = np.maximum(np.floor(points.min((0, 1)) - 15), 0).astype(int)
    right, bottom = np.minimum(np.ceil(points.max((0, 1)) + 16), 128).astype(int)
    box = np.s_[top*scale:bottom*scale, left*scale:right*scale]
    patch = face[box]
    y = (np.arange(patch.shape[0], dtype='f')[:, None] + .5) / scale + top - .5
    x = (np.arange(patch.shape[1], dtype='f') + .5) / scale + left - .5
    v = (y - eye[1]) / dy
    u = (eye[0] + dx*v - x) * side
    t = 42*v + .3*(u-10)
    # Stay outside the eye, nose and lip. Fade before the ear and hair.
    mask = _smoothstep(u/6) * _smoothstep((27-u)/10) * _smoothstep((v*42-6)/7)
    blue, g, r = cv2.split(patch.astype(np.float32))
    mask *= _smoothstep((r-g-3)/12) * _smoothstep((g-blue+4)/10)
    mask *= _smoothstep((g-40)/40) * _smoothstep((248-r)/26)
    mask *= weight
    # Preserve cheek depth even when the input is flatly lit. The cast sits
    # below the shadow. Split the tint across both opponent channels so
    # correcting green does not simply turn the stripe orange.
    light = mask * min(4., .4*shade) * _smoothstep((11-abs(t-25))/8)
    warmth = mask * min(7., .77*red, 1.25*green) * _smoothstep((12-abs(t-30))/8)
    # For B:G:R offsets of (1/3, 0, 1), remove .114/3 + .299 of the shift.
    neutral = light - .337*warmth
    out = face.copy()
    delta = cv2.merge((neutral + warmth/3, neutral, neutral + warmth))
    out[box] = cv2.add(patch, delta, dtype=cv2.CV_8U)
    return out


def _photo_nose(crop, anchors):
    """Retain the selected photo's tip-to-cheek red contrast, not its pixels."""
    x, y = anchors[2]
    if not (30 < anchors[1, 0] - anchors[0, 0] < 44 and 55 < x < 73 and 63 < y < 80
            and abs(x - anchors[:2, 0].mean()) < 6):
        return None
    left, a = _skin_sample(crop, x - 18, y)
    right, b = _skin_sample(crop, x + 18, y)
    tip, c = _skin_sample(crop, x, y)
    if min(a, b, c) < 50 or max(a, b, c) > 239 or abs(a - b) > 50 or abs(left - right) > 18:
        return None
    return max(0., tip - (left + right) * .5)


def _profile_tone(face, crop, anchors, photo, *, balance=None):
    """Reduce excess profile redness without borrowing texture or darkening the tip."""
    if photo is None:
        return face
    span = anchors[1, 0] - anchors[0, 0]
    x, y = anchors[2]
    yaw = x - anchors[:2, 0].mean()
    if not (0 < span < 23 and abs(yaw) > 9 and 43 < x < 86 and 53 < y < 80
            and anchors[3:, 1].min() > y + 13):
        return face
    side = 1 if yaw > 0 else -1
    scale = len(face) // 128
    # Both measures are relative to the visible cheek in the same light.
    tip, light = _skin_sample(face, x - side * 4, y - 1, scale)
    cheek, skin = _skin_sample(face, x - side * 23, y + 3, scale)
    live, a = _skin_sample(crop, x - side * 4, y - 1)
    base, b = _skin_sample(crop, x - side * 23, y + 3)
    excess = tip - cheek - max(photo, live - base)
    # A red arc on the visible nose wing can be missed by a neutral tip.
    # Allow some natural flush there even when the photo tip is neutral.
    wing, wing_light = _skin_sample(face, x - side * 13, y + 2, scale)
    source, source_light = _skin_sample(crop, x - side * 13, y + 2)
    natural = max(5., photo + 3, source - base)
    ring = wing - cheek - natural
    if excess <= 4 and ring <= 1:
        return face
    strength = _smoothstep((23 - span) / 8) * _smoothstep((abs(yaw) - 9) / 4)
    strength *= _smoothstep((anchors[3:, 1].min() - y - 13) / 3) * _smoothstep(span / 6)
    # Assess skin and vivid makeup under neutral light. Leave local
    # differences, brightness and highlight protection in camera space.
    skin_tone = cheek if balance is None else _skin_sample(
        face, x - side * 23, y + 3, scale, balance=balance)[0]
    strength *= _smoothstep((min(skin, light, a, b) - 48) / 45) * _smoothstep((skin_tone - 6) / 10)
    strength *= _smoothstep((246 - max(light, skin, a, b)) / 24)
    amount = np.float32(strength * _smoothstep((excess - 4) / 7) * min(14, (excess - 3) * .80))
    wing_amount = strength * _smoothstep((ring - 1) / 4) * min(14., .95 * ring)
    wing_amount *= _smoothstep((min(wing_light, source_light) - 48) / 39)
    wing_amount *= _smoothstep((246 - max(wing_light, source_light)) / 24)
    if max(amount, wing_amount) < .5:
        return face
    cx, cy = round(x), round(y)
    box = np.s_[(cy - 16)*scale:(cy + 11)*scale, (cx - 19)*scale:(cx + 19)*scale]
    patch = face[box]
    blue, green, red = cv2.split(patch)
    warm = cv2.subtract(red, green, dtype=cv2.CV_32F)
    u = ((np.arange(patch.shape[1], dtype=np.float32) + .5) / scale + np.float32(cx - 19.5 - x)) * side
    v = (np.arange(patch.shape[0], dtype=np.float32)[:, None] + .5) / scale + np.float32(cy - 16.5 - y)
    weight = _smoothstep((u + 18) / 9) * _smoothstep((8 - u) / 6)
    weight = weight * (_smoothstep((v + 15) / 10) * _smoothstep((10 - v) / 6))
    change = amount * weight
    if wing_amount >= .5:
        window = _smoothstep((u + 19) / 4) * _smoothstep((-u - 3) / 5)
        window = window * (_smoothstep((v + 7) / 6) * _smoothstep((10 - v) / 5))
        # Limit each pixel to its excess. Never add two corrections at the seam.
        limit = .95 * np.maximum(warm - np.float32(cheek + natural), 0.)
        change = np.maximum(change, window * np.minimum(limit, np.float32(wing_amount)))
    # Protect neutral highlights, deep folds, clipped channels and vivid makeup.
    pigment = warm if balance is None else cv2.addWeighted(
        red, float(balance[2]), green, -float(balance[1]), 0, dtype=cv2.CV_32F)
    change *= _smoothstep((warm - np.float32(cheek + 1)) / 9) * _smoothstep((82 - pigment) / 18)
    change *= _smoothstep((green.astype(np.float32) - .47 * skin) / (.30 * skin))
    change *= _smoothstep((250 - cv2.max(blue, red).astype(np.float32)) / 14)
    # Approximately orthogonal to the BGR luminance vector.
    delta = cv2.merge((change * .10, change * .32, change * -.67))
    result = face.copy()
    result[box] = cv2.add(patch, delta, dtype=cv2.CV_8U)
    return result


@lru_cache(maxsize=2)
def _nose_grid(scale):
    y, x = np.indices((30 * scale, 40 * scale), np.float32)
    return x, y, (x + .5) / scale - 20.5, (y + .5) / scale - 15.5


def _nose_motion(face, anchors):
    """Dampen excessive nose parallax in the aligned, generated face.

    A nose on a turning face moves laterally relative to both the eyes and
    the mouth. Use that displacement, never a lagged screen position. Pin
    the lids, lips and silhouette and fade out as the far eye disappears.
    """
    if (getattr(anchors, "shape", None) != (5, 2) or not np.isfinite(anchors).all()
            or anchors[3, 0] >= anchors[4, 0]
            or not anchors[:2, 1].max() < anchors[2, 1] < anchors[3:, 1].min()):
        return face
    x, y = anchors[2]
    span = anchors[1, 0] - anchors[0, 0]
    if not (24 < span < 46 and 42 < x < 85 and 63 < y < 80):
        return face
    eyes = anchors[:2, 0].mean()
    lips = anchors[3:, 0].mean()
    yaw = x - (eyes + lips) * .5
    strength = _smoothstep((span - 24) / 8) * _smoothstep((16 - abs(x - eyes)) / 6)
    shift = float(1.1 * np.tanh(yaw * .13) * strength)
    if not np.isfinite(shift) or abs(shift) < .04:
        return face
    scale = len(face) // 128
    cx, cy = round(x), round(y)
    box = np.s_[(cy - 15)*scale:(cy + 15)*scale, (cx - 20)*scale:(cx + 20)*scale]
    u, v, dx, dy = _nose_grid(scale)
    radius = ((dx + (cx - x)) / 14)**2 + ((dy + (cy - y)) / 11)**2
    gain = _smoothstep((1 - radius) / .95)
    result = face.copy()
    result[box] = cv2.remap(face[box], (u + shift * scale * gain).astype(np.float32), v,
                            cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return result


def _closed_corner(crop, cx, cy, dx, dy, sign, width):
    """Use the current, visible lip only to veto relighting during speech."""
    patch = crop[cy - 9:cy + 9, cx - 12:cx + 12]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    red = cv2.subtract(patch[:, :, 2], patch[:, :, 1], dtype=cv2.CV_32F)
    u = (np.arange(-12, 12, dtype=np.float32) + dx) * sign
    v = np.arange(-9, 9, dtype=np.float32)[:, None] + dy
    side = _smoothstep((-u - 2) / 3) * _smoothstep((11 - abs(u)) / 2)
    side = side * _smoothstep((7 - abs(v)) / 3)
    skin = float((gray * side).sum() / max(1., side.sum()))
    if skin < 40:
        return 0.
    # Continuous support around the crease. A dark cavity or a light,
    # desaturated tooth anywhere in the centre is sufficient to opt out.
    inside = _smoothstep((u + 2) / 2) * _smoothstep((min(width, 11.) - u) / 2)
    inside = inside * _smoothstep((4 - abs(v)) / 2)
    reliable = _smoothstep((gray / skin - .45) / .20) * _smoothstep((red - 5) / 9)
    reliable *= _smoothstep((1.17 - gray / skin) / .15)
    return float(1 - (inside * (1 - reliable)).max())


def _seam_support(crop, anchors):
    """Check beyond the near corner for a break in the dark line of a closed lip."""
    left, right = anchors[3:]
    # Follow the tilt, leaving out the outer corners. A tooth behind the
    # far half can be outside the little patch used for corner relief.
    t = np.linspace(.16, .84, 13, dtype=np.float32)[:, None]
    line = left + (right - left) * t
    if line.min() < 4 or line.max() > 123:
        return 0.
    grid = np.repeat(line.astype(np.float32)[None], 7, axis=0)
    grid[:, :, 1] += np.arange(-3, 4, dtype=np.float32)[:, None]
    # Rounding twice (interpolation and grayscale) can change the minimum
    # by a whole level and toggle lower-lip relief on a tiny pose change.
    strip = cv2.remap(crop.astype(np.float32), grid, None, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    spread = float(np.ptp(gray.min(axis=0))) / max(1., gray.mean())
    return float(_smoothstep((.17 - spread) / .038))


def _lower_lip_light(live, projected, u, v, width, cheek, skin, photo):
    """Separate a flattened lower lip from the crease without drawing a new lip."""
    # Broad bands move with the visible corner. A raised bright middle
    # (teeth), a dark cavity, and a well lit lower lip need no relief.
    along = _smoothstep((u + 1) / 3) * _smoothstep((min(width, 11) - u) / 3)
    line = along * _smoothstep((1.65 - abs(v)) / 1.2)
    extent = along * _smoothstep((6.5 - v) / 2.45)
    lower = extent * _smoothstep((v - .95) / 1.3)
    difference = lower / max(1., lower.sum()) - line / max(1., line.sum())
    contrast = float((live * difference).sum()) / max(1., cheek)
    skin = max(1., skin)
    current = float((projected * difference).sum()) / skin
    support = _smoothstep((photo[1] - .62) / .16) * _smoothstep((contrast - .025) / .065)
    support *= _smoothstep((.19 - current) / .09) * _smoothstep((contrast - current - .01) / .055)
    # A closed crease can sit above the visible corner. Only extend
    # the upper edge of the relief when both images support that offset.
    if support > 0 and width > 8:
        band = along * _smoothstep((3.5 - abs(v)) / 1.5)

        def above_corner(gray, threshold, reference):
            shadow = band * np.maximum(0, threshold - gray / max(1., reference))
            return -float((shadow * v).sum()) / max(.1, float(shadow.sum()))

        rise = .85 * _smoothstep((width - 8) / 4)
        rise *= _smoothstep((above_corner(live, .92, cheek) + .15) / .45)
        rise *= _smoothstep((above_corner(projected, .88, skin) + .065) / .24)
        lower = extent * _smoothstep((v + rise - .95) / 1.3)
    amount = min(15., .135 * skin)
    # Do not brighten skin, highlights, or shadows deep inside the mouth.
    upper = min(1., photo[1] + .13) * skin
    return lower * support * _smoothstep((projected / skin - .52) / .15) * np.clip(
        upper - projected, 0, amount)


def _cheek_shadow(patch, live, projected, u, v, width, photo):
    """Fade an overlong closed crease only on the skin behind the corner."""
    support = _smoothstep((12 - width) / 3.5) * _smoothstep((photo[1] - .60) / .17)
    if not support:
        return 0.

    # Compare two neighbouring strips at the same height. A fold already
    # present in the live cheek should remain. Transfer no live detail.
    height = _smoothstep((4.5 - abs(v + 1.5)) / 2.5)
    strip = height * (_smoothstep((-u - 8) / 2) * _smoothstep((u + 11) / 1.))
    edge = height * (_smoothstep((u + 9) / 2.5) * _smoothstep((-u - 2.5) / 2.5))
    strip /= strip.sum()
    inside = edge / edge.sum()
    skin = float((projected * strip).sum())
    cheek = float((live * strip).sum())
    gain = skin / max(1., cheek)
    deficit = min(skin, gain * float((live * inside).sum())) - float((projected * inside).sum())
    if deficit <= 1:
        return 0.

    # A desaturated band can be stubble, a red one can be lipstick.
    red = cv2.subtract(patch[:, :, 2], patch[:, :, 1], dtype=cv2.CV_32F)
    pigment = float((red * strip).sum())
    support *= _smoothstep((pigment - 6) / 8)
    mismatch = abs(float((red * inside).sum()) - pigment) / max(1., pigment)
    support *= _smoothstep((.27 - mismatch) / .15)
    if not support:
        return 0.
    amount = min(deficit - 1, 5., .05 * skin)
    edge *= _smoothstep((.5 - abs(red / pigment - 1)) / .25)
    return edge * support * np.clip(skin - projected, 0, amount)


def _corner_colour(photo, points):
    """Measure red-green contrast at both ends, away from the teeth."""
    result = []
    for side, (x, y) in zip((1, -1), points[3:]):
        patch = cv2.getRectSubPix(photo, (6, 7), (float(x + .5 * side), float(y)))
        b, g, r, _ = cv2.mean(patch)
        result.append((r - g) / max(45., .114 * b + .587 * g + .299 * r))
    return tuple(result)


def _corner_pit(light):
    """Measure an isolated indentation, rejecting a continuous dark seam."""
    smoothed = cv2.blur(light, (3, 3))
    # The enclosing window has at least five pixels of unused border.
    horizontal = np.minimum(np.roll(smoothed, 5, 1), np.roll(smoothed, -5, 1))
    vertical = np.minimum(np.roll(smoothed, 4, 0), np.roll(smoothed, -4, 0))
    return np.minimum(1.5*(horizontal-smoothed), vertical-smoothed)


def _finish_corner(face, crop, anchors, reference):
    """Treat a residual cold corner after the final mouth geometry is known."""
    if reference is None:
        return face
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    index = int(shift < 0)
    x, y = anchors[3 + index]
    if not (7 < span < 26 and abs(shift) > 7 and 38 < x < 90 and 78 < y < 105
            and reference[index] > .10):
        return face
    side = 1 - 2 * index
    scale = len(face) // 128
    skin, level = _skin_sample(face, x-10*side, y, scale)
    edge, source = _skin_sample(crop, x, y-1)
    if min(skin, edge) <= 7 or min(level, source) < 41:
        return face
    strength = _smoothstep((26-span)/8) * _smoothstep((abs(shift)-7)/6) * _smoothstep((span-7)/4)
    strength *= _smoothstep((edge-7)/8) * _smoothstep((skin-9)/10)
    strength *= _smoothstep((reference[index]-.10)/.11)
    if strength < .02:
        return face
    left, top = round(x)-17, round(y)-15
    box = np.s_[top*scale:(top+30)*scale, left*scale:(left+34)*scale]
    cut = face[box]
    small = cv2.resize(cut, (34, 30), interpolation=cv2.INTER_AREA).astype(np.float32)
    live = crop[top:top+30, left:left+34].astype(np.float32)
    luma = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    camera = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY)
    blue, green, red = cv2.split(small)
    colour = red-green
    # The selected photo caps warmth. A desaturated reference, grey beard,
    # blocked region or cold illumination must not lead to painted-on lips.
    target = min(.23, .91*skin/level, .72*reference[index])
    gap = cv2.blur(np.float32(target)*luma-colour, (3, 3))
    if gap.max() < 2:
        return face
    # Alignment matrices use double precision. Keep both fields float32
    # so that their joint resize also works in enhanced mode.
    u = (np.arange(34, dtype='f') + left - float(x))*side
    v = np.arange(30, dtype='f')[:, None] + top - float(y)
    weight = _smoothstep((11-abs(u))/5) * _smoothstep((9-abs(v+1))/4)
    weight *= _smoothstep((gap-1)/7) * _smoothstep((cv2.blur(colour, (5, 5))-1)/6)
    weight *= _smoothstep((23-abs(green-blue))/8) * _smoothstep((colour+5)/8)
    weight *= _smoothstep((luma/level-.34)/.22) * _smoothstep((1.15-luma/level)/.18)
    support = _smoothstep((camera/source-.55)/.25) * _smoothstep((live[..., 2]-live[..., 1]-4)/10)
    weight *= cv2.blur(support, (5, 5)) * np.float32(strength)
    if weight.max() < .025:
        return face
    # Only lift a compact neutral pit with no corresponding camera shadow.
    pit = _corner_pit(luma) - np.maximum(0, _corner_pit(camera))
    evidence = _smoothstep((pit-6)/15) * _smoothstep((14-colour)/8)
    area = cv2.GaussianBlur(cv2.dilate(evidence, None), (5, 5), .8)
    lift = area * np.clip(.85*pit+4, 0, 30)
    # A wide, grey extension can merge into the lip line. Require the
    # outer cheek to be brighter and the camera not to show this shadow.
    jaw = _skin_sample(crop, x-10*side, y)[1]
    offset = cv2.blur((level-luma)-(jaw-camera), (5, 5))
    outside = _smoothstep((3-u)/5) * _smoothstep((u+11)/5)
    darker = _smoothstep((level-cv2.blur(luma, (5, 5))-4)/11)
    muted = _smoothstep((20-colour)/9) * _smoothstep((colour-1)/6)
    extra = np.clip((offset-6)*.60, 0, 14) * darker * muted * outside
    lift = np.maximum(lift, extra)
    # The three-pixel average can mistake the end of a deep lip crease
    # for a pit. Protect the pixels beside the line from a bright halo.
    darkest = cv2.erode(luma, None)
    lift *= 1 - _smoothstep((luma-darkest-24)/22) * _smoothstep((.55-darkest/level)/.21)
    # Recheck limits at the output resolution to preserve fine dark lines,
    # teeth and isolated highlights in a restored 512-pixel face.
    if scale != 1:
        weight, lift = cv2.split(cv2.resize(cv2.merge((weight, lift)), cut.shape[1::-1]))
        blue, green, red = cv2.split(cut.astype(np.float32))
        luma = .114*blue + .587*green + .299*red
        colour = red-green
    weight *= _smoothstep((luma-34)/24) * _smoothstep((225-luma)/32)
    weight *= _smoothstep((1.12-luma/level)/.14) * _smoothstep((23-abs(blue-green))/8)
    add = weight * np.clip(np.float32(target)*luma-colour, 0, 20)
    neutral = weight*lift - .299*add
    if np.max(add + weight*lift) < .5:
        return face
    result = face.copy()
    result[box] = cv2.add(cut, cv2.merge((neutral, neutral, neutral+add)), dtype=cv2.CV_8U)
    return result


def _profile_chroma(face, crop, anchors, reference):
    """Correct a green cast localized to the visible end of a profile lip."""
    if reference is None:
        return face
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if span >= 27 or abs(shift) <= 9:
        return face
    index = int(shift < 0)
    x, y = anchors[3 + index]
    if reference[index] <= .085 or not (38 <= x <= 90 and 80 <= y <= 103):
        return face
    side = 1 - 2 * index
    z = len(face) // 128
    # Check the reference and lighting before measuring a local departure
    # from neighbouring generated skin. Do not 'correct' a coloured light.
    live, _ = _skin_sample(crop, x, y)
    if live < 6:
        return face
    # At full yaw the landmark sits between cheek and lip. Measure just
    # inside the lip so cheek colour cannot hide a small green patch.
    inner = x + 1.5 * side
    mid, level = _skin_sample(face, inner, y - 1, z)
    if mid >= level * .19 or level < 34:
        return face
    skin, lum = _skin_sample(face, x - side * 8, y, z)
    if skin < 12 or mid > skin * .58 or level >= lum * 1.10:
        return face
    cx, cy = round(x), round(y)
    box = np.s_[(cy-10)*z:(cy+10)*z, (cx-10)*z:(cx+10)*z]
    patch = face[box]
    b, g, r = cv2.split(patch.astype(np.float32))
    red = r - g
    # Keep the search window aligned to that same subpixel location.
    # Require near-neutral or missing red across a neighbourhood, not
    # just a weakly warm lip or a single upsampling fringe.
    average = cv2.blur(red, (2 * z + 1,) * 2)
    center = ((10 + inner - cx) * z - .5, (9 + y - cy) * z - .5)
    low = cv2.minMaxLoc(cv2.getRectSubPix(average, (10 * z, 12 * z), center))[0]
    if low >= 3:
        return face
    # A neutral patch can also be a grey beard. Require a green excess
    # relative to blue as well as missing red in this same neighbourhood.
    corner = ((10 + x - cx) * z - .5, center[1])
    green = cv2.mean(cv2.getRectSubPix(g - b, (6 * z, 6 * z), corner))[0]
    if green <= 1:
        return face
    confidence = _smoothstep((reference[index] - .085) / .07) * _smoothstep((live - 6) / 8)
    confidence *= _smoothstep((green - 1) / 3)
    confidence *= _smoothstep((27 - span) / 6) * _smoothstep((abs(shift) - 9) / 4)
    confidence *= _smoothstep((.58 - mid / skin) / .19)
    confidence *= _smoothstep((.19 - mid / level) / .09)
    confidence *= _smoothstep((3 - low) / 5) * _smoothstep((1.10 - level / lum) / .14)
    u = ((np.arange(20 * z, dtype=np.float32) + .5) / z + cx - x - 10.5) * side
    v = (np.arange(20 * z, dtype=np.float32)[:, None] + .5) / z + cy - y - 10.5
    mask = _smoothstep((8 - abs(u)) / 3) * _smoothstep((8 - abs(v + 1)) / 3)
    light = .114 * b + .587 * g + .299 * r
    mask *= _smoothstep((light / lum - .35) / .23) * _smoothstep((1.06 - light / lum) / .18)
    mask *= _smoothstep((18 - abs(b - g)) / 6)
    # Scale warmth by local luminance. Do not tint a black seam, teeth or
    # specular highlights. Brighten red only as much as the other channels
    # can compensate at the same luminance.
    target = light * min(.18, skin / lum * .74, reference[index])
    delta = np.clip(target - red, 0, 28)
    delta *= mask * confidence
    if delta.max() < 1:
        return face
    out = face.copy()
    # Add red-green contrast while preserving BT.601 luma and B-G.
    darken = -.299 * delta
    out[box] = cv2.add(patch, cv2.merge((darken, darken, .701 * delta)), dtype=cv2.CV_8U)
    return out


def _corner_notch(patch, projected, u, v, width, skin, photo, scale):
    """Limit a localized green-black dot where a closed lip meets the cheek."""
    support = _smoothstep((14 - width) / 4) * _smoothstep((min(photo) - .54) / .15)
    support *= _smoothstep((skin - 42) / 25)
    if not support:
        return 0., 0.
    # A small green defect can be several pixels inward and above the
    # landmark, so it vanishes in an area average across the corner.
    b, g, r = cv2.split(patch.astype(np.float32))
    green = cv2.GaussianBlur(np.minimum(g - b, g - r), (0, 0), .50 * scale)
    if green.max() <= 1:
        return 0., 0.
    # Require lighter neighbours along both axes. A crease that continues
    # in either direction is left intact.
    kernel = np.ones((1, 6 * scale + 1), np.uint8)
    dip = cv2.min(cv2.morphologyEx(projected, cv2.MORPH_BLACKHAT, kernel),
                  cv2.morphologyEx(projected, cv2.MORPH_BLACKHAT, kernel.T))
    peak = _smoothstep((green - 1) / 3) * _smoothstep((dip - 15) / 16)
    stain = cv2.dilate(peak, np.ones((4 * scale + 1,) * 2, np.uint8))
    stain = cv2.GaussianBlur(stain, (0, 0), .55 * scale)
    area = _smoothstep((u + 2) / 2) * _smoothstep((min(width - .5, 8) - u) / 2)
    area = area * _smoothstep((6 - abs(v)) / 2) * stain * support
    area *= _smoothstep((projected / skin - .20) / .12) * _smoothstep((.91 - projected / skin) / .18)
    area *= _smoothstep((12 - (r - g)) / 10)
    lift = area * np.clip((dip - 6) * .75, 0, 36)
    # A warm lift below adds .47 in red minus green per unit. Keep
    # the colour adjustment separate to avoid leaving a narrow green rim.
    warmth = area * np.clip((g - r + 9) / .47, 0, 39)
    return lift, warmth


def _upper_corner_shadow(patch, live, projected, u, v, width, cheek, skin, photo):
    """Limit a cool shadow above the crease when the camera sees lit skin."""
    support = _smoothstep((min(photo) - .54) / .15) * _smoothstep((17 - width) / 3)
    support *= _smoothstep((skin - 42) / 25)
    if not support:
        return 0.
    b, g, r = cv2.split(patch.astype(np.float32))
    area = _smoothstep((u + 2) / 3) * _smoothstep((min(width, 9) - u) / 3)
    area = area * _smoothstep((.15 - v) / 1.8) * _smoothstep((8 + v) / 2.5)
    area *= _smoothstep((8 - (r - g)) / 10) * _smoothstep((projected / skin - .35) / .17)
    area *= _smoothstep((live / max(1., cheek) - .76) / .16)
    # Leave neutral shading and saturated makeup intact.
    chroma = np.maximum(abs(r - g), abs(b - g))
    area *= _smoothstep((18 - chroma) / 6)
    pigment = float((chroma * area).sum()) / max(1., float(area.sum()))
    support *= _smoothstep((pigment - 1) / 3)
    # The camera can veto the change. The photo sets a conservative
    # luminance floor after accounting for any existing notch relief.
    floor = min(.70, .90 * min(photo)) * skin
    return support * area * np.clip((floor - projected) * .8, 0, 12)


def _profile_corner(face, anchors, photo=None, *, crop=None):
    """Relieve a dark pit at the visible end after the frontal correction fades."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    strength = float(_smoothstep((32 - span) / 12) * _smoothstep((abs(shift) - 8) / 6))
    width = anchors[4, 0] - anchors[3, 0]
    if not strength or width < 6:
        return face
    sign = 1 if shift > 0 else -1
    x, y = anchors[3 if sign == 1 else 4]
    if not (38 <= x <= 90 and 80 <= y <= 103):
        return face
    scale = len(face) // 128
    cx, cy = round(x), round(y)
    confidence = 0.
    if photo is not None and crop is not None:
        confidence = _closed_corner(crop, cx, cy, cx - x, cy - y, sign, width)
    # Near full profile a fraction of a pixel of foreshortening used to
    # switch off most of the relief between adjacent closed-mouth frames.
    narrow = confidence * _smoothstep((width - 6) / .5)
    strength *= max(_smoothstep((width - 6) / 2), narrow)
    warmth = None
    box = np.s_[(cy - 9)*scale:(cy + 9)*scale, (cx - 12)*scale:(cx + 12)*scale]
    patch = face[box]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    u = ((np.arange(gray.shape[1], dtype=np.float32) + 0.5) / scale + (cx - x) - 12.5) * sign
    v = (np.arange(gray.shape[0], dtype=np.float32)[:, None] + 0.5) / scale + (cy - y) - 9.5
    # Use the skin just behind the generated corner. Keep the far corner,
    # highlights and deep interior of the mouth unchanged.
    side = _smoothstep((-u - 1) / 3) * _smoothstep((11 - abs(u)) / 3)
    side = side * _smoothstep((6 - abs(v)) / 2)
    skin = max(1., (gray * side).sum() / side.sum())
    radius = min(7.8, float(width) * 0.57)
    mask = _smoothstep((u + 3.5) / 4.5) * _smoothstep((radius - u) / 4.1)
    mask = mask * _smoothstep((5.8 - abs(v)) / 3.5) * _smoothstep((gray / skin - 0.23) / 0.25)
    lift = mask * np.clip((skin - gray - 12) * 0.48, 0, 19) * strength
    if photo is not None and width > 9:
        # In profile the strongest shadow is often several pixels inward
        # from the landmark. Fade when the projected lip is too narrow.
        end = min(10., width * .76)
        region = _smoothstep((u + 1) / 4.5) * _smoothstep((end - u) / 2.6)
        region = region * _smoothstep((4.4 - abs(v)) / 2.7)
        region *= _smoothstep((gray / skin - .39) / .20) * _smoothstep((width - 9) / 3.5)
        deficit = float(photo[0]) * skin - gray
        lift += region * np.clip(deficit * .58, 0, 11) * strength
    if photo is not None and crop is not None:
        # In full profile the projected lip can be narrower than the
        # generated crease. Protect the visible end as the far end vanishes.
        if confidence > 0:
            # A long generated crease can contaminate the nearest skin
            # sample. A second strip, farther out on the cheek, bounds it.
            flank = _smoothstep((-u - 4) / 4) * _smoothstep((11 - abs(u)) / 2)
            flank = flank * _smoothstep((7 - abs(v)) / 3)
            light = (gray * flank).sum() / flank.sum()
            # A foreshortened crease spans both lips. Limit the
            # influence of a much brighter lower lip (e.g. glossy makeup).
            tone = float(photo[0]) + np.clip((photo[1] - photo[0]) / 3, -.03, .03)
            target = tone * np.clip(light, skin, 1.12 * skin)
            deficit = np.maximum(0, target - gray - lift)
            region = _smoothstep((u + 6) / 4) * _smoothstep((min(width + 3, 11) - u) / 3)
            region = region * _smoothstep((6 - abs(v)) / 3)
            region *= _smoothstep((gray / skin - .41) / .16)
            lift += region * (16 * np.tanh(deficit * .05)) * strength * confidence
            # A foreshortened lip can leave a dark continuation on the
            # cheek. Bound the residual there by the reference tone and
            # live lighting. Never paste the original lip into the result.
            outer = _smoothstep((u + 7) / 3) * _smoothstep((2.5 - u) / 3.5)
            outer = outer * _smoothstep((5 - abs(v)) / 2.5)
            outer *= _smoothstep((gray / skin - .43) / .18)
            live = cv2.cvtColor(crop[cy - 9:cy + 9, cx - 12:cx + 12], cv2.COLOR_BGR2GRAY)
            live = live.astype(np.float32)
            if scale != 1:
                live = cv2.resize(live, (patch.shape[1], patch.shape[0]))
            cheek = float((live * flank).sum() / flank.sum())
            ceiling = np.minimum(live * np.clip(light / max(1., cheek), .9, 1.1),
                                 (tone + .10) * light)
            remaining = np.maximum(0, ceiling - gray - lift)
            lift += outer * (8 * np.tanh(remaining / 9)) * strength * confidence
            projected = gray + lift
            pit, warmth = _corner_notch(patch, projected, u, v, width, light, photo, scale)
            pit *= strength * confidence
            warmth *= strength * confidence
            seam = _seam_support(crop, anchors)
            if seam > 0:
                closed = strength * confidence * seam
                lower = _lower_lip_light(live, projected, u, v, width, cheek, light, photo) * closed
                warmth = np.maximum(warmth, lower)
                pit = np.maximum(pit, lower)
                lift += closed * _cheek_shadow(patch, live, projected, u, v, width, photo)
            lift += strength * confidence * _upper_corner_shadow(
                patch, live, projected + pit, u, v, width, cheek, light, photo)
            lift += pit
    if lift.max() < 0.5:
        return face
    result = face.copy()
    tint = cv2.cvtColor(lift.astype(np.float32), cv2.COLOR_GRAY2BGR)
    if warmth is not None:
        tint[:, :, 1] -= warmth * .15
        tint[:, :, 2] += warmth * .32
    result[box] = cv2.add(patch, tint, dtype=cv2.CV_8U)
    return result


def _far_eye(face, crop, anchors):
    """Attenuate short duplicate lashes and an isolated far brow on the silhouette."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if abs(shift) <= 8 or span >= 34:
        return face
    side = -1 if shift > 0 else 1
    x, y = anchors[int(shift > 0)]
    x = x if side == 1 else 127 - x
    left, top = round(x) - 20, round(y) - 19
    if not (0 <= left <= 99 and 0 <= top <= 99):
        return face
    # Measure only a contiguous flat exterior. If the background is busy
    # or we cannot see the boundary, leave the generated features alone.
    live = crop[:, ::side][top:top + 29, left:left + 29].astype(np.float32)
    delta = np.max(np.abs(live - live[:, :8].mean(axis=1, keepdims=True)), axis=2)
    edge = _smoothstep((21 - np.maximum.accumulate(delta, axis=1)) / 13).sum(axis=1, keepdims=True)
    region = _smoothstep((edge - 9) / 3) * _smoothstep((24 - edge) / 3)
    if region.max() < 0.02:
        return face
    u = np.arange(29, dtype=np.float32) + (left - x)
    v = np.arange(29, dtype=np.float32)[:, None] + (top - y)
    inward = np.arange(29, dtype=np.float32) - edge
    support = region * _smoothstep((u + 12) / 4) * _smoothstep((3.2 - u) / 2.6)
    brow = _smoothstep((18 - span) / 5) * _smoothstep((abs(shift) - 11) / 4)
    brow = brow * support * _smoothstep((7 - abs(v + 11)) / 3)
    brow *= _smoothstep((4.7 - inward) / 3.2) * _smoothstep((inward + 1.2) / 1.2)
    lash = _smoothstep((span - 15) / 6) * _smoothstep((34 - span) / 5) * _smoothstep((abs(shift) - 8) / 4)
    lash = lash * support * _smoothstep((v + 1.4) / 2) * _smoothstep((5.8 - v) / 2)
    lash *= _smoothstep((4.6 - inward) / 3) * _smoothstep((inward + 3) / 2)
    scale = len(face) // 128
    box = np.s_[top*scale:(top + 29)*scale, left*scale:(left + 29)*scale]
    patch = face[:, ::side][box]
    result = face
    for mask, height in ((brow, 8), (lash, 4)):
        if mask.max() < 0.02:
            continue
        kernel = np.ones(((height * scale) | 1, 1), np.uint8)
        base = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, kernel)
        base = cv2.GaussianBlur(base, (0, 0), scale * 0.54)
        power = cv2.resize(mask.astype(np.float32), patch.shape[1::-1])
        lift = np.clip(cv2.subtract(base, patch, dtype=cv2.CV_32F), 0, 49)
        if result is face:
            result = face.copy()
        target = result[:, ::side][box]
        target[:] = cv2.add(target, lift * (power * 0.84)[:, :, None], dtype=cv2.CV_8U)
    return result


def _lash_dot(face, crop, anchors):
    """Soften an isolated dark spot below the far eye on a turning profile."""
    span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if not (10 < span < 23 and abs(shift) > 10):
        return face
    side = -1 if shift > 0 else 1
    x, y = anchors[int(shift > 0)]
    x = x if side > 0 else 127 - x
    left, top = round(x) - 18, round(y) - 5
    height, width = 22, 29
    if left < 0 or top < 0 or left + width > 128 or top + height > 128:
        return face
    scale = len(face) // 128
    box = np.s_[top*scale:(top + height)*scale, left*scale:(left + width)*scale]
    live = crop[:, ::side][top:top + height, left:left + width]
    patch = face[:, ::side][box]
    small = cv2.resize(patch, (width, height), interpolation=cv2.INTER_AREA) if scale > 1 else patch

    # Compare darkness at the same scale, so a real dark lash passes unchanged.
    def darkest(image):
        return int(cv2.cvtColor(image[8:15, 11:22], cv2.COLOR_BGR2GRAY).min())

    excess = darkest(live) - darkest(small)
    if excess <= 6:
        return face
    pose = _smoothstep((23 - span) / 4) * _smoothstep((span - 10) / 4) * _smoothstep((abs(shift) - 10) / 4)
    columns = np.arange(width, dtype=np.float32)
    u = columns + (left - x)
    v = np.arange(height, dtype=np.float32)[:, None] + (top - y)
    mask = _smoothstep((u + 7) / 3) * _smoothstep((3.8 - u) / 2)
    mask = mask * _smoothstep((v - 2.3) / 2) * _smoothstep((10.1 - v) / 2)
    mask *= pose * _smoothstep((excess - 6) / 20)
    # Require the same narrow boundary band in both images. A textured
    # background or a break in the path to the exterior cancels the lift.
    for image in (live, small):
        exterior = image[:, :7].astype(np.float32)
        shade = exterior.mean(axis=(0, 1))
        mask *= _smoothstep((15 - np.max(np.abs(exterior - shade))) / 8)
        delta = np.max(np.abs(image - shade), axis=2)
        edge = _smoothstep((21 - np.maximum.accumulate(delta, axis=1)) / 13).sum(axis=1, keepdims=True)
        inward = columns - edge
        mask *= _smoothstep((edge - 10) / 3) * _smoothstep((21 - edge) / 3)
        mask *= _smoothstep((inward + 2.5) / 2) * _smoothstep((4.7 - inward) / 2.2)
        if mask.max() < 0.01:
            return face

    # Only a short depression in both directions qualifies. Keep a margin
    # below the generated background to preserve the original silhouette.
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    contrast = gray[:, :7*scale].mean() - gray
    vertical = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones(((5*scale) | 1, 1), np.uint8))
    horizontal = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((1, 6*scale + 1), np.uint8))
    depth = np.minimum(vertical, horizontal) - gray
    lift = np.minimum(depth, np.clip(contrast - 36, 0, 76)) * _smoothstep((depth - 14) / 18)
    lift *= _smoothstep((contrast - 39) / 19)
    lift *= 0.63 * cv2.resize(mask.astype(np.float32), patch.shape[1::-1])
    if lift.max() < 0.5:
        return face
    result = face.copy()
    result[:, ::side][box] = cv2.add(patch, cv2.cvtColor(lift, cv2.COLOR_GRAY2BGR), dtype=cv2.CV_8U)
    return result


def _profile_lip(face, crop, anchors, photo=None):
    """Reduce bright gaps at the silhouette of a visibly closed profile lip.

    The camera sets confidence only. The corrective colour comes from the
    current generated lip, never the person's face or a preceding frame.
    """
    eye_span = anchors[1, 0] - anchors[0, 0]
    shift = anchors[2, 0] - anchors[:2, 0].mean()
    if eye_span >= 30 or abs(shift) <= 10:
        return face
    pose = _smoothstep((30 - eye_span) / 5) * _smoothstep((abs(shift) - 10) / 4)
    inward = -1 if shift > 0 else 1
    x, y = anchors[4 if shift > 0 else 3]
    if not (38 < x < 91 and 81 < y < 103):
        return face
    x0, y0 = round(x - 14), round(y - 10)
    v, u = np.indices((20, 28), dtype=np.float32)
    u = (u + np.float32(x0 - x)) * inward
    v = v + np.float32(y0 - y)

    def colour(patch):
        light = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        redness = patch[:, :, 2].astype(np.float32) - patch[:, :, 1]
        return light, redness

    # Use only a continuous band of lip colour, without a dark cavity
    # or a desaturated tooth. Ambiguous, open or shadowed mouths pass unchanged.
    light, red = colour(crop[y0:y0 + 20, x0:x0 + 28])
    # A tooth at the edge of a moving hard rectangle can switch the
    # entire correction on and off. Keep full veto power in the core and
    # taper only the contribution of samples just outside it.
    across = _smoothstep(4.8 - abs(u))
    core = across * _smoothstep(3.7 - abs(v))
    above = across * _smoothstep(2.3 - abs(v + 7))
    above /= above.sum()
    skin = max((light * above).sum(), 1)
    relative = light / skin
    # Average inside the lip. The larger tooth veto region can include
    # background at large yaw and would make the lip appear desaturated.
    mean = _smoothstep(4.1 - abs(u)) * _smoothstep(3.0 - abs(v))
    mean /= mean.sum()
    confidence = _smoothstep(((red * (mean - above)).sum() - 1) / 5)
    quality = _smoothstep((red - 8) / 10) * _smoothstep((relative - .30) / .24)
    confidence *= 1 - (core * (1 - quality)).max()
    confidence *= _smoothstep(((relative * mean).sum() - .45) / .18)
    if confidence < 0.02:
        return face

    scale = face.shape[0] // 128
    box = np.s_[y0 * scale:(y0 + 20) * scale, x0 * scale:(x0 + 28) * scale]
    patch = face[box]
    support = _smoothstep((u + 9.5) / 3) * _smoothstep((2.5 - u) / 4)
    support *= _smoothstep((5 - abs(v)) / 2.5)
    # Retain the silhouette outside a notch. Strengthening the full
    # outline paints the background on rapid turns. A real notch has lip
    # colour above and below it in this generated frame.
    field = cv2.resize(support * _smoothstep((red - 12) / 18), (28 * scale, 20 * scale))
    # Fractional coverage in the generated image, symmetric under reflection.
    columns = ((np.arange(patch.shape[1], dtype=np.float32) + .5) / scale
               - .5 + np.float32(x0 - x)) * inward
    overlap = np.clip((np.minimum(columns - 1.2, 4.5 - columns) * scale) + .5, 0, 1)
    kernel = 2 * scale + 1
    # Only this narrow strip contributes to the reference. Keep the
    # original summation order and omit zero weights on either side.
    used = np.flatnonzero(overlap)
    strip = slice(used[0], used[-1] + 1)
    weights = (overlap[strip] / overlap.sum())[None, :, None]
    ref = (patch[:, strip] * weights).sum(axis=1, keepdims=True)
    ref = cv2.GaussianBlur(ref, (1, kernel), scale * 0.55)
    gray, tint = colour(patch)
    desired, warmth = colour(ref)
    outline = _smoothstep((20 - eye_span) / 7) * confidence * _smoothstep((abs(shift) - 10) / 4)
    gain = field * np.float32(outline) * _smoothstep((gray - desired + 5) / 26)
    gain *= _smoothstep((warmth - tint + 6) / 15)
    gain = cv2.GaussianBlur(gain, (kernel, kernel), scale * .44)
    notch = cv2.morphologyEx(tint, cv2.MORPH_CLOSE, np.ones((6 * scale + 1, 1), np.uint8))
    support = cv2.resize(support * _smoothstep((red - 8) / 16), (28 * scale, 20 * scale))
    extra = _smoothstep((notch - 8) / 14) * _smoothstep((notch - tint - 1) / 8)
    extra *= support * np.float32(outline) * _smoothstep((gray - desired + 9) / 24)
    extra = cv2.GaussianBlur(extra, (kernel, kernel), scale * .40)
    # Remove a compact glint in the closed seam, including partial profiles.
    band = _smoothstep((u + 5) / 3) * _smoothstep((9 - u) / 3) * _smoothstep((3.5 - abs(v)) / 1.8)
    band *= _smoothstep((red - 16) / 16) * _smoothstep((light / skin - .46) / .22)
    band = cv2.resize(band, (28 * scale, 20 * scale))
    line = np.ones((1, 6 * scale + 1), np.uint8)
    local = cv2.morphologyEx(patch, cv2.MORPH_OPEN, line)
    crest = gray - colour(local)[0]
    peak = _smoothstep((crest - 3) / 10) * band * np.float32(pose * confidence)
    peak = cv2.GaussianBlur(peak, (kernel, kernel), scale * .34)
    if max(gain.max(), peak.max(), extra.max()) < 0.01:
        return face
    result = face.copy()
    def bgr(values):
        return cv2.cvtColor(values, cv2.COLOR_GRAY2BGR)

    base = bgr(gain) * np.clip(ref - patch, -66, 30) * .94
    low = cv2.erode(ref, np.ones((kernel, 1), np.uint8))
    correction = np.clip(.55 * ref + .45 * low - patch, -108, 30)
    shift = base + bgr(extra) * (correction - base)
    if photo is not None:
        # A synthesized seam is often much darker than the upper lip.
        # Don't extend that shade out to the silhouette when filling a notch.
        edge = _smoothstep((columns - 9) / 3) * _smoothstep((14 - columns) / 2)
        cheek = (gray * edge[None, :]).sum() / max(1., edge.sum() * len(gray))
        floor = min(float(photo[0]), .87) * cheek
        darken = -cv2.cvtColor(shift, cv2.COLOR_BGR2GRAY)
        room = np.maximum(gray - floor, 0)
        amount = np.maximum(0, darken - room)
        shift *= bgr(1 - .85 * amount / np.maximum(darken, 1))
    peak *= (1 - gain) * (1 - extra)
    excess = cv2.subtract(patch, local) * bgr(np.minimum(1, 35 / np.maximum(crest, 1)))
    result[box] = cv2.add(patch, shift - bgr(peak) * excess, dtype=cv2.CV_8U)
    return result


def _profile_edge(face, crop, anchors):
    """Stop the hidden brow extending onto an even background in full profile."""
    span = anchors[1, 0] - anchors[0, 0]
    yaw = anchors[2, 0] - anchors[:2, 0].mean()
    if span >= 18 or abs(yaw) <= 10:
        return face
    pose = _smoothstep((18 - span) / 6) * _smoothstep((abs(yaw) - 10) / 4)
    # Read from the exterior towards the hidden eye. Stop as soon as
    # the camera no longer sees a contiguous area of uniform background.
    side = -1 if yaw > 0 else 1
    x, y = anchors[int(yaw > 0)]
    x = x if side > 0 else 127 - x
    left, top = round(x) - 20, round(y) - 21
    if not (0 <= left <= 100 and 0 <= top <= 92):
        return face
    original = crop[:, ::side][top:top + 36, left:left + 28].astype(np.float32)
    delta = np.max(np.abs(original - original[:, :10].mean(axis=1, keepdims=True)), axis=2)
    extent = np.maximum.accumulate(delta, axis=1)
    v, u = np.indices(delta.shape, dtype=np.float32)
    limit = _smoothstep((20 - extent) / 13) * _smoothstep((v - 2) / 6) * _smoothstep((34 - v) / 6)
    limit *= _smoothstep((u - 8) / 5) * _smoothstep((25 - u) / 4)
    mask = cv2.GaussianBlur(limit, (3, 3), 0.6)
    if mask.max() < 0.02:
        return face
    scale = len(face) // 128
    result = face.copy()
    patch = result[:, ::side][top * scale:(top + 36) * scale, left * scale:(left + 28) * scale]
    # Extend the generated exterior colour, never reveal input eye pixels.
    shade = patch[:, :10 * scale].mean(axis=1, keepdims=True, dtype=np.float32)
    weight = cv2.resize(mask, (28 * scale, 36 * scale)) * np.float32(pose)
    patch[:] = cv2.add(patch, weight[:, :, None] * (shade - patch), dtype=cv2.CV_8U)
    return result


def _profile_tip(face, crop, anchors):
    """Fade a thin, detached horizontal shadow at the tip of a profile nose."""
    span = anchors[1, 0] - anchors[0, 0]
    yaw = anchors[2, 0] - anchors[:2, 0].mean()
    pose = _smoothstep((20 - span) / 5) * _smoothstep((abs(yaw) - 10) / 4)
    if not pose:
        return face
    x, y = anchors[2]
    side = -1 if yaw > 0 else 1
    left, top = round(x if side > 0 else 127 - x) - 15, round(y) - 5
    height, width = 20, 26
    if left < 0 or top < 0 or left + width > 128 or top + height > 128:
        return face
    scale = len(face) // 128
    box = np.s_[top*scale:(top + height)*scale, left*scale:(left + width)*scale]
    patch = face[:, ::side][box]
    live = crop[:, ::side][top:top + height, left:left + width].astype(np.float32)

    # The two nose tips can end at different columns. Look for a clean
    # path to the exterior just below both, not through the original tip.
    def exterior(data, size):
        outside = data[:, :8*size]
        delta = outside.mean(axis=(0, 1)) - data
        blue, green, red = cv2.split(np.abs(delta))
        distance = cv2.max(cv2.max(blue, green), red)
        uniform = _smoothstep((14 - distance[:, :8*size].max()) / 8)
        contrast = _smoothstep((distance[:10*size, -4*size:].mean() - 20) / 20)
        extent = np.maximum.accumulate(distance, axis=1)
        path = _smoothstep((17 - extent) / 10)
        below = cv2.dilate(path, np.ones((3*size + 1, 1), np.uint8), anchor=(0, 0))
        return below * uniform * contrast, delta, extent

    raw, _, _ = exterior(live, 1)
    # The generated patch cannot restore coverage vetoed by the input.
    if not raw.any():
        return face
    image = patch.astype(np.float32)
    mask, delta, path = exterior(image, scale)
    mask *= cv2.resize(raw, patch.shape[1::-1])
    if mask.max() < .01:
        return face
    # Skin and nostrils are normally coloured, darker, or connected to
    # the nose above. Require a local dip extending over several columns.
    blue, green, red = cv2.split(delta)
    darkness = (blue + green + red) / 3
    # A dark tip can hang below the shorter generated nose. Extend the
    # correction only where the original outline has receded and the new
    # outline has a clear path to the background above as well as below.
    outside = cv2.erode(path, np.ones((2*scale + 1, 1), np.uint8), anchor=(0, 2*scale))
    original = live[:, :8].mean() - live.mean(axis=2)
    overlap = _smoothstep((cv2.resize(original, patch.shape[1::-1]) - 8) / 14)
    limit = 56 + 14 * _smoothstep((19 - outside) / 9) * overlap
    chroma = cv2.max(cv2.max(blue, green), red) - cv2.min(cv2.min(blue, green), red)
    above = cv2.dilate(-np.abs(darkness), np.ones((5*scale + 1, 1), np.uint8),
                       anchor=(0, 5*scale))
    line = mask * _smoothstep((15 - chroma) / 8) * _smoothstep((limit - 2 - darkness) / 12)
    line *= _smoothstep((darkness + above - 4) / 12)
    v, u = np.indices(mask.shape, np.float32) / scale
    line *= _smoothstep((u - 9) / 4) * _smoothstep((23 - u) / 4)
    line *= _smoothstep((v - 6) / 2) * _smoothstep((14 - v) / 3)
    support = cv2.dilate(line, np.ones((2*scale + 1, 1), np.uint8))
    run = cv2.morphologyEx(support, cv2.MORPH_OPEN, np.ones((1, 2*scale + 1), np.uint8))
    line *= _smoothstep((run - .10) / .25)
    if line.max() < .01:
        return face
    mask *= cv2.dilate(line, np.ones((2*scale + 1, 3*scale + 1), np.uint8))
    mask *= _smoothstep((19 - chroma) / 10) * _smoothstep((limit - darkness) / 8)
    mask *= _smoothstep((darkness - 2) / 9)
    weight = cv2.GaussianBlur(mask, (2*scale + 1,) * 2, .30 * scale) * np.float32(pose * .93)
    # Smoothing the weights must not spill onto dark nostrils, colour
    # boundaries or an existing mark in the live image.
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    change = cv2.blur(np.abs(small - live).max(axis=2), (3, 3))
    change = cv2.resize(change, patch.shape[1::-1])
    weight *= _smoothstep((limit - darkness) / 6) * _smoothstep((19 - chroma) / 6)
    weight *= _smoothstep((change - 3) / 6) * (mask > 0)
    if weight.max() < .01:
        return face
    result = face.copy()
    result[:, ::side][box] = cv2.add(patch, weight[:, :, None] * delta, dtype=cv2.CV_8U)
    return result


def _exterior_streak(patch, gray, depth, track, live, safe, edge, scale, dx, dy, lip):
    """A thin, generated diagonal may sit just *outside* the live outline."""
    # Follow each row in from the background. Require both a clear path
    # and an actual contour further in. Stop before a live mark or strand.
    clear = _smoothstep((17 - edge) / 7)
    inward = np.minimum(np.arange(edge.shape[1]) + 6, edge.shape[1] - 1)
    clear *= _smoothstep((edge[:, inward] - 14) / 12)
    if clear[:, 12:25].max() < .01:
        return None
    v, u = np.indices(gray.shape, dtype=np.float32)
    u = (u + .5) / scale - .5 + np.float32(dx)
    v = (v + .5) / scale - .5 + np.float32(dy)
    field = _smoothstep((u - 12) / 4) * _smoothstep((25 - u) / 3)
    field *= _smoothstep((v + .5) / 1.4) * _smoothstep((min(9., lip - 5) - v) / 2)
    # Do not cross the generated silhouette to reach a nostril. Reject
    # dark or coloured detail even when the live silhouette is shorter.
    exterior = gray[:, :8*scale].mean(axis=1, keepdims=True)
    distance = np.maximum.accumulate(np.abs(gray - exterior), axis=1)
    behind = np.maximum(0, np.arange(gray.shape[1]) - 3 * scale)
    field *= _smoothstep((23 - distance[:, behind]) / 12)
    blue, green, red = cv2.split(patch)
    chroma = cv2.max(cv2.max(blue, green), red) - cv2.min(cv2.min(blue, green), red)
    field *= _smoothstep((34 - chroma.astype(np.float32)) / 12)
    field *= _smoothstep((gray - 98) / 38)
    visible = cv2.resize(clear, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    # Reflecting a two-row dot at the crop boundary can manufacture a line.
    support = cv2.blur(track, (1, 4 * scale + 1), borderType=cv2.BORDER_CONSTANT)
    field *= _smoothstep((support - .47) / .25)
    lift = np.minimum(depth * .95, 48) * field * safe
    seed = lift * visible
    if scale == 1 or seed.max() <= 8:
        return seed
    # At the upper end the diagonal may cross the live outline. Only
    # follow an existing high-confidence streak upwards into this margin.
    linked = seed
    step = np.ones((2, 3), np.uint8)
    for _ in range(2 * scale):
        linked = np.minimum(lift, cv2.dilate(linked, step, anchor=(1, 0)))
    light = cv2.resize(live, gray.shape[::-1])
    continue_line = _smoothstep((linked - 8) / 12) * _smoothstep((light - gray - 18) / 18)
    continue_line *= _smoothstep((light - 153) / 26) * _smoothstep((4.5 - v) / 2)
    return np.maximum(seed, linked * continue_line)


def _profile_shadow(face, crop, anchors):
    """Soften a narrow, persistent dark run below the nose at the outer contour."""
    span = anchors[1, 0] - anchors[0, 0]
    yaw = anchors[2, 0] - anchors[:2, 0].mean()
    pose = float(_smoothstep((21 - span) / 7) * _smoothstep((abs(yaw) - 10) / 4))
    outside = float(_smoothstep((20 - span) / 6) * _smoothstep((abs(yaw) - 9) / 2.5))
    if not (pose or outside):
        return face
    side = -1 if yaw > 0 else 1
    x, y = anchors[2]
    x = x if side > 0 else 127 - x
    left, top = round(x) - 16, round(y) + 7
    height, width = 12, 32
    lip = anchors[4 if yaw > 0 else 3, 1] - (y + 7)
    if left < 0 or top < 0 or left + width > 128 or top + height > 128 or lip < 10:
        return face
    original = crop[:, ::side][top:top + height, left:left + width].astype(np.float32)
    border = original[:, :8].mean(axis=1)
    uniform = _smoothstep((24 - np.ptp(border, axis=0).max()) / 12)
    if not uniform:
        return face
    delta = np.abs(original - border[:, None]).max(axis=2)
    edge = np.maximum.accumulate(delta, axis=1)
    v, u = np.indices(edge.shape, dtype=np.float32)
    # Round only the crop. Keep the falloff tied to the subpixel nose position.
    u += left - (x - 16)
    v += top - (y + 7)
    # Require a connected, uniform exterior less than three pixels away.
    confidence = _smoothstep((16 - np.roll(edge, 3, axis=1)) / 10)
    confidence *= _smoothstep((edge - 5) / 12) * _smoothstep((u - 12) / 5) * _smoothstep((27 - u) / 4)
    confidence *= _smoothstep((v - 1) / 3) * _smoothstep((min(11, lip - 5) - v) / 3)
    confidence *= _smoothstep(lip - 10)  # Fade in just inside the lip safety margin.
    clearance = anchors[3:, 1].min() - (y + 7)
    outside *= _smoothstep(clearance - 10)
    if confidence.max() < 0.02 and not outside:
        return face
    scale = len(face) // 128
    box = np.s_[top * scale:(top + height) * scale, left * scale:(left + width) * scale]
    patch = face[:, ::side][box]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bright = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((1, 2 * scale + 1), np.uint8))
    depth = np.maximum(bright - gray, 0)
    track = cv2.dilate(depth, np.ones((1, scale + 1), np.uint8))
    track = _smoothstep((track - 3) / 8)
    support = cv2.blur(track, (1, 4 * scale + 1))
    # The exterior test uses zero padding and a higher threshold, so
    # it cannot activate when this nonnegative track has no support.
    if support.max() <= .25:
        return face
    strength = cv2.resize(confidence, (width * scale, height * scale)) * np.float32(pose)
    lift = np.minimum(depth, 28) * 0.76 * strength * _smoothstep((support - 0.25) / 0.45)
    # Both branches must respect marks present in the original camera view.
    # Nearest sampling keeps a veto intact at the enhanced resolution.
    live = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    mark = cv2.morphologyEx(live, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8)) - live
    safe = _smoothstep((8 - mark) / 6) * uniform
    safe *= _smoothstep((border.mean(axis=1, keepdims=True) - 125) / 40)
    safe = cv2.resize(safe, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    lift *= safe
    if outside:
        streak = _exterior_streak(patch, gray, depth, track, live, safe, edge, scale,
                                  left - (x - 16), top - (y + 7), clearance)
        if streak is not None:
            # One correction per pixel even if both outlines overlap.
            lift = np.maximum(lift, np.float32(outside) * streak)
    if lift.max() < 0.5:
        return face
    result = face.copy()
    result[:, ::side][box] = cv2.add(patch, cv2.cvtColor(lift, cv2.COLOR_GRAY2BGR), dtype=cv2.CV_8U)
    return result
