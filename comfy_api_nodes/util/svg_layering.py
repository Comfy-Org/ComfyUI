import asyncio
import base64
import logging
import math
import re
import xml.etree.ElementTree as ET
from io import BytesIO
from urllib.parse import urlparse

import aiohttp
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
NON_RENDERED = {
    "defs", "clipPath", "mask", "pattern", "marker", "symbol", "filter", "style", "metadata", "title", "desc",
    "linearGradient", "radialGradient", "script", "font", "font-face",
}
SHAPES = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text"}
NAMED_COLORS = {
    "black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0), "green": (0, 128, 0), "blue": (0, 0, 255),
    "gray": (128, 128, 128), "grey": (128, 128, 128), "yellow": (255, 255, 0), "orange": (255, 165, 0),
    "transparent": None, "none": None,
}
NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
WORK_SIZE = 256
COLOR_TOLERANCE = 24
COVER_PENALTY = 0.5
PIXELS_PER_UNIT = 4
FONT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)


def local_name(tag) -> str:
    return tag.split("}")[-1] if isinstance(tag, str) else ""


def href_of(el) -> str | None:
    return el.get("href") or el.get(XLINK_HREF)


def number(value, ref=0.0, default=0.0):
    if value is None:
        return default
    value = str(value).strip()
    try:
        if value.endswith("%"):
            return float(value[:-1]) * ref / 100.0
        return float(re.sub(r"[a-z]+$", "", value))
    except ValueError:
        return default


def numbers(value: str | None) -> list[float]:
    return [float(x) for x in re.split(r"[\s,]+", (value or "").strip()) if x]


def parse_color(value):
    if value is None:
        return None
    value = value.strip()
    if value.startswith("#"):
        h = value[1:]
        if len(h) in (3, 4):
            h = "".join(ch * 2 for ch in h[:3])
        try:
            return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        except ValueError:
            return 0, 0, 0
    m = re.match(r"rgba?\(([^)]*)\)", value)
    if m:
        channels = [x.strip() for x in m.group(1).split(",")]
        return tuple(int(float(x[:-1]) * 2.55) if x.endswith("%") else int(float(x)) for x in channels[:3])
    return NAMED_COLORS.get(value.lower(), (0, 0, 0))


def luminance(color) -> float:
    return (0.2125 * color[0] + 0.7154 * color[1] + 0.0721 * color[2]) / 255.0


def translation(x: float, y: float) -> np.ndarray:
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float64)


def parse_transform(value: str | None) -> np.ndarray:
    m = np.eye(3)
    for name, args in re.findall(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", value or ""):
        v = numbers(args)
        if not v:
            continue
        if name == "matrix" and len(v) == 6:
            t = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate":
            t = translation(v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            t = np.diag([v[0], v[1] if len(v) > 1 else v[0], 1.0])
        elif name == "rotate":
            a = math.radians(v[0])
            r = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            t = translation(v[1], v[2]) @ r @ translation(-v[1], -v[2]) if len(v) == 3 else r
        elif name == "skewX":
            t = np.array([[1, math.tan(math.radians(v[0])), 0], [0, 1, 0], [0, 0, 1]])
        elif name == "skewY":
            t = np.array([[1, 0, 0], [math.tan(math.radians(v[0])), 1, 0], [0, 0, 1]])
        else:
            continue
        m = m @ t
    return m


def parse_style(value: str | None) -> dict[str, str]:
    out = {}
    for part in (value or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def element_transform(el, ctm: np.ndarray) -> np.ndarray:
    return ctm @ parse_transform(el.get("transform")) if el.get("transform") else ctm


def arc_points(p0, p1, rx, ry, phi, large_arc, sweep, steps=12):
    if rx == 0 or ry == 0:
        return [p1]
    phi = math.radians(phi)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x1 = cp * dx + sp * dy
    y1 = -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry)
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if large_arc == sweep:
        co = -co
    cx1, cy1 = co * rx * y1 / ry, -co * ry * x1 / rx
    cx = cp * cx1 - sp * cy1 + (p0[0] + p1[0]) / 2
    cy = sp * cx1 + cp * cy1 + (p0[1] + p1[1]) / 2

    def angle(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    t1 = angle(1, 0, (x1 - cx1) / rx, (y1 - cy1) / ry)
    dt = angle((x1 - cx1) / rx, (y1 - cy1) / ry, (-x1 - cx1) / rx, (-y1 - cy1) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    out = []
    for k in range(1, steps + 1):
        t = t1 + dt * k / steps
        out.append((cx + rx * math.cos(t) * cp - ry * math.sin(t) * sp, cy + rx * math.cos(t) * sp + ry * math.sin(t) * cp))
    return out


def flatten_path(d: str | None) -> list[list[tuple[float, float]]]:
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|" + NUMBER, d or "")
    subpaths, cur, pt, start, last_ctrl, cmd, i = [], [], (0.0, 0.0), (0.0, 0.0), None, None, 0

    def take(count):
        nonlocal i
        out = [float(t) for t in tokens[i:i + count]]
        if len(out) < count:
            raise IndexError
        i += count
        return out

    while i < len(tokens):
        t = tokens[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur:
                    subpaths.append(cur)
                cur, pt = [], start
                continue
        if cmd is None:
            i += 1
            continue
        rel = cmd.islower()
        c = cmd.upper()
        try:
            if c == "M":
                x, y = take(2)
                if rel:
                    x, y = pt[0] + x, pt[1] + y
                if cur:
                    subpaths.append(cur)
                cur, pt, start = [(x, y)], (x, y), (x, y)
                cmd = "l" if rel else "L"
                last_ctrl = None
            elif c == "L":
                x, y = take(2)
                pt = (pt[0] + x, pt[1] + y) if rel else (x, y)
                cur.append(pt)
                last_ctrl = None
            elif c == "H":
                (x,) = take(1)
                pt = (pt[0] + x if rel else x, pt[1])
                cur.append(pt)
                last_ctrl = None
            elif c == "V":
                (y,) = take(1)
                pt = (pt[0], pt[1] + y if rel else y)
                cur.append(pt)
                last_ctrl = None
            elif c in "CS":
                if c == "C":
                    x1, y1, x2, y2, x, y = take(6)
                    if rel:
                        x1, y1, x2, y2, x, y = pt[0] + x1, pt[1] + y1, pt[0] + x2, pt[1] + y2, pt[0] + x, pt[1] + y
                else:
                    x2, y2, x, y = take(4)
                    if rel:
                        x2, y2, x, y = pt[0] + x2, pt[1] + y2, pt[0] + x, pt[1] + y
                    x1, y1 = (2 * pt[0] - last_ctrl[0], 2 * pt[1] - last_ctrl[1]) if last_ctrl else pt
                for k in range(1, 9):
                    s = k / 8
                    a, b, cc, dd = (1 - s) ** 3, 3 * (1 - s) ** 2 * s, 3 * (1 - s) * s * s, s ** 3
                    cur.append((a * pt[0] + b * x1 + cc * x2 + dd * x, a * pt[1] + b * y1 + cc * y2 + dd * y))
                last_ctrl, pt = (x2, y2), (x, y)
            elif c in "QT":
                if c == "Q":
                    x1, y1, x, y = take(4)
                    if rel:
                        x1, y1, x, y = pt[0] + x1, pt[1] + y1, pt[0] + x, pt[1] + y
                else:
                    x, y = take(2)
                    if rel:
                        x, y = pt[0] + x, pt[1] + y
                    x1, y1 = (2 * pt[0] - last_ctrl[0], 2 * pt[1] - last_ctrl[1]) if last_ctrl else pt
                for k in range(1, 7):
                    s = k / 6
                    cur.append(((1 - s) ** 2 * pt[0] + 2 * (1 - s) * s * x1 + s * s * x,
                                (1 - s) ** 2 * pt[1] + 2 * (1 - s) * s * y1 + s * s * y))
                last_ctrl, pt = (x1, y1), (x, y)
            elif c == "A":
                rx, ry, rot, large, sweep, x, y = take(7)
                if rel:
                    x, y = pt[0] + x, pt[1] + y
                cur.extend(arc_points(pt, (x, y), rx, ry, rot, int(large), int(sweep)))
                pt = (x, y)
                last_ctrl = None
            else:
                i += 1
        except (IndexError, ValueError):
            break
    if cur:
        subpaths.append(cur)
    return [s for s in subpaths if len(s) >= 2]


def shape_polygons(el, vbw: float, vbh: float) -> list[list[tuple[float, float]]]:
    t = local_name(el.tag)
    if t == "rect":
        x, y = number(el.get("x"), vbw), number(el.get("y"), vbh)
        w, h = number(el.get("width"), vbw), number(el.get("height"), vbh)
        rx = number(el.get("rx"), vbw, None) if el.get("rx") is not None else None
        ry = number(el.get("ry"), vbh, None) if el.get("ry") is not None else None
        rx = ry if rx is None else rx
        ry = rx if ry is None else ry
        rx, ry = min(rx or 0, w / 2), min(ry or 0, h / 2)
        if w <= 0 or h <= 0:
            return []
        if rx <= 0:
            return [[(x, y), (x + w, y), (x + w, y + h), (x, y + h)]]
        pts = []
        for cx, cy, a0 in ((x + w - rx, y + ry, -90), (x + w - rx, y + h - ry, 0), (x + rx, y + h - ry, 90), (x + rx, y + ry, 180)):
            for k in range(7):
                a = math.radians(a0 + 15 * k)
                pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
        return [pts]
    if t in ("circle", "ellipse"):
        cx, cy = number(el.get("cx"), vbw), number(el.get("cy"), vbh)
        if t == "circle":
            rx = ry = number(el.get("r"), math.hypot(vbw, vbh) / math.sqrt(2))
        else:
            rx, ry = number(el.get("rx"), vbw), number(el.get("ry"), vbh)
        if rx <= 0 or ry <= 0:
            return []
        return [[(cx + rx * math.cos(2 * math.pi * k / 36), cy + ry * math.sin(2 * math.pi * k / 36)) for k in range(36)]]
    if t in ("polygon", "polyline"):
        v = [float(x) for x in re.findall(NUMBER, el.get("points") or "")]
        pts = list(zip(v[0::2], v[1::2]))
        return [pts] if len(pts) >= 2 else []
    if t == "line":
        return [[(number(el.get("x1"), vbw), number(el.get("y1"), vbh)), (number(el.get("x2"), vbw), number(el.get("y2"), vbh))]]
    if t == "path":
        return flatten_path(el.get("d"))
    return []


def gradient_stops_element(doc: "SvgDocument", gradient):
    el = gradient
    for _ in range(5):
        if [s for s in el if local_name(s.tag) == "stop"] or not href_of(el):
            break
        el = doc.ids.get(href_of(el)[1:], el)
    return el


def image_slot(el, ctm: np.ndarray, vbw: float, vbh: float) -> dict:
    return {
        "M": ctm, "x": number(el.get("x"), vbw), "y": number(el.get("y"), vbh),
        "w": number(el.get("width"), vbw), "h": number(el.get("height"), vbh),
        "par": (el.get("preserveAspectRatio") or "xMidYMid meet").strip(),
    }


def image_matrix(slot: dict, iw: int, ih: int) -> np.ndarray:
    w = slot["w"] or iw
    h = slot["h"] or ih
    par = slot["par"].split()
    align = par[0] if par else "xMidYMid"
    mode = par[1] if len(par) > 1 else "meet"
    if align == "none":
        sx, sy, tx, ty = w / iw, h / ih, slot["x"], slot["y"]
    else:
        sc = (max if mode == "slice" else min)(w / iw, h / ih)
        ax = {"xMin": 0.0, "xMid": 0.5, "xMax": 1.0}.get(align[:4], 0.5)
        ay = {"YMin": 0.0, "YMid": 0.5, "YMax": 1.0}.get(align[4:], 0.5)
        sx = sy = sc
        tx, ty = slot["x"] + (w - iw * sc) * ax, slot["y"] + (h - ih * sc) * ay
    return slot["M"] @ np.array([[sx, 0, tx], [0, sy, ty], [0, 0, 1]])


class SvgDocument:
    def __init__(self, svg: str):
        self.root = root = ET.fromstring(svg)
        view_box = root.get("viewBox")
        if view_box:
            self.vbx, self.vby, self.vbw, self.vbh = numbers(view_box)
        else:
            self.vbx, self.vby, self.vbw, self.vbh = 0.0, 0.0, number(root.get("width")), number(root.get("height"))
        self.ids = {el.get("id"): el for el in root.iter() if el.get("id")}
        self.classes = {}
        for st in root.iter():
            if local_name(st.tag) == "style" and st.text:
                for selectors, body in re.findall(r"([^{}]+)\{([^}]*)\}", re.sub(r"@import[^;]*;", "", st.text)):
                    props = parse_style(body)
                    for s in selectors.split(","):
                        s = s.strip()
                        if s.startswith("."):
                            self.classes.setdefault(s[1:], {}).update(props)
        self.items = []
        self._walk(root, np.eye(3), {}, (), 0)
        self.hrefs = []
        for it in self.items:
            if it["kind"] == "image" and it["href"] not in self.hrefs:
                self.hrefs.append(it["href"])
        self.aux_hrefs = []
        for el in root.iter():
            if local_name(el.tag) in ("image", "feImage"):
                h = href_of(el)
                if h and not h.startswith(("#", "data:", "http")) and h not in self.hrefs and h not in self.aux_hrefs:
                    self.aux_hrefs.append(h)
        self.all_hrefs = self.hrefs + self.aux_hrefs

    def prop(self, el, name: str, inherited: dict):
        style = parse_style(el.get("style"))
        if name in style:
            return style[name]
        if el.get(name) is not None:
            return el.get(name)
        for c in (el.get("class") or "").split():
            if name in self.classes.get(c, {}):
                return self.classes[c][name]
        return inherited.get(name)

    def _is_translucent_fill(self, fill: str) -> bool:
        m = re.match(r"\s*url\(\s*#([^)\s]+)\s*\)", fill)
        paint = self.ids.get(m.group(1)) if m else None
        if paint is None:
            return False
        if local_name(paint.tag) == "pattern":
            return True
        stops = gradient_stops_element(self, paint)
        opacities = [
            number(parse_style(s.get("style")).get("stop-opacity", s.get("stop-opacity")), 1.0, 1.0)
            for s in stops if local_name(s.tag) == "stop"
        ]
        return bool(opacities) and min(opacities) < 0.9

    def _walk(self, el, ctm, inherited, refs, depth):
        if depth > 60:
            return
        t = local_name(el.tag)
        if t in NON_RENDERED:
            return
        if (self.prop(el, "display", {}) or "") == "none" or (self.prop(el, "visibility", {}) or "") == "hidden":
            return
        m = element_transform(el, ctm)
        inh = dict(inherited)
        for k in ("fill", "stroke", "stroke-width", "fill-opacity", "font-size", "text-anchor", "font-weight"):
            v = self.prop(el, k, {})
            if v is not None:
                inh[k] = v
        opacity = number(self.prop(el, "opacity", {}), 1.0, 1.0)
        group = []
        for attr in ("filter", "clip-path", "mask"):
            mm = re.match(r"\s*url\(\s*['\"]?#([^)'\"\s]+)['\"]?\s*\)", self.prop(el, attr, {}) or "")
            if mm and mm.group(1) in self.ids:
                group.append((attr, mm.group(1), m))
        if opacity < 0.999:
            group.append(("opacity", opacity, m))
        blend = (self.prop(el, "mix-blend-mode", {}) or "normal").strip()
        if blend != "normal":
            group.append(("blend", blend, m))
        refs = tuple(refs) + ((tuple(group),) if group else ())
        if t == "image":
            h = href_of(el)
            if h and not h.startswith(("#", "data:", "http")):
                mode = "normal"
                for g in refs:
                    for r in g:
                        if r[0] == "blend":
                            mode = r[1]
                self.items.append({"kind": "image", "href": h, "blend": mode, "refs": refs, "order": len(self.items),
                                   **image_slot(el, m, self.vbw, self.vbh)})
            return
        if t == "use":
            h = href_of(el) or ""
            target = self.ids.get(h[1:]) if h.startswith("#") else None
            if target is not None:
                mu = m @ translation(number(el.get("x"), self.vbw), number(el.get("y"), self.vbh))
                for ch in (target if local_name(target.tag) == "symbol" else [target]):
                    self._walk(ch, mu, inh, refs, depth + 1)
            return
        if t in SHAPES:
            fill = self.prop(el, "fill", inh)
            fill = "black" if fill is None else fill
            stroke = self.prop(el, "stroke", inh)
            fill_opacity = number(self.prop(el, "fill-opacity", inh), 1.0, 1.0)
            if t == "text":
                text = "".join(el.itertext()).strip()
                if not text:
                    return
                size = number(self.prop(el, "font-size", inh), 16.0, 16.0)
                x, y = number(el.get("x"), self.vbw), number(el.get("y"), self.vbh)
                for sub in el:
                    if local_name(sub.tag) == "tspan" and sub.get("x") is not None and el.get("x") is None:
                        x, y = number(sub.get("x"), self.vbw), number(sub.get("y"), self.vbh, y)
                        break
                anchor = self.prop(el, "text-anchor", inh) or "start"
                weight = self.prop(el, "font-weight", inh) or "400"
                w = size * len(text) * (0.62 if str(weight) in ("bold", "700", "800", "900") else 0.55)
                x0 = x - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
                polys = [[(x0, y - 0.78 * size), (x0 + w, y - 0.78 * size), (x0 + w, y + 0.2 * size), (x0, y + 0.2 * size)]]
                kind = "fill"
            else:
                polys = shape_polygons(el, self.vbw, self.vbh)
                kind = "fill" if fill not in ("none", "transparent") else ("stroke" if stroke not in (None, "none") else None)
            if polys and kind and fill_opacity >= 0.5:
                self.items.append({
                    "kind": "shape", "polys": polys, "M": m, "mode": kind, "close": t not in ("line", "polyline"),
                    "translucent": kind == "fill" and self._is_translucent_fill(fill),
                    "sw": number(self.prop(el, "stroke-width", inh), 1.0, 1.0), "refs": refs, "order": len(self.items),
                })
            return
        for ch in el:
            self._walk(ch, m, inh, refs, depth + 1)


def over(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a + b * (1 - a[..., 3:4])


def alpha_only(a: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros_like(a[..., :3]), a[..., 3:]], -1)


def premultiply(rgba: np.ndarray) -> np.ndarray:
    return np.concatenate([rgba[..., :3] * rgba[..., 3:4], rgba[..., 3:4]], -1)


def per_channel(a: np.ndarray, image_filter) -> np.ndarray:
    out = np.empty_like(a)
    for c in range(4):
        im = Image.fromarray(np.clip(a[..., c] * 255, 0, 255).astype(np.uint8))
        out[..., c] = np.asarray(im.filter(image_filter), np.float32) / 255.0
    return out


def blur(a: np.ndarray, sdx: float, sdy: float) -> np.ndarray:
    if sdx <= 0.05 and sdy <= 0.05:
        return a
    return per_channel(a, ImageFilter.GaussianBlur(max(sdx, sdy)))


def shift(a: np.ndarray, dx: float, dy: float) -> np.ndarray:
    dx, dy = int(round(dx)), int(round(dy))
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    out[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)] = a[max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)]
    return out


def blend_colors(cs: np.ndarray, cb: np.ndarray, mode: str) -> np.ndarray:
    if mode == "multiply":
        return cs * cb
    if mode == "screen":
        return cs + cb - cs * cb
    if mode == "darken":
        return np.minimum(cs, cb)
    return np.maximum(cs, cb)


class LayerMatcher:
    def __init__(self, svg: str, parts: list[Image.Image], render: Image.Image):
        self.doc = doc = SvgDocument(svg)
        scale = WORK_SIZE / max(render.size)
        self.W, self.H = max(1, round(render.width * scale)), max(1, round(render.height * scale))
        self.target = np.asarray(render.convert("RGB").resize((self.W, self.H), Image.Resampling.BOX), dtype=np.float32)
        self.to_work = np.array([
            [self.W / doc.vbw, 0, -doc.vbx * self.W / doc.vbw],
            [0, self.H / doc.vbh, -doc.vby * self.H / doc.vbh],
            [0, 0, 1],
        ])
        self.parts = parts
        ys, xs = np.mgrid[0:self.H, 0:self.W]
        self.pixels = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(xs.size)])
        self.small, self.warps, self.layers = {}, {}, {}
        self.image_items = [it for it in doc.items if it["kind"] == "image"]
        self.cover_after = self._cover_masks()

    def _to_work(self, m, pts):
        p = self.to_work @ m
        q = (p[:2, :2] @ np.array(pts, dtype=np.float64).T).T + p[:2, 2]
        return [(float(x), float(y)) for x, y in q]

    def _poly_mask(self, m, polys, mode="fill", stroke_width=1.0, close=True):
        img = Image.new("L", (self.W, self.H), 0)
        draw = ImageDraw.Draw(img)
        scale = math.sqrt(abs(np.linalg.det((self.to_work @ m)[:2, :2])))
        even_odd = None
        for poly in polys:
            q = self._to_work(m, poly)
            if mode == "stroke" or not close or len(q) < 3:
                draw.line(q + ([q[0]] if close and len(q) > 2 else []), fill=255, width=max(1, int(round(stroke_width * scale))))
                continue
            if len(polys) > 1:
                one = Image.new("L", (self.W, self.H), 0)
                ImageDraw.Draw(one).polygon(q, fill=255)
                filled = np.asarray(one) > 0
                even_odd = filled if even_odd is None else (even_odd ^ filled)
            else:
                draw.polygon(q, fill=255)
        mask = np.asarray(img) > 0
        return mask | even_odd if even_odd is not None else mask

    def _cover_masks(self) -> dict[int, np.ndarray]:
        shapes = [it for it in self.doc.items if it["kind"] == "shape"]
        out = {}
        acc = np.zeros((self.H, self.W), bool)
        si = len(shapes) - 1
        for order in sorted({it["order"] for it in self.image_items}, reverse=True):
            while si >= 0 and shapes[si]["order"] > order:
                s = shapes[si]
                flat = [r for g in s["refs"] for r in g]
                if not s["translucent"] and not any(r[0] in ("mask", "opacity") for r in flat):
                    mask = self._poly_mask(s["M"], s["polys"], s["mode"], s["sw"], s["close"])
                    for r in flat:
                        if r[0] == "clip-path":
                            mask &= self._clip_mask(r[1], r[2], None)
                    acc |= mask
                si -= 1
            out[order] = acc.copy()
        return out

    def _clip_mask(self, clip_id, m, bbox):
        clip = self.doc.ids.get(clip_id)
        if clip is None:
            return np.ones((self.H, self.W), bool)
        mc = element_transform(clip, m)
        if clip.get("clipPathUnits", "userSpaceOnUse") == "objectBoundingBox" and bbox is not None:
            mc = mc @ np.array([[bbox[2], 0, bbox[0]], [0, bbox[3], bbox[1]], [0, 0, 1]])
        mask = np.zeros((self.H, self.W), bool)

        def add(el, mx, depth=0):
            nonlocal mask
            t = local_name(el.tag)
            if depth > 10:
                return
            me = element_transform(el, mx)
            if t == "use":
                h = href_of(el) or ""
                target = self.doc.ids.get(h[1:]) if h.startswith("#") else None
                if target is not None:
                    add(target, me @ translation(number(el.get("x")), number(el.get("y"))), depth + 1)
                return
            if t in SHAPES and t != "text":
                polys = shape_polygons(el, self.doc.vbw, self.doc.vbh)
                if polys:
                    mask |= self._poly_mask(me, polys)
            elif t == "text":
                mask |= np.ones((self.H, self.W), bool)
            for ch in el:
                if local_name(ch.tag) in SHAPES or local_name(ch.tag) in ("use", "g"):
                    add(ch, me, depth + 1)

        for ch in clip:
            add(ch, mc)
        return mask

    def _gradient_fill(self, gradient_id, m, polys, area):
        gradient = self.doc.ids.get(gradient_id)
        out = np.zeros((self.H, self.W, 2), np.float32)
        if gradient is None:
            return out
        stops = []
        for s in gradient_stops_element(self.doc, gradient):
            if local_name(s.tag) != "stop":
                continue
            style = parse_style(s.get("style"))
            color = parse_color(style.get("stop-color", s.get("stop-color", "black"))) or (0, 0, 0)
            stops.append((number(s.get("offset"), 1.0, 0.0), luminance(color),
                          number(style.get("stop-opacity", s.get("stop-opacity")), 1.0, 1.0)))
        if not stops:
            return out
        stops.sort()
        pts = np.array([p for poly in polys for p in poly])
        bx, by = pts.min(0)
        bw, bh = np.maximum(pts.max(0) - pts.min(0), 1e-6)
        idx = np.nonzero(area.ravel())[0]
        if idx.size == 0:
            return out
        u, v = (np.linalg.inv(self.to_work @ m) @ self.pixels[:, idx])[:2]
        if gradient.get("gradientUnits", "objectBoundingBox") == "objectBoundingBox":
            u, v = (u - bx) / bw, (v - by) / bh
            ref_w = ref_h = 1.0
        else:
            ref_w, ref_h = self.doc.vbw, self.doc.vbh
        if gradient.get("gradientTransform"):
            q = np.linalg.inv(parse_transform(gradient.get("gradientTransform"))) @ np.stack([u, v, np.ones_like(u)])
            u, v = q[0], q[1]
        if local_name(gradient.tag) == "linearGradient":
            x1, y1 = number(gradient.get("x1"), ref_w, 0.0), number(gradient.get("y1"), ref_h, 0.0)
            x2, y2 = number(gradient.get("x2"), ref_w, ref_w), number(gradient.get("y2"), ref_h, 0.0)
            dx, dy = x2 - x1, y2 - y1
            t = ((u - x1) * dx + (v - y1) * dy) / max(dx * dx + dy * dy, 1e-9)
        else:
            cx, cy = number(gradient.get("cx"), ref_w, 0.5 * ref_w), number(gradient.get("cy"), ref_h, 0.5 * ref_h)
            t = np.hypot(u - cx, v - cy) / max(number(gradient.get("r"), ref_w, 0.5 * ref_w), 1e-9)
        t = np.clip(t, 0, 1)
        offsets = np.array([s[0] for s in stops])
        flat = out.reshape(-1, 2)
        flat[idx, 0] = np.interp(t, offsets, [s[1] for s in stops])
        flat[idx, 1] = np.interp(t, offsets, [s[2] for s in stops])
        return out

    def _mask_value(self, mask_id, m, bbox, assign):
        mask_el = self.doc.ids.get(mask_id)
        if mask_el is None:
            return np.ones((self.H, self.W), np.float32)
        lum = np.zeros((self.H, self.W), np.float32)
        alpha = np.zeros((self.H, self.W), np.float32)
        mm = m
        if mask_el.get("maskContentUnits", "userSpaceOnUse") == "objectBoundingBox" and bbox is not None:
            mm = m @ np.array([[bbox[2], 0, bbox[0]], [0, bbox[3], bbox[1]], [0, 0, 1]])
        alpha_mode = (mask_el.get("mask-type") or parse_style(mask_el.get("style")).get("mask-type")) == "alpha"

        def paint(layer_lum, layer_alpha):
            nonlocal lum, alpha
            lum = layer_lum * layer_alpha + lum * (1 - layer_alpha)
            alpha = layer_alpha + alpha * (1 - layer_alpha)

        def visit(el, mx, inherited, depth=0):
            if depth > 12:
                return
            t = local_name(el.tag)
            me = element_transform(el, mx)
            inh = dict(inherited)
            for k in ("fill", "fill-opacity"):
                v = self.doc.prop(el, k, {})
                if v is not None:
                    inh[k] = v
            opacity = number(self.doc.prop(el, "opacity", {}), 1.0, 1.0)
            if t == "use":
                h = href_of(el) or ""
                target = self.doc.ids.get(h[1:]) if h.startswith("#") else None
                if target is not None:
                    visit(target, me @ translation(number(el.get("x")), number(el.get("y"))), inh, depth + 1)
                return
            if t == "image":
                h = href_of(el)
                if h in assign:
                    layer = self.warp(image_slot(el, me, self.doc.vbw, self.doc.vbh), assign[h]).astype(np.float32) / 255.0
                    paint(0.2125 * layer[..., 0] + 0.7154 * layer[..., 1] + 0.0721 * layer[..., 2], layer[..., 3] * opacity)
                return
            if t in SHAPES and t != "text":
                polys = shape_polygons(el, self.doc.vbw, self.doc.vbh)
                if not polys:
                    return
                area = self._poly_mask(me, polys)
                fill = self.doc.prop(el, "fill", inh) or "black"
                fill_opacity = number(self.doc.prop(el, "fill-opacity", inh), 1.0, 1.0) * opacity
                gm = re.match(r"\s*url\(\s*#([^)\s]+)\s*\)", fill)
                if gm:
                    g = self._gradient_fill(gm.group(1), me, polys, area)
                    paint(g[..., 0], g[..., 1] * fill_opacity * area)
                elif fill not in ("none", "transparent"):
                    color = parse_color(fill) or (0, 0, 0)
                    paint(np.full((self.H, self.W), luminance(color), np.float32), area.astype(np.float32) * fill_opacity)
                return
            for ch in el:
                visit(ch, me, inh, depth + 1)

        for ch in mask_el:
            visit(ch, mm, {})
        return alpha if alpha_mode else lum * alpha

    def _part_at(self, j, factor):
        part = self.parts[j]
        nw, nh = max(1, round(part.width * factor)), max(1, round(part.height * factor))
        key = (j, nw, nh)
        if key not in self.small:
            im = part
            reduce = int(1 / factor) if factor < 1 else 1
            if reduce >= 2:
                im = im.reduce(reduce)
            im = im.convert("RGBA")
            if im.size != (nw, nh):
                im = im.resize((nw, nh), Image.Resampling.BILINEAR)
            self.small[key] = np.asarray(im)
        return self.small[key]

    def warp(self, slot, j):
        key = (tuple(np.round(slot["M"], 4).ravel()), slot["x"], slot["y"], slot["w"], slot["h"], slot["par"], j)
        if key in self.warps:
            return self.warps[key]
        part = self.parts[j]
        p = self.to_work @ image_matrix(slot, part.width, part.height)
        area = abs(np.linalg.det(p[:2, :2]))
        if area < 1e-12:
            self.warps[key] = np.zeros((self.H, self.W, 4), np.uint8)
            return self.warps[key]
        arr = self._part_at(j, min(1.0, math.sqrt(area)))
        ah, aw = arr.shape[:2]
        uv = np.linalg.inv(p @ np.diag([part.width / aw, part.height / ah, 1.0])) @ self.pixels
        u = np.floor(uv[0]).astype(np.int64)
        v = np.floor(uv[1]).astype(np.int64)
        inside = (u >= 0) & (u < aw) & (v >= 0) & (v < ah)
        user = np.linalg.inv(self.to_work @ slot["M"]) @ self.pixels
        w = slot["w"] or part.width
        h = slot["h"] or part.height
        inside &= (user[0] >= slot["x"] - 1e-6) & (user[0] <= slot["x"] + w + 1e-6)
        inside &= (user[1] >= slot["y"] - 1e-6) & (user[1] <= slot["y"] + h + 1e-6)
        out = np.zeros((self.H * self.W, 4), np.uint8)
        out[inside] = arr[v[inside], u[inside]]
        out = out.reshape((self.H, self.W, 4))
        self.warps[key] = out
        return out

    def _filter(self, filter_id, m, src, assign):
        filter_el = self.doc.ids.get(filter_id)
        if filter_el is None:
            return src
        p = self.to_work @ m
        sx, sy = math.hypot(p[0, 0], p[1, 0]), math.hypot(p[0, 1], p[1, 1])
        results = {"SourceGraphic": src, "SourceAlpha": alpha_only(src)}
        last = src

        def get(name):
            return results.get(name, last) if name else last

        for primitive in filter_el:
            t = local_name(primitive.tag)
            try:
                result = self._filter_primitive(t, primitive, get, src, m, sx, sy, assign)
            except (ValueError, IndexError, ZeroDivisionError, np.linalg.LinAlgError):
                result = get(primitive.get("in"))
            if any(primitive.get(k) is not None for k in ("x", "y", "width", "height")):
                result = self._subregion(primitive, m, result)
            if primitive.get("result"):
                results[primitive.get("result")] = result
            last = result
        return last

    def _subregion(self, primitive, m, result):
        big = 1e7
        has_x = primitive.get("x") is not None and primitive.get("width") is not None
        has_y = primitive.get("y") is not None and primitive.get("height") is not None
        if not has_x and not has_y:
            return result
        x0 = number(primitive.get("x"), self.doc.vbw) if has_x else -big
        x1 = x0 + number(primitive.get("width"), self.doc.vbw) if has_x else big
        y0 = number(primitive.get("y"), self.doc.vbh) if has_y else -big
        y1 = y0 + number(primitive.get("height"), self.doc.vbh) if has_y else big
        user = np.linalg.inv(self.to_work @ m) @ self.pixels
        inside = ((user[0] >= x0) & (user[0] <= x1) & (user[1] >= y0) & (user[1] <= y1)).reshape(self.H, self.W)
        return result * inside[..., None]

    def _filter_primitive(self, t, pr, get, src, m, sx, sy, assign):
        a = get(pr.get("in"))
        if t == "feGaussianBlur":
            v = numbers(pr.get("stdDeviation") or "0")
            return blur(a, v[0] * sx, (v[1] if len(v) > 1 else v[0]) * sy)
        if t == "feOffset":
            return shift(a, number(pr.get("dx")) * sx, number(pr.get("dy")) * sy)
        if t == "feFlood":
            style = parse_style(pr.get("style"))
            color = parse_color(pr.get("flood-color") or style.get("flood-color") or "black") or (0, 0, 0)
            opacity = number(pr.get("flood-opacity") or style.get("flood-opacity"), 1.0, 1.0)
            out = np.zeros_like(src)
            out[..., 0], out[..., 1], out[..., 2], out[..., 3] = (color[0] / 255 * opacity, color[1] / 255 * opacity,
                                                                  color[2] / 255 * opacity, opacity)
            return out
        if t == "feDropShadow":
            v = numbers(pr.get("stdDeviation") or "2")
            shadow = blur(alpha_only(a), v[0] * sx, (v[1] if len(v) > 1 else v[0]) * sy)
            shadow = shift(shadow, number(pr.get("dx"), 0, 2) * sx, number(pr.get("dy"), 0, 2) * sy)
            color = parse_color(pr.get("flood-color") or "black") or (0, 0, 0)
            alpha = shadow[..., 3:4] * number(pr.get("flood-opacity"), 1.0, 1.0)
            return over(a, np.concatenate([alpha * color[0] / 255, alpha * color[1] / 255, alpha * color[2] / 255, alpha], -1))
        if t == "feComposite":
            b = get(pr.get("in2"))
            op = pr.get("operator", "over")
            if op == "in":
                return a * b[..., 3:4]
            if op == "out":
                return a * (1 - b[..., 3:4])
            if op == "atop":
                return a * b[..., 3:4] + b * (1 - a[..., 3:4])
            if op == "xor":
                return a * (1 - b[..., 3:4]) + b * (1 - a[..., 3:4])
            if op == "arithmetic":
                k1, k2, k3, k4 = (number(pr.get(k)) for k in ("k1", "k2", "k3", "k4"))
                return np.clip(k1 * a * b + k2 * a + k3 * b + k4, 0, 1)
            return over(a, b)
        if t == "feMerge":
            acc = np.zeros_like(src)
            for node in pr:
                if local_name(node.tag) == "feMergeNode":
                    acc = over(get(node.get("in")), acc)
            return acc
        if t == "feBlend":
            b = get(pr.get("in2"))
            mode = pr.get("mode", "normal")
            ca, cb, aa, ab = a[..., :3], b[..., :3], a[..., 3:4], b[..., 3:4]
            if mode == "multiply":
                c = ca * cb + ca * (1 - ab) + cb * (1 - aa)
            elif mode == "screen":
                c = ca + cb - ca * cb
            elif mode == "darken":
                c = np.minimum(ca * ab, cb * aa) + ca * (1 - ab) + cb * (1 - aa)
            elif mode == "lighten":
                c = np.maximum(ca * ab, cb * aa) + ca * (1 - ab) + cb * (1 - aa)
            else:
                c = ca + cb * (1 - aa)
            return np.concatenate([c, aa + ab - aa * ab], -1)
        if t == "feColorMatrix":
            rgb = a[..., :3] / np.clip(a[..., 3:4], 1e-6, 1)
            kind = pr.get("type", "matrix")
            values = numbers(pr.get("values"))
            x = np.concatenate([rgb, a[..., 3:4]], -1)
            if kind == "matrix" and len(values) == 20:
                mat = np.array(values).reshape(4, 5)
                y = x @ mat[:, :4].T + mat[:, 4]
            elif kind == "saturate":
                s = values[0] if values else 1.0
                mat = np.array([[0.213 + 0.787 * s, 0.715 - 0.715 * s, 0.072 - 0.072 * s],
                                [0.213 - 0.213 * s, 0.715 + 0.285 * s, 0.072 - 0.072 * s],
                                [0.213 - 0.213 * s, 0.715 - 0.715 * s, 0.072 + 0.928 * s]])
                y = np.concatenate([rgb @ mat.T, a[..., 3:4]], -1)
            elif kind == "luminanceToAlpha":
                y = np.zeros_like(x)
                y[..., 3] = (0.2125 * rgb[..., 0] + 0.7154 * rgb[..., 1] + 0.0721 * rgb[..., 2]) * a[..., 3]
            else:
                y = x
            return premultiply(np.clip(y, 0, 1))
        if t == "feComponentTransfer":
            x = np.concatenate([a[..., :3] / np.clip(a[..., 3:4], 1e-6, 1), a[..., 3:4]], -1)
            for fn in pr:
                ch = {"feFuncR": 0, "feFuncG": 1, "feFuncB": 2, "feFuncA": 3}.get(local_name(fn.tag))
                if ch is None:
                    continue
                kind = fn.get("type", "identity")
                c = x[..., ch]
                table = numbers(fn.get("tableValues"))
                if kind == "linear":
                    c = number(fn.get("slope"), 1.0, 1.0) * c + number(fn.get("intercept"))
                elif kind == "gamma":
                    c = (number(fn.get("amplitude"), 1.0, 1.0) * np.power(np.clip(c, 0, 1), number(fn.get("exponent"), 1.0, 1.0))
                         + number(fn.get("offset")))
                elif kind == "table" and len(table) >= 2:
                    c = np.interp(c, np.linspace(0, 1, len(table)), table)
                elif kind == "discrete" and table:
                    c = np.array(table)[np.clip((c * len(table)).astype(int), 0, len(table) - 1)]
                x[..., ch] = np.clip(c, 0, 1)
            return premultiply(x)
        if t == "feMorphology":
            v = numbers(pr.get("radius") or "0")
            radius = int(round(max(v[0] * sx, (v[1] if len(v) > 1 else v[0]) * sy))) if v else 0
            if radius < 1:
                return a
            image_filter = ImageFilter.MinFilter if pr.get("operator", "erode") == "erode" else ImageFilter.MaxFilter
            return per_channel(a, image_filter(2 * radius + 1))
        if t == "feImage":
            h = href_of(pr)
            if h not in assign:
                return np.zeros_like(src)
            return premultiply(self.warp(image_slot(pr, m, self.doc.vbw, self.doc.vbh), assign[h]).astype(np.float32) / 255.0)
        if t == "feTurbulence":
            return np.zeros_like(src)
        return a

    def layer(self, item, assign):
        j = assign.get(item["href"])
        if j is None:
            return None
        key = (item["order"], j, tuple(sorted((h, assign.get(h)) for h in self.doc.aux_hrefs)))
        if key in self.layers:
            return self.layers[key]
        out = premultiply(self.warp(item, j).astype(np.float32) / 255.0)
        part = self.parts[j]
        bbox = (item["x"], item["y"], item["w"] or part.width, item["h"] or part.height)
        for group in reversed(item["refs"]):
            for kind, ref, m in group:
                if kind == "filter":
                    out = self._filter(ref, m, out, assign)
                elif kind == "clip-path":
                    out = out * self._clip_mask(ref, m, bbox)[..., None]
                elif kind == "mask":
                    out = out * self._mask_value(ref, m, bbox, assign)[..., None]
                elif kind == "opacity":
                    out = out * ref
        self.layers[key] = out
        return out

    def composite(self, assign):
        color = np.zeros((self.H, self.W, 3), np.float32)
        alpha = np.zeros((self.H, self.W), np.float32)
        top = np.full((self.H, self.W), -1, np.int64)
        for item in self.image_items:
            layer = self.layer(item, assign)
            if layer is None:
                continue
            a = layer[..., 3]
            mode = item["blend"]
            if mode in ("multiply", "screen", "darken", "lighten"):
                cs = layer[..., :3]
                mixed = blend_colors(cs / np.clip(a, 1e-6, 1)[..., None], color / np.clip(alpha, 1e-6, 1)[..., None], mode)
                color = cs * (1 - alpha[..., None]) + color * (1 - a[..., None]) + (a * alpha)[..., None] * mixed
            else:
                color = layer[..., :3] + color * (1 - a[..., None])
            if mode == "normal":
                top[a > 0.5] = item["order"]
            alpha = a + alpha * (1 - a)
        return color, alpha, top

    def score(self, assign) -> float:
        color, alpha, top = self.composite(assign)
        drawn = alpha > 0.5
        if not drawn.any():
            return 0.0
        rgb = color / np.clip(alpha, 1e-6, 1)[..., None] * 255.0
        agree = np.abs(rgb - self.target).max(-1) <= COLOR_TOLERANCE
        covered = np.zeros((self.H, self.W), bool)
        for order, mask in self.cover_after.items():
            sel = top == order
            if sel.any():
                covered[sel] = mask[sel]
        open_area = drawn & ~covered
        return float((agree & open_area).sum() - ((~agree) & open_area).sum()
                     - COVER_PENALTY * (agree & drawn & covered).sum())

    def _swap(self, assign, href, j):
        trial = dict(assign)
        other = next((k for k, v in trial.items() if v == j), None)
        if other is not None:
            if href in assign:
                trial[other] = assign[href]
            else:
                del trial[other]
        trial[href] = j
        return trial

    def _descend(self, assign, n, sweeps=4):
        best = self.score(assign)
        for _ in range(sweeps):
            changed = False
            for h in self.doc.all_hrefs:
                for j in range(n):
                    if assign.get(h) == j:
                        continue
                    trial = self._swap(assign, h, j)
                    s = self.score(trial)
                    if s > best:
                        best, assign, changed = s, trial, True
            if not changed:
                break
        return assign, best

    def solve(self) -> dict[str, int]:
        n = len(self.parts)
        hrefs = self.doc.all_hrefs
        k = len(hrefs)
        if k == 0 or n == 0:
            return {}
        alone = np.array([[self.score({h: j}) for j in range(n)] for h in hrefs])
        greedy, used = {}, set()
        for i, j in sorted(((i, j) for i in range(k) for j in range(n)), key=lambda ij: -alone[ij]):
            if hrefs[i] in greedy or j in used:
                continue
            greedy[hrefs[i]] = j
            used.add(j)
            if len(greedy) == min(k, n):
                break
        starts = [greedy]
        if k <= n:
            paint = [it["href"] for it in self.image_items]
            paint = [h for i, h in enumerate(paint) if h not in paint[:i]] + [h for h in hrefs if h not in paint]
            starts.append({h: paint.index(h) for h in hrefs})
            starts.append({h: n - k + paint.index(h) for h in hrefs})
            built, taken = {}, set()
            for h in paint:
                best_j, best_s = None, None
                for j in range(n):
                    if j in taken:
                        continue
                    s = self.score({**built, h: j})
                    if best_s is None or s > best_s:
                        best_j, best_s = j, s
                built[h] = best_j
                taken.add(best_j)
            starts.append(built)
        best_assign, best_score = None, None
        for start in starts:
            if len(set(start.values())) < len(start):
                continue
            assign, s = self._descend(dict(start), n)
            if best_score is None or s > best_score:
                best_assign, best_score = assign, s
        return best_assign


def image_references(svg: str) -> list[str]:
    return SvgDocument(svg).all_hrefs


def _encode_layer(image: Image.Image, factor: float) -> str:
    if image.has_transparency_data:
        image = image.convert("RGBA")
    if factor < 1.0:
        image = image.resize((max(1, round(image.width * factor)), max(1, round(image.height * factor))), Image.Resampling.LANCZOS)
    buf = BytesIO()
    if "A" not in image.getbands() or np.asarray(image.getchannel("A")).min() == 255:
        image.convert("RGB").save(buf, "JPEG", quality=90)
        mime = "image/jpeg"
    else:
        rgba = np.asarray(image.convert("RGBA")).copy()
        rgba[rgba[..., 3] == 0] = 0
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"


def embed_image_layers(svg: str, layers: dict[str, Image.Image]) -> str:
    if not layers:
        return svg
    doc = SvgDocument(svg)
    for href, image in layers.items():
        units = [
            math.sqrt(abs(np.linalg.det(image_matrix(it, image.width, image.height)[:2, :2])))
            for it in doc.items if it["kind"] == "image" and it["href"] == href
        ]
        if units:
            factor = min(1.0, PIXELS_PER_UNIT * max(units))
        else:
            factor = min(1.0, PIXELS_PER_UNIT * max(doc.vbw, doc.vbh) / max(image.size))
        uri = _encode_layer(image, factor)
        svg = re.sub(r"(\s)(?:xlink:)?href(\s*=\s*)([\"'])" + re.escape(href) + r"\3",
                     lambda m, uri=uri: f"{m.group(1)}xlink:href{m.group(2)}{m.group(3)}{uri}{m.group(3)}", svg)
    root_tag = re.search(r"<svg\b[^>]*>", svg)
    if "xmlns:xlink" not in root_tag.group(0):
        svg = svg[:root_tag.start()] + '<svg xmlns:xlink="http://www.w3.org/1999/xlink"' + svg[root_tag.start() + 4:]
    return svg


def embed_matched_layers(svg: str, parts: list[Image.Image], render: Image.Image) -> str:
    return embed_image_layers(svg, {h: parts[j] for h, j in LayerMatcher(svg, parts, render).solve().items()})


def _unicode_ranges(css_block: str) -> list[tuple[int, int]]:
    m = re.search(r"unicode-range:\s*([^;]+);", css_block)
    if not m:
        return [(0, 0x10FFFF)]
    ranges = []
    for part in m.group(1).split(","):
        lo, _, hi = part.strip()[2:].partition("-")
        ranges.append((int(lo.replace("?", "0"), 16), int((hi or lo).replace("?", "F"), 16)))
    return ranges


async def embed_fonts(svg: str) -> str:
    imports = [
        (stmt, url) for stmt, url in re.findall(r"(@import\s+url\(\s*['\"]?([^'\")]+)['\"]?\s*\)\s*;?)", svg)
        if urlparse(url.replace("&amp;", "&")).hostname == "fonts.googleapis.com"
    ]
    if not imports:
        return svg
    used = {ord(ch) for ch in "".join(ET.fromstring(svg).itertext())}
    async with aiohttp.ClientSession(
        headers={"User-Agent": FONT_USER_AGENT}, timeout=aiohttp.ClientTimeout(total=60), trust_env=True
    ) as session:

        async def fetch(url: str) -> bytes:
            async with session.get(url) as resp:
                resp.raise_for_status()
                return await resp.read()

        for stmt, url in imports:
            try:
                css = (await fetch(url.replace("&amp;", "&"))).decode()
                blocks = [
                    b for b in re.findall(r"@font-face\s*{[^}]*}", css)
                    if any(lo <= c <= hi for lo, hi in _unicode_ranges(b) for c in used)
                ]
                font_urls = sorted({u for b in blocks for u in re.findall(r"url\((https://fonts\.gstatic\.com/[^)]+)\)", b)})
                fonts = dict(zip(font_urls, await asyncio.gather(*(fetch(u) for u in font_urls))))
            except (aiohttp.ClientError, asyncio.TimeoutError, UnicodeDecodeError) as e:
                logging.warning("Could not embed the Google Fonts from %s, keeping the @import: %r", url, e)
                continue
            inlined = "\n".join(
                re.sub(r"url\((https://fonts\.gstatic\.com/[^)]+)\)",
                       lambda m, fonts=fonts: f"url(data:font/woff2;base64,{base64.b64encode(fonts[m.group(1)]).decode()})", b)
                for b in blocks
            )
            svg = svg.replace(stmt, inlined, 1)
    return svg
