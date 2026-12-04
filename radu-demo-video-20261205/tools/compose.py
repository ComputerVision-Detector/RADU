"""Compose the recorded clips and title cards into the final 1920x1080 MP4.

usage: compose.py PLAN.json OUT.mp4 [--no-captions] [--preview SECONDS,...] [--srt OUT.srt]

PLAN.json: {"parts": [{"card": "title.png", "seconds": 5}, {"clip": "/home/data/claude-demo-work/main"}, ...]}
Clip timelines come from record.py: captions, camera moves and playback speed are markers in recording time.
"""
from __future__ import annotations

import bisect
import json
import math
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
BG = (13, 19, 48)
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_INDEX_KR = 1
EDGE_FADE = 0.4


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def font(path, size):
    return ImageFont.truetype(path, size, index=FONT_INDEX_KR)


@lru_cache(maxsize=64)
def caption_image(title: str, sub: str | None) -> Image.Image:
    ft, fs = font(FONT_B, 38), font(FONT_R, 29)
    pad_x, pad_y, gap = 40, 22, 10
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tw = probe.textlength(title, font=ft)
    sw = probe.textlength(sub, font=fs) if sub else 0
    width = int(max(tw, sw) + 2 * pad_x)
    th = ft.getbbox("가Ag")[3]
    sh = fs.getbbox("가Ag")[3] if sub else 0
    height = int(pad_y * 2 + th + (gap + sh if sub else 0))
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, width - 1, height - 1), radius=22, fill=(14, 20, 40, 222),
                        outline=(255, 255, 255, 38), width=2)
    d.text(((width - tw) / 2, pad_y - 4), title, font=ft, fill=(255, 255, 255, 255))
    if sub:
        d.text(((width - sw) / 2, pad_y + th + gap - 4), sub, font=fs, fill=(214, 221, 238, 255))
    return img


@lru_cache(maxsize=8)
def badge_image(text: str) -> Image.Image:
    f = font(FONT_B, 28)
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tw = probe.textlength(text, font=f)
    width, height = int(tw + 56), 58
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, width - 1, height - 1), radius=29, fill=(79, 98, 232, 236))
    d.text((28, 9), text, font=f, fill=(255, 255, 255, 255))
    return img


def paste_alpha(base: Image.Image, overlay: Image.Image, xy, alpha: float):
    if alpha <= 0.003:
        return
    if alpha < 0.997:
        overlay = overlay.copy()
        overlay.putalpha(overlay.getchannel("A").point(lambda v: int(v * alpha)))
    base.alpha_composite(overlay, dest=(int(xy[0]), int(xy[1])))


class Card:
    def __init__(self, path: str, seconds: float):
        self.path, self.duration = path, seconds
        self.captions, self.badges = [], []

    def frame(self, o: float, captions: bool) -> Image.Image:
        img = Image.open(self.path).convert("RGB")
        z = 1.0 + 0.025 * (o / self.duration)
        if z > 1.0005:
            w, h = W / z, H / z
            box = ((W - w) / 2, (H - h) / 2, (W + w) / 2, (H + h) / 2)
            img = img.resize((W, H), Image.BICUBIC, box=box)
        return img


class Clip:
    def __init__(self, directory: str):
        self.dir = Path(directory)
        tl = json.loads((self.dir / "timeline.json").read_text(encoding="utf-8"))
        self.frames = tl["frames"]
        self.ts = [f[0] for f in self.frames]
        markers = tl["markers"]
        start = next(m["t"] for m in markers if m["kind"] == "start") + 0.25
        end = next(m["t"] for m in markers if m["kind"] == "end")
        # Playback segments: speed and cut changes.
        changes = sorted((m for m in markers if m["kind"] in ("speed", "cut")), key=lambda m: m["t"])
        segs, t, factor, cut = [], start, 1.0, False
        for m in changes + [{"t": end, "kind": "end"}]:
            if m["t"] > t:
                segs.append((t, min(m["t"], end), None if cut else factor))
                t = m["t"]
            if m["kind"] == "speed":
                factor = float(m["factor"])
            elif m["kind"] == "cut":
                cut = bool(m["on"])
            if t >= end:
                break
        self.segs = []
        o = 0.0
        for s0, s1, f in segs:
            dur = 0.0 if f is None else (s1 - s0) / f
            self.segs.append((s0, s1, f, o, o + dur))
            o += dur
        self.duration = o
        self.out_starts = [seg[3] for seg in self.segs]
        # Camera moves, captions and badges in output time.
        self.cams = []
        for m in markers:
            if m["kind"] == "camera":
                self.cams.append((self.out_time(m["t"]), float(m["dur"]), (float(m["zoom"]), float(m["cx"]), float(m["cy"]))))
        self.cams.sort(key=lambda c: c[0])
        self.cam_from = []
        for k, (o_k, _, _) in enumerate(self.cams):
            self.cam_from.append(self._camera(o_k, k))
        self.captions = [(self.out_time(m["t"]), m.get("title"), m.get("sub")) for m in markers if m["kind"] == "caption"]
        self.captions.sort(key=lambda c: c[0])
        self.badges = []
        open_badge = None
        for m in sorted((m for m in markers if m["kind"] == "speed"), key=lambda m: m["t"]):
            if open_badge:
                self.badges.append((open_badge[0], self.out_time(m["t"]), open_badge[1]))
                open_badge = None
            if m.get("badge"):
                open_badge = (self.out_time(m["t"]), m["badge"])

    def out_time(self, s: float) -> float:
        for s0, s1, f, o0, o1 in self.segs:
            if s < s0:
                return o0
            if s <= s1:
                return o0 if f is None else o0 + (s - s0) / f
        return self.duration

    def source_time(self, o: float) -> float:
        k = max(0, bisect.bisect_right(self.out_starts, o) - 1)
        while k < len(self.segs) - 1 and self.segs[k][2] is None:
            k += 1
        s0, s1, f, o0, o1 = self.segs[k]
        return min(s1, s0 + (o - o0) * (f or 1.0))

    def _camera(self, o: float, upto: int | None = None):
        state = (1.0, 960.0, 540.0)
        n = len(self.cams) if upto is None else upto
        for k in range(n):
            o_k, dur, target = self.cams[k]
            if o < o_k:
                break
            p = 1.0 if dur <= 0 else ease((o - o_k) / dur)
            src = self.cam_from[k]
            state = tuple(a + (b - a) * p for a, b in zip(src, target))
        return state

    def frame(self, o: float, captions: bool) -> Image.Image:
        s = self.source_time(o)
        k = max(0, bisect.bisect_right(self.ts, s) - 1)
        src = Image.open(self.dir / "frames" / self.frames[k][1])
        sf = src.width / W
        z, cx, cy = self._camera(o)
        vw, vh = W / z, H / z
        cx = min(max(cx, vw / 2), W - vw / 2)
        cy = min(max(cy, vh / 2), H - vh / 2)
        box = ((cx - vw / 2) * sf, (cy - vh / 2) * sf, (cx + vw / 2) * sf, (cy + vh / 2) * sf)
        if src.format == "JPEG" and z < sf / 1.9:
            # A zoom below ~1x of the 2x frame only needs the half-resolution decode.
            full = src.width
            src.draft("RGB", (int(src.width / 2), int(src.height / 2)))
            box = tuple(v * src.width / full for v in box)
        img = src.convert("RGB")
        if abs(box[2] - box[0] - W) < 0.5 and abs(box[3] - box[1] - H) < 0.5:
            x0, y0 = round(box[0]), round(box[1])
            return img.crop((x0, y0, x0 + W, y0 + H))  # exactly 1:1 source pixels
        return img.resize((W, H), Image.LANCZOS, box=box)


def build_parts(plan: dict):
    parts = []
    for p in plan["parts"]:
        parts.append(Card(p["card"], float(p["seconds"])) if "card" in p else Clip(p["clip"]))
    return parts


PARTS = None
CAPTIONS = True


def init(plan_path: str, captions: bool):
    global PARTS, CAPTIONS
    PARTS = build_parts(json.loads(Path(plan_path).read_text(encoding="utf-8")))
    CAPTIONS = captions


def timeline(parts):
    out, t = [], 0.0
    for p in parts:
        out.append((t, t + p.duration, p))
        t += p.duration
    return out, t


def render(i: int) -> bytes:
    t = i / FPS
    spans, total = timeline(PARTS)
    for t0, t1, part in spans:
        if t < t1 or part is spans[-1][2]:
            break
    o = min(t - t0, part.duration - 1e-6)
    img = part.frame(o, CAPTIONS).convert("RGBA")
    if isinstance(part, Clip):
        for b0, b1, text in part.badges:
            if b0 - 0.2 <= o <= b1 + 0.2:
                a = ease((o - b0 + 0.2) / 0.3) * ease((b1 + 0.2 - o) / 0.3)
                bimg = badge_image(text)
                paste_alpha(img, bimg, (W - bimg.width - 40, 92), a)
        if CAPTIONS and part.captions:
            k = bisect.bisect_right([c[0] for c in part.captions], o) - 1
            if k >= 0:
                c0, title, sub = part.captions[k]
                into = o - c0
                if k > 0 and into < 0.16 and part.captions[k - 1][1]:
                    _, pt, ps = part.captions[k - 1]
                    cimg = caption_image(pt, ps)
                    paste_alpha(img, cimg, ((W - cimg.width) / 2, H - cimg.height - 46), 1 - ease(into / 0.16))
                if title:
                    cimg = caption_image(title, sub)
                    paste_alpha(img, cimg, ((W - cimg.width) / 2, H - cimg.height - 46), ease((into - 0.12) / 0.3))
    fade = min(ease(o / EDGE_FADE), ease((part.duration - o) / EDGE_FADE))
    rgb = img.convert("RGB")
    if fade < 0.999:
        rgb = Image.blend(Image.new("RGB", (W, H), BG), rgb, fade)
    return rgb.tobytes()


def srt(parts, path: Path):
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    spans, _ = timeline(parts)
    lines, n = [], 0
    for t0, t1, part in spans:
        caps = getattr(part, "captions", [])
        for k, (c0, title, sub) in enumerate(caps):
            if not title:
                continue
            end = caps[k + 1][0] if k + 1 < len(caps) else part.duration
            n += 1
            lines += [str(n), f"{ts(t0 + c0)} --> {ts(t0 + end)}", title + ("\n" + sub if sub else ""), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    plan_path, out = sys.argv[1], sys.argv[2]
    captions = "--no-captions" not in sys.argv
    init(plan_path, captions)
    _, total = timeline(PARTS)
    n = int(total * FPS)
    if "--srt" in sys.argv:
        srt(PARTS, Path(sys.argv[sys.argv.index("--srt") + 1]))
    if "--preview" in sys.argv:
        times = [float(x) for x in sys.argv[sys.argv.index("--preview") + 1].split(",")]
        for t in times:
            Image.frombytes("RGB", (W, H), render(int(t * FPS))).save(f"{out}_{t:06.2f}.png")
        print("total", round(total, 2), "s")
        return
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-tune", "stillimage",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(6, initializer=init, initargs=(plan_path, captions)) as pool:
        for k, data in enumerate(pool.imap(render, range(n), chunksize=8)):
            enc.stdin.write(data)
            if k % 300 == 0:
                print(f"{k}/{n}", flush=True)
    enc.stdin.close()
    enc.wait()
    print("done", out, round(total, 2), "s", n, "frames")


if __name__ == "__main__":
    main()
