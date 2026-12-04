"""Shared pieces for driving the live RADU web in headless Chrome for the demo video.

The page, its scripts and every read-only API call come from the running server.
Only the analysis request is answered with a stored real analysis (made by the same
worker and models), and nothing is ever written to the server: saves are answered
locally and every other non-GET request is aborted.
"""
from __future__ import annotations

import asyncio
import json
import math
import mimetypes
import re
import time
from pathlib import Path

BASE = "http://100.116.246.125:8860/"
CHROME = "/usr/bin/google-chrome"
CHROME_ARGS = [
    "--disable-gpu", "--use-angle=swiftshader", "--lang=ko-KR", "--hide-scrollbars",
    "--disable-features=BlockInsecurePrivateNetworkRequests,PrivateNetworkAccessSendPreflights,"
    "PrivateNetworkAccessRespectPreflightResults,LocalNetworkAccessChecks",
]

CURSOR_JS = r"""
(() => {
  if (window.__demoCursor) return;
  const install = () => {
    if (document.getElementById('__demo_cursor')) return;
    const style = document.createElement('style');
    style.textContent = `
      #__demo_cursor{position:fixed;left:0;top:0;width:34px;height:34px;z-index:2147483647;pointer-events:none;
        transform:translate(-200px,-200px);transition:none;filter:drop-shadow(0 2px 3px rgba(0,0,0,.35));}
      .__demo_ripple{position:fixed;z-index:2147483646;pointer-events:none;width:16px;height:16px;margin:-8px 0 0 -8px;
        border-radius:50%;border:3px solid rgba(79,98,232,.95);background:rgba(79,98,232,.18);
        animation:__demo_ripple .55s ease-out forwards;}
      @keyframes __demo_ripple{from{transform:scale(.6);opacity:1}to{transform:scale(3.4);opacity:0}}
      .__demo_dropdown{position:fixed;z-index:2147483640;background:#fff;border:1px solid #c9ced8;border-radius:8px;
        box-shadow:0 10px 30px rgba(20,30,60,.18);padding:4px 0;font:14px/1.2 'Noto Sans KR','Noto Sans CJK KR',sans-serif;color:#1d2433;}
      .__demo_dropdown .g{padding:7px 12px 4px;font-size:12px;color:#7a8396;font-weight:700}
      .__demo_dropdown .o{padding:8px 14px 8px 22px}
      .__demo_dropdown .o.cur{background:#eef1ff;color:#3446c8;font-weight:700}
      .__demo_dropdown .o.hot{background:#4f62e8;color:#fff}
    `;
    document.documentElement.appendChild(style);
    const c = document.createElement('div');
    c.id = '__demo_cursor';
    c.innerHTML = '<svg width="34" height="34" viewBox="0 0 34 34"><path d="M4 2 L4 27 L10.5 21 L15 31.5 L19.5 29.5 L15 19.5 L24 19.5 Z" fill="#fff" stroke="#111" stroke-width="2" stroke-linejoin="round"/></svg>';
    document.documentElement.appendChild(c);
    window.__demoCursor = c;
    let x = -200, y = -200;
    window.__demoCursorAt = () => [x, y];
    addEventListener('mousemove', (e) => { x = e.clientX; y = e.clientY; c.style.transform = `translate(${x - 4}px, ${y - 2}px)`; }, true);
    const ripple = (px, py) => {
      const r = document.createElement('div'); r.className = '__demo_ripple';
      r.style.left = px + 'px'; r.style.top = py + 'px';
      document.documentElement.appendChild(r); setTimeout(() => r.remove(), 700);
    };
    window.__demoRipple = () => ripple(x, y);
    addEventListener('mousedown', (e) => ripple(e.clientX, e.clientY), true);
    // Headless Chrome does not paint native <select> popups, so the demo draws an equivalent list.
    window.__demoDropdown = (sel) => {
      const s = document.querySelector(sel), r = s.getBoundingClientRect();
      const box = document.createElement('div'); box.className = '__demo_dropdown'; box.id = '__demo_dd';
      const add = (o) => { const d = document.createElement('div'); d.className = 'o' + (o.value === s.value ? ' cur' : ''); d.dataset.value = o.value; d.textContent = o.textContent; box.appendChild(d); };
      for (const node of s.children) {
        if (node.tagName === 'OPTGROUP') { const g = document.createElement('div'); g.className = 'g'; g.textContent = node.label; box.appendChild(g); [...node.children].forEach(add); }
        else add(node);
      }
      box.style.left = r.left + 'px'; box.style.width = Math.max(r.width, 250) + 'px'; box.style.visibility = 'hidden';
      document.body.appendChild(box);
      const h = box.getBoundingClientRect().height;
      box.style.top = (r.bottom + 2 + h > innerHeight ? r.top - h - 2 : r.bottom + 2) + 'px'; box.style.visibility = '';
    };
    window.__demoDropdownAt = (v) => { const el = document.querySelector(`#__demo_dd .o[data-value="${v}"]`); const q = el.getBoundingClientRect(); return [q.left + q.width / 2, q.top + q.height / 2]; };
    window.__demoDropdownHot = (v) => document.querySelectorAll('#__demo_dd .o').forEach(d => d.classList.toggle('hot', d.dataset.value === v));
    window.__demoDropdownClose = () => document.getElementById('__demo_dd')?.remove();
  };
  if (document.documentElement) install(); else addEventListener('DOMContentLoaded', install);
  document.addEventListener('DOMContentLoaded', install);
})();
"""


class Replay:
    """Answer the analysis with a stored real run; serve its images; never write to the server."""

    def __init__(self, run_dir: Path, input_image: Path, analyze_seconds: float):
        self.run_dir = Path(run_dir)
        self.doc = json.loads((self.run_dir / "result.json").read_text(encoding="utf-8"))
        self.sid = self.doc["session_id"]
        self.session_doc = json.loads((self.run_dir / f"{self.sid}.json").read_text(encoding="utf-8"))
        self.input_image = Path(input_image)
        self.analyze_seconds = analyze_seconds
        self.log: list[str] = []
        self.analyze_started = None
        self.analyze_finished = None
        self.analyze_query = None
        self.saved = []

    async def handle(self, route):
        req = route.request
        url = req.url
        path = re.sub(r"^https?://[^/]+", "", url).split("?")[0]
        method = req.method
        if path == "/api/analyze" and method == "POST":
            self.analyze_query = url.split("?", 1)[-1]
            self.analyze_started = time.time()
            self.log.append(f"{time.time():.3f} analyze {self.analyze_query}")
            await asyncio.sleep(self.analyze_seconds)
            self.analyze_finished = time.time()
            await route.fulfill(status=200, content_type="application/json",
                                body=json.dumps(self.doc, ensure_ascii=False))
            return
        if path == f"/api/sessions/{self.sid}/image" and method == "GET":
            await route.fulfill(status=200, path=str(self.input_image),
                                content_type=mimetypes.guess_type(self.input_image.name)[0] or "image/png")
            return
        if path == f"/api/sessions/{self.sid}/processed-image" and method == "GET":
            await route.fulfill(status=200, path=str(self.run_dir / f"{self.sid}.processed.jpg"),
                                content_type="image/jpeg")
            return
        if path == f"/api/sessions/{self.sid}" and method == "GET":
            body = dict(self.session_doc)
            body["revision"] = 0
            await route.fulfill(status=200, content_type="application/json",
                                body=json.dumps(body, ensure_ascii=False))
            return
        if path.startswith(f"/api/sessions/{self.sid}") and method == "GET":
            await route.fulfill(status=404, content_type="application/json", body='{"detail":"not found"}')
            return
        if path == "/api/save" and method == "POST":
            self.saved.append(req.post_data)
            await route.fulfill(status=200, content_type="application/json",
                                body=json.dumps({"session_id": self.sid, "revision": 1}))
            return
        if method != "GET":
            # Exports render on the server but write nothing lasting; everything else is blocked.
            if path.startswith("/api/export"):
                self.log.append(f"{time.time():.3f} export {path}")
                await route.continue_()
                return
            self.log.append(f"{time.time():.3f} BLOCKED {method} {path}")
            await route.abort()
            return
        await route.continue_()


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


class Actor:
    """Human-like pointer movement and input on a Playwright page."""

    def __init__(self, page):
        self.page = page
        self.x, self.y = 960.0, 600.0

    async def move(self, x: float, y: float, seconds: float | None = None):
        dist = math.hypot(x - self.x, y - self.y)
        if dist < 0.5:
            return
        if seconds is None:
            seconds = min(1.1, max(0.35, dist / 1400))
        steps = max(2, int(seconds * 60))
        x0, y0 = self.x, self.y
        # A slight arc reads as a hand movement rather than a robot line.
        nx, ny = -(y - y0), (x - x0)
        norm = math.hypot(nx, ny) or 1.0
        bend = min(60.0, dist * 0.08)
        start = time.perf_counter()
        for i in range(1, steps + 1):
            t = ease(i / steps)
            arc = math.sin(math.pi * t) * bend
            px = x0 + (x - x0) * t + nx / norm * arc
            py = y0 + (y - y0) * t + ny / norm * arc
            await self.page.mouse.move(px, py)
            target = start + seconds * i / steps
            delay = target - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
        self.x, self.y = x, y

    async def center_of(self, selector: str, nth: int = 0):
        box = await self.page.locator(selector).nth(nth).bounding_box()
        if not box:
            raise RuntimeError(f"no box for {selector}")
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    async def click(self, selector: str | None = None, at: tuple[float, float] | None = None,
                    nth: int = 0, pause: float = 0.18, dblclick: bool = False):
        if at is None:
            at = await self.center_of(selector, nth)
        await self.move(*at)
        await asyncio.sleep(pause)
        await self.page.mouse.down()
        await asyncio.sleep(0.07)
        await self.page.mouse.up()
        if dblclick:
            await asyncio.sleep(0.08)
            await self.page.mouse.down(click_count=2)
            await asyncio.sleep(0.05)
            await self.page.mouse.up(click_count=2)

    async def dblclick(self, selector: str | None = None, at: tuple[float, float] | None = None, nth: int = 0):
        if at is None:
            at = await self.center_of(selector, nth)
        await self.move(*at)
        await asyncio.sleep(0.15)
        await self.page.mouse.down()
        await asyncio.sleep(0.05)
        await self.page.mouse.up()
        await asyncio.sleep(0.12)
        await self.page.mouse.down(click_count=2)
        await asyncio.sleep(0.05)
        await self.page.mouse.up(click_count=2)

    async def drag(self, start: tuple[float, float], end: tuple[float, float], seconds: float = 0.9):
        await self.move(*start)
        await asyncio.sleep(0.15)
        await self.page.mouse.down()
        await asyncio.sleep(0.12)
        await self.move(*end, seconds=seconds)
        await asyncio.sleep(0.12)
        await self.page.mouse.up()

    async def hover(self, selector: str, nth: int = 0, seconds: float | None = None):
        x, y = await self.center_of(selector, nth)
        await self.move(x, y, seconds)

    async def choose(self, selector: str, value: str):
        """Open a select the way a viewer expects to see it and pick one option."""
        await self.hover(selector)
        await asyncio.sleep(0.2)
        await self.page.evaluate("() => window.__demoRipple()")
        await self.page.evaluate("(s) => window.__demoDropdown(s)", selector)
        await asyncio.sleep(0.9)
        x, y = await self.page.evaluate("(v) => window.__demoDropdownAt(v)", value)
        await self.move(x, y, 0.6)
        await self.page.evaluate("(v) => window.__demoDropdownHot(v)", value)
        await asyncio.sleep(0.35)
        await self.page.evaluate("() => window.__demoRipple()")
        await asyncio.sleep(0.15)
        await self.page.select_option(selector, value)
        await self.page.evaluate("() => window.__demoDropdownClose()")

    async def wheel(self, dy: float, seconds: float = 0.8):
        steps = max(4, int(seconds * 30))
        for i in range(steps):
            await self.page.mouse.wheel(0, dy / steps)
            await asyncio.sleep(seconds / steps)


async def screen_box(page, element_id):
    """Screen rect of a canvas element, from its drawn parts (the group's own rect also covers the page origin)."""
    return await page.evaluate("""(id) => {
      const svg = document.querySelector('#diagram'); const m = svg.getScreenCTM();
      const g = svg.querySelector(`g.diagram-element[data-id="${id}"]`);
      if (!g) return null;
      const parts = [...g.querySelectorAll('rect,ellipse,circle,polygon,path,text,line')].filter(n => { const b = n.getBBox(); return b.width > 0 || b.height > 0; });
      let x1=Infinity,y1=Infinity,x2=-Infinity,y2=-Infinity;
      for (const n of parts) { const b=n.getBBox(); x1=Math.min(x1,b.x); y1=Math.min(y1,b.y); x2=Math.max(x2,b.x+b.width); y2=Math.max(y2,b.y+b.height); }
      const p = (x,y) => ({x: m.a*x + m.c*y + m.e, y: m.b*x + m.d*y + m.f});
      const a = p(x1,y1), b = p(x2,y2);
      return [a.x, a.y, b.x, b.y];
    }""", element_id)


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
