"""Record the RADU demo clips from the live web (headless Chrome screencast) with a timeline of captions/camera/speed.

usage: record.py CLIP   (main | korean | compare)
Frames and timeline go to WORK/<clip>/.
"""
from __future__ import annotations

import asyncio
import os
import base64
import json
import shutil
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

from harness import BASE, CHROME, CHROME_ARGS, CURSOR_JS, Actor, Replay, center, screen_box

S = Path(__file__).resolve().parent  # inputs/ and runs/ live next to this script
WORK = Path(os.environ.get("RADU_DEMO_WORK", "/home/data/claude-demo-work"))
COMPARE_RESULT = "82f75f57a4fe47d78f5bda88b201ed9c"
sleep = asyncio.sleep


class Recorder:
    def __init__(self, cdp, outdir: Path):
        self.cdp = cdp
        self.dir = outdir
        self.frames: list[tuple[float, str]] = []
        self.markers: list[dict] = []
        self.lag: list[float] = []
        (outdir / "frames").mkdir(parents=True, exist_ok=True)

    async def start(self):
        self.cdp.on("Page.screencastFrame", self._on_frame)
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 88, "maxWidth": 3840,
                                                     "maxHeight": 2160, "everyNthFrame": 1})
        self.t0 = time.time()
        self.mark("start")

    def _on_frame(self, params):
        now = time.time()
        ts = params.get("metadata", {}).get("timestamp") or now
        self.lag.append(now - ts)
        name = f"{len(self.frames):06d}.jpg"
        (self.dir / "frames" / name).write_bytes(base64.b64decode(params["data"]))
        self.frames.append((ts, name))
        asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))

    def mark(self, kind, **kw):
        self.markers.append({"t": time.time(), "kind": kind, **kw})

    def cap(self, title=None, sub=None):
        self.mark("caption", title=title, sub=sub)

    def cam(self, zoom=1.0, cx=960.0, cy=540.0, dur=0.9):
        self.mark("camera", zoom=zoom, cx=cx, cy=cy, dur=dur)

    def speed(self, factor, badge=None):
        self.mark("speed", factor=factor, badge=badge)

    def cut(self, on: bool):
        self.mark("cut", on=on)

    async def stop(self):
        self.mark("end")
        await sleep(0.3)
        await self.cdp.send("Page.stopScreencast")
        lag = sorted(self.lag)
        info = {"frames": self.frames, "markers": self.markers, "t0": self.t0, "t1": time.time(),
                "lag_median": lag[len(lag) // 2] if lag else None}
        (self.dir / "timeline.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        return info


RENDERED_STYLE = """(id) => {
  const g = document.querySelector(`#diagram g.diagram-element[data-id="${id}"]`);
  const shape = g && g.querySelector('ellipse,rect,polygon,path,circle');
  const t = g && g.querySelector('text');
  const hex = (c) => { const m = (c || '').match(/[\\d.]+/g); if (!m || m.length < 3) return null; return '#' + m.slice(0, 3).map(v => Math.round(+v).toString(16).padStart(2, '0')).join(''); };
  const cs = (n, k) => n ? getComputedStyle(n)[k] : null;
  return {stroke: hex(cs(shape, 'stroke')), fill: hex(cs(shape, 'fill')), text: hex(cs(t, 'fill')),
          font: t ? parseFloat(cs(t, 'fontSize')) : null};
}"""


async def settle(R: "Recorder", seconds: float = 2.8):
    """Let the editor's delayed autosave (1.8 s after an edit) run before typing in the property
    panel: the autosave applies and redraws the panel, which would take the focus away mid-typing.
    Nothing moves meanwhile, so the wait is cut from the video."""
    R.cut(True)
    await sleep(seconds)
    R.cut(False)


async def focus_field(page, a: Actor, field: str):
    for _ in range(3):
        await a.click(field)
        await sleep(0.15)
        if await page.evaluate("(id) => document.activeElement && document.activeElement.id === id", field.lstrip("#")):
            return
    raise RuntimeError(f"could not focus {field}")


async def inspector_edit(page, a: Actor, eid: str, field: str, value: str, font_size=None, look=None,
                         colors=("stroke", "fill", "text")):
    """Select an element on the canvas, edit its text in the property panel and apply,
    keeping the colours and (unless given) the font size it is drawn with."""
    look = look or await page.evaluate(RENDERED_STYLE, eid)
    await a.click(at=center(await screen_box(page, eid)))
    await sleep(0.8)
    await focus_field(page, a, field)
    await page.keyboard.press("Control+A")
    await sleep(0.15)
    await page.keyboard.type(value, delay=150)
    await sleep(0.35)
    size = font_size or (round(look["font"]) if look.get("font") else None)
    if size:
        await focus_field(page, a, "#prop-font-size")
        await page.keyboard.press("Control+A")
        await page.keyboard.type(str(size), delay=110)
        await sleep(0.3)
    fields = {"stroke": "#prop-stroke", "fill": "#prop-fill", "text": "#prop-text-color"}
    colors = {fields[key]: look[key] for key in colors if look.get(key)}
    await page.evaluate("""(colors) => { for (const [sel, v] of Object.entries(colors)) {
        const i = document.querySelector(sel); if (!i) continue;
        i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true})); } }""", colors)
    await a.click("#apply")
    await sleep(1.0)


async def upload(page, a: Actor, image: Path):
    async with page.expect_file_chooser() as chooser:
        await a.click("#replace-image")
    await (await chooser.value).set_files(str(image))


async def wait_analysis(page):
    await page.wait_for_selector("#busy-overlay", state="attached", timeout=10000)
    await page.wait_for_selector("#busy-overlay", state="detached", timeout=180000)


async def clip_main(page, a: Actor, R: Recorder, replay: Replay):
    image = S / "inputs" / "writer017_fc_009b.png"
    await a.move(1180, 640, 0.01)
    R.cam(1.0, 960, 540, 0)
    R.cap("RADU 작업실", "손으로 그린 순서도 사진을 편집할 수 있는 디지털 순서도로 복원합니다")
    await sleep(3.6)

    # 1 upload
    R.cap("① 손그림 순서도 사진 올리기", "사진이나 스캔 이미지(PNG · JPG · HEIC 등)를 그대로 올립니다")
    await sleep(0.6)
    await upload(page, a, image)
    await sleep(0.6)
    R.cam(1.12, 900, 520, 1.2)
    await a.move(1020, 760, 1.0)
    await sleep(2.4)

    # 2 models
    R.cam(2.0, 480, 790, 1.1)
    R.cap("② 분석 모델 선택", "자동 모드: 글자 영역마다 한국어 필기 LoRA와 영문·도식 LoRA 중 알맞은 쪽을 고릅니다")
    await sleep(0.4)
    await a.hover("#ocr-engine")
    await sleep(4.4)
    R.cap("② 분석 모델 선택", "구조 인식: Qwen3-VL-4B LoRA · 순서도는 ‘도식’만 고르면 더 빠르고 오검출이 줄어듭니다")
    await sleep(1.6)
    await a.choose("#structure-model", "qwen-diagram")
    await sleep(2.2)
    R.cap("직접 학습한 LoRA 모델 4개", "PaddleOCR-VL 1.6 LoRA 2종(한국어 필기 · 영문/도식 글자) + Qwen3-VL-4B LoRA 2종(도식 · 수식/표)")
    await a.move(150, 960, 0.6)
    await a.wheel(560, 1.1)
    await sleep(0.3)
    box = await page.locator("#lora-models summary").bounding_box()
    R.cam(2.0, 480, min(box["y"] + 190, 810), 0.9)
    await a.click("#lora-models summary")
    await sleep(5.6)
    await a.move(150, 700, 0.5)
    await a.wheel(-900, 1.0)
    await sleep(0.3)

    # 3 analyse
    R.cam(1.0, 960, 540, 1.0)
    R.cap("③ 이미지 분석", "전처리 → Qwen3-VL 구조 인식 → PaddleOCR-VL 글자 인식 → 관계 복원 (GPU 1장)")
    await sleep(0.5)
    await a.click("#analyze")
    R.speed(8, f"▶▶ 8배속 · 실제 분석 시간 {replay.analyze_seconds:.1f}초")
    await a.move(1110, 690, 0.8)
    await wait_analysis(page)
    R.speed(1)
    await sleep(0.4)

    # 4 OCR view
    R.cam(1.25, 760, 520, 1.0)
    R.cap("④ 분석 결과 · OCR 기준", "읽어 낸 글자와 위치:  x>y · T = Y · Y = X · x = T · then · Else")
    await sleep(4.6)

    # 5 RADU restore
    R.cap("⑤ RADU 복원", "왼쪽은 원본 사진 위 인식 결과, 오른쪽은 도형·화살표·연결을 복원한 편집 가능한 순서도")
    await a.click("#radu-view")
    R.cam(1.3, 956, 560, 1.0)
    await sleep(5.2)
    R.cap("⑤ RADU 복원 · 작업 순서", "화살표 방향으로 1 → 5 단계를 정하고 then / Else 분기까지 이어 줍니다")
    await a.click("nav.tabs button[data-tab=relations]")
    R.cam(1.55, 1430, 430, 1.0)
    await sleep(5.0)
    await a.click("nav.tabs button[data-tab=properties]")
    await sleep(0.3)

    # 6 edit
    R.cam(1.4, 1345, 570, 1.0)
    R.cap("⑥ 웹에서 검수·편집", "화살촉을 글자 ‘U’로 잘못 읽은 항목을 골라 삭제합니다")
    await sleep(1.0)
    for eid in ("ocr-text-0001", "ocr-text-0008"):
        await a.click(at=center(await screen_box(page, eid)))
        await sleep(0.9)
        await a.click("#delete-selected")
        await sleep(0.9)
    R.cap("⑥ 웹에서 검수·편집", "빈 원 도형에 ‘시작’, ‘끝’ 라벨과 글자 크기를 넣고 변경을 적용합니다")
    for eid, label in (("qwen-node-0001", "시작"), ("qwen-node-0005", "끝")):
        await settle(R)
        await inspector_edit(page, a, eid, "#prop-label", label, font_size=64)
    R.cap("⑥ 웹에서 검수·편집", "도형을 옮기면 연결된 화살표가 함께 따라옵니다")
    x1, y1, x2, y2 = await screen_box(page, "qwen-node-0004")
    grab = (x1 + 12, y1 + 12)
    await a.drag(grab, (grab[0] + 120, grab[1] + 6), seconds=1.2)
    await sleep(1.6)
    await a.click(at=(1300, 900))  # empty canvas: clear the selection
    await sleep(0.5)
    R.cap("⑥ 웹에서 검수·편집", "편집 내용은 작업 순서(1 시작 → … → 5 끝)와 JSON에 바로 반영됩니다")
    await a.click("nav.tabs button[data-tab=relations]")
    R.cam(1.55, 1430, 430, 1.0)
    await sleep(4.4)

    # 7 JSON
    R.cam(1.0, 960, 540, 0.9)
    R.cap("⑦ 결과 JSON", "작업 순서(flow) · 요소 · 관계 · OCR · 모델 정보가 구조화된 JSON으로 남습니다")
    await a.click("#view-json")
    await sleep(0.6)
    pre = await page.locator("#json-view-text").bounding_box()
    R.cam(1.55, pre["x"] + pre["width"] / 2, pre["y"] + 230, 1.0)
    await sleep(3.2)
    await a.move(pre["x"] + pre["width"] / 2, pre["y"] + 300, 0.6)
    await a.wheel(420, 1.2)
    await sleep(2.6)
    R.cam(1.0, 960, 540, 0.8)
    await a.click(".modal-close")
    await sleep(0.6)

    # 8 export
    R.cap("⑧ 내보내기", "JSON · SVG · PNG · PDF로 내보내 문서와 발표 자료에 바로 씁니다")
    await a.click("#export-menu")
    await sleep(0.7)
    await a.click("#export-preview")
    await sleep(0.4)
    modal = await page.locator(".modal").bounding_box()
    R.cam(1.45, modal["x"] + modal["width"] / 2, modal["y"] + modal["height"] / 2 + 10, 1.0)
    await page.wait_for_selector("#export-preview-result img", timeout=20000)
    await sleep(2.4)
    for fmt in ("json", "png", "pdf"):
        await a.hover(f"[data-format={fmt}]", seconds=0.45)
        await sleep(0.35)
    async with page.expect_download(timeout=20000) as download:
        await a.click("[data-format=svg]")
    await download.value
    R.cam(1.0, 960, 540, 1.0)
    await sleep(2.6)
    await a.click("#radu-view")
    await sleep(2.0)


async def clip_korean(page, a: Actor, R: Recorder, replay: Replay):
    image = S / "inputs" / "hf-0137_flowchart.png"
    R.cut(True)
    await upload(page, a, image)
    await page.select_option("#structure-model", "qwen-diagram")
    await sleep(0.8)
    await a.move(190, 318, 0.4)
    await sleep(0.3)
    R.cut(False)
    R.cam(1.0, 960, 540, 0)
    R.cap("예시 2 · 한국어 손글씨 순서도", "모눈종이 노트 사진 · 한글, 영문, 코드가 섞여 있습니다")
    await sleep(3.4)
    await a.click("#analyze")
    R.speed(8, f"▶▶ 8배속 · 실제 분석 시간 {replay.analyze_seconds:.1f}초")
    await a.move(1100, 700, 0.8)
    await wait_analysis(page)
    R.speed(1)
    await sleep(0.3)
    routes = replay.doc["ocr"]["metadata"].get("route_counts", {})
    R.cam(1.45, 760, 540, 1.0)
    R.cap("글자 영역마다 알맞은 LoRA로 인식",
          f"한국어 필기 LoRA {routes.get('parent', 0)}줄 · 영문·도식 LoRA {routes.get('diagram', 0)}줄 · ↓ 같은 화살표 기호도 글자로 읽습니다")
    await sleep(5.2)
    R.cap("RADU 복원", "화살표 기호와 도식 화살표로 ‘시작 → RA 생성 → … → 끝’ 순서를 복원합니다")
    await a.click("#radu-view")
    R.cam(1.1, 956, 589, 1.0)
    await sleep(5.0)
    # Words inside a restored box belong to the box there, so they are corrected on the photo overlay.
    looks = {eid: await page.evaluate(RENDERED_STYLE, eid) for eid in ("ocr-text-0006", "ocr-text-0015")}
    R.cap("잘못 읽은 글자는 원본 위에서 바로 수정", "‘RA값 조기의’ → ‘RA값 초기화’,  ‘슬’ → ‘끝’  (모델이 읽은 원문은 기록으로 남습니다)")
    await a.click("#view-mode")
    await sleep(0.8)
    low = await screen_box(page, "ocr-text-0015")
    R.cam(1.25, 1920 - 960 / 1.25, low[3] - 280 / 1.25, 1.0)
    await sleep(1.2)
    for i, (eid, text) in enumerate((("ocr-text-0006", "RA값 초기화"), ("ocr-text-0015", "끝"))):
        if i == 1:
            R.cap(None)  # the second word sits at the bottom of the photo, under the caption
        await settle(R)
        await inspector_edit(page, a, eid, "#prop-text", text, look=looks[eid], colors=("text",))
    await sleep(0.8)
    R.cap("수정한 글자는 복원 순서도에 바로 반영됩니다", "관계 탭의 작업 순서에도 ‘RA값 초기화’와 ‘끝’이 그대로 이어집니다")
    await a.click("#radu-view")
    R.cam(1.2, 956, 600, 1.0)
    await sleep(1.2)
    await a.click("nav.tabs button[data-tab=relations]")
    R.cam(1.25, 1290, 600, 1.0)
    await sleep(4.6)
    R.cam(1.0, 960, 540, 1.0)
    await sleep(1.6)


async def clip_compare(page, a: Actor, R: Recorder, replay):
    R.cam(1.0, 960, 540, 0)
    await a.move(1250, 300, 0.01)
    R.cap("모델 비교 페이지", "같은 노트 사진에서 기존 도식 LoRA와 팀 도식 LoRA가 찾은 도형·화살표·연결을 나란히 비교합니다")
    await sleep(3.6)
    R.cam(1.3, 960, 520, 1.1)
    await a.hover(".arm:nth-child(1) .counts", seconds=0.8)
    await sleep(1.6)
    await a.hover(".arm:nth-child(2) .counts", seconds=0.8)
    await sleep(2.0)
    R.cam(1.0, 960, 540, 1.0)
    await a.click("#show-ids")
    await sleep(0.6)
    await a.move(960, 820, 0.6)
    await a.wheel(520, 1.4)
    R.cap("모델 비교 페이지", "도형 ID와 연결 방향을 켜서 두 모델의 차이를 원본 위에서 확인합니다")
    await sleep(3.2)
    await a.wheel(-520, 1.0)
    await sleep(1.6)


CLIPS = {
    "main": (clip_main, "auto_w17", "writer017_fc_009b.png", 23.8),
    "korean": (clip_korean, "auto_kr", "hf-0137_flowchart.png", 32.5),
    "compare": (clip_compare, None, None, 0),
}


async def main(name: str):
    fn, run, image, seconds = CLIPS[name]
    out = WORK / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    replay = Replay(S / "runs" / run, S / "inputs" / image, analyze_seconds=seconds) if run else None
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=CHROME, headless=True,
                                          args=CHROME_ARGS + ["--force-device-scale-factor=2", "--window-size=1920,1167"])
        ctx = await browser.new_context(no_viewport=True, locale="ko-KR", accept_downloads=True)
        await ctx.add_init_script(CURSOR_JS)
        if replay:
            await ctx.route("**/api/**", replay.handle)
        else:
            async def read_only(route):
                if route.request.method != "GET":
                    await route.abort()
                else:
                    await route.continue_()
            await ctx.route("**/api/**", read_only)
        page = await ctx.new_page()
        size = await page.evaluate("() => [innerWidth, innerHeight, devicePixelRatio]")
        assert size == [1920, 1080, 2], size
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        url = BASE + (f"static/diagram-compare.html?result={COMPARE_RESULT}" if name == "compare" else "")
        await page.goto(url, wait_until="networkidle")
        await sleep(1.5)
        a = Actor(page)
        cdp = await ctx.new_cdp_session(page)
        R = Recorder(cdp, out)
        await R.start()
        await sleep(0.5)
        try:
            await fn(page, a, R, replay)
        finally:
            info = await R.stop()
            await browser.close()
    print(name, "frames", len(info["frames"]), "secs", round(info["t1"] - info["t0"], 1),
          "lag_median", info["lag_median"], "errors", errors)
    if replay:
        print("replay log", replay.log, "saves", len(replay.saved))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
