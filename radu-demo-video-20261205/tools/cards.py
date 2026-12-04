"""Render the title, section and closing cards (1920x1080 PNG) with headless Chrome."""
import asyncio
import os
from pathlib import Path

from playwright.async_api import async_playwright

S = Path(__file__).resolve().parent  # inputs/ and runs/ live next to this script
OUT = Path(os.environ.get("RADU_DEMO_WORK", "/home/data/claude-demo-work")) / "cards"
PHOTO = (S / "inputs" / "writer017_fc_009b.png").as_uri()
KOREAN = (S / "inputs" / "hf-0137_flowchart.png").as_uri()
RESTORED = (OUT / "restored.png").as_uri()
COMPARE = (OUT / "compare.png").as_uri()

BASE_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{width:1920px;height:1080px;overflow:hidden;color:#fff;font-family:'Noto Sans CJK KR','Noto Sans KR',sans-serif;
  background:radial-gradient(1100px 760px at 78% 32%,#23317d 0%,rgba(13,19,48,0) 70%),
             radial-gradient(900px 700px at 8% 100%,#1a2463 0%,rgba(13,19,48,0) 65%),#0d1330;}
.grid{position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.045) 1px,transparent 1px),
  linear-gradient(90deg,rgba(255,255,255,.045) 1px,transparent 1px);background-size:48px 48px;}
.brand{display:flex;align-items:center;gap:26px}
.mark{width:92px;height:92px;border-radius:24px;background:#4f62e8;display:flex;align-items:center;justify-content:center;
  font-weight:700;font-size:56px;box-shadow:0 18px 40px rgba(79,98,232,.45)}
.radu{font-size:112px;font-weight:700;letter-spacing:6px;line-height:1}
.en{font-size:31px;color:#aeb8ef;letter-spacing:.6px;margin-top:22px}
.ko{font-size:42px;font-weight:700;line-height:1.38;margin-top:34px;max-width:900px}
.row{display:flex;align-items:center;gap:22px;margin-top:46px}
.pill{background:#4f62e8;border-radius:999px;padding:12px 30px;font-size:30px;font-weight:700}
.pill.ghost{background:rgba(255,255,255,.09);border:1px solid rgba(255,255,255,.18)}
.meta{font-size:27px;color:#9aa6dc}
.card{position:absolute;background:#fff;border-radius:18px;padding:16px;box-shadow:0 30px 70px rgba(0,0,0,.45)}
.card img{display:block;border-radius:8px;object-fit:contain;background:#fff}
.cap{position:absolute;font-size:26px;font-weight:700;color:#cfd6ff;letter-spacing:.5px}
.arrow{position:absolute;font-size:92px;color:#7f8ff5;font-weight:700}
"""

TITLE = f"""<div class="grid"></div>
<div style="position:absolute;left:140px;top:205px">
  <div class="brand"><div class="mark">R</div><div class="radu">RADU</div></div>
  <div class="en">Relation Aware Document Understanding</div>
  <div class="ko">요소 간 관계 인식 기반<br>복합 문서 이해 및 디지털 복원 시스템</div>
  <div class="row"><div class="pill">시연 영상</div><div class="meta">Team Detector · 2026-2 캡스톤디자인</div></div>
</div>
<div class="card" style="left:1060px;top:170px;transform:rotate(-4deg)"><img src="{PHOTO}" style="width:380px;height:354px"></div>
<div class="cap" style="left:1130px;top:585px">손그림 사진</div>
<div class="arrow" style="left:1468px;top:330px">→</div>
<div class="card" style="left:1430px;top:470px;transform:rotate(3deg)"><img src="{RESTORED}" style="width:390px;height:363px"></div>
<div class="cap" style="left:1520px;top:880px">편집 가능한 디지털 순서도</div>
"""

SECTION_KOREAN = f"""<div class="grid"></div>
<div style="position:absolute;left:140px;top:300px">
  <div class="pill ghost" style="display:inline-block">예시 2</div>
  <div style="font-size:86px;font-weight:700;margin-top:34px">한국어 손글씨 순서도</div>
  <div style="font-size:36px;color:#cfd6ff;margin-top:26px">모눈종이 노트 사진 · 한글·영문·코드가 섞인 필기</div>
  <div class="meta" style="margin-top:22px">직접 라벨링한 HybridOCR_CustomNotes hf-0137의 일부</div>
</div>
<div class="card" style="left:1290px;top:150px;transform:rotate(3deg)"><img src="{KOREAN}" style="width:470px;height:494px"></div>
"""

SECTION_COMPARE = f"""<div class="grid"></div>
<div style="position:absolute;left:140px;top:150px">
  <div class="pill ghost" style="display:inline-block">추가 기능</div>
  <div style="font-size:80px;font-weight:700;margin-top:30px">Qwen 도식 LoRA 모델 비교</div>
  <div style="font-size:34px;color:#cfd6ff;margin-top:22px">같은 이미지에서 두 LoRA가 찾은 도형·화살표·연결을 나란히 확인합니다</div>
</div>
<div class="card" style="left:240px;top:480px;padding:12px"><img src="{COMPARE}" style="width:1440px;height:470px;object-fit:cover;object-position:top"></div>
"""

OUTRO = """<div class="grid"></div>
<div style="position:absolute;left:140px;top:170px">
  <div class="brand"><div class="mark">R</div><div class="radu" style="font-size:96px">RADU</div></div>
  <div style="margin-top:64px;display:flex;flex-direction:column;gap:30px;font-size:38px;line-height:1.35">
    <div><span style="color:#8f9dff;font-weight:700">01</span>&nbsp;&nbsp;손그림 순서도 사진 → 글자 · 도형 · 화살표 · 작업 순서 자동 복원</div>
    <div><span style="color:#8f9dff;font-weight:700">02</span>&nbsp;&nbsp;직접 튜닝한 LoRA: PaddleOCR-VL 1.6 (한국어 필기 · 영문/도식 글자)<br>
      <span style="visibility:hidden">02</span>&nbsp;&nbsp;+ Qwen3-VL-4B (도식 · 수식/표 구조)</div>
    <div><span style="color:#8f9dff;font-weight:700">03</span>&nbsp;&nbsp;웹에서 검수 · 편집 → JSON · SVG · PNG · PDF 내보내기</div>
  </div>
  <div class="meta" style="margin-top:70px">Team Detector · 2026-2 캡스톤디자인</div>
</div>
"""

CARDS = {"title": TITLE, "sec_korean": SECTION_KOREAN, "sec_compare": SECTION_COMPARE, "outro": OUTRO}


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                                          args=["--disable-gpu", "--allow-file-access-from-files"])
        page = await browser.new_page(viewport={"width": 1920, "height": 1080})
        for name, body in CARDS.items():
            html = OUT / f"{name}.html"
            html.write_text(f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><style>{BASE_CSS}</style></head>"
                            f"<body>{body}</body></html>", encoding="utf-8")
            await page.goto(html.as_uri(), wait_until="load")
            await page.wait_for_timeout(400)
            await page.screenshot(path=str(OUT / f"{name}.png"))
        await browser.close()
    print("cards:", ", ".join(CARDS))


asyncio.run(main())
